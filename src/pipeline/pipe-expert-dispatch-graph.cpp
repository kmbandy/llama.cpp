#include "pipe-expert-dispatch-graph.h"
#include "pipe-prefetch-hints.h"
#include "pipe-issue-trace.h"
#include "pipe-wait-slot-key.h"
#include "pipe-span-trace.h"
#include "pipe-local-experts.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <climits>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <thread>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include <unistd.h>

// Weak: only present when the HIP backend is linked in (WP_WAIT_* knobs).
extern "C" void * ggml_backend_cuda_host_alloc_coherent(size_t size) __attribute__((weak));
extern "C" void   ggml_backend_cuda_host_free_coherent(void * ptr) __attribute__((weak));

// WP_SPINE_SPAN_TRACE: ggml scheduler split events -> spine span trace (see pipe-span-trace.h).
static void spine_sched_span_hook(int ev, int split_id, int n_splits, int is_gpu) {
    pipe_span::sched_event(ev, split_id, n_splits, is_gpu);
}

[[maybe_unused]] static const bool g_spine_sched_span_hook_set = [] {
    if (pipe_span::on()) {
        ggml_backend_sched_set_span_hook(spine_sched_span_hook);
    }
    return true;
}();

namespace pipe_expert_dispatcher {
namespace {

using dispatch_clock = std::chrono::steady_clock;

bool dispatch_stats_enabled() {
    const char * value = std::getenv("WP_DISPATCH_STATS");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

// Guards phantom-row detection (note_batch_tokens below): only meaningful
// when the verify/draft batch is actually padded with phantom mask tokens,
// which since the 2026-08-24 split is WP_SPEC_CONST_WIDTH's decision alone
// -- WP_DS4_CONST_SHAPE=1 no longer implies padding (see
// tools/server/server-context.cpp server_spec_const_width()).
bool const_shape_enabled() {
    static const bool enabled = [] {
        const char * width = std::getenv("WP_SPEC_CONST_WIDTH");
        return width != nullptr && std::atoi(width) > 0;
    }();
    return enabled;
}

bool layer_trace_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_DS4_LAYER_TRACE");
        return value != nullptr && value[0] != '\0';
    }();
    return enabled;
}

uint64_t elapsed_ns(dispatch_clock::time_point begin, dispatch_clock::time_point end) {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
}

bool parse_layer_suffix(const char * name, int32_t & layer) {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
    const char * dash = std::strrchr(name, '-');
    if (dash == nullptr || dash[1] == '\0') {
        return false;
    }
    char * end = nullptr;
    const long value = std::strtol(dash + 1, &end, 10);
    if (end == dash + 1 || *end != '\0' || value < 0 || value > INT32_MAX) {
        return false;
    }
    layer = (int32_t) value;
    return true;
}

bool parse_issue_marker(const char * name, int32_t & layer) {
    static constexpr const char * prefix = "wp_spine_dispatch_issue-";
    constexpr size_t prefix_len = sizeof("wp_spine_dispatch_issue-") - 1;
    if (name == nullptr || std::strncmp(name, prefix, prefix_len) != 0) {
        return false;
    }
    char * end = nullptr;
    const long value = std::strtol(name + prefix_len, &end, 10);
    if (end == name + prefix_len || *end != '-' || value < 0 || value > INT32_MAX) {
        return false;
    }
    layer = (int32_t) value;
    return true;
}

bool parse_wait_marker(const char * name, int32_t & layer) {
    static constexpr const char * prefix = "wp_spine_dispatch_wait-";
    constexpr size_t prefix_len = sizeof("wp_spine_dispatch_wait-") - 1;
    if (name == nullptr || std::strncmp(name, prefix, prefix_len) != 0) {
        return false;
    }
    char * end = nullptr;
    const long value = std::strtol(name + prefix_len, &end, 10);
    if (end == name + prefix_len || *end != '\0' || value < 0 || value > INT32_MAX) {
        return false;
    }
    layer = (int32_t) value;
    return true;
}

FILE * spine_layer_profile_log() {
    static std::mutex mutex;
    static FILE * file = nullptr;
    static bool opened = false;
    std::lock_guard<std::mutex> lock(mutex);
    if (!opened) {
        const char * path = std::getenv("WP_SPINE_LAYER_PROFILE_LOG");
        file = path != nullptr && path[0] != '\0' ? std::fopen(path, "w") : stderr;
        if (file == nullptr) {
            file = stderr;
        }
        opened = true;
        if (file != nullptr) {
            std::fprintf(file, "# WP_SPINE_LAYER_PROFILE ubatch_index\tn_tokens\tlayer\tms_pre\tms_issue\tms_wait\tms_post\tms_total\tms_gap\n");
            std::fprintf(file, "# split timestamps are host-side submission boundaries; no extra backend synchronization is added\n");
            std::fprintf(file, "# ms_gap (2026-09-26): graph-thread time between finish_dispatch() returning and post timing starting -- currently outside both ms_wait and ms_post; see spine_layer_profile_record::ns_gap\n");
        }
    }
    return file;
}

double profile_ms(uint64_t ns) {
    return (double) ns / 1000000.0;
}

int parse_port(const std::string & text) {
    int        port   = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), port);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() || port <= 0 || port > 65535) {
        throw std::invalid_argument("--expert-dispatch expects host:port[,host:port...]");
    }
    return port;
}

std::vector<endpoint> parse_endpoints(const std::string & text) {
    std::vector<endpoint> result;
    size_t                begin = 0;
    while (begin < text.size()) {
        const size_t      comma = text.find(',', begin);
        const std::string item  = text.substr(begin, comma == std::string::npos ? std::string::npos : comma - begin);
        const size_t      colon = item.rfind(':');
        if (colon == std::string::npos || colon == 0 || colon + 1 == item.size()) {
            throw std::invalid_argument("--expert-dispatch expects host:port[,host:port...]");
        }
        result.push_back({
            item.substr(0, colon),
            parse_port(item.substr(colon + 1)),
            "",
        });
        if (comma == std::string::npos) {
            break;
        }
        begin = comma + 1;
    }
    if (result.empty() || begin == text.size()) {
        throw std::invalid_argument("--expert-dispatch expects host:port[,host:port...]");
    }
    return result;
}

struct ngram_env_config {
    std::string path;
    int32_t     top_m = 0;
};

ngram_env_config get_ngram_env_config(int32_t n_expert) {
    ngram_env_config result;
    const char * value = std::getenv("WP_HINT_NGRAM");
    if (value == nullptr || value[0] == '\0') {
        return result;
    }
    result.path = value;
    result.top_m = hint_expert_cap(n_expert);
    const size_t comma = result.path.rfind(',');
    if (comma == std::string::npos || comma + 1 == result.path.size()) {
        return result;
    }
    int parsed = 0;
    const char * begin = result.path.data() + comma + 1;
    const char * end = result.path.data() + result.path.size();
    const auto number = std::from_chars(begin, end, parsed);
    if (number.ec == std::errc() && number.ptr == end) {
        result.path.resize(comma);
        result.top_m = std::min<int32_t>(hint_expert_cap(n_expert), std::max(0, parsed));
    }
    return result;
}

// WP_ROUTING_COUNTS_DUMP=<path> (diagnostics only): counts how often each (layer, expert) is selected by the router
// in decode/verify issues (1..64 tokens) and rewrites <path> every 20000 counted issue calls and at exit.
constexpr int64_t  kRoutingCountsMaxTokens = 64;
constexpr uint64_t kRoutingCountsDumpEvery = 20000;

const std::string & routing_counts_path() {
    static const std::string path = [] {
        const char * value = std::getenv("WP_ROUTING_COUNTS_DUMP");
        return std::string(value != nullptr ? value : "");
    }();
    return path;
}

bool routing_counts_enabled() {
    return !routing_counts_path().empty();
}

// Sized by what is routed, not by a fixed model shape: keyed (layer, expert), guarded by g_routing_counts_mutex. Never
// freed (the atexit dump may run during shutdown).
std::map<std::pair<int32_t, int32_t>, uint64_t> & routing_counts_table() {
    static auto * table = new std::map<std::pair<int32_t, int32_t>, uint64_t>();
    return *table;
}

std::atomic<uint64_t> g_routing_counts_calls{0};
std::mutex            g_routing_counts_mutex;

void routing_counts_dump() noexcept {
    try {
        const std::string & path = routing_counts_path();
        if (path.empty()) {
            return;
        }
        std::lock_guard<std::mutex> lock(g_routing_counts_mutex);
        struct entry { uint64_t count; int layer; int expert; };
        std::vector<entry> entries;
        for (const auto & kv : routing_counts_table()) {
            if (kv.second != 0) {
                entries.push_back({ kv.second, kv.first.first, kv.first.second });
            }
        }
        std::sort(entries.begin(), entries.end(), [](const entry & a, const entry & b) {
            if (a.count != b.count) return a.count > b.count;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });
        const std::string tmp = path + ".tmp";
        FILE * f = std::fopen(tmp.c_str(), "w");
        if (f == nullptr) {
            return;
        }
        std::fprintf(f, "# WP_ROUTING_COUNTS_DUMP decode/verify routing counts\n");
        for (const entry & en : entries) {
            std::fprintf(f, "%d %d  # %llu\n", en.layer, en.expert, (unsigned long long) en.count);
        }
        std::fclose(f);
        std::rename(tmp.c_str(), path.c_str());
    } catch (...) {
    }
}

// The routing and activation reads below use ggml_get_*_1d and raw data pointers, which are valid only for host
// memory. The check runs once per op call (not per element) and throws, so the op latches a failure.
static void require_host_tensors(const char * where, std::initializer_list<const ggml_tensor *> tensors) {
    for (const ggml_tensor * t : tensors) {
        if (t != nullptr && t->buffer != nullptr && !ggml_backend_buffer_is_host(t->buffer)) {
            throw std::runtime_error(std::string(where) + ": tensor '" + ggml_get_name(t) +
                                     "' is not in host memory (output is invalid)");
        }
    }
}

void routing_counts_record(const ggml_tensor * selected_experts, int layer) noexcept {
    try {
        const int64_t n_tokens = selected_experts->ne[1];
        if (n_tokens < 1 || n_tokens > kRoutingCountsMaxTokens || layer < 0) {
            return;
        }
        static const bool atexit_registered = [] { return std::atexit(routing_counts_dump) == 0; }();
        (void) atexit_registered;
        const int64_t n = n_tokens * selected_experts->ne[0];
        {
            std::lock_guard<std::mutex> lock(g_routing_counts_mutex);
            auto & table = routing_counts_table();
            for (int64_t i = 0; i < n; ++i) {
                const int32_t expert = ggml_get_i32_1d(selected_experts, (int) i);
                if (expert < 0) {
                    continue;
                }
                ++table[std::make_pair((int32_t) layer, expert)];
            }
        }
        const uint64_t calls = g_routing_counts_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (calls % kRoutingCountsDumpEvery == 0) {
            routing_counts_dump();
        }
    } catch (...) {
    }
}

}  // namespace

// WP_LOCAL_GPU_PREDICT: userdata of the predict host op (see build_pred_next_op).
struct graph_dispatcher::pred_next_owner {
    graph_dispatcher * owner;
    int32_t            target_layer;
};

// WP_ISSUE_OFFLOAD: everything one offloaded issue op hands to the issue thread. The graph thread fills the
// copies (never graph tensor memory, which the allocator may reuse once the op returns) and the shadow tensor
// headers point at them, so the issue body reads the same ne/nb and element values it reads from the graph
// tensors. Owned by the op_context (one per context, reused across calls): the wait op joins it before the
// context is posted again, so the buffers are never written while the issue thread reads them.
struct graph_dispatcher::issue_job {
    std::vector<float>   act;
    std::vector<uint8_t> wire;       // WP_ASYNC_ISSUE_GPU: packed I8 carrier bytes (n_tokens * row bytes)
    uint64_t             async_epoch = 0;   // WP_ASYNC_ISSUE_GPU: epoch the device published (0 = graph-thread issue)
    // WP_ASYNC_ISSUE_DECODE: async_consume ran the decode prepare (+ prepare_signal) for this consume. compute_issue_impl
    // then takes no second local prepare, on either branch. Set only on success; reset when the consume returns.
    bool                 decode_prepared = false;
    // WP_LOCAL_SKIP_WAIT_ADD async: set by async_consume from decode_post_snap.skip_wait (the poller never reads live fields).
    bool                 skip_wait = false;
    // WP_ASYNC_ISSUE_GPU: the response slot this epoch was published on, resolved by the poller. The body uses it
    // directly instead of re-deriving it through wait_mode(): the graph thread may already be building the next
    // ubatch graph (no CPU split syncs the publish path), which rewrites the per-context build state wait_mode reads.
    wait_slot *          async_slot  = nullptr;
    std::vector<int32_t> sel;
    std::vector<float>   wts;
    std::vector<float>   full_act;   // chunk 0 only, and only when the full view is not the op's own activations
    std::vector<int32_t> full_sel;
    std::vector<float>   full_wts;
    float                dummy = 0.0f;   // backs the shadow of dst: the body zeroes it, the graph zeroes the real dst
    ggml_tensor dst_t{}, act_t{}, sel_t{}, wts_t{}, full_act_t{}, full_sel_t{}, full_wts_t{};
    const ggml_tensor * full_act_p = nullptr;   // nullptr = the body uses the op's own input (as the sync path does)
    const ggml_tensor * full_sel_p = nullptr;
    const ggml_tensor * full_wts_p = nullptr;
    bool        posted = false;   // graph thread only
    bool        done   = false;   // guarded by issue_mu_
    std::string error;            // written by the issue thread before done is set; read after
};

// Shadow header: same type and ne as `src`, contiguous strides, data -> a job-owned buffer.
static void make_issue_shadow(ggml_tensor & t, const ggml_tensor * src, void * data) {
    t      = ggml_tensor{};
    t.type = src->type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        t.ne[i] = src->ne[i];
    }
    t.nb[0] = ggml_type_size(src->type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    }
    t.data = data;
}

// Key of an op_context in op_contexts: one 8-key block per layer. Row groups 0..3 take 2..5, whole-layer chunks
// 0..1 take 0..1, so no (layer, group, chunk) pair shares a key with another layer or with another group/chunk.
static inline int32_t op_context_key(int32_t layer, int32_t group, int32_t chunk_index) {
    return layer * 8 + (group >= 0 ? 2 + group : chunk_index);
}

// Batch-size bounds (token counts, not model shape). Decode and spec-verify batches are at most
// k_pipe_decode_max_tokens; a larger batch is prefill-sized (wait ring, GPU wire pack, full wire view).
static constexpr int64_t k_pipe_decode_max_tokens = 64;
// Batches at or below this stay synchronous on the graph thread (the issue op is not offloaded).
static constexpr int64_t k_issue_sync_max_tokens = 16;
// Largest decode batch that gets a WP_SCORE_SUMMARY frame.
static constexpr int64_t k_score_summary_max_tokens = 16;

// Decode sequence lanes (WP_DECODE_SEQ_LANES, or its older name WP_SPINE_SEQ_LANES; 2..4, else 0 = off). Read once.
// Must agree with build_trunk_seq_lanes (qwen4exp.cpp), which reads the same two names in the same order.
static int32_t seq_lanes_env() {
    static const int32_t v = [] {
        const char * e = std::getenv("WP_DECODE_SEQ_LANES");
        if (e == nullptr) {
            e = std::getenv("WP_SPINE_SEQ_LANES");
        }
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 0;
        return (n >= 2 && n <= 4) ? (int32_t) n : (int32_t) 0;
    }();
    return v;
}

// Lanes per layer for the op's n_tokens. Small ops (n_tokens <= k_pipe_decode_max_tokens) use WP_SPINE_SEQ_LANES when it is set; all other
// ops use the row-group lanes (WP_SPINE_ROW_GROUPS, 2..4, default 2). Lanes 0..last-1 stash their routing for the
// hint block; the last lane emits it once over the union of all lanes' rows, in lane order.
static int32_t row_group_lanes(int64_t n_tokens) {
    const int32_t seq = seq_lanes_env();
    if (seq != 0 && n_tokens <= k_pipe_decode_max_tokens) {
        return seq;
    }
    static const int32_t v = [] {
        const char * e = std::getenv("WP_SPINE_ROW_GROUPS");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 2;
        return (n >= 2 && n <= 4) ? (int32_t) n : (int32_t) 2;
    }();
    return v;
}

// Most lanes any op can use: the small-op lanes when set, the row-group lanes otherwise (the larger of the two).
static int32_t max_spine_lanes() {
    return std::max(seq_lanes_env(), row_group_lanes(std::numeric_limits<int64_t>::max()));
}

// WP_ASYNC_DECODE_GATE_FIX: the decode-gate fields of a context as of its latest build. The graph thread writes it under
// decode_mu_ at build time; the poller copies it under decode_mu_ (it never reads the live op_context fields the next
// build rewrites). seq is the global build order, for the overlap diagnostic (a consume whose context was rebuilt while it
// ran). Written on every build, whatever the knob, so the diagnostic can compare.
struct decode_post_snap {
    bool                           built = false;
    int32_t                        layer = -1;
    int32_t                        slot  = 0;
    uint64_t                       seq   = 0;
    pipe_local_experts::provider * local = nullptr;
    // WP_LOCAL_SKIP_WAIT_ADD async: the local-only publish of this build skips the zero fill and the wait (see
    // note_skip_wait_built). Reset by every build (build_issue rebuilds the whole snapshot).
    bool                           skip_wait = false;
};
static std::atomic<uint64_t> g_decode_build_seq{ 0 };

struct graph_dispatcher::op_context {
    graph_dispatcher * owner = nullptr;
    int32_t            layer = -1;
    int32_t            chunk_index = 0;
    int32_t            chunk_count = 1;
    // -1 = whole layer; 0..3 = row group A..D (key op_context_key(layer, group, 0), chunk_index 0).
    int32_t            group = -1;
    int64_t            token_offset = 0;
    // WP_DISPATCH_DEVICE_PLANE: set by build_issue only when it built the slot copy for this issue (else -1 and
    // the dispatch is host-only). devplane_row0 is the absolute row this issue's rows start at in that slot.
    int32_t            devplane_slot = -1;
    int64_t            devplane_row0 = 0;
    // hparams.swiglu_clamp_exp[layer]; <= 0 means no clamp. See the note on
    // pipe_expert_dispatch_req::swiglu_clamp -- the spine's own clamped SwiGLU
    // is unreachable on the dispatch path, so the worker must apply it and the
    // limit has to travel with every request.
    float              swiglu_clamp = 0.0f;
    ggml_tensor *      issued = nullptr;
    // WP_DECODE_DEFER_HINTS=1: the post-send hint bookkeeping, run by wait_core (graph thread) just before it blocks on
    // the remote result instead of in compute_issue_impl, so the local launch and the remote send go out first.
    std::function<void()> deferred_hints;
    // WP_ISSUE_GPU_PACK: the op's src[0] is the packed ml8_4 wire carrier (set on every build of this context).
    bool               wire_packed = false;
    // WP_ASYNC_ISSUE_GPU publish lane (async_lane < 0 = none). Ring is host-mapped; depth 1 (see pipe-async-issue.h).
    int32_t            async_lane = -1;
    wait_slot *        async_slot = nullptr;   // response slot; its ctrl->pad[0] = device epoch, pad[1] = ready
    uint8_t *          async_ring_packed = nullptr;
    int32_t *          async_ring_ids = nullptr;
    float *            async_ring_wts = nullptr;
    int64_t            async_cap_tokens = 0;
    int64_t            async_n_tokens = 0;     // n_tokens of the latest build that uses this lane
    int64_t            async_row_bytes = 0;
    int64_t            async_k = 0;
    int64_t            async_n_embd = 0;
    // Set by build_issue on every build: this build chose build_publish_issue for the context (wait_mode rule E).
    bool               async_publish_built = false;
    // WP_ASYNC_ISSUE_DECODE: this build is a decode publish (the poller runs the local prepare and the gate signal).
    bool               async_decode_built = false;
    uint64_t           async_decode_epoch = 0;   // epoch whose gate signal the poller already enqueued (no double)
    decode_post_snap   decode_snap;              // WP_ASYNC_DECODE_GATE_FIX: copied by the poller under decode_mu_
    // Graph thread only: the local node's decode_gated bit of this build (note_local_gated). Reset by build_issue.
    bool               local_gated_built = false;
    // Graph thread only: the local node reads the static device tables with no decode prepare work (note_local_devtable).
    bool               local_devtable_built = false;
    // Ring publish tag (1-based index into async_publish_tags_); 0 = not a ring publisher.
    uint64_t           async_tag = 0;
    ggml_tensor *      full_activations = nullptr;
    ggml_tensor *      full_selected_experts = nullptr;
    ggml_tensor *      full_weights = nullptr;
    dispatcher::dispatch_handle handle = 0;
    // WP_LOCAL_EXPERT_OWNER: the chunk had no remote assignment, so no dispatch was opened (handle unused).
    bool               local_only = false;
    // WP_LOCAL_EXPERT_OWNER: prepare() ran for this issue (the paired wait must call release() with local_key).
    bool               local_prepared = false;
    uint64_t           local_key = 0;
    uint64_t           seq_id = 0;
    dispatch_stats     stats;
    // WP_ISSUE_OFFLOAD: the job of this context's issue op (nullptr until it is first offloaded).
    std::unique_ptr<issue_job> offload;
};

static bool async_issue_decode_on();

static int64_t wait_ring_depth();
static int64_t wait_ring_depth_secondary();
static int32_t wait_timeout_ms();
static void * doorbell_ring_block(pipe_doorbell_segment * db, uint32_t kind, int32_t ring_index, size_t need);
static std::atomic<int32_t> g_dispatcher_instances{0};

graph_dispatcher::graph_dispatcher(const std::string & endpoints,
                                   int32_t             n_embd,
                                   int32_t             n_ff_exp,
                                   int32_t             n_expert,
                                   int32_t             n_expert_used,
                                   int32_t             last_no_defer_layer,
                                   int32_t             phantom_token,
                                   const std::map<int32_t, int32_t> & layer_n_expert) :
    remote(parse_endpoints(endpoints), layer_n_expert, last_no_defer_layer, n_embd, n_ff_exp, n_expert,
           n_expert_used),
    phantom_token_(phantom_token),
    collect_stats_(dispatch_stats_enabled()) {
    // First dispatcher in the process keeps WP_WAIT_RING_SLOTS; later ones (e.g. pipeline-streams stream B) use
    // WP_WAIT_RING_SLOTS_SECONDARY.
    wait_ring_depth_ = g_dispatcher_instances.fetch_add(1) == 0 ? wait_ring_depth() : wait_ring_depth_secondary();
    if (wait_ring_depth_ > 0 && wait_ring_depth_ < 3 * (int64_t) max_spine_lanes()) {
        const int64_t requested = wait_ring_depth_;
        wait_ring_depth_ = 3 * (int64_t) max_spine_lanes();
        LLAMA_LOG_WARN("expert dispatch: wait ring depth raised from %lld to %lld (3 x %d lanes)\n",
                       (long long) requested, (long long) wait_ring_depth_, (int) max_spine_lanes());
    }
    static std::once_flag chunks_log_once;
    std::call_once(chunks_log_once, [this] {
        LLAMA_LOG_WARN("expert dispatch: wp dispatch chunks=%d\n", remote.dispatch_chunks());
    });
    // WP_ASYNC_ISSUE_DECODE: publish the effective state so the expert pool never records a compute-stream fence (and
    // never waits on an incomplete copy-stream fence) while async decode gates may be armed.
    pipe_local_experts::set_async_decode_active(async_issue_decode_on());
    if (layer_trace_enabled()) {
        const char * p = std::getenv("WP_DS4_LAYER_TRACE");
        layer_trace_ = std::fopen(p, "w");
        if (layer_trace_ != nullptr) {
            LLAMA_LOG_WARN("expert dispatch: WP_DS4_LAYER_TRACE=%s (one line per layer)\n", p);
        }
    }
    if (const char * p = std::getenv("WP_DISPATCH_NULL"); p != nullptr && p[0] == '1') {
        LLAMA_LOG_WARN(
            "expert dispatch: WP_DISPATCH_NULL=1 (TIMING PROBE: routed experts "
            "zeroed, workers never contacted, outputs are garbage)\n");
    }
    if (const char * p = std::getenv("WP_FORWARD_LOG"); p != nullptr && p[0] != '\0') {
        forward_log_ = std::fopen(p, "w");
        if (forward_log_ != nullptr) {
            LLAMA_LOG_WARN(
                "expert dispatch: WP_FORWARD_LOG=%s (one line per llama_decode: "
                "n_tokens n_layers ns_wall ns_pack ns_issue ns_wait ns_unpack "
                "ns_dispatch ns_other epoch_end)\n",
                p);
        }
    }
    if (remote.n_embd() != n_embd || remote.n_ff_exp() != n_ff_exp || remote.n_expert() != n_expert ||
        remote.n_expert_used() != n_expert_used) {
        throw std::runtime_error("expert dispatcher workers do not match the model MoE dimensions");
    }
    // PREDICTED top-M: one token's worth of pages by default (the model's n_expert_used, read from the dispatcher).
    {
        const char * v = std::getenv("WP_PREFETCH_TOPM");
        const long m = (v != nullptr && v[0] != '\0') ? strtol(v, nullptr, 10) : (long) remote.n_expert_used();
        predicted_top_m_ = m > 0 ? (size_t) m : (size_t) 0;   // 0 = uncapped
    }
    // PSCORE layer cap: the MoE layer count this dispatcher can see (host last_no_defer_layer, the worker-advertised
    // value, and the per-layer expert map). Sized here so no model layer count is a fixed constant.
    {
        int32_t cap = std::max<int32_t>(std::max<int32_t>(last_no_defer_layer, remote.last_no_defer_layer()) + 1, 1);
        for (const auto & kv : layer_n_expert) {
            cap = std::max<int32_t>(cap, kv.first + 1);
        }
        pscore_layer_cap_ = cap;
    }
    pscore_routed_.reset(new std::atomic<uint64_t>[(size_t) pscore_layer_cap_ * (size_t) n_expert]());

    const ngram_env_config ngram = get_ngram_env_config(n_expert);
    if (ngram.top_m > 0 && !ngram.path.empty()) {
        try {
            std::unique_ptr<ngram_hint_table> table(new ngram_hint_table(ngram.path));
            if (table->n_experts() != remote.n_expert()) {
                throw std::runtime_error("n-gram table expert count does not match the model");
            }
            if (last_no_defer_layer >= 0 && table->n_layers() > last_no_defer_layer + 1) {
                throw std::runtime_error("n-gram table layer count exceeds the model main stack");
            }
            ngram_top_m_ = std::min<int32_t>(ngram.top_m, table->row_width());
            LLAMA_LOG_WARN("expert dispatch: WP_HINT_NGRAM=%s,%d (%d layers, %zu token-layer rows)\n",
                           ngram.path.c_str(), ngram_top_m_, table->n_layers(), table->row_count());
            ngram_table_ = std::move(table);
        } catch (const std::exception & error) {
            LLAMA_LOG_WARN("expert dispatch: WP_HINT_NGRAM disabled: %s\n", error.what());
        }
    }

    if (last_no_defer_layer >= 0) {
        remote.set_last_no_defer_layer(last_no_defer_layer);
    }

    // Spec §3: print the ACTUAL runtime value at WARN (logger threshold 3 filters
    // INFO; libllama WARN maps to 2 and passes). A gate whose value you cannot
    // see in the log has cost this project three separate retracted measurement sets.
    // Default 0 = feature off = defer nothing. Do NOT add this to struct Options
    // (ABI mismatch 2026-07-30); env var read at startup only.
    const int k = remote.defer_k();
    LLAMA_LOG_WARN(
        "expert dispatch: WP_DEFER_K=%d (%s; 0=off/defer nothing; K=immediate experts per token) "
        "last_no_defer_layer=%d\n",
        k,
        k <= 0 ? "OFF" : "ON",
        remote.last_no_defer_layer());
}

// Defined further down (WP_ASYNC_ISSUE_GPU diagnostics); needed by the destructor's shutdown line.
static bool async_issue_gpu_enabled();
static void async_stats_line(const char * when, uint64_t jobs, uint64_t wait_ns, uint64_t handler_ns);

int graph_dispatcher::local_offset_slot(int32_t group, int32_t chunk_index) {
    int base = local_ctx_base_.load(std::memory_order_acquire);
    if (base < 0) {
        const int fresh = pipe_local_experts::acquire_ctx_base();
        int expected = -1;
        if (local_ctx_base_.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel)) {
            base = fresh;
        } else {
            pipe_local_experts::release_ctx_base(fresh);
            base = expected;
        }
    }
    return base * pipe_local_experts::k_offset_slots + pipe_local_experts::offset_slot(group, chunk_index);
}

// WP_LOCAL_SKIP_JOIN_MS (default 2000): bound of the quiescence join in end_decode after a step that built a skipped wait.
static int64_t local_skip_join_ms() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_LOCAL_SKIP_JOIN_MS");
        const long long n = (e != nullptr && e[0] != '\0') ? std::atoll(e) : 2000;
        return (int64_t) (n > 0 ? n : 2000);
    }();
    return v;
}
// Join counters: joins run, joins that timed out (poller parked), largest ready - consumed lag seen at a join.
static std::atomic<uint64_t> g_skip_join_count{ 0 };
static std::atomic<uint64_t> g_skip_join_timeouts{ 0 };
static std::atomic<uint64_t> g_skip_join_max_lag{ 0 };

graph_dispatcher::~graph_dispatcher() {
    if (pipe_local_experts::provider * lp = pipe_local_experts::get_provider()) {
        lp->ring_release(this);   // a destroyed context must not keep the process-wide ring token
    }
    struct base_release {
        std::atomic<int> & b;
        ~base_release() { const int v = b.load(); if (v >= 0) pipe_local_experts::release_ctx_base(v); }
    } base_release_guard{ local_ctx_base_ };
    async_poller_.stop();   // WP_ASYNC_ISSUE_GPU: the poller calls back into this object
    if (!pred_next_owners_.empty()) {
        // WP_LOCAL_GPU_PREDICT: one line per dispatcher, only when the predict op was ever built.
        fprintf(stderr, "expert dispatch gpu-predict: calls=%llu ids=%llu\n",
                (unsigned long long) pred_next_calls_.load(std::memory_order_relaxed),
                (unsigned long long) pred_next_ids_.load(std::memory_order_relaxed));
    }
    if (async_issue_gpu_enabled()) {
        async_stats_line("shutdown", async_poller_.jobs(), async_poller_.wait_ns(), async_poller_.handler_ns());
        std::fprintf(stderr, "wp: local-only skip joins=%llu timeouts=%llu max_lag=%llu\n",
                     (unsigned long long) g_skip_join_count.load(), (unsigned long long) g_skip_join_timeouts.load(),
                     (unsigned long long) g_skip_join_max_lag.load());
    }
    // WP_ISSUE_OFFLOAD: posted issue jobs run to completion, then the thread is joined (before the remote goes).
    issue_stop_thread();
    // Queued GPU-flag fold jobs finish (and publish) before the sockets go away.
    wait_stop_thread();
    // Best-effort drain so a short-lived context does not leave workers hanging.
    try {
        while (remote.has_open_dispatch()) {
            (void) remote.finish_dispatch();
        }
        (void) remote.drain_deferred();
    } catch (...) {
        // Destructor must not throw; workers will drop on socket close.
    }
    if (pred_thread_started_.load()) {
        {
            std::lock_guard<std::mutex> lock(pred_mutex_);
            pred_stop_ = true;
        }
        pred_cv_.notify_all();
        for (std::thread & t : pred_threads_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
    if (trace_thread_started_.load()) {
        {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            trace_stop_ = true;
        }
        trace_cv_.notify_one();
        if (trace_thread_.joinable()) {
            trace_thread_.join();
        }
    }
    if (capture_file_ != nullptr) {
        std::fclose(capture_file_);
        capture_file_ = nullptr;
    }
    if (forward_log_ != nullptr) {
        std::fclose(forward_log_);
        forward_log_ = nullptr;
    }
    if (layer_trace_ != nullptr) {
        std::fclose(layer_trace_);
        layer_trace_ = nullptr;
    }
    if (ggml_backend_cuda_host_free_coherent != nullptr) {
        for (auto & entry : wait_slots_) {
            ggml_backend_cuda_host_free_coherent(entry.second.ctrl);
        }
    }
    wait_slots_.clear();
}

void graph_dispatcher::layer_trace_issue_return(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (layer_trace_ == nullptr) {
        return;
    }
    layer_trace_record & record = layer_traces_[layer];
    record.dense_ns = 0;
    record.dense_started = time;
    record.dense_active = true;
}

void graph_dispatcher::layer_trace_wait_entry(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (layer_trace_ == nullptr) {
        return;
    }
    const auto it = layer_traces_.find(layer);
    if (it == layer_traces_.end() || !it->second.dense_active) {
        return;
    }
    it->second.dense_ns += elapsed_ns(it->second.dense_started, time);
    it->second.dense_active = false;
}

void graph_dispatcher::spine_profile_begin(dispatch_clock::time_point begin) noexcept {
    spine_profile_ = {};
    spine_profile_.begin = begin;
    spine_profile_.active = true;
}

graph_dispatcher::spine_profile_stats graph_dispatcher::spine_profile_end(dispatch_clock::time_point end) noexcept {
    spine_profile_stats stats;
    if (!spine_profile_.active) {
        return stats;
    }
    stats = spine_profile_.stats;
    if (spine_profile_.have_first_issue) {
        stats.ns_before_first_issue = elapsed_ns(spine_profile_.begin, spine_profile_.first_issue);
    }
    if (spine_profile_.have_last_wait) {
        stats.ns_after_last_wait = elapsed_ns(spine_profile_.last_wait_end, end);
    }
    const uint64_t accounted = stats.ns_dispatch_issue_total + stats.ns_dispatch_wait_total +
        stats.ns_between_issue_and_wait_total + stats.ns_before_first_issue + stats.ns_after_last_wait;
    const uint64_t ns_graph = elapsed_ns(spine_profile_.begin, end);
    stats.ns_gaps = ns_graph > accounted ? ns_graph - accounted : 0;
    spine_profile_.active = false;
    return stats;
}

void graph_dispatcher::spine_profile_issue_begin(dispatch_clock::time_point time) noexcept {
    if (!spine_profile_.active) {
        return;
    }
    spine_profile_.issue_started = time;
    spine_profile_.issue_active = true;
    if (!spine_profile_.have_first_issue) {
        spine_profile_.first_issue = time;
        spine_profile_.have_first_issue = true;
    }
}

void graph_dispatcher::spine_profile_issue_end(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (!spine_profile_.active || !spine_profile_.issue_active) {
        return;
    }
    spine_profile_.stats.ns_dispatch_issue_total += elapsed_ns(spine_profile_.issue_started, time);
    spine_profile_.issue_ended[layer] = time;
    ++spine_profile_.stats.n_layers;
    spine_profile_.issue_active = false;
}

void graph_dispatcher::spine_profile_wait_begin(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (!spine_profile_.active) {
        return;
    }
    const auto it = spine_profile_.issue_ended.find(layer);
    if (it != spine_profile_.issue_ended.end()) {
        spine_profile_.stats.ns_between_issue_and_wait_total += elapsed_ns(it->second, time);
    }
    spine_profile_.issue_started = time;
    spine_profile_.issue_active = true;
}

void graph_dispatcher::spine_profile_wait_end(dispatch_clock::time_point time) noexcept {
    if (!spine_profile_.active || !spine_profile_.issue_active) {
        return;
    }
    spine_profile_.stats.ns_dispatch_wait_total += elapsed_ns(spine_profile_.issue_started, time);
    spine_profile_.last_wait_end = time;
    spine_profile_.have_last_wait = true;
    spine_profile_.issue_active = false;
}

void graph_dispatcher::mark_issue_tensor(ggml_tensor * tensor, int32_t layer, int32_t chunk_index,
                                         int32_t group) noexcept {
    if (tensor != nullptr && group >= 0) {
        ggml_format_name(tensor, "wp_spine_dispatch_issue-%d-g%d", layer, group);
    } else if (tensor != nullptr) {
        ggml_format_name(tensor, "wp_spine_dispatch_issue-%d-%d", layer, chunk_index);
    }
}

void graph_dispatcher::mark_wait_tensor(ggml_tensor * tensor, int32_t layer, int32_t group) noexcept {
    if (tensor != nullptr && group >= 0) {
        ggml_format_name(tensor, "wp_spine_dispatch_wait-%d-g%d", layer, group);
    } else if (tensor != nullptr) {
        ggml_format_name(tensor, "wp_spine_dispatch_wait-%d", layer);
    }
}

void graph_dispatcher::spine_layer_profile_begin(
        uint64_t ubatch_index, uint32_t n_tokens, dispatch_clock::time_point begin) noexcept {
    spine_layer_profile_ = {};
    spine_layer_profile_.ubatch_index = ubatch_index;
    spine_layer_profile_.n_tokens = n_tokens;
    spine_layer_profile_.begin = begin;
    spine_layer_profile_.active = true;
}

void graph_dispatcher::spine_layer_profile_split(
        const char * backend_name,
        const ggml_cgraph * graph,
        int split_id,
        int n_splits,
        bool before,
        dispatch_clock::time_point time) noexcept {
    if (!spine_layer_profile_.active || graph == nullptr) {
        return;
    }
    // This observes the split that the scheduler already built. It never adds
    // a node, changes a backend assignment, or synchronizes a backend.
    GGML_UNUSED(n_splits);

    ggml_cgraph * mutable_graph = const_cast<ggml_cgraph *>(graph);
    const int n_nodes = ggml_graph_n_nodes(mutable_graph);
    for (int i = 0; i < n_nodes; ++i) {
        const ggml_tensor * node = ggml_graph_node(mutable_graph, i);
        if (node == nullptr) {
            continue;
        }

        int32_t layer = -1;
        const bool issue_marker = parse_issue_marker(node->name, layer);
        const bool wait_marker = parse_wait_marker(node->name, layer);
        if (before && (issue_marker || (!wait_marker && parse_layer_suffix(node->name, layer)))) {
            spine_layer_profile_record & record = spine_layer_profile_.layers[layer];
            if (record.last_split_id != split_id) {
                record.last_split_id = split_id;
                record.split_backends.emplace_back(backend_name != nullptr ? backend_name : "unknown");
            }
        }

        if (!before && std::strncmp(node->name, "l_last-", sizeof("l_last-") - 1) == 0 &&
            parse_layer_suffix(node->name, layer)) {
            spine_layer_profile_.layer_boundaries[layer] = time;
            spine_layer_profile_record & record = spine_layer_profile_.layers[layer];
            record.end = time;
            record.have_end = true;
        }
    }
}

void graph_dispatcher::spine_layer_profile_issue(int32_t layer, uint64_t ns_issue) noexcept {
    if (spine_layer_profile_.active) {
        spine_layer_profile_.layers[layer].ns_issue += ns_issue;
    }
}

void graph_dispatcher::spine_layer_profile_wait(int32_t layer, uint64_t ns_wait) noexcept {
    if (spine_layer_profile_.active) {
        spine_layer_profile_.layers[layer].ns_wait += ns_wait;
    }
}

void graph_dispatcher::spine_layer_profile_finish_return(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (!spine_layer_profile_.active) {
        return;
    }
    spine_layer_profile_record & record = spine_layer_profile_.layers[layer];
    record.finish_return = time;
    record.have_finish_return = true;
}

void graph_dispatcher::spine_layer_profile_post_begin(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (!spine_layer_profile_.active) {
        return;
    }
    spine_layer_profile_record & record = spine_layer_profile_.layers[layer];
    // ns_gap: the graph-thread interval between finish_dispatch() returning
    // (ns_wait's window already closed, INSIDE that call) and post timing
    // starting here -- see spine_layer_profile_record::ns_gap's comment.
    if (record.have_finish_return && time > record.finish_return) {
        record.ns_gap = elapsed_ns(record.finish_return, time);
    }
    record.post_begin = time;
    record.have_post = true;
}

void graph_dispatcher::write_spine_layer_profile() noexcept {
    FILE * file = spine_layer_profile_log();
    if (file == nullptr) {
        return;
    }

    uint64_t sum_pre = 0;
    uint64_t sum_issue = 0;
    uint64_t sum_wait = 0;
    uint64_t sum_post = 0;
    uint64_t sum_gap = 0;
    for (const auto & entry : spine_layer_profile_.layers) {
        const int32_t layer = entry.first;
        const spine_layer_profile_record & record = entry.second;
        const uint64_t total = record.ns_pre + record.ns_issue + record.ns_wait + record.ns_post;
        // ms_gap is appended AFTER ms_total (existing column order/semantics
        // unchanged) -- see spine_layer_profile_record::ns_gap's comment for
        // what it measures: graph-thread time between finish_dispatch()
        // returning and post timing starting, currently outside both
        // ms_wait and ms_post.
        std::fprintf(file, "%llu\t%u\t%d\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n",
                     (unsigned long long) spine_layer_profile_.ubatch_index,
                     spine_layer_profile_.n_tokens,
                     layer,
                     profile_ms(record.ns_pre), profile_ms(record.ns_issue),
                     profile_ms(record.ns_wait), profile_ms(record.ns_post),
                     profile_ms(total), profile_ms(record.ns_gap));
        std::fprintf(file, "SPLITS\t%llu\t%u\t%d\t%zu\t",
                     (unsigned long long) spine_layer_profile_.ubatch_index,
                     spine_layer_profile_.n_tokens, layer, record.split_backends.size());
        for (size_t i = 0; i < record.split_backends.size(); ++i) {
            if (i != 0) {
                std::fputc(',', file);
            }
            std::fputs(record.split_backends[i].c_str(), file);
        }
        std::fputc('\n', file);
        sum_pre += record.ns_pre;
        sum_issue += record.ns_issue;
        sum_wait += record.ns_wait;
        sum_post += record.ns_post;
        sum_gap += record.ns_gap;
    }
    std::fprintf(file, "%llu\t%u\tSUMMARY\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\n",
                 (unsigned long long) spine_layer_profile_.ubatch_index,
                 spine_layer_profile_.n_tokens,
                 profile_ms(sum_pre), profile_ms(sum_issue), profile_ms(sum_wait),
                 profile_ms(sum_post), profile_ms(sum_pre + sum_issue + sum_wait + sum_post),
                 profile_ms(sum_gap));
    std::fflush(file);
}

void graph_dispatcher::spine_layer_profile_end(dispatch_clock::time_point end) noexcept {
    if (!spine_layer_profile_.active) {
        return;
    }
    for (auto & entry : spine_layer_profile_.layers) {
        const int32_t layer = entry.first;
        spine_layer_profile_record & record = entry.second;
        const auto previous = spine_layer_profile_.layer_boundaries.find(layer - 1);
        if (previous != spine_layer_profile_.layer_boundaries.end()) {
            record.start = previous->second;
            record.have_start = true;
        } else if (!record.have_start) {
            record.start = spine_layer_profile_.begin;
            record.have_start = true;
        }
        if (!record.have_end) {
            record.end = end;
            record.have_end = true;
        }
        if (record.have_issue && record.issue_begin > record.start) {
            record.ns_pre = elapsed_ns(record.start, record.issue_begin);
        }
        if (record.have_post && record.end > record.post_begin) {
            record.ns_post = elapsed_ns(record.post_begin, record.end);
        }
    }
    write_spine_layer_profile();
    spine_layer_profile_.active = false;
}

void graph_dispatcher::spine_layer_profile_issue_begin(int32_t layer, dispatch_clock::time_point time) noexcept {
    if (!spine_layer_profile_.active) {
        return;
    }
    spine_layer_profile_record & record = spine_layer_profile_.layers[layer];
    if (!record.have_start) {
        const auto previous = spine_layer_profile_.layer_boundaries.find(layer - 1);
        record.start = previous != spine_layer_profile_.layer_boundaries.end()
            ? previous->second : time;
        record.have_start = true;
    }
    record.issue_begin = time;
    record.have_issue = true;
}

void graph_dispatcher::write_layer_trace(int32_t layer) noexcept {
    if (layer_trace_ == nullptr) {
        return;
    }
    layer_trace_record & record = layer_traces_[layer];
    if (record.dense_active) {
        record.dense_ns += elapsed_ns(record.dense_started, dispatch_clock::now());
        record.dense_active = false;
    }
    const layer_trace_stats transport = remote.layer_trace(layer);
    const auto first = op_contexts.find(op_context_key(layer, -1, 0));
    const auto second = op_contexts.find(op_context_key(layer, -1, 1));
    const bool chunked = second != op_contexts.end() && second->second != nullptr &&
                         second->second->chunk_count > 1;
    std::string labels = "(" + std::to_string(layer) + ",0," +
                         std::to_string(first != op_contexts.end() && first->second != nullptr
                                            ? first->second->seq_id : 0) + ")";
    if (chunked) {
        labels += " (" + std::to_string(layer) + ",1," +
                  std::to_string(second->second->seq_id) + ")";
    }
    // scatter_ns was a placeholder (always printed 0) until now: it is
    // transport.fold_ns, the scatter_add()-only time (the "+fold" half of
    // "decode_ns meaning unpack+fold" -- decode_ns is the wire-dtype -> f32
    // step alone, still separate so a WP_EXPERT_WIRE_GPU_UNPACK A/B can see
    // which half moved).
    // fold_block_ns/tail_after_last_byte_ns/recv_frame_ns/assign_zero_ns are
    // the WP_DISPATCH_RECV_AHEAD foldtail fields (2026-09-26, see their
    // comments on layer_trace_stats) -- appended at the end so existing
    // parsers of this line (which key on "field=" tokens, not position)
    // keep working unchanged.
    std::fprintf(layer_trace_, "DS4 layer=%d chunks=%d labels=%s dense_ns=%llu encode_ns=%llu send_ns=%llu recv_ns=%llu decode_ns=%llu scatter_ns=%llu plan_ns=%llu copy_ns=%llu fold_block_ns=%llu tail_after_last_byte_ns=%llu recv_frame_ns=%llu assign_zero_ns=%llu\n",
                 layer,
                 chunked ? 2 : 1,
                 labels.c_str(),
                 (unsigned long long) record.dense_ns,
                 (unsigned long long) transport.encode_ns,
                 (unsigned long long) transport.send_ns,
                 (unsigned long long) transport.recv_ns,
                 (unsigned long long) transport.decode_ns,
                 (unsigned long long) transport.fold_ns,
                 (unsigned long long) transport.plan_ns,
                 (unsigned long long) transport.copy_ns,
                 (unsigned long long) transport.fold_block_ns,
                 (unsigned long long) transport.tail_after_last_byte_ns,
                 (unsigned long long) transport.recv_frame_ns,
                 (unsigned long long) transport.assign_zero_ns);
    std::fflush(layer_trace_);
}

// WP_ISSUE_GPU_PACK=1 (default OFF): pack the issue's activations to the ml8_4 wire on the GPU, in the graph.
static bool issue_gpu_pack_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ISSUE_GPU_PACK");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// WP_ASYNC_ISSUE_GPU=1 (default OFF, byte-identical when off): S0 lets GPU-packed (prefill) issues take the issue
// offload thread; S1/S2 (publish op, poller, failure paths) hang off the same flag. Read once.
static bool async_issue_gpu_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_ISSUE_GPU");
        const bool v = e != nullptr && e[0] == '1';
        if (v) {
            std::fprintf(stderr, "expert dispatch: WP_ASYNC_ISSUE_GPU=1 read (publish path needs WP_ISSUE_GPU_PACK=1, "
                         "WP_ISSUE_OFFLOAD=1, WP_WAIT_GPU_FLAG=1; counters print with phase=PREFILL and at shutdown)\n");
        }
        return v;
    }();
    return on;
}

static bool gpu_backend_present() {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        if (ggml_backend_dev_type(ggml_backend_dev_get(i)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            return true;
        }
    }
    return false;
}

static bool async_publish_enabled();
static int64_t wait_slot_tokens();

// WP_ASYNC_ISSUE_DECODE=1 (default off, read once). Decode-sized (n_tokens <= wait slot tokens) MoE issues take the
// publish op too; the local expert prepare then runs on the poller and the local node is gated on a device flag.
// Requires WP_ASYNC_ISSUE_GPU=1 (async_publish_enabled()).
static bool async_issue_decode_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_ISSUE_DECODE");
        return e != nullptr && e[0] == '1';
    }();
    return on && async_publish_enabled() &&
           !pipe_local_experts::g_async_decode_blocked.load(std::memory_order_relaxed);
}

static bool async_decode_sized(int64_t n_tokens) {
    return async_issue_decode_on() && n_tokens >= 1 && n_tokens <= wait_slot_tokens();
}

// Gate for the GPU pack. Prefill only (n_tokens > k_pipe_decode_max_tokens): at or below that the f32 "full" wire view is still needed by
// the hint/trace consumers, and the packed path does not carry it. Excludes the devplane copy (it reads f32 on the
// GPU and keeps the f32 path), the scored op, and chunked issues (chunk views would need per-chunk packing).
bool graph_dispatcher::issue_packable(const ggml_tensor * activations, int32_t chunk_count, bool devplane_engaged,
                                      const ggml_tensor * full_activations, const ggml_tensor * full_selected,
                                      const ggml_tensor * full_weights, const ggml_tensor * selected_experts,
                                      const ggml_tensor * weights, bool decode_sized, bool * wire_blocked) const {
    const bool shape_ok = issue_gpu_pack_enabled() && !devplane_engaged && score_probs_ == nullptr && chunk_count == 1 &&
           activations->type == GGML_TYPE_F32 && ggml_is_contiguous(activations) &&
           (activations->ne[1] > k_pipe_decode_max_tokens || decode_sized) && activations->ne[2] == 1 && activations->ne[3] == 1 &&
           (full_activations == nullptr || full_activations == activations) &&
           (full_selected == nullptr || full_selected == selected_experts) &&
           (full_weights == nullptr || full_weights == weights) && gpu_backend_present();
    // Same as remote.accepts_prepacked_activations(n_embd), split so a wire-dtype-only refusal is visible.
    const bool topology_ok = shape_ok && remote.prepacked_topology_ok((int32_t) activations->ne[0]);
    const bool wire_ok     = remote.prepacked_wire_dtype_ok();
    if (wire_blocked != nullptr) {
        *wire_blocked = topology_ok && !wire_ok;
    }
    // WP_PUBLISH_WHY=1: log (first 8 decode-sized refusals) which precondition failed.
    static const bool why_on = [] { const char * e = std::getenv("WP_PUBLISH_WHY"); return e && e[0] == '1'; }();
    static std::atomic<int> why_n{ 0 };
    if (why_on && decode_sized && !(topology_ok && wire_ok) && why_n.fetch_add(1) < 8) {
        std::fprintf(stderr,
                     "WP_PUBLISH_WHY n=%lld pack_env=%d devplane=%d score=%d chunks=%d f32=%d contig=%d ne23=%d "
                     "full_act=%d full_sel=%d full_w=%d gpu=%d topology=%d wire=%d\n",
                     (long long) activations->ne[1], (int) issue_gpu_pack_enabled(), (int) devplane_engaged,
                     (int) (score_probs_ != nullptr), (int) chunk_count, (int) (activations->type == GGML_TYPE_F32),
                     (int) ggml_is_contiguous(activations), (int) (activations->ne[2] == 1 && activations->ne[3] == 1),
                     (int) (full_activations == nullptr || full_activations == activations),
                     (int) (full_selected == nullptr || full_selected == selected_experts),
                     (int) (full_weights == nullptr || full_weights == weights), (int) gpu_backend_present(),
                     (int) remote.prepacked_topology_ok((int32_t) activations->ne[0]), (int) wire_ok);
    }
    return topology_ok && wire_ok;
}

// The pack node (GGML_OP_ML8_WIRE_PACK, GPU) feeds the same issue op as before, now reading the I8 carrier of
// ne[0] = row bytes, ne[1] = n_tokens. The op's dst keeps the f32 shape of the activations, so its consumers and the
// wait/ordering graph are unchanged. The op is a CUSTOM op, so the scheduler copies only the packed bytes to host.
// The carrier's bytes are the expert wire of pipe_expert_wire_dtype(): ml8_4 blocks, or bf16 values for WP_EXPERT_WIRE=bf16.
static ggml_tensor * expert_wire_pack_op(ggml_context * ctx, ggml_tensor * activations) {
    return pipe_expert_wire_dtype() == PIPE_HIDDEN_BF16 ? ggml_bf16_wire_pack(ctx, activations)
                                                        : ggml_ml8_wire_pack(ctx, activations);
}

ggml_tensor * graph_dispatcher::build_packed_issue(ggml_context * ctx, ggml_tensor * activations,
                                                   ggml_tensor * selected_experts, ggml_tensor * weights,
                                                   op_context * context) {
    context->wire_packed   = true;
    context->devplane_slot = -1;   // packed issues never carry a device-plane copy
    context->devplane_row0 = 0;
    ggml_tensor * packed = expert_wire_pack_op(ctx, activations);
    // WP_ISSUE_GPU_PACK_CHECK=1 (debug): also hand the f32 activations to the issue op, which re-packs them on the
    // host and compares with the GPU-packed bytes (compute_issue_packed).
    static const bool check = [] {
        const char * e = std::getenv("WP_ISSUE_GPU_PACK_CHECK");
        return e != nullptr && e[0] == '1';
    }();
    ggml_tensor * args[4] = { packed, selected_experts, weights, activations };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, activations->ne[0], activations->ne[1], 1, 1, args, check ? 4 : 3,
                          compute_issue_packed, 1, context);
}

// ---- WP_ASYNC_ISSUE_GPU (S1/S2): GGML_OP_WP_ISSUE_PUBLISH lanes ---------------------------------------------
// Rule: the publish path is used only for packed (prefill, GPU-pack) issues whose local node needs no host ids
// (provider absent, or needs_ids() false). Decode and ring-off keep the CPU issue op, whose local prepare needs
// host ids. The consumer is the poller in pipe-async-issue.cpp; it runs compute_issue_impl on the ring contents.

static bool async_publish_enabled() {
    return async_issue_gpu_enabled() && issue_gpu_pack_enabled();
}

static int64_t async_cap_tokens_default() {
    static const int64_t cap = [] {
        const char * e = std::getenv("WP_ASYNC_ISSUE_CAP_TOKENS");
        const long long v = e != nullptr ? std::atoll(e) : 0;
        return v > 0 ? (int64_t) v : (int64_t) 8192;
    }();
    return cap;
}

static int async_poll_us() {
    static const int us = [] {
        const char * e = std::getenv("WP_ASYNC_ISSUE_POLL_US");
        const int v = e != nullptr ? std::atoi(e) : 0;
        return v > 0 ? v : 50;
    }();
    return us;
}

// WP_ASYNC_ISSUE_GPU diagnostics (process-wide, relaxed). Every rejected eligibility rule counts once per build.
enum async_reject_reason : int {
    AR_NOT_PACKED = 0, AR_SMALL_BATCH, AR_OVER_CAP, AR_WAIT_MODE, AR_FULL_VIEW, AR_LOCAL_IDS,
    AR_CHUNKED, AR_SCORED, AR_NO_ALLOC, AR_OFFLOAD_UNSAFE, AR_PREFILL_AHEAD, AR_ROUTER2_REUSE_SCORE,
    AR_TRACE_PROFILE, AR_RING_SLOT, AR_WIRE_DTYPE, AR_OTHER, AR_COUNT
};
static const char * const k_async_reject_names[AR_COUNT] = {
    "not_packed", "small_batch(<=64)", "over_cap", "wait_mode!=2", "full_view", "local_needs_ids",
    "chunked", "scored", "no_coherent_alloc", "remote_not_offload_safe", "prefill_layer_ahead",
    "router2_reuse_score_summary", "trace_or_profile", "ring_slot_unsupported", "wire_dtype_not_prepackable",
    "other",
};
static std::atomic<uint64_t> g_async_built{0};
static std::atomic<uint64_t> g_async_reject[AR_COUNT];

// WP_ASYNC_DECODE_LOG=1 diagnostics (read once; off = one bool check). One "ADL " line per event on stderr.
static bool adl_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_LOG");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static uint64_t adl_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// WP_DOORBELL_STATS=1 (read once; off = one bool check per site): stall counters on the doorbell path. Ring-reuse gate
// = the poller's spin on the lane's pad[2] (device ack) before re-publishing a ring entry. WAIT_ADD failures are the
// ctrl->fail flags seen by check_wait_gpu_failures (device-side timeouts, and worker-side lane failures, both set fail).
static bool doorbell_stats_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DOORBELL_STATS");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static std::atomic<uint64_t> g_db_gate_n{0};        // ring-reuse gate entries with epoch > 1
static std::atomic<uint64_t> g_db_gate_blocked{0};  // of those, entries that had to spin
static std::atomic<uint64_t> g_db_gate_ns_total{0};
static std::atomic<uint64_t> g_db_gate_ns_max{0};
static std::atomic<uint64_t> g_db_wait_fail{0};     // WAIT_ADD ctrl->fail observed (timeouts + worker lane failures)

static void doorbell_gate_note(bool blocked, uint64_t ns) {
    g_db_gate_n.fetch_add(1, std::memory_order_relaxed);
    if (blocked) {
        g_db_gate_blocked.fetch_add(1, std::memory_order_relaxed);
        g_db_gate_ns_total.fetch_add(ns, std::memory_order_relaxed);
        uint64_t prev = g_db_gate_ns_max.load(std::memory_order_relaxed);
        while (ns > prev && !g_db_gate_ns_max.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {
        }
    }
}

static void doorbell_stats_line(const char * when) {
    const uint64_t n = g_db_gate_n.load(std::memory_order_relaxed);
    const uint64_t b = g_db_gate_blocked.load(std::memory_order_relaxed);
    const uint64_t t = g_db_gate_ns_total.load(std::memory_order_relaxed);
    const uint64_t m = g_db_gate_ns_max.load(std::memory_order_relaxed);
    LLAMA_LOG_WARN("WPDBG-STALL spine (%s) ring_gate n=%llu blocked=%llu total=%.3f ms max=%.1f us | "
                   "wait_add_fail=%llu (cumulative)\n",
                   when, (unsigned long long) n, (unsigned long long) b, (double) t * 1e-6, (double) m * 1e-3,
                   (unsigned long long) g_db_wait_fail.load(std::memory_order_relaxed));
}

// WP_ASYNC_DECODE_GATE_FIX (read once; default ON under WP_ASYNC_ISSUE_DECODE, =0 = A/B opt-out): (3) the poller reads the
// decode-gate fields from decode_post_snap instead of the live op_context (build_issue rewrites those while the poller runs).
// (2) the zero path advances the decode gate for ring lanes too (see async_zero).
static bool gate_fix_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_GATE_FIX");
        return async_issue_decode_on() && (e == nullptr || e[0] != '0');
    }();
    return on;
}

// WP_ASYNC_GATE_DIAG=1 (read once): end_decode prints one GATE_DIAG line every 200 steps (counters below).
static bool gate_diag_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_GATE_DIAG");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// WP_ASYNC_DECODE_FALLBACK_RELEASE=1 (read once, default off): see release_lower_sync_prepares().
static bool decode_fallback_release_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_FALLBACK_RELEASE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
// WP_DECODE_HOST_OPT=1 (read once, default off): trims serial host work on the decode critical path. Here: the sync local
// prepare (provider->prepare: residency, page-ins, offset tables) runs on a helper thread while the graph thread plans and
// sends the remote request of the same layer; compute_issue_impl joins it before returning (so before the local node).
// The worker side (ExpertPool::ensure_resident, provider prepare) has its own trims behind the same variable.
// WP_DECODE_DEFER_HINTS=1 (read once, default off): see op_context::deferred_hints.
static bool decode_defer_hints_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DECODE_DEFER_HINTS");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
static bool decode_host_opt_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DECODE_HOST_OPT");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

namespace {
// One persistent helper thread (leaked at exit on purpose: no join against a blocked cv during static destruction).
class prep_helper {
  public:
    struct task {
        std::function<void()>   fn;
        std::mutex              mu;
        std::condition_variable cv;
        bool                    done = false;
        std::exception_ptr      error;
    };

    static prep_helper & get() {
        static prep_helper * h = new prep_helper();
        return *h;
    }

    std::shared_ptr<task> submit(std::function<void()> fn) {
        auto t = std::make_shared<task>();
        t->fn  = std::move(fn);
        {
            std::lock_guard<std::mutex> lock(mu_);
            q_.push_back(t);
        }
        cv_.notify_one();
        return t;
    }

    // Blocks until the task ran; returns its exception (null = ok).
    static std::exception_ptr wait(const std::shared_ptr<task> & t) {
        std::unique_lock<std::mutex> lock(t->mu);
        t->cv.wait(lock, [&] { return t->done; });
        return t->error;
    }

  private:
    prep_helper() {
        std::thread([this] { loop(); }).detach();
    }

    void loop() {
        for (;;) {
            std::shared_ptr<task> t;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&] { return !q_.empty(); });
                t = std::move(q_.front());
                q_.pop_front();
            }
            std::exception_ptr err;
            try {
                t->fn();
            } catch (...) {
                err = std::current_exception();
            }
            t->fn = nullptr;
            {
                std::lock_guard<std::mutex> lock(t->mu);
                t->error = err;
                t->done  = true;
            }
            t->cv.notify_all();
        }
    }

    std::mutex                         mu_;
    std::condition_variable            cv_;
    std::deque<std::shared_ptr<task>>  q_;
};
}  // namespace

static std::atomic<uint64_t> g_fallback_released{ 0 };   // sync prepares released by release_lower_sync_prepares
static std::atomic<uint64_t> g_gate_diag_consume{ 0 };   // decode consumes that ran prepare + prepare_signal
static std::atomic<uint64_t> g_gate_diag_zero{ 0 };      // zero-path gate advances (no prepare)
static std::atomic<uint64_t> g_gate_diag_overlap{ 0 };   // consumes whose context was rebuilt while they ran
static uint64_t              g_gate_diag_steps = 0;      // end_decode calls (graph thread)

// WP_ASYNC_GATE_DIAG: per-(layer, slot) ring of the last 8 gate consumes (or zero advances). Each entry: the epoch, when the
// poller saw it (t_seen), prepare start/end (t_prep0/t_prep1), and the end of prepare_signal (t_sig1, the gate release).
// Written by the poller and read by end_decode; guarded by g_gate_trace_mu (its own lock, not decode_mu_).
struct gate_trace_entry {
    uint64_t epoch;
    uint64_t t_seen;
    uint64_t t_prep0;
    uint64_t t_prep1;
    uint64_t t_sig1;
    bool     zero;
};
struct gate_trace_ring {
    gate_trace_entry e[8];
    uint64_t         n = 0;
};
static std::mutex                                       g_gate_trace_mu;
static std::map<std::pair<int, int>, gate_trace_ring>   g_gate_trace;
static uint64_t gate_now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void gate_trace_record(int layer, int slot, uint64_t epoch, uint64_t t_seen, uint64_t t_p0, uint64_t t_p1,
                              uint64_t t_s1, bool zero) {
    std::lock_guard<std::mutex> lock(g_gate_trace_mu);
    gate_trace_ring & r = g_gate_trace[{ layer, slot }];
    gate_trace_entry & e = r.e[r.n % 8];
    e.epoch  = epoch;
    e.t_seen = t_seen;
    e.t_prep0 = t_p0;
    e.t_prep1 = t_p1;
    e.t_sig1 = t_s1;
    e.zero   = zero;
    ++r.n;
}
// Prints the last (up to 8) entries of one gate, oldest first. Times are ms before `now`; the durations are per stage.
static void gate_trace_dump(int layer, int slot) {
    std::lock_guard<std::mutex> lock(g_gate_trace_mu);
    const uint64_t now = gate_now_ns();
    const auto it = g_gate_trace.find({ layer, slot });
    if (it == g_gate_trace.end()) {
        std::fprintf(stderr, "GATE_TRACE il=%d slot=%d: no consumes recorded\n", layer, slot);
        return;
    }
    const gate_trace_ring & r = it->second;
    const uint64_t n = r.n < 8 ? r.n : 8;
    std::fprintf(stderr, "GATE_TRACE il=%d slot=%d entries=%llu (last %llu, oldest first; ms: seen_ago, "
                 "poller_wait=seen->prepare_start, prepare, prepare_signal)\n", layer, slot,
                 (unsigned long long) r.n, (unsigned long long) n);
    for (uint64_t k = r.n - n; k < r.n; ++k) {
        const gate_trace_entry & e = r.e[k % 8];
        std::fprintf(stderr, "GATE_TRACE  epoch=%llu zero=%d seen_ago=%.2f poller_wait=%.2f prepare=%.2f signal=%.2f\n",
                     (unsigned long long) e.epoch, (int) e.zero, (double) (now - e.t_seen) / 1e6,
                     (double) (e.t_prep0 - e.t_seen) / 1e6, (double) (e.t_prep1 - e.t_prep0) / 1e6,
                     (double) (e.t_sig1 - e.t_prep1) / 1e6);
    }
}

// WP_ASYNC_DECODE_EARLY_RELEASE=1 (read once, default off): a decode prepare's pins are released as soon as the device has
// finished its gate execution (gen_done >= gen), by a sweep before each decode prepare, instead of by the next prepare of
// the same (layer, slot) or the end_decode backstop. Needs WP_ASYNC_ISSUE_DECODE (without gates the path is inert).
static bool decode_early_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_ASYNC_DECODE_EARLY_RELEASE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
static std::atomic<uint64_t> g_early_released{ 0 };     // pins released by the sweep (gate completed)
static std::atomic<uint64_t> g_early_waited{ 0 };       // decode prepares that failed, waited for the device, retried
static std::atomic<uint64_t> g_early_max_live{ 0 };     // max open decode prepares (decode_early_ size) seen

// WP_ASYNC_ISSUE_DECODE: sync-origin (decode=false) local prepares of decode-sized issues, taken while async decode is on.
// Expected 0 once every decode publish takes its single decode prepare in async_consume (GATE_DIAG reports it).
static std::atomic<uint64_t> g_sync_prep_async_on{ 0 };
// Set for the duration of async_consume (poller thread). A sync-origin prepare seen here is a double-prepare bug.
static thread_local bool     tl_in_async_consume = false;

static size_t g_adl_lane_count = 0;                 // lanes registered with the poller (graph thread writes)
static thread_local int g_adl_last_reject = -1;     // last async_reject reason seen by the current build (graph thread)

static bool async_reject(int reason) {
    if (adl_on()) {
        g_adl_last_reject = reason;
    }
    g_async_reject[reason].fetch_add(1, std::memory_order_relaxed);
    return false;
}

static void async_stats_line(const char * when, uint64_t jobs, uint64_t wait_ns, uint64_t handler_ns) {
    uint64_t total_reject = 0;
    for (int r = 0; r < AR_COUNT; ++r) {
        total_reject += g_async_reject[r].load(std::memory_order_relaxed);
    }
    char breakdown[256] = "";
    size_t off = 0;
    for (int r = 0; r < AR_COUNT && off < sizeof(breakdown); ++r) {
        const int n = std::snprintf(breakdown + off, sizeof(breakdown) - off, "%s%s=%llu", r ? " " : "",
                                    k_async_reject_names[r],
                                    (unsigned long long) g_async_reject[r].load(std::memory_order_relaxed));
        if (n < 0) {
            break;
        }
        off += (size_t) n;
    }
    const double jobs_d = jobs > 0 ? (double) jobs : 1.0;
    LLAMA_LOG_WARN("expert dispatch: async-issue (%s) n_publish_built=%llu n_publish_consumed=%llu "
                   "n_cpu_issue_fallback=%llu [%s] poller_wait avg=%.1f us/job total=%.2f ms "
                   "consume avg=%.1f us/job total=%.2f ms\n",
                   when,
                   (unsigned long long) g_async_built.load(std::memory_order_relaxed),
                   (unsigned long long) jobs,
                   (unsigned long long) total_reject, breakdown,
                   (double) wait_ns / jobs_d * 1.0e-3, (double) wait_ns * 1.0e-6,
                   (double) handler_ns / jobs_d * 1.0e-3, (double) handler_ns * 1.0e-6);
}

// Shadow header with an explicit shape (the poller must not read graph tensors while the graph runs).
static void make_shadow_shape(ggml_tensor & t, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, void * data) {
    t      = ggml_tensor{};
    t.type = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    }
    t.data = data;
}

bool graph_dispatcher::local_needs_host_ids(int64_t n_tokens) const {
    pipe_local_experts::provider * local = pipe_local_experts::get_provider();
    return local != nullptr && local->needs_ids_for(n_tokens, ring_granted_.load(std::memory_order_acquire));
}

// WP_LOCAL_DEFER_RELEASE=1 -- opt-in, default off. Read once. When on, a mode-2 (GPU flag) wait is kept in decode
// instead of being demoted to mode 1, and the local pins are released later on the graph thread by the next
// local_prepare_issue (see there) rather than by a CPU wait node.
static bool local_defer_release_on() {
    static const bool on = [] {
        const char * e = std::getenv("WP_LOCAL_DEFER_RELEASE");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// Build-time gate (graph thread). Every condition here is static for the build: runtime state (decode_active_,
// the scope) is checked by the consumer's body, which is the same body the offloaded path runs.
bool graph_dispatcher::async_publish_ok(op_context * context, int64_t n_tokens, int32_t chunk_count, int32_t layer,
                                        int32_t group, bool decode) {
    if (!async_publish_enabled()) {
        return false;   // off: no counting, no behavior change
    }
    if (chunk_count != 1) {
        return async_reject(AR_CHUNKED);
    }
    if (score_probs_ != nullptr) {
        return async_reject(AR_SCORED);
    }
    // WP_DOORBELL is a remote-worker channel: with no worker (all experts in-process) it is never engaged.
    if (n_workers() > 0 && remote.doorbell_segment() != nullptr) {
        // WP_DOORBELL: the worker reads only decode publishes, and only with the clamp it got at attach.
        if (!decode || context->swiglu_clamp != remote.doorbell_swiglu_clamp()) {
            return async_reject(AR_OTHER);
        }
    }
    if (decode) {
        if (!async_decode_sized(n_tokens)) {
            return async_reject(AR_OTHER);
        }
    } else if (n_tokens <= k_pipe_decode_max_tokens) {
        return async_reject(AR_SMALL_BATCH);
    }
    if (ggml_backend_cuda_host_alloc_coherent == nullptr) {
        return async_reject(AR_NO_ALLOC);
    }
    // WP_ISSUE_OFFLOAD is not required: the publish poller is the issue thread for this path. The remote's
    // offload_safe() (socket ownership, dedup, deferral) guards remote dispatch only. With no worker the chunk is
    // local-only (no begin_dispatch, no socket), so the check is skipped; see remote_offload_ok().
    if (!remote_offload_ok()) {
        return async_reject(AR_OFFLOAD_UNSAFE);
    }
    if (const char * v = std::getenv("WP_PREFILL_LAYER_AHEAD"); v != nullptr && v[0] == '1') {
        return async_reject(AR_PREFILL_AHEAD);
    }
    if (router2_topm() > 0 || reuse_last_enabled() || score_summary_enabled()) {
        return async_reject(AR_ROUTER2_REUSE_SCORE);
    }
    if (layer_trace_ != nullptr || spine_profile_.active || spine_layer_profile_.active) {
        return async_reject(AR_TRACE_PROFILE);
    }
    if (!decode && local_needs_host_ids(n_tokens)) {
        return async_reject(AR_LOCAL_IDS);   // decode / ring off: keep the CPU issue op (local prepare needs host ids)
    }
    if (context->full_activations != nullptr || context->full_selected_experts != nullptr ||
        context->full_weights != nullptr) {
        return async_reject(AR_FULL_VIEW);
    }
    if (n_tokens > async_cap_tokens_default() || (context->async_lane >= 0 && n_tokens > context->async_cap_tokens)) {
        return async_reject(AR_OVER_CAP);
    }
    // Mode 2 (GPU flag) is required: the device spins on the response slot, and the fold publishes it.
    // skip_publish_rule: this build has not recorded its publish decision yet (build_issue sets it after this call).
    wait_slot * slot = nullptr;
    if (wait_mode(layer, n_tokens, chunk_count, &slot, group, /*skip_publish_rule=*/true, decode) != 2) {
        return async_reject(AR_WAIT_MODE);
    }
    // Ring slots are accepted: the publish lane and request buffers belong to the ring entry (build_publish_issue).
    return true;
}

bool graph_dispatcher::decode_published(int32_t layer, int32_t group) const {
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    return it != op_contexts.end() && it->second != nullptr && it->second->async_decode_built;
}

bool graph_dispatcher::decode_gate_active(int32_t layer, int slot) const {
    const auto it = decode_gate_built_.find({ layer, slot });
    return it != decode_gate_built_.end() && it->second;
}

// Registers the lane with the poller. The poller is stopped and restarted (graph thread, between executions, so no
// consume is in flight) because add_lane must not race with its scan.
void graph_dispatcher::async_start_lane(op_context * context) {
    async_poller_.stop();
    pipe_async_issue::lane l;
    l.ready = reinterpret_cast<const uint64_t *>(&context->async_slot->ctrl->pad[1]);
    l.user  = context;
    context->async_lane = (int32_t) async_poller_.add_lane(l);
    if (adl_on()) {
        ++g_adl_lane_count;
    }
    if (context->async_slot->ring) {
        // Registered while the poller is stopped: the poller reads this map without a lock.
        async_ring_lane_slot_[(size_t) context->async_lane] = context->async_slot;
    }
    async_poller_.set_diag(gate_diag_on());   // before start(): the poller reads the flag on its thread
    async_poller_.start(
        [this](size_t i, uint64_t e) { async_consume(i, e); },
        [this](size_t i, uint64_t e) { async_zero(i, e); },
        [this](const char * m) { latch_failure(m); },
        async_poll_us());
}

ggml_tensor * graph_dispatcher::build_publish_issue(ggml_context * ctx, ggml_tensor * activations,
                                                    ggml_tensor * selected_experts, ggml_tensor * weights,
                                                    op_context * context) {
    const int64_t n_embd   = activations->ne[0];
    const int64_t n_tokens = activations->ne[1];
    const int64_t k        = selected_experts->ne[0];
    const int64_t row_bytes = (int64_t) pipe_expert_wire_row_bytes((int32_t) n_embd);
    context->wire_packed   = true;
    context->devplane_slot = -1;
    context->devplane_row0 = 0;
    context->async_n_tokens = n_tokens;
    wait_slot * slot = nullptr;
    if (wait_mode(context->layer, n_tokens, 1, &slot, context->group) != 2 || slot == nullptr) {
        throw std::runtime_error("WP_ASYNC_ISSUE_GPU: no GPU-flag response slot for the publish lane");
    }
    uint64_t tag = 0;
    if (slot->ring) {
        // Ring entry: the lane (ready = the entry's pad[1]) and the request buffers belong to the entry. Every
        // context that publishes through it shares them; the device names the publisher in pad[3] (tag).
        const int64_t cap = (int64_t) (slot->cap_floats / (size_t) n_embd);
        if (n_tokens > cap) {
            throw std::runtime_error("WP_ASYNC_ISSUE_GPU: publish exceeds the ring slot token capacity");
        }
        if (slot->async_lane < 0) {
            const size_t cap_n = (size_t) cap;
            uint8_t * packed_buf = nullptr;
            int32_t * ids_buf    = nullptr;
            float *   wts_buf    = nullptr;
            uint8_t * valid_buf  = nullptr;
            if (slot->doorbell) {
                // WP_DOORBELL: the ring buffers live in the shm segment (allocated at connect).
                pipe_doorbell_segment * db = remote.doorbell_segment();
                packed_buf = static_cast<uint8_t *>(doorbell_ring_block(db, PIPE_DOORBELL_KIND_RING_PACKED, slot->ring_index, cap_n * (size_t) row_bytes));
                ids_buf    = static_cast<int32_t *>(doorbell_ring_block(db, PIPE_DOORBELL_KIND_RING_IDS, slot->ring_index, cap_n * (size_t) k * 4));
                wts_buf    = static_cast<float *>(doorbell_ring_block(db, PIPE_DOORBELL_KIND_RING_WTS, slot->ring_index, cap_n * (size_t) k * 4));
                valid_buf  = static_cast<uint8_t *>(doorbell_ring_block(db, PIPE_DOORBELL_KIND_RING_VALID, slot->ring_index, cap_n));
            } else {
                packed_buf = static_cast<uint8_t *>(ggml_backend_cuda_host_alloc_coherent(cap_n * (size_t) row_bytes));
                ids_buf    = static_cast<int32_t *>(ggml_backend_cuda_host_alloc_coherent(cap_n * (size_t) k * 4));
                wts_buf    = static_cast<float *>(ggml_backend_cuda_host_alloc_coherent(cap_n * (size_t) k * 4));
            }
            if (packed_buf == nullptr || ids_buf == nullptr || wts_buf == nullptr) {
                throw std::runtime_error("WP_ASYNC_ISSUE_GPU: host ring allocation failed");
            }
            slot->async_cap_tokens = cap;
            slot->async_row_bytes  = row_bytes;
            slot->async_k          = k;
            slot->async_packed     = packed_buf;
            slot->async_ids        = ids_buf;
            slot->async_wts        = wts_buf;
            slot->async_valid      = valid_buf;
            // The coherent block is not zeroed by the allocator: the device epoch and the ready word start at 0.
            __atomic_store_n(&slot->ctrl->pad[0], (uint64_t) 0, __ATOMIC_RELEASE);
            __atomic_store_n(&slot->ctrl->pad[1], (uint64_t) 0, __ATOMIC_RELEASE);
            context->async_slot = slot;   // async_start_lane takes the ready word from here
            async_start_lane(context);
            slot->async_lane = context->async_lane;
        }
        if (slot->async_k != k || slot->async_row_bytes != row_bytes) {
            throw std::runtime_error("WP_ASYNC_ISSUE_GPU: ring entry geometry differs from a publishing context");
        }
        if (context->async_tag == 0) {
            // The poller indexes this vector without a lock while builds may append: reserve once so it never
            // reallocates (contexts are bounded by 2 per layer plus chunk keys).
            if (async_publish_tags_.capacity() == 0) {
                async_publish_tags_.reserve(4096);
            }
            if (async_publish_tags_.size() >= async_publish_tags_.capacity()) {
                throw std::runtime_error("WP_ASYNC_ISSUE_GPU: publish tag table full");
            }
            async_publish_tags_.push_back(context);
            context->async_tag = (uint64_t) async_publish_tags_.size();
            if (slot->doorbell) {
                // WP_DOORBELL: tag -> MoE layer. The worker reads pad[3] (tag) and looks the layer up here. Written once per
                // tag (tags are never reused), before the publish op can store ready.
                if (context->async_tag > (uint64_t) wp_doorbell_tag_slots()) {
                    throw std::runtime_error("WP_DOORBELL: publish tag table full");
                }
                int32_t * layers = static_cast<int32_t *>(doorbell_ring_block(remote.doorbell_segment(),
                                                                              PIPE_DOORBELL_KIND_OPAQUE, 0,
                                                                              (size_t) wp_doorbell_tag_slots() * 4));
                __atomic_store_n(&layers[context->async_tag - 1], (int32_t) context->layer, __ATOMIC_RELEASE);
            }
        }
        tag = context->async_tag;
        context->async_slot        = slot;
        context->async_lane        = slot->async_lane;
        context->async_cap_tokens  = slot->async_cap_tokens;
        context->async_row_bytes   = row_bytes;
        context->async_k           = k;
        context->async_n_embd      = n_embd;
        context->async_ring_packed = slot->async_packed;
        context->async_ring_ids    = slot->async_ids;
        context->async_ring_wts    = slot->async_wts;
        if (slot->doorbell) {
            // WP_DOORBELL: row validity for the worker (phantom rows = 0). Same for every build of this ubatch.
            for (int64_t t = 0; t < cap; ++t) {
                slot->async_valid[t] = (t < n_tokens && !is_phantom_row(t + context->token_offset)) ? 1 : 0;
            }
        }
    } else if (context->async_lane < 0) {
        const int64_t cap = async_cap_tokens_default();
        context->async_slot       = slot;
        context->async_cap_tokens = cap;
        context->async_row_bytes  = row_bytes;
        context->async_k          = k;
        context->async_n_embd     = n_embd;
        context->async_ring_packed = static_cast<uint8_t *>(ggml_backend_cuda_host_alloc_coherent((size_t) (cap * row_bytes)));
        context->async_ring_ids    = static_cast<int32_t *>(ggml_backend_cuda_host_alloc_coherent((size_t) (cap * k * 4)));
        context->async_ring_wts    = static_cast<float *>(ggml_backend_cuda_host_alloc_coherent((size_t) (cap * k * 4)));
        if (context->async_ring_packed == nullptr || context->async_ring_ids == nullptr ||
            context->async_ring_wts == nullptr) {
            throw std::runtime_error("WP_ASYNC_ISSUE_GPU: host ring allocation failed");
        }
        // The coherent block is not zeroed by the allocator: the device epoch and the ready word start at 0.
        __atomic_store_n(&slot->ctrl->pad[0], (uint64_t) 0, __ATOMIC_RELEASE);
        __atomic_store_n(&slot->ctrl->pad[1], (uint64_t) 0, __ATOMIC_RELEASE);
        async_start_lane(context);
    }
    // op_params: ring_packed, ring_ids, ring_wts, dev_seq (= ctrl->pad[0]), ready (= ctrl->pad[1]), ctrl, tag.
    // tag 0 = no header (per-key slot); ring publishers write their tag to ctrl->pad[3] (and n_tokens to pad[4]).
    void * params[7] = {
        context->async_ring_packed, context->async_ring_ids, context->async_ring_wts,
        &context->async_slot->ctrl->pad[0], &context->async_slot->ctrl->pad[1], context->async_slot->ctrl,
        reinterpret_cast<void *>(static_cast<uintptr_t>(tag)),
    };
    ggml_tensor * packed = expert_wire_pack_op(ctx, activations);
    // The publish kernel copies ids/weights linearly; the router's top-k ids are an argsort view (row stride
    // n_expert), so hand it dense copies (the CPU issue op got dense copies from the scheduler's input copy).
    ggml_tensor * ids_dense = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx, selected_experts);
    ggml_tensor * wts_dense = ggml_is_contiguous(weights) ? weights : ggml_cont(ctx, weights);
    if (adl_on()) {
        std::fprintf(stderr, "ADL %llu build_publish_issue layer=%d group=%d branch=%s lane=%d async_slot=%p ring_entry=%d\n",
                     (unsigned long long) adl_us(), context->layer, context->group, slot->ring ? "ring" : "non-ring",
                     context->async_lane, (void *) context->async_slot, slot->ring ? slot->ring_index : -1);
    }
    return ggml_wp_issue_publish(ctx, packed, ids_dense, wts_dense, n_embd, params);
}

// Poller thread. Runs the same body as the offloaded issue, on shadows of the ring (the body copies what it keeps).
void graph_dispatcher::async_consume(size_t lane_index, uint64_t epoch) {
    // Poller thread marker (sync-origin prepare check in local_prepare_issue) for the duration of this consume.
    struct poller_scope {
        poller_scope()  { tl_in_async_consume = true; }
        ~poller_scope() { tl_in_async_consume = false; }
    } poller_scope_guard;
    op_context * context = static_cast<op_context *>(async_poller_.at(lane_index).user);
    op_context * lane_ctx = context;   // the lane's registering context; a ring consume remaps `context` to the tagged one
    const uint64_t trace_seen = gate_diag_on() ? gate_now_ns() : 0;
    if (adl_on() && g_adl_lane_count > 0) {
        // Heartbeat, at most once per second. Runs only when a job arrives (the idle poll loop is in pipe-async-issue.cpp).
        // Lane state is read on the poller thread, which owns `consumed`. tag = ready + 2 (ctrl->pad[3]).
        static uint64_t adl_next_hb = 0;
        const uint64_t  adl_now     = adl_us();
        if (adl_now >= adl_next_hb) {
            adl_next_hb = adl_now + 1000000;
            char buf[512] = "";
            size_t off = 0;
            for (size_t i = 0; i < g_adl_lane_count && off < sizeof(buf); ++i) {
                pipe_async_issue::lane & L = async_poller_.at(i);
                const uint64_t ready    = __atomic_load_n(L.ready, __ATOMIC_ACQUIRE);
                const uint64_t tag      = __atomic_load_n(L.ready + 2, __ATOMIC_ACQUIRE);
                const int n = std::snprintf(buf + off, sizeof(buf) - off,
                                            " lane%zu(ready=%llu consumed=%llu tag=%llu)", i,
                                            (unsigned long long) ready, (unsigned long long) L.consumed,
                                            (unsigned long long) tag);
                if (n < 0) {
                    break;
                }
                off += (size_t) n;
            }
            std::fprintf(stderr, "ADL %llu heartbeat lanes=%zu%s\n", (unsigned long long) adl_now,
                         g_adl_lane_count, buf);
        }
    }
    // Same first steps as issue_post on the graph thread: surface GPU timeouts, and join folds down to one in flight
    // (not all): the remote takes up to four open dispatches (one per row-group lane), so this lane's issue may
    // overlap up to three previous folds. A ring entry is re-published only after the device consumed its previous
    // epoch, which needs that fold's flag.
    wait_drain_below(4);
    check_wait_gpu_failures();
    // Ring lanes: the slot is fixed per lane (async_ring_lane_slot_). Never derive it from the registering context:
    // the graph thread may be rebuilding (next ubatch) and re-pointing that context's async_slot right now.
    const auto ring_it = async_ring_lane_slot_.find(lane_index);
    wait_slot * slot = ring_it != async_ring_lane_slot_.end() ? ring_it->second : context->async_slot;
    int64_t n_tokens = context->async_n_tokens;
    if (slot->ring) {
        // The poller observed ready == epoch, so the device's header for this epoch is visible (acquire loads).
        const uint64_t tag = __atomic_load_n(&slot->ctrl->pad[3], __ATOMIC_ACQUIRE);
        const uint64_t nt  = __atomic_load_n(&slot->ctrl->pad[4], __ATOMIC_ACQUIRE);
        op_context * tagged = (tag >= 1 && tag <= async_publish_tags_.size()) ? async_publish_tags_[tag - 1] : nullptr;
        if (tagged == nullptr || tagged->async_slot != slot) {
            latch_failure("WP_ASYNC_ISSUE_GPU: ring publish header names an unknown context (output is invalid)");
            if (!slot->doorbell) {   // doorbell: the worker owns ctrl->flag for this epoch
                wait_publish_zero(slot, epoch, (int64_t) slot->cap_floats);
            }
            return;
        }
        if (nt == 0 || nt > (uint64_t) slot->async_cap_tokens) {
            latch_failure("WP_ASYNC_ISSUE_GPU: ring publish n_tokens exceeds the ring slot capacity (output is invalid)");
            if (!slot->doorbell) {   // doorbell: the worker owns ctrl->flag for this epoch
                wait_publish_zero(slot, epoch, (int64_t) slot->cap_floats);
            }
            return;
        }
        context  = tagged;
        n_tokens = (int64_t) nt;
    }
    if (!context->offload) {
        context->offload.reset(new issue_job());
    }
    issue_job & job = *context->offload;
    // The job object is reused by the graph-thread offload path too: the flag is cleared on every exit (below).
    struct job_flag_reset {
        issue_job * j;
        ~job_flag_reset() { j->decode_prepared = false; }
    } job_flag_reset_guard{ &job };
    job.decode_prepared = false;
    job.async_epoch = epoch;
    job.async_slot  = slot;
    const int64_t k        = context->async_k;
    if (adl_on()) {
        std::fprintf(stderr, "ADL %llu consume_job layer=%d group=%d tag=%llu epoch=%llu n_tokens=%lld\n",
                     (unsigned long long) adl_us(), context->layer, context->group,
                     (unsigned long long) context->async_tag, (unsigned long long) epoch, (long long) n_tokens);
    }
    make_shadow_shape(job.act_t, GGML_TYPE_I8, context->async_row_bytes, n_tokens, 1, context->async_ring_packed);
    make_shadow_shape(job.sel_t, GGML_TYPE_I32, k, n_tokens, 1, context->async_ring_ids);
    make_shadow_shape(job.wts_t, GGML_TYPE_F32, 1, k, n_tokens, context->async_ring_wts);
    make_shadow_shape(job.dst_t, GGML_TYPE_F32, context->async_n_embd, n_tokens, 1, &job.dummy);
    job.full_act_p = nullptr;
    job.full_sel_p = nullptr;
    job.full_wts_p = nullptr;
    // WP_ASYNC_DECODE_GATE_FIX (3): the decode-gate fields come from the snapshot taken at build time, under decode_mu_.
    // Off: the live op_context fields, as before. The snapshot is always read here (cheap) so the overlap diagnostic can compare.
    decode_post_snap snap{};
    {
        std::lock_guard<std::mutex> lock(decode_mu_);
        snap = context->decode_snap;
    }
    job.skip_wait = snap.skip_wait;
    const bool decode_built = gate_fix_on() ? snap.built : context->async_decode_built;
    if (decode_built) {
        // WP_ASYNC_ISSUE_DECODE: the local prepare of this decode publish runs here, on the published ids, before the
        // remote send. Its offset-table writes and the gate flag go to the compute stream; the device gate of this
        // (layer, slot) sits behind the issue's response wait, so it cannot run before them. A failed prepare latches;
        // the gate is still signalled so the stream does not stall to its timeout.
        const int32_t gate_slot = local_offset_slot(context->group, context->chunk_index);
        pipe_local_experts::provider * local = gate_fix_on() ? snap.local : pipe_local_experts::get_provider();
        if (local != nullptr && local->has_layer(context->layer) && local_compute_backend_ == nullptr) {
            latch_failure("WP_ASYNC_ISSUE_DECODE: no local compute backend for the local experts (output is invalid)");
        } else if (local != nullptr && local->has_layer(context->layer)) {
            uint64_t gen = 0;
            {
                std::lock_guard<std::mutex> lock(decode_mu_);
                gen = ++decode_gen_[{ context->layer, gate_slot }];
            }
            pipe_local_experts::tl_async_decode_prepare = true;
            const uint64_t trace_p0 = gate_diag_on() ? gate_now_ns() : 0;
            try {
                local_prepare_issue(context, &job.sel_t, /*decode=*/true, gen);
                job.decode_prepared = true;   // compute_issue_impl takes no second prepare (both branches)
            } catch (const std::exception & error) {
                std::fprintf(stderr, "WP_ASYNC_ISSUE_DECODE: local prepare failed: %s\n", error.what());
                latch_failure("WP_ASYNC_ISSUE_DECODE: local prepare failed (output is invalid)");
            }
            const uint64_t trace_p1 = gate_diag_on() ? gate_now_ns() : 0;
            if (adl_on()) {
                std::fprintf(stderr, "ADL %llu consume_after_local_prepare layer=%d slot=%d gen=%llu\n",
                             (unsigned long long) adl_us(), context->layer, gate_slot, (unsigned long long) gen);
            }
            local->prepare_signal(context->layer, gate_slot, gen, local_compute_backend_);
            if (gate_diag_on()) {
                gate_trace_record(context->layer, gate_slot, epoch, trace_seen, trace_p0, trace_p1, gate_now_ns(), false);
            }
            pipe_local_experts::tl_async_decode_prepare = false;
            if (adl_on()) {
                std::fprintf(stderr, "ADL %llu consume_after_prepare_signal layer=%d slot=%d gen=%llu\n",
                             (unsigned long long) adl_us(), context->layer, gate_slot, (unsigned long long) gen);
            }
            context->async_decode_epoch = epoch;
            if (gate_fix_on()) {
                // The zero path of this lane looks at the registering context: mark the epoch done there too, so a
                // zero for it (consume threw after the prepare) does not advance the gate a second time.
                lane_ctx->async_decode_epoch = epoch;
            }
            if (gate_diag_on()) {
                g_gate_diag_consume.fetch_add(1, std::memory_order_relaxed);
                uint64_t seq_now = 0;
                {
                    std::lock_guard<std::mutex> lock(decode_mu_);
                    seq_now = context->decode_snap.seq;
                }
                if (seq_now != snap.seq) {
                    g_gate_diag_overlap.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    if (slot->doorbell) {
        // WP_DOORBELL: the worker reads this epoch from the ring and answers on ctrl->flag. Nothing is sent and no fold job
        // is queued, so wait_inflight_ stays 0 for doorbell layers and end_decode's wait_drain does not block on them.
        if (!decode_built) {
            latch_failure("WP_DOORBELL: a non-decode publish reached the doorbell lane (output is invalid)");
            return;
        }
        // Ring reuse gate: the device must have consumed the previous epoch of this entry (pad[2], written by k_wait_ack).
        const auto t0 = std::chrono::steady_clock::now();
        bool gate_blocked = false;
        while (epoch > 1 && __atomic_load_n(&slot->ctrl->pad[2], __ATOMIC_ACQUIRE) < epoch - 1) {
            gate_blocked = true;
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(wait_timeout_ms())) {
                latch_failure("WP_DOORBELL: ring ack timeout (output is invalid)");
                break;
            }
            std::this_thread::yield();
        }
        if (epoch > 1 && doorbell_stats_on()) {
            const uint64_t gate_ns = gate_blocked
                ? (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now() - t0).count()
                : 0;
            doorbell_gate_note(gate_blocked, gate_ns);
        }
        return;
    }
    const uint64_t adl_t0 = adl_on() ? adl_us() : 0;
    compute_issue_impl(&job.dst_t, &job.act_t, &job.sel_t, &job.wts_t, 0, 1, context, nullptr, &job);
    if (adl_on()) {
        std::fprintf(stderr, "ADL %llu consume_compute_done layer=%d elapsed_us=%llu\n",
                     (unsigned long long) adl_us(), context->layer,
                     (unsigned long long) (adl_us() - adl_t0));
    }
}

// Poller thread (or abort): release a wait for `epoch` with zeros. Used for failed consumes and for epochs the device
// published that no consume will ever see.
void graph_dispatcher::async_zero(size_t lane_index, uint64_t epoch) noexcept {
    const auto ring_it = async_ring_lane_slot_.find(lane_index);
    op_context * context = static_cast<op_context *>(async_poller_.at(lane_index).user);
    const uint64_t trace_t = gate_diag_on() ? gate_now_ns() : 0;
    // Gate advance for an epoch that no consume will prepare for (see the comment inside). `ctx` is the publisher of the
    // epoch; nullptr = unknown, no advance.
    auto advance_gate = [&](op_context * ctx) {
        // Decode gates exist only under async decode: without it there is nothing to advance.
        if (ctx == nullptr || !async_issue_decode_on()) {
            return;
        }
        const bool fix = gate_fix_on();
        decode_post_snap snap{};
        try {
            std::lock_guard<std::mutex> lock(decode_mu_);
            snap = ctx->decode_snap;
        } catch (...) {
            return;
        }
        const bool built = fix ? snap.built : ctx->async_decode_built;
        if (!built || ctx->async_decode_epoch == epoch) {
            return;
        }
        // Decode publish whose consume did not signal the gate (failed before the prepare): advance the gate's generation
        // without a prepare, so the local node of this execution does not wait for its timeout. No pins were taken.
        try {
            pipe_local_experts::provider * local = fix ? snap.local : pipe_local_experts::get_provider();
            if (local != nullptr && local->has_layer(ctx->layer) && local_compute_backend_ == nullptr) {
                latch_failure("WP_ASYNC_ISSUE_DECODE: no local compute backend for the local experts (output is invalid)");
            } else if (local != nullptr && local->has_layer(ctx->layer)) {
                const int32_t gate_slot = local_offset_slot(ctx->group, ctx->chunk_index);
                uint64_t gen = 0;
                {
                    std::lock_guard<std::mutex> lock(decode_mu_);
                    gen = ++decode_gen_[{ ctx->layer, gate_slot }];
                }
                local->prepare_signal(ctx->layer, gate_slot, gen, local_compute_backend_);
                if (gate_diag_on()) {
                    g_gate_diag_zero.fetch_add(1, std::memory_order_relaxed);
                    const uint64_t now = gate_now_ns();
                    gate_trace_record(ctx->layer, gate_slot, epoch, trace_t, now, now, now, true);
                }
            }
        } catch (...) {
        }
    };
    if (ring_it != async_ring_lane_slot_.end()) {
        // A ring entry is shared by several (layer, group) contexts, and its header (pad[3]) names only the publisher of the
        // LATEST epoch. Only epoch == ready is attributable: advance that publisher's gate. For any other unseen epoch the
        // publisher is unknown; advancing the lane's registering context (a different layer) would desynchronise that gate,
        // so no gate is advanced and the real gate times out (latched, then resynchronised at end_decode).
        wait_slot * rslot = ring_it->second;
        op_context * publisher = nullptr;
        if (epoch != 0 && __atomic_load_n(&rslot->ctrl->pad[1], __ATOMIC_ACQUIRE) == epoch) {
            const uint64_t tag = __atomic_load_n(&rslot->ctrl->pad[3], __ATOMIC_ACQUIRE);
            if (tag >= 1 && tag <= async_publish_tags_.size()) {
                op_context * p = async_publish_tags_[tag - 1];
                if (p != nullptr && p->async_slot == rslot) {
                    publisher = p;
                }
            }
        }
        advance_gate(publisher);
        wait_publish_zero(rslot, epoch, (int64_t) rslot->cap_floats);
        return;
    }
    if (context == nullptr || context->async_slot == nullptr) {
        return;
    }
    advance_gate(context);
    if (context->async_slot->ring) {
        // Ring entry: the header of an unseen or failed epoch is not reliable, so zero the whole slot (the wait
        // reads only its own n_tokens rows; the zero is off the hot path).
        wait_publish_zero(context->async_slot, epoch, (int64_t) context->async_slot->cap_floats);
        return;
    }
    wait_publish_zero(context->async_slot, epoch, context->async_n_embd * context->async_n_tokens);
}

ggml_tensor * graph_dispatcher::build(ggml_context * ctx,
                                      ggml_tensor *  activations,
                                      ggml_tensor *  selected_experts,
                                      ggml_tensor *  weights,
                                      int32_t        layer,
                                      float          swiglu_clamp,
                                      bool            chunked) {
    if (layer < 0) {
        throw std::invalid_argument("expert dispatch requires a non-negative layer");
    }
    if (activations->type != GGML_TYPE_F32 || selected_experts->type != GGML_TYPE_I32 ||
        weights->type != GGML_TYPE_F32) {
        throw std::invalid_argument("expert dispatch requires F32 activations, I32 expert ids, and F32 weights");
    }

    if (chunked) {
        const int64_t n_tokens = activations->ne[1];
        const int64_t n_first = n_tokens / 2;
        const int64_t n_second = n_tokens - n_first;
        const int64_t n_expert_used = selected_experts->ne[0];
        ggml_tensor * activations_a = ggml_view_2d(ctx, activations, activations->ne[0], n_first,
                                                   activations->nb[1], 0);
        ggml_tensor * activations_b = ggml_view_2d(ctx, activations, activations->ne[0], n_second,
                                                   activations->nb[1], n_first * activations->nb[1]);
        ggml_tensor * selected_a = ggml_view_2d(ctx, selected_experts, n_expert_used, n_first,
                                                selected_experts->nb[1], 0);
        ggml_tensor * selected_b = ggml_view_2d(ctx, selected_experts, n_expert_used, n_second,
                                                selected_experts->nb[1], n_first * selected_experts->nb[1]);
        ggml_tensor * weights_a = ggml_view_3d(ctx, weights, weights->ne[0], weights->ne[1], n_first,
                                               weights->nb[1], weights->nb[2], 0);
        ggml_tensor * weights_b = ggml_view_3d(ctx, weights, weights->ne[0], weights->ne[1], n_second,
                                               weights->nb[1], weights->nb[2], n_first * weights->nb[2]);
        ggml_tensor * issue_a = build_issue(ctx, activations_a, selected_a, weights_a, layer, swiglu_clamp,
                                            0, 2, nullptr, activations, selected_experts, weights, 0);
        ggml_tensor * issue_b = build_issue(ctx, activations_b, selected_b, weights_b, layer, swiglu_clamp,
                                            1, 2, issue_a, activations, selected_experts, weights, n_first);
        GGML_UNUSED(issue_b);
        return build_wait(ctx, layer);
    }

    auto & context = op_contexts[op_context_key(layer, -1, 0)];
    if (!context) {
        context.reset(new op_context{ this, layer });
    }
    context->chunk_index = 0;
    context->chunk_count = 1;
    context->group = -1;
    context->token_offset = 0;
    context->full_activations = nullptr;
    context->full_selected_experts = nullptr;
    context->full_weights = nullptr;
    // Assign every call, not just on creation: op_contexts is cached per layer
    // for the lifetime of the dispatcher, so a create-only assignment would pin
    // whatever value the first graph build happened to see.
    context->swiglu_clamp = swiglu_clamp;
    if (issue_packable(activations, 1, false, nullptr, nullptr, nullptr, selected_experts, weights)) {
        // GGML_OP_CUSTOM, not MAP_CUSTOM3: llama-graph only marks the latter, so mark it here.
        ggml_tensor * issued = build_packed_issue(ctx, activations, selected_experts, weights, context.get());
        mark_issue_tensor(issued, layer, 0, -1);
        return issued;
    }
    context->wire_packed = false;
    return ggml_map_custom3(ctx, activations, selected_experts, weights, compute, 1, context.get());
}

ggml_tensor * graph_dispatcher::build_issue(ggml_context * ctx,
                                            ggml_tensor *  activations,
                                            ggml_tensor *  selected_experts,
                                            ggml_tensor *  weights,
                                            int32_t        layer,
                                            float          swiglu_clamp,
                                            int32_t        chunk_index,
                                            int32_t        chunk_count,
                                            ggml_tensor *  issue_dependency,
                                            ggml_tensor *  full_activations,
                                            ggml_tensor *  full_selected_experts,
                                            ggml_tensor *  full_weights,
                                            int64_t        token_offset,
                                            int32_t        group) {
    if (layer < 0) {
        throw std::invalid_argument("expert dispatch requires a non-negative layer");
    }
    if (group >= 0) {
        if (group > 3 || chunk_index != 0 || chunk_count != 1) {
            throw std::invalid_argument("expert dispatch row group must be 0..3 and unchunked");
        }
        if (remote.dispatch_chunks() != 1) {
            throw std::invalid_argument("expert dispatch row groups need WP_DISPATCH_CHUNKS=1");
        }
    }
    if (activations->type != GGML_TYPE_F32 || selected_experts->type != GGML_TYPE_I32 ||
        weights->type != GGML_TYPE_F32) {
        throw std::invalid_argument("expert dispatch requires F32 activations, I32 expert ids, and F32 weights");
    }

    if (chunk_count < 1 || chunk_index < 0 || chunk_index >= chunk_count) {
        throw std::invalid_argument("expert dispatch has an invalid chunk index");
    }
    if (issue_dependency != nullptr) {
        ggml_tensor * gate = ggml_scale(ctx, ggml_view_1d(ctx, issue_dependency, 1, 0), 0.0f);
        weights = ggml_add(ctx, weights, gate);
    }
    if (remote.dispatch_chunks() == 2) {
        // Do not rely on the model residual path to order this recv before the next issue.
        const auto previous_wait = wait_tensors_.find(layer - 1);
        if (previous_wait != wait_tensors_.end()) {
            ggml_tensor * gate = ggml_scale(ctx, ggml_view_1d(ctx, previous_wait->second, 1, 0), 0.0f);
            weights = ggml_add(ctx, weights, gate);
        }
    }
    // WP_DISPATCH_DEVICE_PLANE (default off: remote.devplane_slot() is null unless a worker engaged, so none of this
    // is built). Copies this issue's activation rows into the spine-side device slot as an ordinary graph node. The
    // issue op then takes the 1-element view of that copy as a fourth source (compute_issue_devplane never reads it),
    // so the scheduler orders the op after the copy without touching any value. The issue op keeps its host
    // activation input: workers without the plane still encode from it. Skipped when the scored op is active.
    // Slot = group 0 / non-lane -> slot 0, group 1 -> slot 1. Group rows start at slot row 0; chunk rows at token_offset.
    ggml_tensor * devplane_dep = nullptr;
    if (score_probs_ == nullptr) {
        if (ggml_tensor * slot = remote.devplane_slot(group >= 0 ? group : 0)) {
            const int64_t n_rows = activations->ne[1];
            const int64_t row0   = group >= 0 ? 0 : token_offset;
            if (activations->ne[0] == slot->ne[0] && activations->ne[2] == 1 && activations->ne[3] == 1 &&
                n_rows > 0 && row0 >= 0 && row0 + n_rows <= slot->ne[1]) {
                ggml_tensor * dst    = ggml_view_2d(ctx, slot, slot->ne[0], n_rows, slot->nb[1], (size_t) row0 * slot->nb[1]);
                ggml_tensor * copied = ggml_cpy(ctx, activations, dst);
                devplane_dep         = ggml_view_1d(ctx, copied, 1, 0);
            }
        }
    }
    const int32_t key = op_context_key(layer, group, chunk_index);
    auto & context = op_contexts[key];
    if (!context) {
        context.reset(new op_context{ this, layer });
    }
    context->chunk_index         = chunk_index;
    context->chunk_count         = chunk_count;
    context->group               = group;
    context->token_offset        = token_offset;
    context->swiglu_clamp = swiglu_clamp;
    context->full_activations    = full_activations;
    context->full_selected_experts = full_selected_experts;
    context->full_weights        = full_weights;
    ggml_tensor * issued = nullptr;
    const bool packed_issue = issue_packable(activations, chunk_count, devplane_dep != nullptr,
                                             full_activations, full_selected_experts, full_weights,
                                             selected_experts, weights);
    // WP_ASYNC_ISSUE_DECODE: a decode-sized issue that is not packed on the prefill rule may take the publish op
    // (same packed inputs, decode-sized). Anything else keeps the CPU issue op below.
    const int32_t gate_slot = local_offset_slot(group, chunk_index);
    {   // WP_PUBLISH_WHY=1: decode-size gate inputs (first 8 decode-sized builds)
        static const bool why_on = [] { const char * e = std::getenv("WP_PUBLISH_WHY"); return e && e[0] == '1'; }();
        static std::atomic<int> why_n{ 0 };
        if (why_on && !packed_issue && activations->ne[1] <= k_pipe_decode_max_tokens && why_n.fetch_add(1) < 8) {
            std::fprintf(stderr, "WP_PUBLISH_WHY gate n=%lld decode_sized=%d issue_decode_on=%d slot_tokens=%lld blocked=%d\n",
                         (long long) activations->ne[1], (int) async_decode_sized(activations->ne[1]),
                         (int) async_issue_decode_on(), (long long) wait_slot_tokens(),
                         (int) pipe_local_experts::g_async_decode_blocked.load(std::memory_order_relaxed));
        }
    }
    const bool decode_candidate = !packed_issue && async_decode_sized(activations->ne[1]) &&
        issue_packable(activations, chunk_count, devplane_dep != nullptr, full_activations, full_selected_experts,
                       full_weights, selected_experts, weights, /*decode_sized=*/true);
    context->wire_packed = packed_issue;
    // This build's publish decision, recorded before anything reads wait_mode for it (wait_mode rule E).
    context->async_publish_built = false;
    context->async_decode_built  = false;
    decode_gate_built_[{ layer, gate_slot }] = false;
    context->local_gated_built = false;   // set again by note_local_gated if the local node of this build is gated
    context->local_devtable_built = false;   // set again by note_local_devtable (static device tables, no prepare work)
    if (activations->ne[1] > 16 || group >= 0 || chunk_count > 1) {   // local node not prefetch-eligible
        if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
            local->pf_disarm();
        }
    }
    {   // WP_ASYNC_DECODE_GATE_FIX: the poller reads this snapshot, not the live fields (written under decode_mu_).
        // The rebuilt snapshot has skip_wait = false (default member initializer): a rebuild never inherits a true bit.
        std::lock_guard<std::mutex> lock(decode_mu_);
        if (context->decode_snap.skip_wait) {
            skip_ctx_count_.fetch_sub(1, std::memory_order_relaxed);   // true -> false: this context no longer skips
        }
        context->decode_snap = decode_post_snap{ false, layer, gate_slot,
                                                 g_decode_build_seq.fetch_add(1, std::memory_order_relaxed) + 1, nullptr };
    }
    if (adl_on()) {
        g_adl_last_reject = -1;   // reason of this build's publish attempt, if any (async_reject sets it)
    }
    if (!packed_issue && !decode_candidate && async_publish_enabled()) {
        // AR_WIRE_DTYPE: the pack would be admitted for this shape (decode_sized probes any size), and only the expert
        // wire dtype refuses it. Without this reason that case counted as small_batch and hid the missing publish path.
        bool wire_blocked = false;
        (void) issue_packable(activations, chunk_count, devplane_dep != nullptr, full_activations,
                              full_selected_experts, full_weights, selected_experts, weights,
                              /*decode_sized=*/true, &wire_blocked);
        (void) async_reject(wire_blocked ? AR_WIRE_DTYPE
                                         : (activations->ne[1] <= k_pipe_decode_max_tokens ? AR_SMALL_BATCH : AR_NOT_PACKED));
    }
    if (packed_issue && async_publish_ok(context.get(), activations->ne[1], chunk_count, layer, group)) {
        g_async_built.fetch_add(1, std::memory_order_relaxed);
        context->async_publish_built = true;
        issued = build_publish_issue(ctx, activations, selected_experts, weights, context.get());
    } else if (decode_candidate && async_publish_ok(context.get(), activations->ne[1], chunk_count, layer, group,
                                                   /*decode=*/true)) {
        g_async_built.fetch_add(1, std::memory_order_relaxed);
        context->async_publish_built = true;
        context->async_decode_built  = true;
        decode_gate_built_[{ layer, gate_slot }] = true;
        {   // WP_ASYNC_DECODE_GATE_FIX: the decode gate of this build, as the poller will read it.
            std::lock_guard<std::mutex> lock(decode_mu_);
            context->decode_snap = decode_post_snap{ true, layer, gate_slot,
                                                     g_decode_build_seq.fetch_add(1, std::memory_order_relaxed) + 1,
                                                     pipe_local_experts::get_provider() };
        }
        issued = build_publish_issue(ctx, activations, selected_experts, weights, context.get());
    } else if (packed_issue) {
        issued = build_packed_issue(ctx, activations, selected_experts, weights, context.get());
    } else if (score_probs_ != nullptr && score_probs_layer_ == layer && chunk_count == 1 && group < 0) {
        // WP_SCORE_SUMMARY=1 only: the same issue op with the router probs as a
        // fourth, read-only source (adds a dependency, nothing else).
        ggml_tensor * args[4] = { activations, selected_experts, weights, score_probs_ };
        issued = ggml_custom_4d(ctx, activations->type, activations->ne[0], activations->ne[1],
                                activations->ne[2], activations->ne[3], args, 4,
                                compute_issue_scored, 1, context.get());
        score_issue_tensor_ = issued;
    } else if (devplane_dep != nullptr) {
        // WP_DISPATCH_DEVICE_PLANE: same issue op with the slot-copy dependency as a fourth, unread source.
        ggml_tensor * args[4] = { activations, selected_experts, weights, devplane_dep };
        issued = ggml_custom_4d(ctx, activations->type, activations->ne[0], activations->ne[1],
                                activations->ne[2], activations->ne[3], args, 4,
                                compute_issue_devplane, 1, context.get());
    } else {
        issued = ggml_map_custom3(ctx, activations, selected_experts, weights, compute_issue, 1, context.get());
    }
    score_probs_       = nullptr;
    score_probs_layer_ = -1;
    mark_issue_tensor(issued, layer, chunk_index, group);
    context->issued = issued;
    if (adl_on()) {
        const bool attempted = packed_issue || decode_candidate;
        const char * decision = context->async_publish_built ? "publish"
                                : (packed_issue ? "packed CPU issue" : "plain CPU issue");
        char tail[256] = "";
        if (context->async_publish_built) {
            wait_slot * ws = context->async_slot;
            if (ws != nullptr && ws->ring) {
                std::snprintf(tail, sizeof(tail), " async_decode_built=%d wait=ring entry=%d lane=%d",
                              (int) context->async_decode_built, ws->ring_index, context->async_lane);
            } else {
                std::snprintf(tail, sizeof(tail), " async_decode_built=%d wait=key key=%d",
                              (int) context->async_decode_built, (int) key);
            }
        } else if (attempted) {
            const int rej = g_adl_last_reject;
            std::snprintf(tail, sizeof(tail), " reject=%d(%s)", rej,
                          rej >= 0 && rej < AR_COUNT ? k_async_reject_names[rej] : "none");
        }
        std::fprintf(stderr, "ADL %llu build_issue layer=%d group=%d chunk=%d n_tokens=%lld decision=%s%s\n",
                     (unsigned long long) adl_us(), layer, group, chunk_index,
                     (long long) activations->ne[1], decision, tail);
    }
    if (devplane_dep != nullptr) {
        // The copy was built for this issue: the slot is the group's (or slot 0), rows start at row0.
        context->devplane_slot = group >= 0 ? group : 0;
        context->devplane_row0 = group >= 0 ? 0 : token_offset;
    }
    return issued;
}

ggml_tensor * graph_dispatcher::after_issue(ggml_context * ctx, ggml_tensor * tensor, int32_t layer, int32_t group) {
    if (tensor == nullptr) {
        throw std::invalid_argument("after_issue requires a tensor");
    }
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it == op_contexts.end() || it->second == nullptr || it->second->issued == nullptr) {
        throw std::runtime_error("after_issue has no issue node for layer " + std::to_string(layer));
    }
    // ACC keeps both src edges, so the FFN that consumes this result cannot
    // start before issue. Inplace: one element, no residual copy. `tensor` is
    // the shexp *input* (a scale/view of the residual), not the issue
    // activations themselves — issue has already copied those to the CPU.
    ggml_tensor * gate = ggml_view_1d(ctx, it->second->issued, 1, 0);
    if (it->second->chunk_count > 1) {
        const auto next = op_contexts.find(op_context_key(layer, -1, 1));
        if (next == op_contexts.end() || next->second == nullptr || next->second->issued == nullptr) {
            throw std::runtime_error("after_issue has incomplete chunk issues for layer " + std::to_string(layer));
        }
        gate = ggml_add(ctx, gate, ggml_view_1d(ctx, next->second->issued, 1, 0));
    }
    ggml_tensor * zero = ggml_scale(ctx, gate, 0.0f);
    return ggml_acc_inplace(ctx, tensor, zero, tensor->nb[1], tensor->nb[2], tensor->nb[3], 0);
}

ggml_tensor * graph_dispatcher::build_wait(ggml_context * ctx, int32_t layer, int32_t group) {
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it == op_contexts.end() || it->second == nullptr || it->second->issued == nullptr) {
        throw std::runtime_error("build_wait has no issue node for layer " + std::to_string(layer));
    }
    // Two copies of `issued`: compute_wait's signature is still custom2, but
    // both srcs are the CPU issue node. A GPU shexp src here made wait a
    // GPU→CPU split input and serialized recv behind shexp.
    ggml_tensor * issued = it->second->issued;
    ggml_tensor * wait = nullptr;
    if (it->second->chunk_count == 1) {
        wait = ggml_map_custom2(ctx, issued, issued, compute_wait, 1, it->second.get());
        mark_wait_tensor(wait, layer, group);
    } else {
        const auto next = op_contexts.find(op_context_key(layer, -1, 1));
        if (next == op_contexts.end() || next->second == nullptr || next->second->issued == nullptr) {
            throw std::runtime_error("build_wait has incomplete chunk issues for layer " + std::to_string(layer));
        }
        ggml_tensor * wait_a = ggml_map_custom2(ctx, issued, next->second->issued,
                                                compute_wait, 1, it->second.get());
        ggml_tensor * wait_b = ggml_map_custom2(ctx, next->second->issued, wait_a,
                                                compute_wait, 1, next->second.get());
        mark_wait_tensor(wait_a, layer);
        mark_wait_tensor(wait_b, layer);
        wait = ggml_concat(ctx, wait_a, wait_b, 1);
    }
    // Row-group waits are not read back by build_issue (chunk gate only).
    if (group < 0) {
        wait_tensors_[layer] = wait;
    }
    return wait;
}

// WP_DISPATCH_NULL=1 -- TIMING PROBE ONLY. Read once. When on, the combined dispatch op and BOTH
// split ops (compute_issue_impl, compute_wait) zero their outputs and never contact a worker.
static bool dispatch_null_probe() {
    static const bool on = [] {
        const char * e = std::getenv("WP_DISPATCH_NULL");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// ---- WP_WAIT_ZEROCOPY / WP_WAIT_GPU_FLAG ---------------------------------------

static bool wait_env_on(const char * name) {
    const char * e = std::getenv(name);
    return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0;
}

// 0 = off (legacy), 1 = WP_WAIT_ZEROCOPY, 2 = WP_WAIT_GPU_FLAG (implies 1).
static int wait_knob_mode() {
    static const int mode = [] {
        const bool zc = wait_env_on("WP_WAIT_ZEROCOPY");
        const bool gf = wait_env_on("WP_WAIT_GPU_FLAG");
        if (gf && wait_env_on("WP_SHEXP_NO_GATE")) {
            // The GPU flag path orders the consuming kernel after the CPU issue
            // only through the shexp gate; without it the kernel could start
            // before `expect` is written.
            std::fprintf(stderr,
                         "expert dispatch: WP_WAIT_GPU_FLAG needs the shexp gate; "
                         "WP_SHEXP_NO_GATE is set -> using WP_WAIT_ZEROCOPY only\n");
            return 1;
        }
        return gf ? 2 : ((zc || gf) ? 1 : 0);
    }();
    return mode;
}

static int64_t wait_slot_tokens() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_WAIT_SLOT_TOKENS");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 32;
        return n > 0 ? (int64_t) n : (int64_t) 32;
    }();
    return v;
}

// WP_WAIT_RING_SLOT_TOKENS (default 4096): token capacity of the ring (prefill-sized) slots. Decode-sized per-key
// slots keep WP_WAIT_SLOT_TOKENS.
// WP_WAIT_RING_SLOT_TOKENS: token capacity of the shared prefill ring slots. Unset = WP_WAIT_SLOT_TOKENS (the
// historical single capacity), so prefill-sized waits keep falling back to the CPU wait unless a config opts in
// (the in-graph async-publish config sets 4096).
static int64_t wait_ring_slot_tokens() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_WAIT_RING_SLOT_TOKENS");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 0;
        return n > 0 ? (int64_t) n : wait_slot_tokens();
    }();
    return v;
}

static int32_t wait_timeout_ms() {
    static const int32_t v = [] {
        const char * e = std::getenv("WP_WAIT_GPU_TIMEOUT_MS");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 2000;
        return n > 0 ? (int32_t) n : (int32_t) 2000;
    }();
    return v;
}

// WP_WAIT_RING_SLOTS (default 6, 0 = off): prefill-sized waits (> 64 tokens) share a ring of slots instead of one
// slot per (layer, group). The ring index is the (layer, group)'s position in build order mod depth, so the depth
// bounds the dispatches in flight. The default 6 is 2 lanes x 3 layers. The constructor raises a non-zero depth to
// 3 x max_spine_lanes(), so a slot is never reused while still in flight. Mode 2 reuses an entry only after the device
// acks its previous epoch (ctrl->pad[2], see the gf_mode==2 path in compute_issue_impl). With WP_ASYNC_ISSUE_DECODE,
// decode-sized waits use the ring as well (async_decode_sized); without it they keep the per-key slots.
static int64_t wait_ring_depth() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_WAIT_RING_SLOTS");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 6;
        return n > 0 ? (int64_t) n : (int64_t) 0;
    }();
    return v;
}

// WP_WAIT_RING_SLOTS_SECONDARY (default 0 = per-key path): ring depth for every graph_dispatcher after the first.
static int64_t wait_ring_depth_secondary() {
    static const int64_t v = [] {
        const char * e = std::getenv("WP_WAIT_RING_SLOTS_SECONDARY");
        const long   n = (e != nullptr && e[0] != '\0') ? std::strtol(e, nullptr, 10) : 0;
        return n > 0 ? (int64_t) n : (int64_t) 0;
    }();
    return v;
}

// Prefill-sized waits (n_tokens > this) use the wait ring.
static constexpr int64_t k_wait_ring_min_tokens = k_pipe_decode_max_tokens;
static constexpr int32_t k_wait_ring_key_base   = -(1 << 30);

int64_t wp_doorbell_ring_depth() {
    return wait_ring_depth();
}

int64_t wp_doorbell_ring_cap_tokens() {
    return wait_ring_slot_tokens();
}

// Publish tags per process (async_publish_tags_ reserves 4096). The shm tag -> layer table has this many int32 entries.
int64_t wp_doorbell_tag_slots() {
    return 4096;
}

bool wp_doorbell_prereqs_ok(std::string * why) {
    const char * missing = nullptr;
    if (!async_issue_decode_on()) {
        missing = "WP_ASYNC_ISSUE_DECODE (with WP_ASYNC_ISSUE_GPU and WP_ISSUE_GPU_PACK) is off";
    } else if (wait_ring_depth() <= 0) {
        missing = "WP_WAIT_RING_SLOTS is 0";
    } else if (wait_knob_mode() != 2) {
        missing = "WP_WAIT_GPU_FLAG is off";
    }
    if (missing != nullptr && why != nullptr) {
        *why = missing;
    }
    return missing == nullptr;
}

// WP_DOORBELL: host pointer of a ring block allocated at connect (dispatcher doorbell_setup). Throws when it is missing.
static void * doorbell_ring_block(pipe_doorbell_segment * db, uint32_t kind, int32_t ring_index, size_t need) {
    const pipe_doorbell_slot * s = db->find(kind, -1, 0, (uint32_t) ring_index);
    if (s == nullptr || s->bytes < need) {
        throw std::runtime_error("WP_DOORBELL: ring block missing or too small (shm table out of step with the graph)");
    }
    return db->host_ptr(*s);
}

graph_dispatcher::wait_slot * graph_dispatcher::wait_slot_for(int32_t layer, int32_t group, int64_t n_floats,
                                                              bool create) {
    const int64_t n_embd_ = remote.n_embd();
    const int64_t n_tok_  = n_embd_ > 0 ? n_floats / n_embd_ : 0;
    int32_t ring_r = -1;
    // WP_ASYNC_ISSUE_DECODE: decode-sized waits share the ring too. A context whose prefill publish bound a ring lane
    // must not publish decode epochs into a per-key slot (its lane and buffers belong to the ring entry), so both
    // sizes resolve to the same slot kind.
    if (wait_ring_depth_ > 0 && (n_tok_ > k_wait_ring_min_tokens || async_decode_sized(n_tok_))) {
        const int32_t lk = wait_slot_key(layer, group);
        const auto a = wait_ring_assign_.find(lk);
        if (a != wait_ring_assign_.end()) {
            ring_r = a->second;
        } else if (create) {
            ring_r = (int32_t) (wait_ring_assign_.size() % (size_t) wait_ring_depth_);
            wait_ring_assign_.emplace(lk, ring_r);
        } else {
            return nullptr;   // not yet assigned: the build-time caller creates it
        }
    }
    const int32_t key = ring_r >= 0 ? k_wait_ring_key_base - ring_r : wait_slot_key(layer, group);
    const auto it = wait_slots_.find(key);
    if (it != wait_slots_.end()) {
        return (size_t) n_floats <= it->second.cap_floats ? &it->second : nullptr;
    }
    if (!create || ggml_backend_cuda_host_alloc_coherent == nullptr) {
        return nullptr;
    }
    const size_t cap_floats = (size_t) remote.n_embd() * (size_t) (ring_r >= 0 ? wait_ring_slot_tokens() : wait_slot_tokens());
    if ((size_t) n_floats > cap_floats) {
        return nullptr;
    }
    wait_slot slot;
    pipe_doorbell_segment * db = ring_r >= 0 ? remote.doorbell_segment() : nullptr;
    if (db != nullptr) {
        // WP_DOORBELL: the ring entry was allocated in the shm segment at connect (dispatcher doorbell_setup).
        const pipe_doorbell_slot * sc = db->find(PIPE_DOORBELL_KIND_WAIT_CTRL, -1, 0, (uint32_t) ring_r);
        const pipe_doorbell_slot * sd = db->find(PIPE_DOORBELL_KIND_WAIT_DATA, -1, 0, (uint32_t) ring_r);
        if (sc == nullptr || sd == nullptr || sd->bytes < cap_floats * sizeof(float)) {
            return nullptr;
        }
        slot.ctrl = static_cast<ggml_wait_ctrl *>(db->host_ptr(*sc));
        slot.data = static_cast<float *>(db->host_ptr(*sd));
    } else {
        void * mem = ggml_backend_cuda_host_alloc_coherent(sizeof(ggml_wait_ctrl) + cap_floats * sizeof(float));
        if (mem == nullptr) {
            return nullptr;
        }
        slot.ctrl = static_cast<ggml_wait_ctrl *>(mem);
        slot.data = reinterpret_cast<float *>(static_cast<char *>(mem) + sizeof(ggml_wait_ctrl));
    }
    slot.doorbell  = db != nullptr;
    slot.cap_floats = cap_floats;
    slot.layer      = layer;
    slot.group      = group;
    slot.ring       = ring_r >= 0;
    slot.ring_index = ring_r;
    if (slot.ring) {
        // Coherent allocation is not zeroed: the consumed ack starts at 0 so the first reuse waits correctly.
        __atomic_store_n(&slot.ctrl->pad[2], (uint64_t) 0, __ATOMIC_RELEASE);
    }
    return &wait_slots_.emplace(key, slot).first->second;
}

int graph_dispatcher::wait_mode(int32_t layer, int64_t n_tokens, int chunk_count, wait_slot ** slot_out,
                                int32_t group, bool skip_publish_rule, bool decode_publish) {
    // Body wrapped in a lambda so the returned mode can be logged on every path (WP_ASYNC_DECODE_LOG).
    const int mode_out = [&]() -> int {
    int mode = wait_knob_mode();
    if (mode == 0 || chunk_count != 1 || remote.dispatch_chunks() == 2 || n_tokens <= 0 ||
        local_skip_wait_active(n_tokens)) {
        return 0;
    }
    // Prefill-sized waits resolve to a ring slot (wait_slot_for, same test), which has its own token capacity.
    const bool ring_sized = wait_ring_depth_ > 0 && (n_tokens > k_wait_ring_min_tokens || async_decode_sized(n_tokens));
    if (n_tokens > (ring_sized ? wait_ring_slot_tokens() : wait_slot_tokens())) {
        return 0;
    }
    // Mode 2 has no CPU wait node, so local_release_wait (the pair of local_prepare_issue) never runs for it. When the
    // local provider needs host ids for this token count, the pins would survive to the end_decode backstop. Demote to
    // mode 1, which keeps the CPU wait node. Decided from n_tokens only, so build time and compute time agree.
    // WP_LOCAL_DEFER_RELEASE=1 skips the demotion: the pins are released by the next local_prepare_issue instead.
    // WP_ASYNC_ISSUE_DECODE: a decode publish keeps mode 2 (its local pins are released by the poller's next prepare of
    // the same (layer, slot), not by a CPU wait node). Only the publish build is exempt; the CPU fallback is demoted.
    if (mode == 2 && !local_defer_release_on() && local_needs_host_ids(n_tokens) && !decode_publish &&
        !decode_published(layer, group)) {
        mode = 1;
    }
    wait_slot * slot = wait_slot_for(layer, group, n_tokens * (int64_t) remote.n_embd(), false);
    if (slot == nullptr) {
        return 0;
    }
    // Mode 1 (zero-copy, host-folded, no device flag) on a shared ring slot is racy (measured 2026-11-16: results
    // depend on WP_WAIT_RING_SLOTS), so ring slots serve GPU-flag (mode 2) waits only; mode 1 keeps the CPU wait.
    if (slot->ring && mode != 2) {
        return 0;
    }
    // WP_ASYNC_ISSUE_GPU rule E: a ring slot is used only by publishing occupants. A context whose build did not
    // choose the publish op gets the legacy CPU wait (no slot), so the device epoch and the poller lane stay in step.
    if (slot->ring && !skip_publish_rule && async_publish_enabled()) {
        const auto it = op_contexts.find(op_context_key(layer, group, 0));
        const bool published = it != op_contexts.end() && it->second != nullptr && it->second->async_publish_built;
        if (!published) {
            return 0;
        }
    }
    if (slot_out != nullptr) {
        *slot_out = slot;
    }
    return mode;
    }();
    if (adl_on() && async_decode_sized(n_tokens)) {
        std::fprintf(stderr, "ADL %llu wait_mode layer=%d group=%d mode=%d decode_published=%d\n",
                     (unsigned long long) adl_us(), layer, group, mode_out, (int) decode_published(layer, group));
    }
    return mode_out;
}

bool graph_dispatcher::local_skip_wait_active(int64_t n_tokens) const {
    if (!remote.local_skip_wait_add() || issue_offload_enabled()) {
        return false;
    }
    if (!async_issue_decode_on()) {
        return true;
    }
    // Async decode on: skip only when no wait slot can exist for this batch (wait_mode() == 0, never a publish).
    if (remote.dispatch_chunks() == 2) {
        return false;
    }
    const int64_t cap = std::max<int64_t>(wait_slot_tokens(), wait_ring_depth_ > 0 ? wait_ring_slot_tokens() : 0);
    return n_tokens > cap;
}

bool graph_dispatcher::local_async_skip_ok(int32_t layer, int32_t group) {
    if (!remote.local_skip_wait_add() || issue_offload_enabled() || !async_issue_decode_on()) {
        return false;
    }
    // Decode publish of this (layer, group) built by this graph (decode_published), with its device gate built.
    if (!decode_published(layer, group) || !decode_gate_active(layer, local_offset_slot(group, 0))) {
        return false;
    }
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it == op_contexts.end() || it->second == nullptr) {
        return false;
    }
    const op_context * context = it->second.get();
    // Single chunk only; the local node was built gated (not devtable, not ring); the publish slot is not a doorbell
    // (the doorbell consume returns before compute_issue_impl, so its zero is owned by the worker).
    return context->chunk_count == 1 && (context->local_gated_built || context->local_devtable_built) &&
           context->async_slot != nullptr && !context->async_slot->doorbell;
}

void graph_dispatcher::note_local_devtable(int32_t layer, int32_t group, bool devtable_noop) {
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it != op_contexts.end() && it->second != nullptr) {
        it->second->local_devtable_built = devtable_noop;
    }
}

void graph_dispatcher::note_local_gated(int32_t layer, int32_t group, bool gated) {
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it != op_contexts.end() && it->second != nullptr) {
        it->second->local_gated_built = gated;
    }
}

void graph_dispatcher::note_skip_wait_built(int32_t layer, int32_t group) {
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it == op_contexts.end() || it->second == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(decode_mu_);
        if (!it->second->decode_snap.skip_wait) {
            it->second->decode_snap.skip_wait = true;
            skip_ctx_count_.fetch_add(1, std::memory_order_relaxed);   // false -> true
        }
    }
    static std::atomic<bool> engaged_logged{ false };
    if (!engaged_logged.exchange(true)) {
        std::fprintf(stderr, "wp: async local-only wait-add skip engaged (layer %d)\n", layer);
    }
}

void graph_dispatcher::local_async_skip_diag(int32_t layer, int32_t group, char * buf, size_t n) {
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    const op_context * context = it != op_contexts.end() ? it->second.get() : nullptr;
    const bool slot_present = context != nullptr && context->async_slot != nullptr;
    std::snprintf(buf, n,
                  "skip_add=%d offload=%d async_decode=%d published=%d gate_active=%d ctx=%d chunks=%d "
                  "gated_built=%d devtable_built=%d slot=%d doorbell=%d skip_ctx=%d",
                  (int) remote.local_skip_wait_add(), (int) issue_offload_enabled(), (int) async_issue_decode_on(),
                  (int) decode_published(layer, group), (int) decode_gate_active(layer, local_offset_slot(group, 0)),
                  (int) (context != nullptr),
                  context != nullptr ? (int) context->chunk_count : -1,
                  context != nullptr ? (int) context->local_gated_built : -1,
                  context != nullptr ? (int) context->local_devtable_built : -1,
                  (int) slot_present,
                  slot_present ? (int) context->async_slot->doorbell : -1,
                  (int) skip_ctx_count_.load(std::memory_order_relaxed));
}

int graph_dispatcher::wait_add_mode(const ggml_tensor * shexp, int32_t layer, int32_t group) {
    if (wait_knob_mode() == 0 || shexp == nullptr || local_skip_wait_active(shexp->ne[1])) {
        return 0;
    }
    const auto it = op_contexts.find(op_context_key(layer, group, 0));
    if (it == op_contexts.end() || it->second == nullptr || it->second->issued == nullptr ||
        it->second->chunk_count != 1) {
        return 0;
    }
    const ggml_tensor * issued = it->second->issued;
    if (shexp->type != GGML_TYPE_F32 || issued->type != GGML_TYPE_F32 || !ggml_is_contiguous(shexp) ||
        !ggml_are_same_shape(shexp, issued) || shexp->ne[0] != remote.n_embd() ||
        shexp->ne[2] != 1 || shexp->ne[3] != 1) {
        return 0;
    }
    // Creates the slot (build time, dispatch thread); wait_mode() then resolves it.
    if (wait_slot_for(layer, group, shexp->ne[0] * shexp->ne[1], true) == nullptr) {
        return 0;
    }
    return wait_mode(layer, shexp->ne[1], 1, nullptr, group);
}

ggml_tensor * graph_dispatcher::build_wait_add(ggml_context * ctx, ggml_tensor * shexp, ggml_tensor * wait,
                                               int32_t layer, int32_t group) {
    wait_slot * slot = nullptr;
    const int   mode = wait_mode(layer, shexp->ne[1], 1, &slot, group);
    GGML_ASSERT(mode != 0 && slot != nullptr);
    // mode 1: ctrl == nullptr (no device wait; the host already folded into the
    // slot before the consuming split runs) and `wait` is the ordering edge.
    // mode 2: no CPU wait node at all; the op spins on the slot's epoch flag.
    GGML_ASSERT(mode == 2 ? wait == nullptr : wait != nullptr);
    return ggml_wait_add(ctx, shexp, wait, slot->data, mode == 2 ? slot->ctrl : nullptr, wait_timeout_ms());
}

void graph_dispatcher::wait_publish(wait_slot * slot, uint64_t epoch) noexcept {
    // Data first (plain stores / memcpy by the caller), then a release fence, then
    // the release store of the flag the device spins on.
    std::atomic_thread_fence(std::memory_order_release);
    __atomic_store_n(&slot->ctrl->flag, epoch, __ATOMIC_RELEASE);
}

void graph_dispatcher::wait_publish_zero(wait_slot * slot, uint64_t epoch, int64_t n_floats) noexcept {
    if (slot == nullptr) {
        return;
    }
    std::memset(slot->data, 0, (size_t) n_floats * sizeof(float));
    wait_publish(slot, epoch);
}

void graph_dispatcher::wait_enqueue(const wait_job & job) {
    {
        std::lock_guard<std::mutex> lock(wait_mu_);
        if (!wait_thread_started_) {
            wait_thread_ = std::thread([this] { wait_bg_loop(); });
            wait_thread_started_ = true;
        }
        wait_q_.push_back(job);
        ++wait_inflight_;
    }
    wait_cv_.notify_one();
}

void graph_dispatcher::wait_bg_loop() {
    pipe_span::ThreadGuard span_role(pipe_span::ROLE_WAIT_BG);
    for (;;) {
        wait_job job;
        {
            std::unique_lock<std::mutex> lock(wait_mu_);
            wait_cv_.wait(lock, [this] { return wait_stop_ || !wait_q_.empty(); });
            if (wait_q_.empty()) {
                return;   // stop requested and drained
            }
            job = wait_q_.front();
            wait_q_.pop_front();
        }
        // Same receive + FIXED-worker-order fold as the host-blocking op; wait_core
        // never throws (failures latch and zero the slot). Publish is the very last
        // touch of dispatcher state for this layer.
        wait_core(job.context, nullptr, job.slot->data, job.n_tokens, true);
        wait_publish(job.slot, job.epoch);
        {
            std::lock_guard<std::mutex> lock(wait_mu_);
            --wait_inflight_;
        }
        wait_idle_cv_.notify_all();
    }
}

void graph_dispatcher::wait_drain() {
    std::unique_lock<std::mutex> lock(wait_mu_);
    wait_idle_cv_.wait(lock, [this] { return wait_inflight_ == 0; });
}

void graph_dispatcher::wait_drain_below(size_t limit) {
    std::unique_lock<std::mutex> lock(wait_mu_);
    wait_idle_cv_.wait(lock, [this, limit] { return wait_inflight_ < limit; });
}

void graph_dispatcher::wait_stop_thread() noexcept {
    try {
        {
            std::lock_guard<std::mutex> lock(wait_mu_);
            wait_stop_ = true;
        }
        wait_cv_.notify_all();
        if (wait_thread_.joinable()) {
            wait_thread_.join();
        }
    } catch (...) {
    }
}

void graph_dispatcher::check_wait_gpu_failures() {
    for (auto & entry : wait_slots_) {
        ggml_wait_ctrl * ctrl = entry.second.ctrl;
        if (__atomic_load_n(&ctrl->fail, __ATOMIC_ACQUIRE) != 0) {
            g_db_wait_fail.fetch_add(1, std::memory_order_relaxed);   // failure path only
            __atomic_store_n(&ctrl->fail, (uint64_t) 0, __ATOMIC_RELEASE);
            const std::string message = "expert dispatch: GPU timed out (" + std::to_string(wait_timeout_ms()) +
                                        " ms) waiting for the remote partial of layer " +
                                        std::to_string(entry.second.layer) +
                                        (entry.second.group >= 0 ? " group " + std::to_string(entry.second.group) : std::string()) +
                                        " (WP_WAIT_GPU_FLAG); output is invalid";
            std::fprintf(stderr, "%s\n", message.c_str());
            latch_failure(message.c_str());
        }
    }
}

void graph_dispatcher::begin_graph_build(ggml_context * ctx) {
    issue_drain();   // WP_ISSUE_OFFLOAD: no posted job may still read the op contexts this build rewrites
    // WP_ASYNC_ISSUE_GPU: the previous graph has synchronized, so every published epoch is already in the ring.
    // Release the waits of epochs the poller never consumed (abort path, S2).
    async_poller_.abort_outstanding();
    graph_build_ctx_ = ctx;
    wait_tensors_.clear();
    last_issue_layer_ = -1;
    last_expanded_wait_layer_ = -1;
    for (int32_t & v : last_group_issue_layer_) { v = -1; }
    for (int32_t & v : last_group_wait_layer_) { v = -1; }
}

bool graph_dispatcher::begin_issue_build(ggml_context * ctx, int32_t layer, int32_t group) {
    if (graph_build_ctx_ != ctx) {
        begin_graph_build(ctx);
    }

    const int32_t previous_layer = layer - 1;
    if (group >= 0) {
        // Group g issues layer l only after its own wait l-1 was expanded.
        const bool ordered = last_group_issue_layer_[group] != previous_layer ||
                             last_group_wait_layer_[group] >= previous_layer;
        if (!ordered) {
            std::fprintf(stderr,
                         "expert dispatch graph order: layer %d group %d issue created before its wait %d expanded\n",
                         layer, group, previous_layer);
        }
        last_group_issue_layer_[group] = layer;
        return ordered;
    }
    const bool ordered = last_issue_layer_ != previous_layer ||
                         last_expanded_wait_layer_ >= previous_layer;
    if (!ordered) {
        std::fprintf(stderr,
                     "expert dispatch graph order: layer %d issue created before layer %d wait expanded\n",
                     layer, previous_layer);
    }
    last_issue_layer_ = layer;
    return ordered;
}

void graph_dispatcher::note_wait_expanded(ggml_context * ctx, int32_t layer, int32_t group) {
    if (graph_build_ctx_ != ctx) {
        begin_graph_build(ctx);
    }
    if (group >= 0) {
        last_group_wait_layer_[group] = std::max(last_group_wait_layer_[group], layer);
        return;
    }
    last_expanded_wait_layer_ = std::max(last_expanded_wait_layer_, layer);
}

size_t graph_dispatcher::n_workers() const {
    return remote.workers().size();
}

bool graph_dispatcher::hint_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("WP_PREFETCH_HINT");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

bool graph_dispatcher::reuse_last_enabled() {
    // Not cached: the unit test has to A/B the flag in one process, and a
    // getenv per hint is lost in the noise next to a 9 MiB page-in.
    const char * value = std::getenv("WP_HINT_REUSE_LAST");
    return value != nullptr && value[0] == '1';
}

// Decode/spec-verify only. Same 32 that WP_DEFER_MAX_WIDTH / spec prefill
// gate / LAST_K use to tell a verify batch from a 2048-token prefill.
static uint32_t reuse_max_tokens() {
    static const uint32_t value = [] {
        const char * e = std::getenv("WP_HINT_REUSE_MAX_TOKENS");
        const long   v = (e != nullptr && e[0] != '\0') ? strtol(e, nullptr, 10) : 32;
        return v > 0 ? (uint32_t) v : 32u;
    }();
    return value;
}

// WP_HINT_REUSE_PAGES: max expert-pages a reuse flush may offer. Default 32
// so a 64-deep worker queue still has room for hash CERTAIN + router2.
// 0 = uncapped (the 2026-08-19 flood: 43 layers x ~6 ids into a 64-page queue).
// Not cached: the unit test A/Bs the budget in one process.
static size_t reuse_page_budget() {
    const char * e = std::getenv("WP_HINT_REUSE_PAGES");
    if (e == nullptr || e[0] == '\0') {
        return 32;
    }
    const long v = strtol(e, nullptr, 10);
    return v > 0 ? (size_t) v : 0;
}

void graph_dispatcher::note_dispatched_experts(
        int32_t layer, const std::vector<pipe_expert_assignment> & assignments,
        uint32_t n_tokens) noexcept {
    try {
        if (!reuse_last_enabled() || !hint_enabled() || layer < 0 ||
            n_tokens == 0 || n_tokens > reuse_max_tokens() || assignments.empty()) {
            return;
        }
        // Rank by how many tokens in this ubatch actually used the expert, so a
        // verify-batch union that exceeds hint_expert_cap() keeps the
        // ones shared across positions, not the lowest ids.
        struct ranked {
            int32_t expert_id;
            int     n_used;
        };
        std::vector<ranked> ranked_experts;
        ranked_experts.reserve(assignments.size());
        for (const pipe_expert_assignment & assignment : assignments) {
            if (assignment.expert_id < 0) {
                continue;
            }
            int n_used = 0;
            for (float w : assignment.weights) {
                if (w != 0.0f) {
                    ++n_used;
                }
            }
            if (n_used > 0) {
                ranked_experts.push_back({ assignment.expert_id, n_used });
            }
        }
        if (ranked_experts.empty()) {
            return;
        }
        const size_t cap = (size_t) hint_expert_cap(remote.n_expert());
        if (ranked_experts.size() > cap) {
            std::nth_element(ranked_experts.begin(),
                             ranked_experts.begin() + (ptrdiff_t) cap,
                             ranked_experts.end(),
                             [](const ranked & a, const ranked & b) {
                                 return a.n_used != b.n_used ? a.n_used > b.n_used
                                                             : a.expert_id < b.expert_id;
                             });
            ranked_experts.resize(cap);
        }
        reuse_set set;
        set.n_tokens = n_tokens;
        set.experts.reserve(ranked_experts.size());
        for (const ranked & e : ranked_experts) {
            set.experts.push_back(e.expert_id);
        }
        std::sort(set.experts.begin(), set.experts.end());
        last_dispatched_[layer] = std::move(set);
    } catch (...) {
        // Advisory. A dropped reuse set costs one missed hint.
    }
}

size_t graph_dispatcher::flush_reuse_hints() noexcept {
    // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration.
    std::lock_guard<std::recursive_mutex> io_lock(io_mutex_);
    if (!reuse_last_enabled() || !hint_enabled() || last_dispatched_.empty()) {
        return 0;
    }
    size_t sent = 0;
    try {
        const size_t                 budget = reuse_page_budget();
        size_t                       pages  = 0;
        const std::vector<int32_t> & hash_layers = oracle_.layers();
        // Map is layer-ascending. Skip hash layers (tid2eid already exact),
        // emit soonest first, stop when the next FULL layer would exceed the
        // page budget. A partial layer is not offered: n_expert_used or nothing.
        for (const auto & entry : last_dispatched_) {
            if (std::binary_search(hash_layers.begin(), hash_layers.end(), entry.first)) {
                continue;
            }
            const std::vector<int32_t> & experts = entry.second.experts;
            if (experts.empty()) {
                continue;
            }
            if (budget != 0 && pages + experts.size() > budget) {
                break;
            }
            std::vector<int32_t> & previous = last_reuse_hint_[entry.first];
            if (previous == experts) {
                pages += experts.size();
                continue;
            }
            const size_t n = remote.send_prefetch_hints(entry.first, experts,
                                                        PIPE_HINT_PREDICTED,
                                                        entry.second.n_tokens);
            if (n == 0) {
                // in_flight / no route: do not mark sent, retry this layer next
                // flush. Breaking keeps soonest-first instead of skipping to L40.
                break;
            }
            previous = experts;
            pages += experts.size();
            sent += n;
        }
    } catch (...) {
    }
    return sent;
}

void graph_dispatcher::clear_reuse_hints() noexcept {
    last_dispatched_.clear();
    last_reuse_hint_.clear();
}

void graph_dispatcher::register_hash_layer(int32_t         layer,
                                           int32_t         n_expert_used,
                                           int32_t         n_vocab,
                                           const int32_t * data) {
    oracle_.register_layer(layer, n_expert_used, n_vocab, remote.n_expert(), data);
}

float graph_dispatcher::predicted_conf_min() {
    static const float value = [] {
        const char * v = std::getenv("WP_PREFETCH_CONF_MIN");
        if (v == nullptr || v[0] == '\0') {
            // Same 0.4 the draft head's own conf_min uses. A token the drafter
            // would not have kept is not worth a 9 MiB read either.
            return 0.4f;
        }
        const float f = strtof(v, nullptr);
        return f > 0.0f ? std::min(f, 1.0f) : 0.0f;   // 0 = gate off
    }();
    return value;
}

size_t graph_dispatcher::prefetch_for_tokens(const int32_t * tokens, size_t n_tokens,
                                             size_t n_certain, const float * conf) {
    // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration. This
    // is the exact function whose doc comment already said "MUST NOT be
    // called with a dispatch in flight: it writes to the same sockets" --
    // now enforced rather than just documented.
    std::lock_guard<std::recursive_mutex> io_lock(io_mutex_);
    if (!hint_enabled() || oracle_.empty() || tokens == nullptr || n_tokens == 0) {
        return 0;
    }
    if (n_certain > n_tokens) {
        n_certain = n_tokens;
    }
    size_t sent = 0;
    // Two passes, two frames, because a worker that receives one merged set
    // cannot tell which ids it may cheaply discard. The dedup below is per
    // (layer, provenance) for the same reason -- a predicted set that happens to
    // equal the last CERTAIN set is still a different statement.
    for (int pass = 0; pass < 2; ++pass) {
        const bool     certain    = (pass == 0);
        const size_t   beg        = certain ? 0 : n_certain;
        const size_t   count      = certain ? n_certain : n_tokens - n_certain;
        const uint32_t provenance = certain ? PIPE_HINT_CERTAIN : PIPE_HINT_PREDICTED;
        if (count == 0) {
            continue;
        }
        // CERTAIN tokens are ground truth, so their experts are certainties and
        // the flat union is exactly right. Only the PREDICTED tail carries a
        // confidence worth spending a fetch budget against.
        const float * pass_conf = (!certain && conf != nullptr) ? conf + beg : nullptr;
        for (int32_t layer : oracle_.layers()) {
            if (certain) {
                if (!oracle_.experts_for(layer, tokens + beg, count, hint_experts_) ||
                    hint_experts_.empty()) {
                    continue;
                }
            } else {
                if (!oracle_.experts_ranked(layer, tokens + beg, count, pass_conf, hint_ranked_) ||
                    hint_ranked_.empty()) {
                    continue;
                }

                // *** THE CONFIDENCE GATE. ***
                // Before this, a predicted frame was the UNION of every expert
                // every drafted token touches -- ~6 ids per token into a space of
                // 256, all indistinguishable. The worker then took the first M in
                // ASCENDING EXPERT ID, i.e. it selected by nothing. Both the gate
                // and the cap have to run HERE, because this is the only place
                // that knows how likely each id was.
                const float  conf_min = predicted_conf_min();
                const size_t top_m    = predicted_top_m();
                // *** THE FLOOR IS A PER-LAYER TRUST DECISION, NOT A PER-EXPERT FILTER. ***
                // Dropping individual experts below the floor has the same defect as
                // halving top-M: it leaves a layer partially covered, and a partially
                // covered layer pages in exactly like an uncovered one. So the floor
                // now asks "is this layer's prediction trustworthy at all" -- if the
                // BEST expert clears it, emit the whole set; if not, emit nothing and
                // spend no bandwidth. That still gates volume (an undecided layer
                // costs zero) without ever producing a useless partial set.
                if (conf_min > 0.0f) {
                    float best = 0.0f;
                    for (const hash_oracle::ranked_expert & e : hint_ranked_) {
                        best = std::max(best, e.conf);
                    }
                    if (best < conf_min) {
                        hint_ranked_.clear();
                    }
                }
                if (top_m != 0 && hint_ranked_.size() > top_m) {
                    // Partial sort by DESCENDING confidence, ties by ascending id
                    // so the surviving set is a deterministic function of the
                    // tokens -- last_hint_ dedup depends on that.
                    std::nth_element(hint_ranked_.begin(), hint_ranked_.begin() + (ptrdiff_t) top_m,
                                     hint_ranked_.end(),
                                     [](const hash_oracle::ranked_expert & a,
                                        const hash_oracle::ranked_expert & b) {
                                         return a.conf != b.conf ? a.conf > b.conf
                                                                 : a.expert_id < b.expert_id;
                                     });
                    hint_ranked_.resize(top_m);
                }
                if (hint_ranked_.empty()) {
                    continue;
                }

                // Back to ascending expert id: that is the wire's dedup invariant
                // (pipe_encode_expert_prefetch_hint rejects anything else), and
                // the worker no longer needs the ranking -- the selection it used
                // to approximate has already happened.
                hint_experts_.clear();
                hint_experts_.reserve(hint_ranked_.size());
                for (const hash_oracle::ranked_expert & e : hint_ranked_) {
                    hint_experts_.push_back(e.expert_id);
                }
                std::sort(hint_experts_.begin(), hint_experts_.end());
            }
            // Same set as last time for this layer and provenance: the worker
            // would resolve it to pages it already holds and discard it. Skip.
            std::vector<int32_t> & previous = last_hint_[layer * 2 + pass];
            if (previous == hint_experts_) {
                continue;
            }
            previous = hint_experts_;
            // Swallowing here is deliberate and is the property that makes this
            // safe to leave enabled: a hint carries no correctness weight, so no
            // failure inside it may reach the decode. A broken socket surfaces on
            // the next real dispatch, which is where it belongs.
            try {
                sent += remote.send_prefetch_hints(layer, hint_experts_, provenance, (uint32_t) count);
            } catch (...) {
                return sent;
            }
        }
    }
    return sent;
}

int graph_dispatcher::router2_topm() {
    static const int value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2");
        if (v == nullptr || v[0] == '\0') {
            return 0;
        }
        return std::min<int32_t>(hint_expert_cap(INT32_MAX), std::max(0, std::atoi(v)));
    }();
    return value;
}

float graph_dispatcher::router2_conf_min() {
    static const float value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_CONF");
        if (v == nullptr || v[0] == '\0') {
            return 0.10f;   // the whole-expert pager's WP_HOST_PREFETCH_MIN_CONF default
        }
        const float f = strtof(v, nullptr);
        return f > 0.0f ? std::min(f, 1.0f) : 0.0f;   // 0 = gate off, for the A/B
    }();
    return value;
}

// WP_HINT_ROUTER2_DEPTH_DECAY=1 restores the halving of top-M with depth.
// DEFAULT OFF -- see the note at its use site: emitting fewer experts than a
// layer consumes cannot stop that layer paging in.
static const bool s_depth_decay = [] {
    const char * v = std::getenv("WP_HINT_ROUTER2_DEPTH_DECAY");
    return v != nullptr && v[0] == '1';
}();

const pscore_model * graph_dispatcher::router2_pscore() {
    static const pscore_model * model = []() -> const pscore_model * {
        const char * path = std::getenv("WP_HINT_ROUTER2_PSCORE");
        if (path == nullptr || path[0] == '\0') {
            return nullptr;
        }
        static pscore_model m;
        std::string         err;
        if (!parse_pscore_file(path, m, &err)) {
            std::fprintf(stderr, "WP_HINT_ROUTER2_PSCORE: %s -- pscore admission OFF\n", err.c_str());
            return nullptr;
        }
        std::fprintf(stderr, "WP_HINT_ROUTER2_PSCORE: loaded %zu buckets from %s, PMIN=%.3f\n",
                     m.buckets.size(), path, (double) router2_pmin());
        return &m;
    }();
    return model;
}

float graph_dispatcher::router2_pmin() {
    static const float value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_PMIN");
        return (v != nullptr && v[0] != '\0') ? (float) std::atof(v) : 0.6f;
    }();
    return value;
}

int graph_dispatcher::router2_lookahead() const {
    static const int env_k = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_K");
        if (v == nullptr || v[0] == '\0') {
            return 4;   // was 1. K is a COUNT: targets L+2 .. L+K+1 are all scored.
        }
        // Lead time IS the mechanism: at K=1 the target is ~10 ms out, which is
        // inside the window where the demand path already holds the page, so
        // every candidate skipped as VRAM-resident. K=7 produced the first host
        // landings this rig has ever recorded. Precision decays with distance,
        // which is what the top-M halving and the rising floor are for.
        return std::max(1, std::atoi(v));
    }();
    // Targets past the last MoE layer have no router to score, so K is capped at the layer count.
    return std::max(1, std::min(env_k, pscore_layer_cap_));
}

int graph_dispatcher::router2_dmin() {
    static const int value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_DMIN");
        if (v == nullptr || v[0] == '\0') {
            return 2;
        }
        return std::min(64, std::max(1, std::atoi(v)));
    }();
    return value;
}

bool graph_dispatcher::router2_row_quota() {
    static const bool value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_ROW_QUOTA");
        return v == nullptr || v[0] == '\0' || v[0] != '0';   // default ON; 0 = old vote cap
    }();
    return value;
}

int graph_dispatcher::router2_row_cap() {
    static const int value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_ROW_CAP");
        if (v == nullptr || v[0] == '\0') {
            return 0;   // 0 = each row gets its full top-M
        }
        return std::min<int32_t>(hint_expert_cap(INT32_MAX), std::max(0, std::atoi(v)));
    }();
    return value;
}

size_t graph_dispatcher::router2_total_cap() {
    // 20 per target layer = the worker's WP_EXPERT_CPU_TIER_PREFETCH_MAX (80
    // per decode step) split over the default K=4 layers. 6 rows x top-6 is 36
    // before dedup; rows overlap heavily so ~15-25 survive, i.e. the cap bites
    // only on unusually diverse batches and trims the lowest rows first.
    static const size_t value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_TOTAL_CAP");
        if (v == nullptr || v[0] == '\0') {
            return (size_t) 20;
        }
        const long n = strtol(v, nullptr, 10);
        return n > 0 ? (size_t) n : (size_t) 0;   // 0 = uncapped
    }();
    return value;
}

// WP_PREDICT_ALL_LAYERS=1 (read once, default off): every MoE layer's router snapshot is scored and predicts its
// target, instead of only the first snapshot per decode (the first-wins gate in enqueue_prediction). With it on and
// WP_HINT_QUEUE_DEPTH unset, the predictor queue defaults to depth 8 so the per-layer snapshots are not clobbered by
// the one-slot mailbox. Off = byte-identical behaviour.
static bool predict_all_layers() {
    static const bool on = [] {
        const char * e = std::getenv("WP_PREDICT_ALL_LAYERS");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// WP_PREDICT_ALL_LAYERS stats: per-layer offered counts (incremented under pred_mutex_ in enqueue_prediction) and the
// decode-step counter that paces the stats line. Per-layer vector grows to the highest layer offered (no fixed cap).
static std::vector<uint64_t> s_pred_offered_by_layer;
static uint64_t s_predict_all_steps = 0;

size_t graph_dispatcher::pred_queue_depth() {
    static const size_t value = [] {
        const char * v = std::getenv("WP_HINT_QUEUE_DEPTH");
        if (v == nullptr || v[0] == '\0') {
            return predict_all_layers() ? (size_t) 8 : (size_t) 0;   // default 0 = legacy one-slot mailbox, byte-identical
        }
        const long n = strtol(v, nullptr, 10);
        return n > 0 ? (size_t) n : (size_t) 0;
    }();
    return value;
}

size_t graph_dispatcher::pred_thread_count() {
    static const size_t value = [] {
        const char * v = std::getenv("WP_PREDICT_THREADS");
        if (v == nullptr || v[0] == '\0') {
            return (size_t) 1;
        }
        const long n = strtol(v, nullptr, 10);
        return n > 1 ? std::min<size_t>((size_t) n, (size_t) 16) : (size_t) 1;
    }();
    return value;
}

float graph_dispatcher::router2_conf_step() {
    static const float value = [] {
        const char * v = std::getenv("WP_HINT_ROUTER2_CONF_STEP");
        if (v == nullptr || v[0] == '\0') {
            return 0.05f;
        }
        const float f = strtof(v, nullptr);
        return f > 0.0f ? f : 0.0f;
    }();
    return value;
}

int graph_dispatcher::predict_max_tokens() {
    static const int value = [] {
        const char * v = std::getenv("WP_PREDICT_MAX_TOKENS");
        if (v == nullptr || v[0] == '\0') {
            return 16;
        }
        return std::max(1, std::atoi(v));
    }();
    return value;
}

void graph_dispatcher::register_router_layer(int32_t layer, int32_t n_expert, int32_t n_embd,
                                             const float * w, const float * b) {
    if (n_expert != remote.n_expert() || n_embd != remote.n_embd()) {
        throw std::invalid_argument("router layer dims do not match the dispatcher");
    }
    if (w == nullptr || b == nullptr) {
        throw std::invalid_argument("router layer registered without weights");
    }
    (void) router2_pscore();   // parse + log once at startup
    router_layer & rl = routers_[layer];
    rl.w.assign(w, w + (size_t) n_expert * (size_t) n_embd);
    rl.b.assign(b, b + (size_t) n_expert);
}

void graph_dispatcher::enqueue_prediction(int32_t layer, const std::vector<float> & activations,
                                          int64_t n_tokens) noexcept {
    try {
        // WP_HINT_ROUTER2_MAX_TOKENS (default PREFETCH_HINT_MAX_TOKENS = 16): widest batch the predictor scores.
        // A par3 DFlash verify ubatch is 3 x (1 + n-max 5) = 18 rows, so 16 silently skipped every full step.
        static const int64_t max_tokens = [] {
            const char * v = std::getenv("WP_HINT_ROUTER2_MAX_TOKENS");
            return (v != nullptr && v[0] != '\0') ? (int64_t) std::max(1, std::atoi(v))
                                                  : (int64_t) PREFETCH_HINT_MAX_TOKENS;
        }();
        if (router2_topm() <= 0 || n_tokens <= 0 || n_tokens > max_tokens || routers_.empty()) {
            return;
        }
        bool any_target = false;
        for (int d = 0; d < router2_lookahead(); ++d) {
            if (routers_.find(layer + router2_dmin() + d) != routers_.end()) {
                any_target = true;
                break;
            }
        }
        if (!any_target) {
            return;   // past the last layer, or the oracle was cleared
        }
        if (!pred_thread_started_.exchange(true)) {
            for (size_t i = 0, n = pred_thread_count(); i < n; ++i) {
                pred_threads_.emplace_back([this] { predictor_loop(); });
            }
        }
        const size_t depth = pred_queue_depth();
        {
            std::lock_guard<std::mutex> lock(pred_mutex_);
            ++pred_offered_;
            if (layer >= 0) {
                if ((size_t) layer >= s_pred_offered_by_layer.size()) {
                    s_pred_offered_by_layer.resize((size_t) layer + 1, 0);
                }
                ++s_pred_offered_by_layer[layer];
            }
            // First snapshot this decode is the one with lead. Overwriting it
            // with a later layer (latest-wins) is what made K=7 score middle
            // layers with no lead. Drop the NEW job instead. This gate decides
            // WHAT gets scored (the earliest layer, for maximum lead) and is
            // unchanged by WP_HINT_QUEUE_DEPTH -- the queue only changes
            // whether an ACCEPTED snapshot can survive the predictor still
            // being busy with a previous one.
            // WP_HINT_ROUTER2_EVERY_LAYER=1: score every layer's snapshot
            // instead (layer L -> L+2 at K=1, one layer of lead). Offline on
            // DS4.1 decode (~/ds4-runs/dsv41/pred/score.py) router_{L+2} on
            // h_L at top-6 named 43% of the NVMe misses left after the RAM
            // victim tier, 1.7 reads per miss caught; the one-snapshot
            // horizon above transfers from much further away.
            // WP_PREDICT_ALL_LAYERS=1 implies it (every layer's snapshot is scored, not just the decode's first).
            static const bool every_layer = [] {
                const char * e = std::getenv("WP_HINT_ROUTER2_EVERY_LAYER");
                return predict_all_layers() || (e != nullptr && e[0] == '1');
            }();
            if (pred_snapshot_taken_ && !every_layer) {
                ++pred_dropped_;
                return;
            }
            pred_snapshot_taken_ = true;

            if (depth == 0) {
                // Legacy path: one slot, unconditional overwrite, byte-identical
                // to the mailbox this replaces when the knob is unset. If the
                // predictor has not yet drained a previous decode's snapshot
                // (pred_inbox_.valid still true), this silently replaces it --
                // exactly as before. That silent loss is invisible to
                // pred_dropped_/pred_offered_/pred_scored_, which is the gap
                // WP_HINT_QUEUE_DEPTH exists to close.
                pred_inbox_.layer    = layer;
                pred_inbox_.n_tokens = n_tokens;
                pred_inbox_.activations.assign(activations.begin(), activations.end());
                pred_inbox_.valid    = true;
                pred_inbox_.gen      = pscore_gen_;
                pred_inbox_.tstep    = pscore_tstep_.load(std::memory_order_relaxed);
                pred_inbox_.enq_t    = std::chrono::steady_clock::now();
            } else {
                // Bounded FIFO: never overwrites a queued-but-undrained
                // snapshot. Full is the only way to lose one here, and that
                // loss is counted (pred_queue_overflow_) and distinct from
                // pred_dropped_ (same-decode duplicate suppression above).
                if (pred_queue_.size() >= depth) {
                    ++pred_queue_overflow_;
                    return;
                }
                pred_job job;
                job.layer    = layer;
                job.n_tokens = n_tokens;
                job.activations.assign(activations.begin(), activations.end());
                job.valid    = true;
                job.gen      = pscore_gen_;
                job.tstep    = pscore_tstep_.load(std::memory_order_relaxed);
                job.enq_t    = std::chrono::steady_clock::now();
                pred_queue_.push_back(std::move(job));
                pred_queue_hwm_ = std::max(pred_queue_hwm_, pred_queue_.size());
            }
        }
        pred_cv_.notify_one();
    } catch (...) {
        // Swallow. A dropped snapshot costs one hint, never the decode.
    }
}

// ---------------------------------------------------------------------------
// WP_HINT_TRACE: see graph_dispatcher::trace_layer in the header, and
// tools/wp-expert-worker/hint_trace_read.py for the reader. All integers and
// floats are little-endian (host order on every supported target).
//
//   file   := header record*
//   header := "WPHT1\0\0\0" u32 version(=2) u32 n_expert u32 n_embd u32 trace_k
//             u32 top_n(=16) u32 pid u32 reserved[4]                  (48 bytes)
//                                  (version 2 adds types 6 LENS and 7 ACCEPT)
//   record := u32 type u32 payload_bytes payload
//   type 1 ROUTING: u32 step i32 layer u32 n_rows u32 k u32 phantom_mask u32 flags
//                   i32 ids[n_rows][k]  f32 gate[n_rows][k]
//   type 2 PRED:    u32 step i32 src_layer u32 n_rows u32 n_dist u32 top_n
//                   i32 dist[n_dist]
//                   then for each dist index i, row r (row-major):
//                   u16 ids[top_n] f32 score[top_n] f32 prob[top_n]
//   type 3 FOOTER:  u64 dropped_pred u64 dropped_all
//   type 4 DRAFT:   u32 step u32 n_slots u32 n_embd_h u32 flags
//                   i32 token[n_slots] f32 conf[n_slots] i32 anchor
//                   f32 hidden[n_slots][n_embd_h]          (n_embd_h may be 0)
//                   flags bit0 = hidden present, bit1 = hidden is post-norm LM-head input,
//                   bits 8..15 = draft seq id. One per DSpark draft call (per seq); `step` is
//                   the step of the draft decode (its layer 40-42 ROUTING records share it).
//                   The verify batch that consumes it is the next target decode: step+1.
//   type 5 BATCH:   u32 step u32 n_rows i32 pos0 i32 token[n_rows]
//                   input tokens of every decode call with <= 32 rows (target verify AND
//                   draft decodes), keyed by the same step as ROUTING.
//   type 6 LENS:    u32 step u32 layer u32 n_rows u32 n_embd u32 dtype(0=f32,1=f16,2=bf16)
//                   u32 flags(=0) data[n_rows][n_embd] (dtype-sized elements, row-major).
//                   Hidden-state rows of one layer; row order = ubatch row order (row 0 =
//                   committed token, rows 1.. = drafts [+ phantoms]). dtype from WP_LENS_DTYPE
//                   (f32 default), converted on the caller thread.
//   type 7 ACCEPT:  u32 step u32 seq u32 n_draft u32 n_accepted u32 n_emitted u32 flags
//                   i32 draft[n_draft] i32 emitted[n_emitted]
//                   draft = draft tokens of the verify; emitted = target-sampled tokens
//                   (accepted[] from the server, emitted[i] = sample at verify row i).
//                   flags bit0 = row-drop armed, bit1 = capped by row-drop, bit2 = replay round.
// flags bit0 = decode batch (always set: prefill ubatches are not traced).
// dist[i] = target_layer - src_layer; only targets with a registered router
// are listed. 0xFFFF in ids = padding.
static constexpr uint32_t TRACE_REC_ROUTING = 1;
static constexpr uint32_t TRACE_REC_PRED    = 2;
static constexpr uint32_t TRACE_REC_FOOTER  = 3;
static constexpr uint32_t TRACE_REC_DRAFT   = 4;
static constexpr uint32_t TRACE_REC_BATCH   = 5;
static constexpr uint32_t TRACE_REC_LENS    = 6;
static constexpr uint32_t TRACE_REC_ACCEPT  = 7;
static constexpr uint32_t TRACE_TOP_N       = 16;
static constexpr int64_t  TRACE_MAX_ROWS    = 32;   // above this = prefill, not traced

const char * graph_dispatcher::hint_trace_path() {
    static const char * value = [] {
        const char * v = std::getenv("WP_HINT_TRACE");
        return (v != nullptr && v[0] != '\0') ? v : (const char *) nullptr;
    }();
    return value;
}

void graph_dispatcher::trace_layer(int32_t layer, const std::vector<float> & activations, int64_t n_tokens,
                                   const ggml_tensor * selected_experts, const ggml_tensor * weights,
                                   int64_t n_expert_used) noexcept {
    if (hint_trace_path() == nullptr) {
        return;
    }
    try {
        if (n_tokens <= 0 || n_tokens > TRACE_MAX_ROWS || n_expert_used <= 0 ||
            selected_experts == nullptr || weights == nullptr) {
            return;
        }
        static const size_t queue_cap = [] {
            const char * v = std::getenv("WP_HINT_TRACE_QUEUE");
            const long   n = (v != nullptr && v[0] != '\0') ? strtol(v, nullptr, 10) : 256;
            return n > 0 ? (size_t) n : (size_t) 256;
        }();
        // Cheap pre-check so a stalled writer cannot grow the queue without bound.
        {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            if (trace_queue_.size() >= queue_cap * 16) {
                trace_dropped_all_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        trace_job job;
        job.step   = trace_step_.load(std::memory_order_relaxed);
        job.layer  = layer;
        job.n_rows = (uint32_t) n_tokens;
        job.k      = (uint32_t) n_expert_used;
        job.ids.resize((size_t) (n_tokens * n_expert_used));
        job.gate.resize((size_t) (n_tokens * n_expert_used));
        for (int64_t i = 0; i < n_tokens * n_expert_used; ++i) {
            job.ids[(size_t) i]  = ggml_get_i32_1d(selected_experts, (int) i);
            job.gate[(size_t) i] = ggml_get_f32_1d(weights, (int) i);
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            if (is_phantom_row(t)) {
                job.phantom |= 1u << t;
            }
        }
        if (!trace_thread_started_.exchange(true)) {
            trace_thread_ = std::thread([this] { trace_loop(); });
        }
        {
            std::lock_guard<std::mutex> lock(trace_mutex_);
            if (trace_queue_.size() < queue_cap && !routers_.empty() &&
                activations.size() >= (size_t) n_tokens * (size_t) remote.n_embd()) {
                job.activations.assign(activations.begin(),
                                       activations.begin() + (size_t) n_tokens * (size_t) remote.n_embd());
            } else {
                trace_dropped_pred_.fetch_add(1, std::memory_order_relaxed);
            }
            trace_queue_.push_back(std::move(job));
        }
        trace_cv_.notify_one();
    } catch (...) {
        // Diagnostics only: a lost record must not touch the decode.
    }
}

void graph_dispatcher::trace_batch(const int32_t * tokens, uint32_t n_rows, int32_t pos0) noexcept {
    if (hint_trace_path() == nullptr || tokens == nullptr || n_rows == 0 || n_rows > (uint32_t) TRACE_MAX_ROWS) {
        return;
    }
    try {
        trace_job job;
        job.kind   = TRACE_REC_BATCH;
        job.step   = trace_step_.load(std::memory_order_relaxed);
        job.n_rows = n_rows;
        job.pos0   = pos0;
        job.tokens.assign(tokens, tokens + n_rows);
        trace_push_aux(std::move(job));
    } catch (...) {
    }
}

void graph_dispatcher::trace_draft(uint32_t n_slots, const int32_t * tokens, const float * conf, int32_t anchor,
                                   const float * hidden, uint32_t n_embd_h, uint32_t flags) noexcept {
    if (hint_trace_path() == nullptr || n_slots == 0 || tokens == nullptr || conf == nullptr) {
        return;
    }
    try {
        trace_job job;
        job.kind   = TRACE_REC_DRAFT;
        job.step   = trace_step_.load(std::memory_order_relaxed);
        job.n_rows = n_slots;
        job.anchor = anchor;
        job.flags  = flags;
        job.tokens.assign(tokens, tokens + n_slots);
        job.conf.assign(conf, conf + n_slots);
        if (hidden != nullptr && n_embd_h > 0) {
            job.n_embd_h = n_embd_h;
            job.hidden.assign(hidden, hidden + (size_t) n_slots * n_embd_h);
        }
        trace_push_aux(std::move(job));
    } catch (...) {
    }
}

// WP_LENS_DTYPE: f32 (default) | f16 | bf16. Read once; unknown values fall back to f32.
static uint32_t trace_lens_dtype() {
    static const uint32_t dtype = [] {
        const char * v = std::getenv("WP_LENS_DTYPE");
        if (v == nullptr || v[0] == '\0' || std::strcmp(v, "f32") == 0) {
            return (uint32_t) 0;
        }
        if (std::strcmp(v, "f16") == 0) {
            return (uint32_t) 1;
        }
        if (std::strcmp(v, "bf16") == 0) {
            return (uint32_t) 2;
        }
        std::fprintf(stderr, "WP_LENS_DTYPE: unknown value '%s', using f32\n", v);
        return (uint32_t) 0;
    }();
    return dtype;
}

void graph_dispatcher::trace_lens(uint32_t layer, uint32_t n_rows, uint32_t n_embd, const float * data) noexcept {
    if (hint_trace_path() == nullptr || data == nullptr || n_rows == 0 || n_embd == 0) {
        return;
    }
    try {
        const uint32_t dtype = trace_lens_dtype();
        const size_t   n     = (size_t) n_rows * (size_t) n_embd;
        trace_job job;
        job.kind   = TRACE_REC_LENS;
        job.step   = trace_step_.load(std::memory_order_relaxed);
        job.layer  = (int32_t) layer;
        job.n_rows = n_rows;
        job.n_embd_h = n_embd;
        job.dtype  = dtype;
        job.flags  = 0;
        if (dtype == 1) {
            job.blob.resize(n * sizeof(ggml_fp16_t));
            ggml_fp32_to_fp16_row(data, (ggml_fp16_t *) job.blob.data(), (int64_t) n);
        } else if (dtype == 2) {
            job.blob.resize(n * sizeof(ggml_bf16_t));
            ggml_fp32_to_bf16_row(data, (ggml_bf16_t *) job.blob.data(), (int64_t) n);
        } else {
            job.blob.resize(n * sizeof(float));
            std::memcpy(job.blob.data(), data, n * sizeof(float));
        }
        trace_push_aux(std::move(job));
    } catch (...) {
    }
}

void graph_dispatcher::trace_accept(int32_t seq, uint32_t n_draft, const int32_t * draft, uint32_t n_accepted,
                                    const int32_t * emitted, uint32_t n_emitted, uint32_t flags) noexcept {
    if (hint_trace_path() == nullptr || (n_draft > 0 && draft == nullptr) ||
        (n_emitted > 0 && emitted == nullptr)) {
        return;
    }
    try {
        trace_job job;
        job.kind       = TRACE_REC_ACCEPT;
        job.step       = trace_step_.load(std::memory_order_relaxed);
        job.seq        = seq;
        job.n_rows     = n_draft;
        job.n_accepted = n_accepted;
        job.n_emitted  = n_emitted;
        job.flags      = flags;
        if (n_draft > 0) {
            job.tokens.assign(draft, draft + n_draft);
        }
        if (n_emitted > 0) {
            job.emitted.assign(emitted, emitted + n_emitted);
        }
        trace_push_aux(std::move(job));
    } catch (...) {
    }
}

void graph_dispatcher::trace_push_aux(trace_job && job) {
    if (!trace_thread_started_.exchange(true)) {
        trace_thread_ = std::thread([this] { trace_loop(); });
    }
    {
        std::lock_guard<std::mutex> lock(trace_mutex_);
        if (trace_queue_.size() >= 16 * 256) {
            trace_dropped_all_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        trace_queue_.push_back(std::move(job));
    }
    trace_cv_.notify_one();
}

void graph_dispatcher::trace_loop() {
    FILE * fp = std::fopen(hint_trace_path(), "wb");
    if (fp == nullptr) {
        std::fprintf(stderr, "WP_HINT_TRACE: cannot open %s\n", hint_trace_path());
    } else {
        static char io_buf[1 << 20];
        std::setvbuf(fp, io_buf, _IOFBF, sizeof(io_buf));
    }
    const int32_t n_expert = remote.n_expert();
    const int32_t n_embd   = remote.n_embd();
    int trace_k = std::max(1, std::min(64, (int) remote.n_expert_used()));   // default: one token's experts
    if (const char * v = std::getenv("WP_HINT_TRACE_K"); v != nullptr && v[0] != '\0') {
        trace_k = std::min(64, std::max(1, std::atoi(v)));
    }
    const auto put = [fp](const void * p, size_t n) {
        if (fp != nullptr) {
            std::fwrite(p, 1, n, fp);
        }
    };
    const auto put_u32 = [&put](uint32_t v) { put(&v, sizeof(v)); };
    {
        const char magic[8] = { 'W', 'P', 'H', 'T', '1', 0, 0, 0 };
        put(magic, sizeof(magic));
        put_u32(2);
        put_u32((uint32_t) n_expert);
        put_u32((uint32_t) n_embd);
        put_u32((uint32_t) trace_k);
        put_u32(TRACE_TOP_N);
        put_u32((uint32_t) getpid());
        for (int i = 0; i < 4; ++i) {
            put_u32(0);
        }
    }
    router2_scratch       scratch;
    std::vector<uint16_t> ids;
    std::vector<float>    score, prob;
    for (;;) {
        trace_job job;
        {
            std::unique_lock<std::mutex> lock(trace_mutex_);
            trace_cv_.wait(lock, [this] { return trace_stop_ || !trace_queue_.empty(); });
            if (trace_queue_.empty()) {
                break;   // stop requested and drained
            }
            job = std::move(trace_queue_.front());
            trace_queue_.pop_front();
        }
        try {
            if (job.kind == TRACE_REC_BATCH) {
                put_u32(TRACE_REC_BATCH);
                put_u32((uint32_t) (3 * 4 + job.tokens.size() * 4));
                put_u32(job.step);
                put_u32(job.n_rows);
                put_u32((uint32_t) job.pos0);
                put(job.tokens.data(), job.tokens.size() * sizeof(int32_t));
                continue;
            }
            if (job.kind == TRACE_REC_DRAFT) {
                put_u32(TRACE_REC_DRAFT);
                put_u32((uint32_t) (4 * 4 + job.tokens.size() * 4 + job.conf.size() * 4 + 4 + job.hidden.size() * 4));
                put_u32(job.step);
                put_u32(job.n_rows);
                put_u32(job.n_embd_h);
                put_u32(job.flags);
                put(job.tokens.data(), job.tokens.size() * sizeof(int32_t));
                put(job.conf.data(), job.conf.size() * sizeof(float));
                put(&job.anchor, sizeof(int32_t));
                put(job.hidden.data(), job.hidden.size() * sizeof(float));
                continue;
            }
            if (job.kind == TRACE_REC_LENS) {
                put_u32(TRACE_REC_LENS);
                put_u32((uint32_t) (6 * 4 + job.blob.size()));
                put_u32(job.step);
                put_u32((uint32_t) job.layer);
                put_u32(job.n_rows);
                put_u32(job.n_embd_h);
                put_u32(job.dtype);
                put_u32(job.flags);
                put(job.blob.data(), job.blob.size());
                continue;
            }
            if (job.kind == TRACE_REC_ACCEPT) {
                put_u32(TRACE_REC_ACCEPT);
                put_u32((uint32_t) (6 * 4 + job.tokens.size() * 4 + job.emitted.size() * 4));
                put_u32(job.step);
                put_u32((uint32_t) job.seq);
                put_u32(job.n_rows);
                put_u32(job.n_accepted);
                put_u32(job.n_emitted);
                put_u32(job.flags);
                put(job.tokens.data(), job.tokens.size() * sizeof(int32_t));
                put(job.emitted.data(), job.emitted.size() * sizeof(int32_t));
                continue;
            }
            {
                put_u32(TRACE_REC_ROUTING);
                put_u32((uint32_t) (6 * 4 + job.ids.size() * 4 + job.gate.size() * 4));
                put_u32(job.step);
                put_u32((uint32_t) job.layer);
                put_u32(job.n_rows);
                put_u32(job.k);
                put_u32(job.phantom);
                put_u32(1);
                put(job.ids.data(), job.ids.size() * sizeof(int32_t));
                put(job.gate.data(), job.gate.size() * sizeof(float));
            }
            if (job.activations.empty()) {
                continue;
            }
            std::vector<int32_t> dists;
            for (int d = 1; d <= trace_k; ++d) {
                if (routers_.find(job.layer + d) != routers_.end()) {
                    dists.push_back(d);
                }
            }
            if (dists.empty()) {
                continue;
            }
            const size_t per_row = TRACE_TOP_N;
            const size_t n_cells = dists.size() * (size_t) job.n_rows;
            ids.resize(n_cells * per_row);
            score.resize(n_cells * per_row);
            prob.resize(n_cells * per_row);
            for (size_t i = 0; i < dists.size(); ++i) {
                const router_layer & rl = routers_.find(job.layer + dists[i])->second;
                const size_t         off = i * (size_t) job.n_rows * per_row;
                router2_trace_scores(rl.w.data(), rl.b.data(), job.activations.data(), (int64_t) job.n_rows,
                                     n_expert, n_embd, (int32_t) TRACE_TOP_N, scratch,
                                     ids.data() + off, score.data() + off, prob.data() + off);
            }
            put_u32(TRACE_REC_PRED);
            put_u32((uint32_t) (5 * 4 + dists.size() * 4 + n_cells * per_row * (2 + 4 + 4)));
            put_u32(job.step);
            put_u32((uint32_t) job.layer);
            put_u32(job.n_rows);
            put_u32((uint32_t) dists.size());
            put_u32(TRACE_TOP_N);
            put(dists.data(), dists.size() * sizeof(int32_t));
            for (size_t cell = 0; cell < n_cells; ++cell) {
                put(ids.data() + cell * per_row, per_row * sizeof(uint16_t));
                put(score.data() + cell * per_row, per_row * sizeof(float));
                put(prob.data() + cell * per_row, per_row * sizeof(float));
            }
        } catch (...) {
            // Lose the record, keep tracing.
        }
    }
    const uint64_t footer[2] = { trace_dropped_pred_.load(), trace_dropped_all_.load() };
    put_u32(TRACE_REC_FOOTER);
    put_u32(sizeof(footer));
    put(footer, sizeof(footer));
    if (fp != nullptr) {
        std::fclose(fp);
    }
}

static int local_predict_prefetch_level();

// Predictor timing (debug stats). File-scope, so shared by all dispatchers in
// the process. Queue latency = pop time - enqueue time; score time = wall time
// of the scoring try-block (including its catch). Printed in the
// "expert dispatch predictor: offered=" stats line.
static std::atomic<uint64_t> s_pq_sum_ns{0}, s_pq_max_ns{0}, s_pq_n{0};
static std::atomic<uint64_t> s_ps_sum_ns{0}, s_ps_max_ns{0}, s_ps_n{0};

static void pred_timing_add(std::atomic<uint64_t> & sum, std::atomic<uint64_t> & mx,
                            std::atomic<uint64_t> & n, uint64_t ns) {
    sum.fetch_add(ns, std::memory_order_relaxed);
    n.fetch_add(1, std::memory_order_relaxed);
    uint64_t cur = mx.load(std::memory_order_relaxed);
    while (ns > cur && !mx.compare_exchange_weak(cur, ns, std::memory_order_relaxed)) {
    }
}

static double pred_timing_avg_us(const std::atomic<uint64_t> & sum, const std::atomic<uint64_t> & n) {
    const uint64_t c = n.load(std::memory_order_relaxed);
    return c == 0 ? 0.0 : (double) sum.load(std::memory_order_relaxed) / 1000.0 / (double) c;
}

static double pred_timing_max_us(const std::atomic<uint64_t> & mx) {
    return (double) mx.load(std::memory_order_relaxed) / 1000.0;
}

// Destructor records scoring time, so it also fires on the `continue` paths.
struct pred_score_timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~pred_score_timer() {
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        pred_timing_add(s_ps_sum_ns, s_ps_max_ns, s_ps_n, (uint64_t) ns);
    }
};

void graph_dispatcher::predictor_loop() {
    // Reused across every job this thread ever scores (single-threaded
    // consumer, so no locking needed): see router2_scratch on why this
    // matters once WP_HINT_QUEUE_DEPTH lets more than one snapshot per
    // decode reach the K-deep GEMV loop below.
    router2_scratch scratch;
    for (;;) {
        pred_job job;
        {
            std::unique_lock<std::mutex> lock(pred_mutex_);
            pred_cv_.wait(lock, [this] {
                return pred_stop_ || pred_inbox_.valid || !pred_queue_.empty();
            });
            if (pred_stop_) {
                return;
            }
            if (!pred_queue_.empty()) {
                // Queue is FIFO, so a queued job with the same source layer is NEWER than the one at the
                // front. With several threads, skip the older one (stale) and score the newest of its kind.
                // Single thread: never skips, byte-identical to the original pop.
                const bool multi = pred_thread_count() > 1;
                bool have = false;
                while (!pred_queue_.empty() && !have) {
                    pred_job cand = std::move(pred_queue_.front());
                    pred_queue_.pop_front();
                    if (multi && std::any_of(pred_queue_.begin(), pred_queue_.end(),
                                             [&cand](const pred_job & q) { return q.layer == cand.layer; })) {
                        pred_stale_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    job  = std::move(cand);
                    have = true;
                }
            } else {
                job = std::move(pred_inbox_);
                pred_inbox_.valid = false;
            }
            ++pred_scored_;
        }
        pred_timing_add(s_pq_sum_ns, s_pq_max_ns, s_pq_n,
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - job.enq_t).count());
        pred_score_timer score_timer;
        try {
            if (router2_pscore() != nullptr) {
                pscore_process_job(job, scratch);
                continue;
            }
            const int32_t n_expert = remote.n_expert();
            const int32_t n_embd   = remote.n_embd();
            const int     K        = router2_lookahead();
            const int     base_m   = router2_topm();
            // DECAYING HORIZON, same policy as the whole-expert pager's
            // submit_xlayer_prefetch: the nearest target gets the full top-M at
            // the base floor, and each layer further out gets HALF the width and
            // a HIGHER floor. Prediction quality falls with distance, so a fixed
            // (M, conf) at depth 3 spends real bandwidth on noise -- and on this
            // rig speculative bytes compete with demand reads for the same queue.
            for (int d = 0; d < K; ++d) {
                const int32_t dist   = router2_dmin() + d;   // default 2: L+2 .. L+K+1
                const int32_t target = job.layer + dist;
                const auto    it     = routers_.find(target);
                if (it == routers_.end()) {
                    continue;
                }
                // *** M IS NEVER LESS THAN n_expert_used. ***
                // This used to halve top-M with depth (base_m >> d), ported from
                // the whole-expert pager's submit_xlayer_prefetch. That is wrong
                // here and it is not a tuning knob, it is a defect: a layer routes
                // to n_expert_used experts, so prefetching FEWER than that leaves
                // the layer paging in anyway. The read is spent and the stall
                // still happens. Partial coverage of a layer is worth nothing --
                // coverage is all-or-nothing per layer.
                // At K=36 the old rule emitted 6,3,1,1,1... i.e. one expert against
                // a layer needing six, which cannot prevent a single page-in.
                // WP_HINT_ROUTER2_DEPTH_DECAY=1 restores the old behaviour for A/B.
                const int32_t m = std::min<int32_t>(hint_expert_cap(n_expert),
                                                    router2_topm_for_d(dist, s_depth_decay ? std::max(1, base_m >> d) : base_m));
                // Clamp at 1.0 -- the bound of a PROBABILITY -- not at an
                // arbitrary 0.99. The whole-expert pager hardcodes 0.99 here
                // (wp-pager.cpp:838 and :960) and that ceiling silently
                // overrides an explicit setting: ask for a 0.995 floor and you
                // get 0.99 with nothing reporting the difference. A floor that
                // reaches 1.0 at depth d means "emit nothing that far out",
                // which is a legitimate answer and needs no magic number.
                const float   conf =
                    std::min(1.0f, router2_conf_min() + (float) d * router2_conf_step());
                const router_layer & rl = it->second;
                std::vector<int32_t>              experts;
                std::vector<std::vector<int32_t>> tiers;
                if (router2_row_quota()) {
                    // Per-row quotas, deduped across rows, row 0 first. The
                    // vote-ranked path below cut the union to 16 by votes,
                    // which starves the later draft rows (coverage row0 22% ->
                    // row5 10%).
                    tiers = router2_row_tiers(
                        rl.w.data(), rl.b.data(), job.activations.data(), job.n_tokens,
                        n_expert, n_embd, m, std::min<int32_t>(hint_expert_cap(n_expert), router2_row_cap()), conf,
                        router2_margin_for_d(dist), router2_margin_late_for_d(dist),
                        router2_total_cap(), scratch);
                    for (const std::vector<int32_t> & tier : tiers) {
                        experts.insert(experts.end(), tier.begin(), tier.end());
                    }
                    std::sort(experts.begin(), experts.end());
                } else {
                    experts = router2_top_experts(
                        rl.w.data(), rl.b.data(), job.activations.data(), job.n_tokens,
                        n_expert, n_embd, m, conf, scratch);
                }
                if (experts.empty()) {
                    continue;   // the gate rejected the whole layer: correct, not a failure
                }
                if (local_predict_prefetch_level() == 2) {
                    // Direct mode: prefetch from this predictor thread, not the graph thread. Relies on
                    // prefetch_experts() taking the provider's mutex (serializes it with prepare()).
                    try {
                        if (auto * p = pipe_local_experts::get_provider(); p != nullptr && p->has_layer(target)) {
                            p->prefetch_experts(target, experts);
                        }
                    } catch (...) {
                        // one lost prefetch is one lost hint
                    }
                    continue;   // not stored in pred_ready_: the graph-thread consumer does nothing for it
                }
                {
                    // A set for this target from a NEWER (gen, source layer) wins. Single-thread FIFO makes this
                    // always true, so it is the old unconditional overwrite there.
                    std::lock_guard<std::mutex> lock(pred_mutex_);
                    pred_result & slot = pred_ready_[target];
                    if (slot.src < 0 || job.gen > slot.gen || (job.gen == slot.gen && job.layer >= slot.src)) {
                        slot = pred_result{ (uint32_t) job.n_tokens, std::move(experts), std::move(tiers),
                                            job.gen, job.layer };
                    }
                }
            }
        } catch (...) {
            // Swallow and keep serving; one lost prediction is one lost hint.
        }
    }
}

// ---- PSCORE age factor ------------------------------------------------------
// Step definition (matches fitpscore2.py: si = index among steps that have target
// ROUTING records): one step = one target decode/verify pass of <= 32 rows. Wide
// (prefill) ubatches and layers >= n_target (the DSpark draft model's NextN
// layers 40-42) never advance it.
// Target layer count for PSCORE: the MoE layers before the draft/NextN tail, bounded by the table this dispatcher
// allocated. A host value above the allocated cap is clamped and logged once (never a silent drop).
int32_t graph_dispatcher::pscore_n_target() const noexcept {
    const int32_t want = remote.last_no_defer_layer() + 1;
    if (want > pscore_layer_cap_) {
        static std::atomic<bool> warned{ false };
        if (!warned.exchange(true)) {
            std::fprintf(stderr, "PSCORE: %d target layers exceed the table (%d); clamped\n", want, pscore_layer_cap_);
        }
    }
    return std::min<int32_t>(want, pscore_layer_cap_);
}

void graph_dispatcher::pscore_note_step(int32_t layer, int64_t n_tokens) noexcept {
    if (pscore_routed_ == nullptr || router2_pscore() == nullptr || layer < 0) {
        return;
    }
    const int32_t n_target = pscore_n_target();
    if (layer >= n_target) {
        return;   // draft / NextN layer
    }
    if (n_tokens <= 0) {
        return;
    }
    if (n_tokens > TRACE_MAX_ROWS) {
        // Prefill: forget decode history ("never routed since the last prefill").
        if (layer <= pscore_prefill_layer_) {
            const size_t n = (size_t) pscore_layer_cap_ * (size_t) remote.n_expert();
            for (size_t i = 0; i < n; ++i) {
                pscore_routed_[i].store(0, std::memory_order_relaxed);
            }
        }
        pscore_prefill_layer_ = layer;
        return;
    }
    if (layer <= pscore_prev_layer_ || pscore_tstep_.load(std::memory_order_relaxed) == 0) {
        pscore_tstep_.fetch_add(1, std::memory_order_relaxed);   // first target layer of a new pass
    }
    pscore_prev_layer_ = layer;
}

// Record that layer's router picked these experts in the current target step.
// Called after enqueue_prediction for the same layer, and the (cur, prev) pair
// lets pscore_age ignore a same-step write that lands before a late evaluation.
void graph_dispatcher::pscore_note_routing(int32_t layer, const ggml_tensor * selected_experts, int64_t n_tokens,
                                           int64_t n_expert_used) noexcept {
    if (pscore_routed_ == nullptr || router2_pscore() == nullptr || selected_experts == nullptr ||
        n_tokens <= 0 || n_tokens > TRACE_MAX_ROWS || n_expert_used <= 0) {
        return;
    }
    const int32_t n_target = pscore_n_target();
    const uint32_t step    = pscore_tstep_.load(std::memory_order_relaxed);
    if (layer < 0 || layer >= n_target || step == 0) {
        return;
    }
    const int32_t n_expert = remote.n_expert();
    for (int64_t t = 0; t < n_tokens; ++t) {
        if (is_phantom_row(t)) {
            continue;   // the fit's act_all skips phantom rows too
        }
        for (int64_t k = 0; k < n_expert_used; ++k) {
            const int32_t e = ggml_get_i32_1d(selected_experts, (int) (t * n_expert_used + k));
            if (e < 0 || e >= n_expert) {
                continue;
            }
            std::atomic<uint64_t> & slot = pscore_routed_[(size_t) layer * (size_t) n_expert + (size_t) e];
            const uint64_t          v    = slot.load(std::memory_order_relaxed);
            if ((uint32_t) (v >> 32) == step) {
                continue;   // already stamped this step (single writer)
            }
            slot.store(((uint64_t) step << 32) | (v >> 32), std::memory_order_relaxed);
        }
    }
}

// Age as of target step `tstep`: last routing STRICTLY before that step. 99 =
// never, otherwise capped at 98.
uint32_t graph_dispatcher::pscore_age(int32_t layer, int32_t expert, uint32_t tstep) const noexcept {
    if (pscore_routed_ == nullptr || layer < 0 || layer >= pscore_layer_cap_ || expert < 0 ||
        expert >= remote.n_expert()) {
        return 99;
    }
    const uint64_t v   = pscore_routed_[(size_t) layer * (size_t) remote.n_expert() + (size_t) expert]
                             .load(std::memory_order_relaxed);
    uint32_t       cur = (uint32_t) (v >> 32);
    if (cur >= tstep) {
        cur = (uint32_t) v;   // routed at/after the evaluated step: fall back to the earlier one
        if (cur >= tstep) {
            return 99;        // cannot happen unless history was reset; treat as unknown
        }
    }
    return cur == 0 ? 99u : std::min<uint32_t>(tstep - cur, 98u);
}

// PSCORE admission for one source layer's snapshot. Cells are (d, row) with
// target = src + d, d = 2..K+1. Scores/probs come from router2_trace_scores --
// the exact function WP_HINT_TRACE records -- so the features match the ones the
// weights were fitted on. Top-7 is requested: ranks 0..5 are candidates, rank 6
// gives s6 for margin/gap.
void graph_dispatcher::pscore_process_job(const pred_job & job, router2_scratch & scratch) {
    static constexpr int TOP_N = 7;
    const pscore_model & model  = *router2_pscore();
    const int32_t n_expert = remote.n_expert();
    const int32_t n_embd   = remote.n_embd();
    if (n_expert < TOP_N || job.n_tokens <= 0 || job.n_tokens > TRACE_MAX_ROWS) {
        return;   // same coverage as the tracer (decode/verify batches only)
    }
    const uint64_t gen   = job.gen + 1;   // stamp 0 = never written
    const int      K     = router2_lookahead();
    const float    pmin  = router2_pmin();
    const size_t   slab  = (size_t) job.n_tokens * (size_t) TOP_N;   // one distance's [rows][TOP_N] block
    // Phase 1, lock-free: router scores for every lookahead distance into this thread's scratch. This is the
    // expensive part (K x rows x n_expert x n_embd), so it runs concurrently across predictor threads.
    scratch.trace_ids.resize((size_t) K * slab);
    scratch.trace_score.resize((size_t) K * slab);
    scratch.trace_prob.resize((size_t) K * slab);
    for (int dd = 0; dd < K; ++dd) {
        const int32_t d  = 2 + dd;
        const auto    it = routers_.find(job.layer + d);
        if (it == routers_.end() || d >= 64) {
            continue;
        }
        const router_layer & rl = it->second;
        router2_trace_scores(rl.w.data(), rl.b.data(), job.activations.data(), job.n_tokens, n_expert, n_embd,
                             TOP_N, scratch, scratch.trace_ids.data() + (size_t) dd * slab,
                             scratch.trace_score.data() + (size_t) dd * slab,
                             scratch.trace_prob.data() + (size_t) dd * slab);
    }
    // Phase 2: page aggregation and admission touch state shared by all predictor threads (pscore_pages_,
    // job seq, touched list), so they run under pscore_mutex_. Cheap next to phase 1.
    std::lock_guard<std::mutex> plock(pscore_mutex_);
    if (pscore_pages_.empty()) {
        for (const auto & kv : routers_) {
            pscore_n_layer_ = std::max(pscore_n_layer_, kv.first + 1);
        }
        pscore_pages_.resize((size_t) pscore_n_layer_ * (size_t) n_expert);
    }
    const uint64_t job_seq = ++pscore_job_seq_;
    std::vector<int32_t> & touched = scratch.trace_touched;
    touched.clear();
    for (int dd = 0; dd < K; ++dd) {
        const int32_t d      = 2 + dd;
        const int32_t target = job.layer + d;
        if (routers_.find(target) == routers_.end() || d >= 64) {
            continue;
        }
        const uint16_t * ids   = scratch.trace_ids.data() + (size_t) dd * slab;
        const float *    score = scratch.trace_score.data() + (size_t) dd * slab;
        const float *    prob  = scratch.trace_prob.data() + (size_t) dd * slab;
        for (int64_t r = 0; r < job.n_tokens; ++r) {
            const float * sc  = score + r * TOP_N;
            const float   s6  = sc[6];
            const float   gap = sc[0] - s6;
            for (int k = 0; k < 6; ++k) {
                const int32_t e = ids[r * TOP_N + k];
                pscore_page & pg = pscore_pages_[(size_t) target * (size_t) n_expert + (size_t) e];
                const float   margin = sc[k] - s6;
                const float   p      = prob[r * TOP_N + k];
                if (pg.stamp != gen) {
                    pg.stamp  = gen;
                    pg.d_mask = 0;
                    pg.min_d  = (int16_t) d;
                    pg.rank   = (int16_t) k;
                    pg.row    = (int16_t) std::min<int64_t>(r, 5);
                    pg.margin = margin;
                    pg.prob   = p;
                    pg.gap    = gap;
                } else {
                    pg.min_d  = std::min<int16_t>(pg.min_d, (int16_t) d);
                    pg.rank   = std::min<int16_t>(pg.rank, (int16_t) k);
                    pg.row    = std::min<int16_t>(pg.row, (int16_t) std::min<int64_t>(r, 5));
                    pg.margin = std::max(pg.margin, margin);
                    pg.prob   = std::max(pg.prob, p);
                    pg.gap    = std::max(pg.gap, gap);
                }
                pg.d_mask |= (uint64_t) 1 << d;
                if (pg.eval_stamp != job_seq && pg.hinted_stamp != gen) {
                    pg.eval_stamp = job_seq;
                    touched.push_back(target * n_expert + e);
                }
            }
        }
    }
    // All cells of this source layer are in: evaluate each touched, not-yet-hinted page once.
    // Admission d = target - src of this job (each page is hit by exactly one d per source layer).
    std::lock_guard<std::mutex> lock(pred_mutex_);
    for (const int32_t idx : touched) {
        pscore_page & pg = pscore_pages_[(size_t) idx];
        pscore_evaluated_.fetch_add(1, std::memory_order_relaxed);
        pscore_features f;
        f.v[PSF_MIN_D]  = (float) pg.min_d;
        f.v[PSF_RANK]   = (float) std::min<int16_t>(pg.rank, 5);
        f.v[PSF_MARGIN] = pg.margin;
        f.v[PSF_PROB]   = pg.prob;
        f.v[PSF_N_DIST] = (float) __builtin_popcountll(pg.d_mask);
        f.v[PSF_LAYER]  = (float) (idx / n_expert);
        f.v[PSF_GAP]    = pg.gap;
        f.v[PSF_ROW]    = (float) std::min<int16_t>(pg.row, 5);
        f.v[PSF_AGE]    = (float) pscore_age(idx / n_expert, idx % n_expert, job.tstep);
        const double P = pscore_eval(model, f);
        if (P < (double) pmin) {
            continue;
        }
        pg.hinted_stamp = gen;
        pscore_admitted_d_[idx / n_expert - job.layer].fetch_add(1, std::memory_order_relaxed);
        pscore_admitted_dec_[std::min(9, (int) (P * 10.0))].fetch_add(1, std::memory_order_relaxed);
        pred_result & res = pred_ready_[idx / n_expert];
        res.n_tokens      = (uint32_t) job.n_tokens;
        res.experts.insert(std::upper_bound(res.experts.begin(), res.experts.end(), idx % n_expert),
                           idx % n_expert);   // ascending, merged with earlier unflushed admissions
    }
}

// WP_LOCAL_PREDICT_PREFETCH=1: router predictions go to the LOCAL expert provider (local_predict_prefetch)
// instead of the remote workers; flush_predicted_hints() then leaves pred_ready_ untouched. Default off.
// WP_LOCAL_PREDICT_PREFETCH=2: direct mode -- predictor_loop() calls the local provider's prefetch_experts()
// itself and does not store into pred_ready_. Level 2 implies level 1 for flush_predicted_hints().
// Unset/invalid -> 0. Read once.
static int local_predict_prefetch_level() {
    static const int level = [] {
        const char * e = std::getenv("WP_LOCAL_PREDICT_PREFETCH");
        if (e != nullptr && std::strcmp(e, "1") == 0) { return 1; }
        if (e != nullptr && std::strcmp(e, "2") == 0) { return 2; }
        return 0;
    }();
    return level;
}
static bool local_predict_prefetch_on() {
    return local_predict_prefetch_level() >= 1;
}
// Counters for local_predict_prefetch(): calls to prefetch_experts() and total experts it reported submitted.
static std::atomic<uint64_t> s_local_predict_calls{ 0 };
static std::atomic<uint64_t> s_local_predict_submitted{ 0 };

void graph_dispatcher::flush_predicted_hints() noexcept {
    if (local_predict_prefetch_on()) {
        return;   // predictions stay in pred_ready_ for local_predict_prefetch()
    }
    // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration.
    // Recursive because this is called from INSIDE compute()/compute_issue()
    // (same thread, already holding io_mutex_) as well as, in principle,
    // standalone -- a plain mutex would self-deadlock on the nested case.
    std::lock_guard<std::recursive_mutex> io_lock(io_mutex_);
    try {
        std::map<int32_t, pred_result> ready;
        {
            std::lock_guard<std::mutex> lock(pred_mutex_);
            if (pred_ready_.empty()) {
                return;
            }
            ready.swap(pred_ready_);
        }
        // Cap so reuse (32) + router2 fits the 64-deep worker queue. Default 16
        // PAGES PER DECODE, not per flush. 0 = uncapped. Soonest layer first,
        // all-or-nothing per layer (row-quota mode: per tier, row 0 first).
        static const size_t page_budget = [] {
            const char * e = std::getenv("WP_HINT_ROUTER2_PAGES");
            if (e == nullptr || e[0] == '\0') {
                // Row-quota hints are ~20/layer x K layers: a 16-page budget
                // would pass one layer and stop. Default to the worker's
                // WP_EXPERT_CPU_TIER_PREFETCH_MAX; the old 16 stays the
                // default for the vote-ranked mode.
                return router2_row_quota() ? (size_t) 80 : (size_t) 16;
            }
            const long v = strtol(e, nullptr, 10);
            return v > 0 ? (size_t) v : (size_t) 0;
        }();
        for (auto & entry : ready) {
            const std::vector<int32_t> & experts = entry.second.experts;
            if (experts.empty()) {
                continue;
            }
            const bool pscore = router2_pscore() != nullptr;   // admission is the cap
            if (!pscore && page_budget != 0 &&
                router2_pages_this_decode_ + experts.size() > page_budget) {
                break;
            }
            std::vector<int32_t> & previous = last_pred_hint_[entry.first];
            if (!pscore && previous == experts) {
                continue;
            }
            if (!entry.second.tiers.empty()) {
                // Row-quota mode: one frame per tier, row 0 first, so the
                // worker's per-step cap (which keeps arrival order) truncates
                // the later rows. The wire is strictly ascending and cannot
                // carry a priority order inside one frame.
                std::vector<int32_t> sent_union;
                bool                 out_of_budget = false;
                for (const std::vector<int32_t> & tier : entry.second.tiers) {
                    if (page_budget != 0 &&
                        router2_pages_this_decode_ + tier.size() > page_budget) {
                        out_of_budget = true;
                        break;
                    }
                    if (remote.send_prefetch_hints(entry.first, tier, PIPE_HINT_PREDICTED,
                                                   entry.second.n_tokens) == 0) {
                        out_of_budget = true;   // declined/failed: stop for this flush too
                        break;
                    }
                    router2_pages_this_decode_ += tier.size();
                    sent_union.insert(sent_union.end(), tier.begin(), tier.end());
                }
                if (!sent_union.empty()) {
                    std::sort(sent_union.begin(), sent_union.end());
                    previous = std::move(sent_union);
                }
                if (out_of_budget) {
                    break;
                }
                continue;
            }
            const size_t n = remote.send_prefetch_hints(entry.first, experts,
                                                        PIPE_HINT_PREDICTED,
                                                        entry.second.n_tokens);
            if (n == 0) {
                break;
            }
            previous = experts;
            router2_pages_this_decode_ += experts.size();
        }
    } catch (...) {
        // Swallow. A broken socket surfaces on the next real dispatch.
    }
}

void graph_dispatcher::prefetch_layer_ahead(int32_t layer, uint32_t n_tokens) noexcept {
    // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration.
    std::lock_guard<std::recursive_mutex> io_lock(io_mutex_);
    try {
        static const bool enabled = [] {
            const char * v = std::getenv("WP_PREFILL_LAYER_AHEAD");
            return v != nullptr && v[0] == '1';
        }();
        static const uint32_t width = [] {
            const char * e = std::getenv("WP_PREFILL_LAYER_AHEAD_WIDTH");
            const long   v = (e != nullptr && e[0] != '\0') ? strtol(e, nullptr, 10) : 8;
            return v > 0 ? (uint32_t) v : 8u;
        }();
        if (!enabled || n_tokens <= width) {
            return;
        }
        int32_t nxt = -1;
        for (const worker_info & worker : remote.workers()) {
            const auto it = std::upper_bound(
                worker.layers.begin(), worker.layers.end(), layer);
            if (it != worker.layers.end() && (nxt < 0 || *it < nxt)) {
                nxt = *it;
            }
        }
        if (nxt < 0) {
            return;
        }
        const int32_t n_expert = remote.n_expert();
        if (n_expert <= 0) {
            return;
        }
        // One frame of the full expert set; send_prefetch_hints partitions by
        // worker. Protocol allows more than hint_expert_cap() (that
        // cap is generation-side for decode). A whole-slice frame is how the
        // worker tells this apart from a decode CERTAIN hint and keeps it off
        // the 64-deep spec queue.
        std::vector<int32_t> experts((size_t) n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            experts[(size_t) e] = e;
        }
        (void) remote.send_prefetch_hints(nxt, experts, PIPE_HINT_CERTAIN, n_tokens);
    } catch (...) {
    }
}

size_t graph_dispatcher::prefetch_ngram_for_tokens(const int32_t * tokens, size_t n_tokens) noexcept {
    // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration.
    std::lock_guard<std::recursive_mutex> io_lock(io_mutex_);
    if (ngram_table_ == nullptr || tokens == nullptr || n_tokens == 0 ||
        n_tokens > PREFETCH_HINT_MAX_TOKENS) {
        return 0;
    }
    size_t sent = 0;
    try {
        for (int32_t layer = 0; layer < ngram_table_->n_layers(); ++layer) {
            std::vector<int32_t> experts =
                ngram_table_->top_experts(tokens, n_tokens, layer, ngram_top_m_);
            if (experts.empty()) {
                continue;
            }
            std::vector<int32_t> & previous = last_ngram_hint_[layer];
            if (previous == experts) {
                continue;
            }
            previous = experts;
            sent += remote.send_prefetch_hints(layer, experts, PIPE_HINT_PREDICTED,
                                               (uint32_t) n_tokens);
        }
    } catch (...) {
    }
    return sent;
}

// WP_ML8_PROBE=path: one record per listed layer of the expert input, the
// selected expert ids, and the routing weights. Read-only. Unset does nothing.
// WP_ML8_PROBE_LAYERS=l0,l1,... selects the layers; unset or empty = every layer.
// WP_ML8_PROBE_TOKENS=32 (default) keeps the file to the rows the offline ml8-3 check actually scores.
static void ml8_probe_maybe_dump(int32_t layer, const std::vector<float> & activations,
                                  const ggml_tensor * selected_experts, const ggml_tensor * weights,
                                  int64_t n_tokens, int64_t n_embd, int64_t n_expert_used) {
    static const char * const path = [] {
        const char * p = std::getenv("WP_ML8_PROBE");
        return (p != nullptr && p[0] != '\0') ? p : nullptr;
    }();
    if (path == nullptr || selected_experts == nullptr || weights == nullptr || n_tokens <= 0) {
        return;
    }
    static const int max_tokens = [] {
        const char * p = std::getenv("WP_ML8_PROBE_TOKENS");
        const int n = (p != nullptr && p[0] != '\0') ? std::atoi(p) : 32;
        return n > 0 ? n : 32;
    }();
    static const std::set<int32_t> layers = [] {
        std::set<int32_t> out;
        const char * p = std::getenv("WP_ML8_PROBE_LAYERS");
        const std::string spec = (p != nullptr && p[0] != '\0') ? p : "";
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                out.insert(std::atoi(item.c_str()));
            }
        }
        return out;
    }();
    if (!layers.empty() && !layers.count(layer)) {
        return;
    }
    static FILE * fp = nullptr;
    if (fp == nullptr) {
        fp = std::fopen(path, "wb");
        if (fp == nullptr) {
            return;
        }
    }
    const int32_t rows = (int32_t) std::min<int64_t>(n_tokens, max_tokens);
    const uint32_t magic = 0x33384c4d; // 'ML83'
    const int32_t header[4] = { layer, rows, (int32_t) n_embd, (int32_t) n_expert_used };
    std::fwrite(&magic, sizeof(magic), 1, fp);
    std::fwrite(header, sizeof(header), 1, fp);
    std::fwrite(activations.data(), sizeof(float), (size_t) rows * (size_t) n_embd, fp);
    for (int32_t t = 0; t < rows; ++t) {
        for (int32_t s = 0; s < (int32_t) n_expert_used; ++s) {
            const int index = t * (int) n_expert_used + s;
            const int32_t expert = ggml_get_i32_1d(selected_experts, index);
            const float weight = ggml_get_f32_1d(weights, index);
            std::fwrite(&expert, sizeof(expert), 1, fp);
            std::fwrite(&weight, sizeof(weight), 1, fp);
        }
    }
    std::fflush(fp);
}

void graph_dispatcher::capture_routing(const char * prefix, int32_t layer,
                                       const std::vector<float> & activations,
                                       const ggml_tensor * selected_experts,
                                       int64_t n_tokens, int64_t n_expert_used) noexcept {
    try {
        if (n_tokens <= 0 || n_tokens > predict_max_tokens()) {
            return;
        }
        if (capture_file_ == nullptr) {
            const std::string path =
                std::string(prefix) + "." + std::to_string((long) getpid()) + ".bin";
            capture_file_ = std::fopen(path.c_str(), "ab");
            if (capture_file_ == nullptr) {
                return;
            }
        }
        // WP_PREDICT_CAPTURE_IDS=1: routing ids only (record n_embd = 0, no activations) for long cache traces.
        static const bool ids_only = [] {
            const char * e = std::getenv("WP_PREDICT_CAPTURE_IDS");
            return e != nullptr && e[0] == '1';
        }();
        const int32_t n_embd = ids_only ? 0 : remote.n_embd();
        // Record: magic 'WPC1', layer, n_tokens, n_embd, n_expert_used,
        // f32 h[n_tokens * n_embd], i32 sel[n_tokens * n_expert_used].
        const uint32_t magic  = 0x31435057;
        const int32_t  header[4] = { layer, (int32_t) n_tokens, n_embd, (int32_t) n_expert_used };
        std::fwrite(&magic, sizeof(magic), 1, capture_file_);
        std::fwrite(header, sizeof(header), 1, capture_file_);
        std::fwrite(activations.data(), sizeof(float),
                    (size_t) n_tokens * (size_t) n_embd, capture_file_);
        for (int64_t i = 0; i < n_tokens * n_expert_used; ++i) {
            const int32_t expert = ggml_get_i32_1d(selected_experts, (int) i);
            std::fwrite(&expert, sizeof(expert), 1, capture_file_);
        }
    } catch (...) {
        // Capture is diagnostics; losing a record must not touch the decode.
    }
}

void graph_dispatcher::note_batch_tokens(const int32_t * tokens, size_t n_tokens) noexcept {
    try {
        if (tokens == nullptr || n_tokens == 0) {
            phantom_rows_.clear();
            return;
        }
        phantom_rows_.clear();
        if (const_shape_enabled() && phantom_token_ >= 0) {
            for (size_t i = 0; i < n_tokens; ++i) {
                if (tokens[i] == phantom_token_) {
                    phantom_rows_.assign(n_tokens, 0);
                    for (size_t j = i; j < n_tokens; ++j) {
                        phantom_rows_[j] = tokens[j] == phantom_token_;
                    }
                    break;
                }
            }
        }
        if (capture_file_ == nullptr) {
            const char * prefix = std::getenv("WP_PREDICT_CAPTURE");
            if (prefix == nullptr || prefix[0] == '\0') {
                return;
            }
            const std::string path = std::string(prefix) + "." +
                std::to_string((long) getpid()) + ".bin";
            capture_file_ = std::fopen(path.c_str(), "ab");
            if (capture_file_ == nullptr) {
                return;
            }
        }
        const uint32_t marker = 0x31425457u;
        const uint32_t count = (uint32_t) n_tokens;
        std::fwrite(&marker, sizeof(marker), 1, capture_file_);
        std::fwrite(&count, sizeof(count), 1, capture_file_);
        std::fwrite(tokens, sizeof(int32_t), n_tokens, capture_file_);
        std::fflush(capture_file_);
    } catch (...) {
    }
}

bool graph_dispatcher::is_phantom_row(int64_t token) const noexcept {
    return token >= 0 && (size_t) token < phantom_rows_.size() && phantom_rows_[(size_t) token] != 0;
}

void graph_dispatcher::zero_phantom_rows(std::vector<float> & result, int64_t n_tokens, int64_t n_embd,
                                         int64_t token_offset) const noexcept {
    for (int64_t token = 0; token < n_tokens; ++token) {
        if (is_phantom_row(token + token_offset)) {
            std::fill(result.begin() + token*n_embd, result.begin() + (token + 1)*n_embd, 0.0f);
        }
    }
}

void graph_dispatcher::latch_failure(const char * message) noexcept {
    try {
        std::lock_guard<std::mutex> lock(failure_mutex_);
        if (failed_.load(std::memory_order_relaxed)) {
            return;
        }
        failure_message_ = message;
        failed_.store(true, std::memory_order_release);
    } catch (...) {
        failed_.store(true, std::memory_order_release);
    }
}

bool graph_dispatcher::failed() const noexcept {
    return failed_.load(std::memory_order_acquire);
}

std::string graph_dispatcher::failure_message() const {
    std::lock_guard<std::mutex> lock(failure_mutex_);
    return failure_message_;
}

void graph_dispatcher::begin_decode() noexcept {
    // Hold the dispatcher lock across the whole llama_decode() call. A draft
    // context can borrow this dispatcher, so per-callback locking still allows
    // it to issue while the target's chunk handles are open.
    io_mutex_.lock();
    decode_scope_open_ = true;
    phantom_rows_.clear();
    router2_pages_this_decode_ = 0;
    pred_snapshot_taken_       = false;
    // WP_PREDICT_ALL_LAYERS stats, every 200 decode steps (cumulative counts since process start). One line:
    // offered per layer (layers that were offered a snapshot), prepared-expert coverage by consumed predictions,
    // prepares with no prediction pin, and the pool's prefetch hits.
    if (predict_all_layers() && ++s_predict_all_steps % 200 == 0) {
        std::string per_layer;
        int32_t     hi = -1;
        {
            std::lock_guard<std::mutex> lock(pred_mutex_);
            for (int32_t l = 0; l < (int32_t) s_pred_offered_by_layer.size(); ++l) {
                if (s_pred_offered_by_layer[l] > 0) {
                    hi = l;
                }
            }
            for (int32_t l = 0; l <= hi; ++l) {
                per_layer += std::to_string(l) + ":" + std::to_string(s_pred_offered_by_layer[l]) + (l < hi ? " " : "");
            }
        }
        uint64_t cover_req = 0, cover_hit = 0, none_at_prepare = 0, pf_hit = 0;
        if (pipe_local_experts::provider * p = pipe_local_experts::get_provider(); p != nullptr) {
            p->predict_stats(cover_req, cover_hit, none_at_prepare, pf_hit);
        }
        std::fprintf(stderr,
            "expert dispatch predict-all: steps=%llu offered_by_layer=[%s] "
            "coverage=%llu/%llu (%.1f%%) none_at_prepare=%llu prefetch_hits=%llu\n",
            (unsigned long long) s_predict_all_steps, per_layer.c_str(),
            (unsigned long long) cover_hit, (unsigned long long) cover_req,
            cover_req > 0 ? 100.0 * (double) cover_hit / (double) cover_req : 0.0,
            (unsigned long long) none_at_prepare, (unsigned long long) pf_hit);
    }
    ++pscore_gen_;
    trace_step_.fetch_add(1, std::memory_order_relaxed);
    remote.begin_deferral_window();
    decode_t0_ = dispatch_clock::now();
    if (!collect_stats_ && forward_log_ == nullptr) {
        return;
    }
    decode_active_                       = true;
    decode_layers_                       = 0;
    decode_ns_pack_                      = 0;
    decode_ns_issue_                     = 0;
    decode_ns_wait_                      = 0;
    decode_ns_unpack_                    = 0;
    decode_ns_total_                     = 0;
    decode_ns_fold_overlapped_            = 0;
    decode_n_partials_folded_early_       = 0;
    decode_first_await_in_flight_        = 0;
    decode_max_in_flight_                = 0;
    decode_n_tokens_                     = 0;
    decode_workers_.clear();
    for (const worker_info & worker : remote.workers()) {
        decode_workers_.push_back({ worker.endpoint });
    }
}

void graph_dispatcher::end_decode() noexcept {
    // begin_decode() holds this recursive lock for the decode scope.
    std::unique_lock<std::recursive_mutex> io_lock(io_mutex_, std::adopt_lock);
    // WP_ASYNC_ISSUE_DECODE: the host otherwise leaves llama_decode while the GPU is still inside the step (its
    // layers wait on device gates fed by the poller). The next ubatch's graph then runs CPU issue ops / fences on
    // the same compute stream behind those gates, and every later gate times out (10 s per layer, seen live).
    // Finish the step's GPU work here; the poller never takes io_mutex_, so this cannot deadlock on it.
    if (async_issue_decode_on() && local_compute_backend_ != nullptr) {
        ggml_backend_synchronize(local_compute_backend_);
        if (skip_ctx_count_.load(std::memory_order_relaxed) > 0) {
            // WP_LOCAL_SKIP_WAIT_ADD async: some decode publish of this graph (built now or in a reused graph) has no wait
            // node, so nothing held the poller to this step's end. Join on every step while such contexts exist. The join
            // only observes; a timeout latches the failure (no park, no zero-publish).
            uint64_t lag = 0;
            const bool caught = async_poller_.wait_caught_up((int) local_skip_join_ms(), &lag);
            g_skip_join_count.fetch_add(1, std::memory_order_relaxed);
            if (lag > g_skip_join_max_lag.load(std::memory_order_relaxed)) {
                g_skip_join_max_lag.store(lag, std::memory_order_relaxed);
            }
            if (!caught) {
                const uint64_t n = g_skip_join_timeouts.fetch_add(1, std::memory_order_relaxed) + 1;
                char msg[192];
                std::snprintf(msg, sizeof(msg), "local-only skip join timed out after %lld ms, lag %llu (output is invalid)",
                              (long long) local_skip_join_ms(), (unsigned long long) lag);
                if (n == 1) {
                    std::fprintf(stderr, "wp: %s\n", msg);
                }
                latch_failure(msg);
            }
        }
    }
    issue_drain();   // WP_ISSUE_OFFLOAD: every posted issue job runs before the decode scope (io_mutex_) ends
    decode_scope_open_ = false;
    // WP_WAIT_GPU_FLAG: the last layer's fold job must be finished (and its
    // happens-before acquired) before anything below touches the remote state.
    wait_drain();
    check_wait_gpu_failures();
    // WP_ASYNC_ISSUE_DECODE: every decode gate's fail word, read after the sync above. A timed-out gate ran its local node on
    // unprepared expert tables, so the step fails here (llama_decode returns an error). The host generation of each failed gate
    // is resynchronized to the device gen_done word, so the next execution's flag is gen_done + 1 again.
    if (async_issue_decode_on()) {
        try {
            if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
                std::vector<pipe_local_experts::provider::decode_gate_failure> failures;
                local->decode_gates_take_failures(failures);
                if (!failures.empty()) {
                    if (gate_diag_on()) {
                        // What the poller was doing when the gate gave up (state now, and the last completed calls).
                        const auto ds = async_poller_.diag();
                        const uint64_t now = gate_now_ns();
                        static const char * const names[] = { "scan", "consume", "zero", "parked" };
                        std::fprintf(stderr, "POLLER_STATE state=%s since_ms_ago=%.2f lane=%zu epoch=%llu queue_depth=%llu\n",
                                     names[ds.state & 3], ds.since_ns ? (double) (now - ds.since_ns) / 1e6 : -1.0,
                                     ds.lane, (unsigned long long) ds.epoch, (unsigned long long) ds.queue_depth);
                        for (const auto & pe : async_poller_.diag_recent()) {
                            std::fprintf(stderr, "POLLER_RECENT kind=%s lane=%zu epoch=%llu start_ms_ago=%.2f dur_ms=%.2f\n",
                                         pe.kind == 2 ? "zero" : "consume", pe.lane, (unsigned long long) pe.epoch,
                                         (double) (now - pe.t0_ns) / 1e6, (double) (pe.t1_ns - pe.t0_ns) / 1e6);
                        }
                        for (const auto & f : failures) {
                            gate_trace_dump(f.layer, f.slot);
                        }
                    }
                    // The poller may still be inside a consume of a timed-out execution (the gate gave up after 250 ms, and
                    // nothing above waited for the poller). Park it first: the in-flight consume finishes, unseen epochs get
                    // their zero advance, and only then is the host generation resynchronised to the device.
                    async_poller_.abort_outstanding();
                    {
                        std::lock_guard<std::mutex> lock(decode_mu_);
                        for (const auto & f : failures) {
                            if (gate_diag_on()) {
                                const auto hg = decode_gen_.find({ f.layer, f.slot });
                                std::fprintf(stderr, "GATE_RESYNC il=%d slot=%d host_gen=%llu -> gen_done=%llu\n",
                                             (int) f.layer, (int) f.slot,
                                             (unsigned long long) (hg != decode_gen_.end() ? hg->second : 0),
                                             (unsigned long long) f.gen_done);
                            }
                            decode_gen_[{ f.layer, f.slot }] = f.gen_done;
                        }
                    }
                    for (const auto & f : failures) {
                        std::fprintf(stderr, "WP_ASYNC_DECODE_GATE: decode gate timed out (layer=%d slot=%d gen_done=%llu "
                                     "fail=0x%llx); the local node ran on unprepared tables\n", (int) f.layer, (int) f.slot,
                                     (unsigned long long) f.gen_done, (unsigned long long) f.fail);
                    }
                    latch_failure("WP_ASYNC_DECODE_GATE: a decode gate timed out (output is invalid)");
                }
            }
        } catch (...) {
            latch_failure("WP_ASYNC_DECODE_GATE: decode gate failure check failed (output is invalid)");
        }
    }
    // WP_ASYNC_DECODE_EARLY_RELEASE: after the synchronize above every gate of this step has finished, so the sweep
    // releases the decode pins it can; the backstop below takes whatever is left (no fence: the step is complete).
    if (async_issue_decode_on() && decode_early_on()) {
        if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
            decode_early_sweep(local);
        }
    }
    // WP_LOCAL_EXPERT_OWNER backstop: the graph has finished, so every prepare still open lost its wait.
    local_release_leaked();
    // WP_LOCAL_DEVTABLE_CACHE: step boundary of the device-table mover (no-op unless the knob is on).
    if (local_compute_backend_ != nullptr) {
        if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
            local->devtable_step(local_compute_backend_);
        }
    }
    // WP_ASYNC_ISSUE_DECODE: quiescent point (GPU synced above, pins released) -> provider pool maintenance.
    if (async_issue_decode_on()) {
        if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
            local->step_boundary();
        }
    }
    // WP_ASYNC_GATE_DIAG=1: dispatcher side of the diagnostic, one line per 200 steps. host_consumes is the sum of decode_gen_
    // (consumes + zero advances); the provider's GATE_DIAG line gives prepares vs device gen_done per gate.
    if (gate_diag_on() && ++g_gate_diag_steps % 200 == 0) {
        uint64_t host_sum = 0;
        size_t   n_gates  = 0;
        {
            std::lock_guard<std::mutex> lock(decode_mu_);
            for (const auto & kv : decode_gen_) {
                host_sum += kv.second;
                ++n_gates;
            }
        }
        std::fprintf(stderr, "GATE_DIAG_DISPATCH steps=%llu gates=%zu host_gen_sum=%llu consume=%llu zero_advance=%llu "
                     "overlap=%llu\n", (unsigned long long) g_gate_diag_steps, n_gates, (unsigned long long) host_sum,
                     (unsigned long long) g_gate_diag_consume.load(std::memory_order_relaxed),
                     (unsigned long long) g_gate_diag_zero.load(std::memory_order_relaxed),
                     (unsigned long long) g_gate_diag_overlap.load(std::memory_order_relaxed));
        if (decode_early_on()) {
            size_t live_now = 0;
            try {
                std::lock_guard<std::mutex> lock(decode_mu_);
                live_now = decode_early_.size();
            } catch (...) {
            }
            std::fprintf(stderr, "EARLY_RELEASE steps=%llu released=%llu waited_sweeps=%llu max_live=%llu live_now=%zu\n",
                         (unsigned long long) g_gate_diag_steps,
                         (unsigned long long) g_early_released.load(std::memory_order_relaxed),
                         (unsigned long long) g_early_waited.load(std::memory_order_relaxed),
                         (unsigned long long) g_early_max_live.load(std::memory_order_relaxed), live_now);
        }
        // Sync prepares that reached the end_decode backstop with no CPU wait (mode-2 contexts), and the number released
        // by the fallback path. A growing leaked count names the backstop as the holder.
        std::fprintf(stderr, "LEAK_DIAG steps=%llu leaked_releases=%llu fallback_released=%llu\n",
                     (unsigned long long) g_gate_diag_steps,
                     (unsigned long long) local_leaked_releases_.load(std::memory_order_relaxed),
                     (unsigned long long) g_fallback_released.load(std::memory_order_relaxed));
        // Sync-origin prepares of decode-sized issues with WP_ASYNC_ISSUE_DECODE on (expected 0 after the double-prepare fix).
        std::fprintf(stderr, "SYNC_PREP_ASYNC steps=%llu sync_prepares_async_on=%llu\n",
                     (unsigned long long) g_gate_diag_steps,
                     (unsigned long long) g_sync_prep_async_on.load(std::memory_order_relaxed));
    }
    // PREDICTION CADENCE. Emitted once per decode so a run's log says how often
    // the predictor actually ran, rather than how often it was asked to. See the
    // latest-wins comment in enqueue_prediction.
    if (collect_stats_ && router2_topm() > 0) {
        const uint64_t offered = pred_offered();
        const uint64_t dropped = pred_dropped();
        if (offered > 0) {
            // stderr, not LLAMA_LOG_INFO: the library log level filters INFO out of
            // the router's journal (verified 2026-08-19 -- the same reason the
            // union diagnostic uses fprintf).
            //
            // queue=<depth> (0 = legacy one-slot mailbox) overflow=<count> is
            // WP_HINT_QUEUE_DEPTH's own loss counter -- distinct from `dropped`
            // above, which only counts same-decode duplicate snapshots (the
            // first-wins gate, unaffected by the queue). overflow is the count
            // that should read ~0 once the depth covers the real
            // predictor-vs-offer-rate lag; hwm is how deep the backlog got, so
            // hwm pinned at queue tells you the depth itself is still too
            // shallow (or the K-deep GEMV loop is the actual bottleneck and no
            // depth will fix it -- see router2_scratch).
            std::fprintf(stderr,
                "expert dispatch predictor: offered=%llu scored=%llu dropped=%llu (%.1f%% dropped) "
                "queue=%zu overflow=%llu hwm=%zu"
                " queue_us avg=%.1f max=%.1f score_us avg=%.1f max=%.1f threads=%zu stale=%llu\n",
                (unsigned long long) offered,
                (unsigned long long) pred_scored(),
                (unsigned long long) dropped,
                100.0 * (double) dropped / (double) offered,
                pred_queue_depth(),
                (unsigned long long) pred_queue_overflow(),
                pred_queue_high_water(),
                pred_timing_avg_us(s_pq_sum_ns, s_pq_n),
                pred_timing_max_us(s_pq_max_ns),
                pred_timing_avg_us(s_ps_sum_ns, s_ps_n),
                pred_timing_max_us(s_ps_max_ns),
                pred_thread_count(),
                (unsigned long long) pred_stale());
        }
    }
    // Last-layer path should have left nothing pending; if anything remains it
    // missed its fold point (bug). Drain and count as late inside the dispatcher.
    try {
        const std::vector<float> leftover = remote.drain_deferred();
        if (!leftover.empty()) {
            LLAMA_LOG_WARN(
                "expert dispatch: drained %zu deferred partial values after decode "
                "(n_deferred_late will reflect this; last layer must not defer)\n",
                leftover.size());
        }
    } catch (const std::exception & error) {
        latch_failure(error.what());
    } catch (...) {
        latch_failure("expert dispatch failed while draining deferred partials");
    }

    remote.end_deferral_window();

    // Both lines below fire once per decode (every token), so they are gated on
    // WP_DISPATCH_STATS like the predictor line above; ungated they flood the
    // router journal at several lines per second.
    if (collect_stats_) {
        const deferral_stats & dstats = remote.get_deferral_stats();
        // WARN so they are visible under the llama-server default logger
        // threshold (3); INFO is filtered.
        LLAMA_LOG_WARN(
            "expert dispatch deferral: WP_DEFER_K=%d nvme_util_pct=%.1f ns_gap=%.2f ms "
            "n_deferred=%llu n_deferred_late=%llu\n",
            dstats.defer_k,
            dstats.nvme_util_pct,
            dstats.ns_gap * 1.0e-6,
            (unsigned long long) dstats.n_deferred,
            (unsigned long long) dstats.n_deferred_late);

        // Same treatment for the prefetch hint: these are the spine's side of the
        // mechanism, and they are what tells a run that "prefetch did nothing"
        // apart from "prefetch was never offered".
        if (hint_enabled() || router2_topm() > 0 || ngram_table_ != nullptr) {
            const prefetch_hint_stats & hstats = remote.get_prefetch_hint_stats();
            LLAMA_LOG_WARN(
                "expert dispatch prefetch hint: layers=%zu frames=%llu experts=%llu "
                "sent_in_flight=%llu send_failed=%llu no_route=%llu "
                "skip_dynamic=%llu skip_in_flight=%llu score_frames=%llu score_skipped=%llu\n",
                oracle_.layers().size(),
                (unsigned long long) hstats.n_frames,
                (unsigned long long) hstats.n_experts,
                (unsigned long long) hstats.n_sent_in_flight,
                (unsigned long long) hstats.n_send_failed,
                (unsigned long long) hstats.n_no_oracle,
                (unsigned long long) hstats.n_skipped_dynamic,
                (unsigned long long) hstats.n_skipped_in_flight,
                (unsigned long long) hstats.n_score_frames,
                (unsigned long long) hstats.n_score_skipped);
            if (router2_pscore() != nullptr) {
                // Cumulative since process start. admit_by_d lists d=2..K+1; admit_by_p
                // is deciles of P (0.0-0.1 ... 0.9-1.0; only >= PMIN are nonzero).
                std::string by_d, by_p;
                for (int d = 2; d < 64 && d <= router2_lookahead() + 1; ++d) {
                    by_d += (by_d.empty() ? "" : ",") + std::to_string(pscore_admitted_d_[d].load());
                }
                for (int i = 0; i < 10; ++i) {
                    by_p += (by_p.empty() ? "" : ",") + std::to_string(pscore_admitted_dec_[i].load());
                }
                std::fprintf(stderr,
                    "expert dispatch pscore: pmin=%.2f evaluated=%llu admit_by_d[2..]=%s admit_by_p[deciles]=%s\n",
                    (double) router2_pmin(), (unsigned long long) pscore_evaluated_.load(),
                    by_d.c_str(), by_p.c_str());
            }
        }
    }

    const uint64_t ns_wall = elapsed_ns(decode_t0_, dispatch_clock::now());
    if (forward_log_ != nullptr && decode_active_ && decode_layers_ > 0) {
        const uint64_t ns_dispatch = decode_ns_total_;
        const uint64_t ns_other = ns_wall > ns_dispatch ? ns_wall - ns_dispatch : 0;
        const double epoch_end =
            (double) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count() / 1e6;
        std::fprintf(forward_log_,
                     "%u %zu %llu %llu %llu %llu %llu %llu %llu %.6f\n",
                     decode_n_tokens_,
                     decode_layers_,
                     (unsigned long long) ns_wall,
                     (unsigned long long) decode_ns_pack_,
                     (unsigned long long) decode_ns_issue_,
                     (unsigned long long) decode_ns_wait_,
                     (unsigned long long) decode_ns_unpack_,
                     (unsigned long long) ns_dispatch,
                     (unsigned long long) ns_other,
                     epoch_end);
        std::fflush(forward_log_);
    }
    if (!collect_stats_ || !decode_active_) {
        decode_active_ = false;
        return;
    }
    decode_active_ = false;
    if (decode_layers_ == 0) {
        return;
    }

    const double ns_to_ms = 1.0e-6;
    // phase= and n_tokens= (2026-08-03): this block is emitted once per
    // llama_context::decode(), so prefill and decode blocks were previously
    // distinguishable only by their position in the log. With a real prompt and
    // n_ubatch chunking there are several prefill blocks, and any tooling that
    // assumed "block 1 is prefill" silently mis-attributed the rest.
    // ms/tok is the cross-phase-comparable column: prefill amortises, decode does not.
    LLAMA_LOG_WARN(
        "expert dispatch: phase=%s n_tokens=%u layers=%zu pack=%.2f ms issue=%.2f ms wait=%.2f ms "
        "unpack=%.2f ms total=%.2f ms (%.3f ms/tok) ns_fold_overlapped=%.2f ms "
        "n_partials_folded_early=%llu first_await_in_flight avg=%.1f max_in_flight=%zu "
        "(workers=%zu)\n",
        // 3-way: n_tokens > 1 alone would call every speculative-verify batch a
        // prefill, and with DSpark on that is ~97% of them by count.
        decode_n_tokens_ >= k_pipe_decode_max_tokens ? "PREFILL" : (decode_n_tokens_ > 1 ? "verify" : "decode"),
        decode_n_tokens_,
        decode_layers_,
        decode_ns_pack_ * ns_to_ms,
        decode_ns_issue_ * ns_to_ms,
        decode_ns_wait_ * ns_to_ms,
        decode_ns_unpack_ * ns_to_ms,
        decode_ns_total_ * ns_to_ms,
        decode_ns_total_ * ns_to_ms / (double) std::max<uint32_t>(1, decode_n_tokens_),
        decode_ns_fold_overlapped_ * ns_to_ms,
        (unsigned long long) decode_n_partials_folded_early_,
        (double) decode_first_await_in_flight_ / (double) decode_layers_,
        decode_max_in_flight_,
        n_workers());
    if (async_issue_gpu_enabled()) {
        async_stats_line("periodic", async_poller_.jobs(), async_poller_.wait_ns(), async_poller_.handler_ns());
    }
    if (doorbell_stats_on()) {
        doorbell_stats_line("periodic");   // WP_DOORBELL_STATS: same cadence as the async-issue line above
    }
    // WP_UNPACK_OVERLAP=1 (see pipe-expert-dispatcher.cpp's
    // unpack_overlap_enabled() for the mechanism): the dispatcher now decodes
    // each worker's response as its socket becomes ready instead of strictly
    // after the previous fixed-order worker, so a decode that used to happen
    // entirely after the last recv (and show up in `unpack` above) can now
    // happen while an earlier-in-fixed-order-but-slower worker is still on
    // the wire. That moves its cost into `wait` above instead. The SUM
    // (issue+wait+unpack == total) is unaffected; only the split between wait
    // and unpack shifts. Printed once per decode block, same cadence as the
    // line above, so a run's log always says which attribution is in effect.
    if (std::getenv("WP_UNPACK_OVERLAP") != nullptr && std::getenv("WP_UNPACK_OVERLAP")[0] == '1') {
        LLAMA_LOG_WARN(
            "expert dispatch: WP_UNPACK_OVERLAP=1 -- wait/unpack split above may attribute "
            "some decode cost to `wait` that previously showed as `unpack` (see "
            "unpack_overlap_enabled() in pipe-expert-dispatcher.cpp); total is unaffected\n");
    }
    for (const worker_dispatch_stats & worker : decode_workers_) {
        const double avg_wait_ms = worker.n_requests == 0
            ? 0.0
            : worker.ns_wait * ns_to_ms / (double) worker.n_requests;
        LLAMA_LOG_WARN(
            "expert dispatch worker %s requests=%llu experts=%llu wait=%.2f ms (avg %.2f ms/req)\n",
            worker.endpoint.c_str(),
            (unsigned long long) worker.n_requests,
            (unsigned long long) worker.n_experts_total,
            worker.ns_wait * ns_to_ms,
            avg_wait_ms);
    }
}

void graph_dispatcher::compute(ggml_tensor *       dst,
                               const ggml_tensor * activations,
                               const ggml_tensor * selected_experts,
                               const ggml_tensor * weights,
                               int                 ith,
                               int                 nth,
                               void *              userdata) {
    graph_dispatcher * owner = nullptr;
    try {
        // The op is registered with n_tasks=1, but ggml_graph_plan sizes the
        // split's thread pool from its WIDEST op: when the two chunk waits
        // share a split with their CONCAT (K=2), every pool thread calls in
        // with nth>1. Thread 0 does the work; the rest return to the barrier.
        // Throwing here (as before) fired before `owner` was set, so the
        // failure was never latched and the dispatch slots leaked silently.
        if (ith != 0) {
            return;
        }
        GGML_UNUSED(nth);
        op_context * context = static_cast<op_context *>(userdata);
        if (context == nullptr || context->owner == nullptr) {
            throw std::runtime_error("expert dispatch custom op has no dispatcher");
        }
        owner = context->owner;
        owner->issue_drain();   // WP_ISSUE_OFFLOAD: posted issue jobs go first (wire order, one owner of the remote)
        // MAD-LAB DS4-Flash pipeline-streams: per-dispatcher socket
        // exclusivity -- see io_mutex_'s declaration for why this is needed
        // even though a single graph_dispatcher used to have exactly one
        // caller thread. Recursive: flush_predicted_hints() below re-enters
        // this same lock on the same thread.
        std::lock_guard<std::recursive_mutex> io_lock(owner->io_mutex_);
        if (owner->failed()) {
            ggml_set_zero(dst);
            return;
        }
        // WP_DISPATCH_NULL=1 -- TIMING PROBE ONLY (outputs are garbage; never
        // pair with a quality gate). Zero the routed-expert result and return
        // without contacting any worker: the decode then costs only the
        // spine's own compute + graph scaffolding. Hop-theory probe A,
        // 2026-08-22. Combined op (and, via dispatch_null_probe(), the split
        // issue/wait ops); decode_layers_ still counts so WP_FORWARD_LOG emits.
        if (dispatch_null_probe()) {
            ggml_set_zero(dst);
            if (owner->decode_active_) {
                ++owner->decode_layers_;
            }
            return;
        }
        const bool collect_stats = owner->decode_active_;
        const dispatch_clock::time_point total_start =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};

        require_host_tensors("expert dispatch compute", { activations, selected_experts, weights });
        const int64_t n_embd        = activations->ne[0];
        const int64_t n_tokens      = activations->ne[1];
        const int64_t n_expert_used = selected_experts->ne[0];
        // Weights must be [1, n_expert_used, n_tokens] — a bare [n_tokens] 1-D
        // tensor PASSES ggml_can_repeat against [n_embd, n_tokens] (because
        // ne[i] % src1->ne[i] == 0) and then broadcasts along the WRONG AXIS.
        const bool shapes_match =
            n_embd == owner->remote.n_embd() && n_tokens > 0 &&
            activations->ne[2] == 1 && activations->ne[3] == 1 &&
            selected_experts->ne[1] == n_tokens &&
            selected_experts->ne[2] == 1 && selected_experts->ne[3] == 1 &&
            weights->ne[0] == 1 && weights->ne[1] == n_expert_used &&
            weights->ne[2] == n_tokens && weights->ne[3] == 1 &&
            ggml_are_same_shape(dst, activations);
        if (!shapes_match) {
            throw std::runtime_error("expert dispatch custom op input shapes do not match");
        }

        // f32 STRAIGHT THROUGH as of PIPE_VERSION 4. This used to round to f16
        // here, which put a ~3e-4 relative error on the input of EVERY routed
        // expert on EVERY layer while attention, the shared expert and the
        // residual all kept f32. See pipe_expert_dispatch_req::activations.
        std::vector<float> wire_activations((size_t) n_embd * (size_t) n_tokens);
        const dispatch_clock::time_point pack_start =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};
        if (ggml_is_contiguous(activations)) {
            std::memcpy(wire_activations.data(), activations->data,
                        wire_activations.size() * sizeof(float));
        } else {
            for (size_t i = 0; i < wire_activations.size(); ++i) {
                wire_activations[i] = ggml_get_f32_1d(activations, (int) i);
            }
        }
        const dispatch_clock::time_point pack_end =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};

        // WP_LOCAL_EXPERT_OWNER: local experts are never assigned (empty table = none local).
        const std::vector<uint8_t> & local_table = owner->remote.local_expert_mask(context->layer);
        std::map<int32_t, pipe_expert_assignment> by_expert;
        for (int64_t token = 0; token < n_tokens; ++token) {
            if (owner->is_phantom_row(token)) {
                continue;
            }
            std::set<int32_t> token_experts;
            for (int64_t slot = 0; slot < n_expert_used; ++slot) {
                const int     index  = (int) (token * n_expert_used + slot);
                const int32_t expert = ggml_get_i32_1d(selected_experts, index);
                if (!token_experts.insert(expert).second) {
                    throw std::runtime_error("expert dispatch received a repeated expert for one token");
                }
                if (!local_table.empty() && (size_t) expert < local_table.size() && local_table[(size_t) expert] != 0) {
                    continue;
                }
                auto inserted = by_expert.emplace(expert, pipe_expert_assignment{});
                if (inserted.second) {
                    inserted.first->second.expert_id = expert;
                    inserted.first->second.weights.resize((size_t) n_tokens, 0.0f);
                }
                inserted.first->second.weights[(size_t) token] = ggml_get_f32_1d(weights, index);
            }
        }

        std::vector<pipe_expert_assignment> assignments;
        assignments.reserve(by_expert.size());
        for (auto & entry : by_expert) {
            assignments.push_back(std::move(entry.second));
        }
        if (assignments.empty() && !local_table.empty()) {
            // WP_LOCAL_EXPERT_OWNER: every routed expert of this op is local. No dispatch, zero output.
            ggml_set_zero(dst);
            if (owner->decode_active_) {
                ++owner->decode_layers_;
            }
            return;
        }

        // Predicted hints: flush whatever the scorer thread finished (sockets
        // are quiet here -- in_flight == 0 under WP_DEFER_K=0; with deferral
        // on, send_prefetch_hints declines and counts it), then hand it this
        // layer's activations. The GEMM runs off-thread and its result ships
        // at the NEXT layer's entry -- one layer of lead spent on the handoff
        // instead of +26 ms/step of critical-path scoring (2026-08-07 A/B).
        owner->pscore_note_step(context->layer, n_tokens);
        if (owner->router2_topm() > 0) {
            owner->flush_predicted_hints();
            owner->enqueue_prediction(context->layer, wire_activations, n_tokens);
        }
        owner->trace_layer(context->layer, wire_activations, n_tokens, selected_experts, weights, n_expert_used);
        owner->pscore_note_routing(context->layer, selected_experts, n_tokens, n_expert_used);
        owner->note_dispatched_experts(context->layer, assignments, (uint32_t) n_tokens);
        ml8_probe_maybe_dump(context->layer, wire_activations, selected_experts, weights,
                             n_tokens, n_embd, n_expert_used);
        if (const char * capture_prefix = std::getenv("WP_PREDICT_CAPTURE");
            capture_prefix != nullptr && capture_prefix[0] != '\0') {
            owner->capture_routing(capture_prefix, context->layer, wire_activations,
                                   selected_experts, n_tokens, n_expert_used);
        }
        owner->prefetch_layer_ahead(context->layer, (uint32_t) n_tokens);

        const uint64_t           seq_id = owner->next_seq_id.fetch_add(1, std::memory_order_relaxed);
        // dispatch() issues deferred reads before returning, waits only for
        // immediate experts, and folds the previous layer's deferred partials
        // into the returned block (residual path for layer N+1).
        const dispatcher::dispatch_handle handle = owner->remote.begin_dispatch(
            context->layer, seq_id, (uint32_t) n_tokens, wire_activations, assignments,
            context->swiglu_clamp, 0, nullptr, 0, "graph_dispatcher::compute");
        dispatch_stats layer_stats;
        std::vector<float> result = owner->remote.finish_dispatch(handle, &layer_stats);
        owner->zero_phantom_rows(result, n_tokens, n_embd);
        const dispatch_clock::time_point unpack_start =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};
        if (ggml_is_contiguous(dst) && dst->type == GGML_TYPE_F32) {
            std::memcpy(dst->data, result.data(), result.size() * sizeof(float));
        } else {
            for (size_t i = 0; i < result.size(); ++i) {
                ggml_set_f32_1d(dst, (int) i, result[i]);
            }
        }

        if (collect_stats) {
            const dispatch_clock::time_point total_end = dispatch_clock::now();
            ++owner->decode_layers_;
            owner->decode_n_tokens_ = (uint32_t) n_tokens;
            owner->decode_ns_pack_ += elapsed_ns(pack_start, pack_end);
            owner->decode_ns_issue_ += layer_stats.ns_issue;
            owner->decode_ns_wait_ += layer_stats.ns_wait;
            owner->decode_ns_unpack_ += elapsed_ns(unpack_start, total_end);
            owner->decode_ns_total_ += elapsed_ns(total_start, total_end);
            owner->decode_ns_fold_overlapped_ += layer_stats.ns_fold_overlapped;
            owner->decode_n_partials_folded_early_ += layer_stats.n_partials_folded_early;
            owner->decode_first_await_in_flight_ += layer_stats.first_await_in_flight;
            owner->decode_max_in_flight_ = std::max(owner->decode_max_in_flight_, layer_stats.max_in_flight);
            for (const worker_dispatch_stats & worker : layer_stats.workers) {
                for (worker_dispatch_stats & decode_worker : owner->decode_workers_) {
                    if (decode_worker.endpoint != worker.endpoint) {
                        continue;
                    }
                    decode_worker.ns_wait += worker.ns_wait;
                    decode_worker.n_requests += worker.n_requests;
                    decode_worker.n_experts_total += worker.n_experts_total;
                    break;
                }
            }
        }
    } catch (const std::exception & error) {
        if (owner != nullptr) {
            owner->latch_failure(error.what());
        }
        ggml_set_zero(dst);
    } catch (...) {
        if (owner != nullptr) {
            owner->latch_failure("expert dispatch custom op failed with an unknown exception");
        }
        ggml_set_zero(dst);
    }
}

void graph_dispatcher::compute_issue(ggml_tensor *       dst,
                                     const ggml_tensor * activations,
                                     const ggml_tensor * selected_experts,
                                     const ggml_tensor * weights,
                                     int                 ith,
                                     int                 nth,
                                     void *              userdata) {
    compute_issue_impl(dst, activations, selected_experts, weights, ith, nth, userdata, nullptr);
}

void graph_dispatcher::compute_issue_packed(ggml_tensor * dst, int ith, int nth, void * userdata) {
    // src[0] is the packed wire carrier; compute_issue_impl reads it as such when context->wire_packed is set.
    if (const ggml_tensor * f32 = dst->src[3]; f32 != nullptr && ith == 0) {
        const op_context * c       = static_cast<const op_context *>(userdata);
        const int64_t      n_embd  = f32->ne[0];
        const int64_t      n_tok   = f32->ne[1];
        const size_t       rb      = (size_t) pipe_expert_wire_row_bytes((int32_t) n_embd);
        thread_local std::vector<uint8_t> ref;
        ref.resize((size_t) n_tok * rb);
        pipe_expert_wire_pack_matrix(ref.data(), (const float *) f32->data, (uint32_t) n_tok, (int32_t) n_embd);
        int64_t bad_rows = 0, first_bad = -1;
        for (int64_t r = 0; r < n_tok; ++r) {
            if (std::memcmp(ref.data() + r * rb, (const uint8_t *) dst->src[0]->data + r * rb, rb) != 0) {
                if (first_bad < 0) first_bad = r;
                ++bad_rows;
            }
        }
        static std::atomic<int> logged{0};
        if (bad_rows > 0 || logged.load() < 4) {
            if (logged.fetch_add(1) < 400) {
                std::fprintf(stderr, "wp gpu-pack check: layer=%d group=%d n_tokens=%lld bad_rows=%lld first_bad=%lld\n",
                             c->layer, c->group, (long long) n_tok, (long long) bad_rows, (long long) first_bad);
            }
        }
    }
    compute_issue_impl(dst, dst->src[0], dst->src[1], dst->src[2], ith, nth, userdata, nullptr);
}

void graph_dispatcher::compute_issue_devplane(ggml_tensor * dst, int ith, int nth, void * userdata) {
    // src[3] is the slot-copy dependency only; the op reads src[0..2] exactly as compute_issue does.
    compute_issue_impl(dst, dst->src[0], dst->src[1], dst->src[2], ith, nth, userdata, nullptr);
}

void graph_dispatcher::compute_issue_scored(ggml_tensor * dst, int ith, int nth, void * userdata) {
    compute_issue_impl(dst, dst->src[0], dst->src[1], dst->src[2], ith, nth, userdata, dst->src[3]);
}

bool graph_dispatcher::score_summary_enabled() const {
    static const bool enabled = [] {
        const char * e = std::getenv("WP_SCORE_SUMMARY");
        return e != nullptr && e[0] == '1';
    }();
    return enabled;
}

void graph_dispatcher::set_score_probs(int32_t layer, ggml_tensor * probs) {
    score_probs_layer_ = layer;
    score_probs_       = probs;
}

void graph_dispatcher::set_pred_next(int32_t layer, ggml_tensor * ids) {
    pred_next_layer_ = layer;
    pred_next_       = ids;
}

void graph_dispatcher::clear_pred_next() {
    pred_next_layer_ = -1;
    pred_next_       = nullptr;
}

// Host op (CPU backend, after the issue op): reads the GPU's predicted expert ids for layer+1 and hands the distinct
// ids to the local provider so it can page them in one layer early. Runs on ith == 0 only. A lost prediction only
// costs a missed prefetch, so nothing here may fail the decode.
void graph_dispatcher::compute_pred_next(ggml_tensor * dst, const ggml_tensor * ids, const ggml_tensor * after,
                                         int ith, int nth, void * userdata) {
    (void) dst;
    (void) after;
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * owner = static_cast<const pred_next_owner *>(userdata);
    try {
        pipe_local_experts::provider * local = pipe_local_experts::get_provider();
        if (local == nullptr || !local->has_layer(owner->target_layer) || ids->type != GGML_TYPE_I32) {
            return;
        }
        // ids: [M, n_tokens] I32 from ggml_top_k over the router logits, so every id is already in [0, n_expert).
        std::vector<int32_t> experts;
        experts.reserve((size_t) (ids->ne[0] * ids->ne[1]));
        for (int64_t t = 0; t < ids->ne[1]; ++t) {
            for (int64_t m = 0; m < ids->ne[0]; ++m) {
                const int32_t e = *(const int32_t *) ((const char *) ids->data + m * ids->nb[0] + t * ids->nb[1]);
                if (e >= 0) {
                    experts.push_back(e);
                }
            }
        }
        std::sort(experts.begin(), experts.end());
        experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
        owner->owner->pred_next_calls_.fetch_add(1, std::memory_order_relaxed);
        if (experts.empty()) {
            return;
        }
        owner->owner->pred_next_ids_.fetch_add(experts.size(), std::memory_order_relaxed);
        local->prefetch_experts(owner->target_layer, experts);
    } catch (...) {
        // one lost prediction is one lost prefetch
    }
}

ggml_tensor * graph_dispatcher::build_pred_next_op(ggml_context * ctx, int32_t layer, ggml_tensor * after) {
    ggml_tensor * ids = pred_next_;
    const bool match  = ids != nullptr && pred_next_layer_ == layer;
    clear_pred_next();
    if (!match) {
        return nullptr;
    }
    // Owner outlives the graph: one per layer, created once, never replaced (a built graph may still reference it).
    std::unique_ptr<pred_next_owner> & owner = pred_next_owners_[layer];
    if (!owner) {
        owner.reset(new pred_next_owner{ this, layer + 1 });
    }
    return ggml_map_custom2(ctx, ids, after, compute_pred_next, 1, owner.get());
}

bool graph_dispatcher::is_score_issue_tensor(const ggml_tensor * t) const {
    return t != nullptr && t == score_issue_tensor_;
}

bool graph_dispatcher::issue_offload_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("WP_ISSUE_OFFLOAD");
        return e != nullptr && e[0] == '1';
    }();
    return enabled;
}

bool graph_dispatcher::issue_offload_ok(const op_context * context, const ggml_tensor * activations,
                                        const ggml_tensor * score_probs) const {
    static const bool prefill_layer_ahead = [] {
        const char * v = std::getenv("WP_PREFILL_LAYER_AHEAD");
        return v != nullptr && v[0] == '1';
    }();
    if (!issue_offload_enabled() || !decode_scope_open_) {
        return false;   // decode scope: io_mutex_ is held by this thread for the whole llama_decode
    }
    if (score_probs != nullptr || context->devplane_slot >= 0) {
        return false;   // scored and devplane issue ops keep their synchronous path
    }
    if (activations->ne[1] <= k_issue_sync_max_tokens) {
        return false;   // decode and spec verify stay synchronous
    }
    // Diagnostics that accumulate into shared counters or call non-thread-safe profilers stay synchronous.
    if (decode_active_ || layer_trace_ != nullptr || spine_profile_.active || spine_layer_profile_.active) {
        return false;
    }
    // Hint paths that take io_mutex_ or write the socket inside the issue op (in_flight decides their sends).
    if (router2_topm() > 0 || prefill_layer_ahead || reuse_last_enabled() || score_summary_enabled()) {
        return false;
    }
    return remote_offload_ok();
}

bool graph_dispatcher::remote_offload_ok() const {
    // Zero workers: no remote dispatch can run, so the socket-ownership and deferral/dedup conditions of
    // offload_safe() do not apply. The in-process path is the same one that runs when offload_safe() is true.
    return n_workers() == 0 || remote.offload_safe();
}

void graph_dispatcher::issue_post(op_context * context, ggml_tensor * dst, const ggml_tensor * activations,
                                  const ggml_tensor * selected_experts, const ggml_tensor * weights) {
    require_host_tensors("expert dispatch issue post", { activations, selected_experts, weights });
    // Packed (GPU-pack) issues carry the I8 wire carrier [row bytes, n_tokens]: n_embd comes from the remote.
    const bool packed_post = context->wire_packed;
    const int64_t n_embd        = packed_post ? (int64_t) remote.n_embd() : activations->ne[0];
    const int64_t n_tokens      = activations->ne[1];
    const int64_t n_expert_used = selected_experts->ne[0];
    const bool packed_post_dims_ok = !packed_post ||
        (activations->type == GGML_TYPE_I8 &&
         activations->ne[0] == (int64_t) pipe_expert_wire_row_bytes((int32_t) n_embd) &&
         dst->type == GGML_TYPE_F32 && dst->ne[0] == n_embd && dst->ne[1] == n_tokens);
    const bool shapes_match =
        packed_post_dims_ok &&
        n_embd == remote.n_embd() && n_tokens > 0 &&
        activations->ne[2] == 1 && activations->ne[3] == 1 &&
        selected_experts->ne[1] == n_tokens &&
        selected_experts->ne[2] == 1 && selected_experts->ne[3] == 1 &&
        weights->ne[0] == 1 && weights->ne[1] == n_expert_used &&
        weights->ne[2] == n_tokens && weights->ne[3] == 1;
    if (!shapes_match) {
        throw std::runtime_error("expert dispatch issue op input shapes do not match");
    }
    // The body's own first steps, on the graph thread so they keep their place before the post.
    pipe_span::set_state(pipe_span::S_ISS_DRAIN, context->layer, 0, context->group);
    wait_drain();
    check_wait_gpu_failures();

    pipe_span::set_state(pipe_span::S_ISS_POST, context->layer, 0, context->group);
    if (!context->offload) {
        context->offload.reset(new issue_job());
    }
    issue_job & job = *context->offload;
    if (job.posted) {
        // Not reached in a normal graph (every issue has exactly one wait). Never reuse buffers under a live job.
        try {
            issue_join(context);
        } catch (...) {
        }
    }

    // Copies, made exactly as the synchronous body makes them (memcpy when contiguous, else element by element).
    if (packed_post) {
        // S0: the packed carrier is already host bytes (the GPU pack node copied them); copy the bytes only.
        job.wire.resize((size_t) ggml_nbytes(activations));
        std::memcpy(job.wire.data(), activations->data, job.wire.size());
    } else {
        job.act.resize((size_t) n_embd * (size_t) n_tokens);
        if (ggml_is_contiguous(activations)) {
            std::memcpy(job.act.data(), activations->data, job.act.size() * sizeof(float));
        } else {
            for (size_t i = 0; i < job.act.size(); ++i) {
                job.act[i] = ggml_get_f32_1d(activations, (int) i);
            }
        }
    }
    job.sel.resize((size_t) ggml_nelements(selected_experts));
    for (size_t i = 0; i < job.sel.size(); ++i) {
        job.sel[i] = ggml_get_i32_1d(selected_experts, (int) i);
    }
    job.wts.resize((size_t) ggml_nelements(weights));
    for (size_t i = 0; i < job.wts.size(); ++i) {
        job.wts[i] = ggml_get_f32_1d(weights, (int) i);
    }
    make_issue_shadow(job.act_t, activations, packed_post ? static_cast<void *>(job.wire.data()) : static_cast<void *>(job.act.data()));
    make_issue_shadow(job.sel_t, selected_experts, job.sel.data());
    make_issue_shadow(job.wts_t, weights, job.wts.data());

    // The "full" layer view (chunk 0 only). Pointer identity with the op's own inputs is kept, because the body
    // tests it (single_full / rg_big).
    job.full_act_p = nullptr;
    job.full_sel_p = nullptr;
    job.full_wts_p = nullptr;
    if (context->chunk_index == 0) {
        if (context->full_activations != nullptr) {
            const ggml_tensor * f = context->full_activations;
            if (f == activations) {
                job.full_act_p = &job.act_t;
            } else {
                const int64_t full_tokens = f->ne[1];
                job.full_act.resize((size_t) n_embd * (size_t) full_tokens);
                if (ggml_is_contiguous(f)) {
                    std::memcpy(job.full_act.data(), f->data, job.full_act.size() * sizeof(float));
                } else {
                    for (size_t i = 0; i < job.full_act.size(); ++i) {
                        job.full_act[i] = ggml_get_f32_1d(f, (int) i);
                    }
                }
                make_issue_shadow(job.full_act_t, f, job.full_act.data());
                job.full_act_p = &job.full_act_t;
            }
        }
        if (context->full_selected_experts != nullptr) {
            const ggml_tensor * f = context->full_selected_experts;
            if (f == selected_experts) {
                job.full_sel_p = &job.sel_t;
            } else {
                job.full_sel.resize((size_t) ggml_nelements(f));
                for (size_t i = 0; i < job.full_sel.size(); ++i) {
                    job.full_sel[i] = ggml_get_i32_1d(f, (int) i);
                }
                make_issue_shadow(job.full_sel_t, f, job.full_sel.data());
                job.full_sel_p = &job.full_sel_t;
            }
        }
        if (context->full_weights != nullptr) {
            const ggml_tensor * f = context->full_weights;
            if (f == weights) {
                job.full_wts_p = &job.wts_t;
            } else {
                job.full_wts.resize((size_t) ggml_nelements(f));
                for (size_t i = 0; i < job.full_wts.size(); ++i) {
                    job.full_wts[i] = ggml_get_f32_1d(f, (int) i);
                }
                make_issue_shadow(job.full_wts_t, f, job.full_wts.data());
                job.full_wts_p = &job.full_wts_t;
            }
        }
    }
    make_issue_shadow(job.dst_t, dst, &job.dummy);

    // The op's output is read by the graph (after_issue's 0 * issued): zero the real tensor here, as the body does.
    if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
        *static_cast<float *>(dst->data) = 0.0f;
    }
    issue_enqueue(context);
    job.posted = true;
}

void graph_dispatcher::issue_enqueue(op_context * context) {
    {
        std::lock_guard<std::mutex> lock(issue_mu_);
        context->offload->done = false;
        context->offload->error.clear();
        if (!issue_thread_started_) {
            issue_thread_ = std::thread([this] { issue_loop(); });
            issue_thread_started_ = true;
        }
        issue_q_.push_back(context);
        ++issue_inflight_;
    }
    issue_cv_.notify_one();
}

void graph_dispatcher::issue_loop() {
    pipe_span::ThreadGuard span_role(pipe_span::ROLE_ISSUE);
    for (;;) {
        op_context * context = nullptr;
        {
            std::unique_lock<std::mutex> lock(issue_mu_);
            issue_cv_.wait(lock, [this] { return issue_stop_ || !issue_q_.empty(); });
            if (issue_q_.empty()) {
                return;   // stop requested and every posted job has run
            }
            context = issue_q_.front();
            issue_q_.pop_front();
        }
        issue_job & job = *context->offload;
        try {
            // Same body as the synchronous issue op, on the job's shadows. Its own catch latches failures and
            // records the message in job.error.
            compute_issue_impl(&job.dst_t, &job.act_t, &job.sel_t, &job.wts_t, 0, 1, context, nullptr, &job);
        } catch (const std::exception & error) {
            job.error = error.what();
        } catch (...) {
            job.error = "expert dispatch issue job failed with an unknown exception";
        }
        {
            std::lock_guard<std::mutex> lock(issue_mu_);
            job.done = true;
            --issue_inflight_;
        }
        issue_done_cv_.notify_all();
    }
}

void graph_dispatcher::issue_drain() {
    if (!issue_thread_started_) {   // flag off, or nothing ever offloaded: no job can be in flight
        return;
    }
    std::unique_lock<std::mutex> lock(issue_mu_);
    issue_done_cv_.wait(lock, [this] { return issue_inflight_ == 0; });
}

void graph_dispatcher::issue_join(op_context * context) {
    if (!context->offload || !context->offload->posted) {
        return;
    }
    pipe_span::Scope span_join(pipe_span::S_ISS_JOIN, context->layer, (uint32_t) context->seq_id, context->group);
    issue_job & job = *context->offload;
    std::string error;
    {
        std::unique_lock<std::mutex> lock(issue_mu_);
        issue_done_cv_.wait(lock, [&job] { return job.done; });
        error = job.error;
    }
    job.posted = false;
    if (!error.empty()) {
        throw std::runtime_error(error);
    }
}

void graph_dispatcher::issue_stop_thread() noexcept {
    try {
        {
            std::lock_guard<std::mutex> lock(issue_mu_);
            issue_stop_ = true;
        }
        issue_cv_.notify_all();
        if (issue_thread_.joinable()) {
            issue_thread_.join();
        }
    } catch (...) {
    }
}

// WP_ASYNC_DECODE_EARLY_RELEASE: release every open decode prepare whose gate execution the device has finished. The
// entries are taken out under decode_mu_ (so each is released once, also against end_decode's backstop); the provider
// release runs with no dispatcher lock held (it takes the provider's mu_). The acquire load orders the device's SIGNAL
// (after the consumer on the compute stream) before the copy-stream page-ins that the caller enqueues afterwards.
size_t graph_dispatcher::decode_early_sweep(pipe_local_experts::provider * local) noexcept {
    std::vector<early_pin> ready;
    try {
        std::lock_guard<std::mutex> lock(decode_mu_);
        for (auto it = decode_early_.begin(); it != decode_early_.end(); ) {
            // done == nullptr: no gate word for this prepare; it is released by end_decode (after its synchronize).
            if (it->done != nullptr && __atomic_load_n(it->done, __ATOMIC_ACQUIRE) >= it->gen) {
                ready.push_back(*it);
                it = decode_early_.erase(it);
            } else {
                ++it;
            }
        }
    } catch (...) {
        return 0;
    }
    for (const early_pin & p : ready) {
        try {
            local->release(p.layer, p.key, nullptr);   // nullptr fence: the consumer is complete (gen_done observed)
        } catch (...) {
        }
    }
    if (!ready.empty()) {
        g_early_released.fetch_add(ready.size(), std::memory_order_relaxed);
    }
    return ready.size();
}

// WP_ASYNC_DECODE_EARLY_RELEASE: a decode prepare failed (no pins taken). Poll the sweep for up to 50 ms, yielding, until
// it frees something. No lock is held across the wait. Returns immediately when no decode prepare is open (nothing to free).
void graph_dispatcher::decode_early_wait(pipe_local_experts::provider * local) noexcept {
    try {
        std::lock_guard<std::mutex> lock(decode_mu_);
        if (decode_early_.empty()) {
            return;
        }
    } catch (...) {
        return;
    }
    g_early_waited.fetch_add(1, std::memory_order_relaxed);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    while (std::chrono::steady_clock::now() < deadline) {
        if (decode_early_sweep(local) > 0) {
            return;
        }
        std::this_thread::yield();
    }
}

void graph_dispatcher::local_prepare_issue(op_context * context, const ggml_tensor * selected_experts, bool decode,
                                           uint64_t decode_gen, std::function<void()> * defer) {
    require_host_tensors("expert dispatch local prepare", { selected_experts });
    // WP_LOCAL_DEFER_RELEASE / WP_LOCAL_SKIP_WAIT_ADD (local-only): this issue runs after every lower layer's local node
    // was enqueued. Its inputs come from the residual stream, which carries each lower layer's local partial (the
    // shexp + partial sum), so the scheduler runs those local nodes first. release() then records its last-use fence on
    // the compute stream AFTER those nodes, and the pool holds the slots until that fence passes. Pins are dropped here
    // instead of by a CPU wait node. Decode publishes run on the poller: no walk over op_contexts there.
    const bool skip_wait = local_skip_wait_active(selected_experts->ne[1]);
    if (!decode && (local_defer_release_on() || skip_wait)) {
        for (auto & kv : op_contexts) {
            op_context * other = kv.second.get();
            if (other == nullptr || other == context || !other->local_prepared || other->layer >= context->layer) {
                continue;
            }
            // Skip mode: only the same (row group, chunk) stream. Its issue reads that stream's residual rows, which carry
            // this layer's local node. Another group's or chunk's node may not be enqueued yet, so its pins stay until a
            // later issue of their own stream, or the end_decode backstop.
            if (skip_wait && (other->group != context->group || other->chunk_index != context->chunk_index)) {
                continue;
            }
            local_release_wait(other);
        }
    }
    pipe_local_experts::provider * local = pipe_local_experts::get_provider();
    if (local == nullptr || !local->has_layer(context->layer)) {
        return;
    }
    if (local_compute_backend_ == nullptr) {
        throw std::runtime_error("WP_LOCAL_EXPERT_OWNER: no GPU compute backend for the local experts");
    }
    if (selected_experts->type != GGML_TYPE_I32 || selected_experts->ne[2] != 1 || selected_experts->ne[3] != 1) {
        throw std::runtime_error("WP_LOCAL_EXPERT_OWNER: selected experts must be I32 [k, n_tokens]");
    }
    const int64_t n_expert_used = selected_experts->ne[0];
    const int64_t n_tokens      = selected_experts->ne[1];
    // All rows of the chunk, phantom rows included: the local node computes every row, so every expert it
    // touches must be resident.
    std::vector<int32_t> ids;
    ids.reserve((size_t) (n_expert_used * n_tokens));
    if (defer != nullptr && selected_experts->nb[0] == sizeof(int32_t) && selected_experts->data != nullptr) {
        // WP_DECODE_HOST_OPT: direct strided reads (same element as ggml_get_i32_1d, which re-derives the 4-D index and
        // goes through a type switch per element).
        const char * base = (const char *) selected_experts->data;
        for (int64_t t = 0; t < n_tokens; ++t) {
            const char * row = base + (size_t) t * selected_experts->nb[1];
            for (int64_t k = 0; k < n_expert_used; ++k) {
                ids.push_back(*(const int32_t *) (row + (size_t) k * sizeof(int32_t)));
            }
        }
    } else {
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < n_expert_used; ++k) {
                ids.push_back(ggml_get_i32_1d(selected_experts, (int) (t * n_expert_used + k)));
            }
        }
    }
    // The same context is issued again while its previous prepare is still open: its wait never ran (the
    // graph execution that issued it was cut short). The previous graph has finished, so its local node is
    // done; release its pins now, before this prepare can reuse the (layer, slot) offset tables or the arena.
    if (!decode && context->local_prepared) {
        const uint64_t n = ++local_stale_releases_;
        if (n <= 16) {
            std::fprintf(stderr, "WP_LOCAL_EXPERT_OWNER: stale prepare released (no wait ran): layer=%d group=%d "
                         "chunk=%d count=%llu\n", context->layer, (int) context->group, (int) context->chunk_index,
                         (unsigned long long) n);
        }
        if (async_issue_decode_on()) {
            // WP_ASYNC_ISSUE_DECODE: no fence here. This runs on the poller too, and a compute-stream fence recorded behind
            // gates still outstanding stalls the copy-stream page-ins that wait on it. Keep the pin; end_decode releases it
            // after its synchronize (stale_pins_).
            const std::pair<int32_t, uint64_t> pin{ context->layer, context->local_key };
            context->local_prepared = false;
            std::lock_guard<std::mutex> lock(decode_mu_);
            stale_pins_.push_back(pin);
        } else {
            local_release_wait(context);
        }
    }
    // Unique per prepare; the paired wait passes the same key to release(). local_prepared is set only after
    // prepare() returns, so a throwing prepare (which holds no pins) leaves no key behind.
    const uint64_t key = next_local_key().fetch_add(1, std::memory_order_relaxed);
    // Same slot the local node of this issue reads (llama-graph build_local_experts_partial).
    const int slot = local_offset_slot(context->group, context->chunk_index);
    if (decode && decode_early_on()) {
        // WP_ASYNC_DECODE_EARLY_RELEASE: the single release path for decode pins. The previous prepare of this gate is NOT
        // released here. The sweep runs before every decode prepare and releases each open prepare whose gate execution has
        // completed (done == nullptr: no gate word, so the pin waits for end_decode).
        const uint64_t * done = local->decode_gen_done_word(context->layer, slot);
        decode_early_sweep(local);
        pipe_span::Scope span_local(pipe_span::S_ISS_LOCAL_PREP, context->layer, 0, context->group);
        pipe_local_experts::tl_prep_origin = pipe_local_experts::PREP_DECODE_EARLY;
        try {
            local->prepare(context->layer, key, slot, ids.empty() ? nullptr : ids.data(), n_expert_used,
                           n_tokens, local_compute_backend_);
        } catch (const std::exception &) {
            // The provider throws before taking any pin, so a retry is safe. Wait for the device to finish an
            // execution (bounded), sweep, retry once; a second failure goes to the caller as before.
            decode_early_wait(local);
            local->prepare(context->layer, key, slot, ids.empty() ? nullptr : ids.data(), n_expert_used,
                           n_tokens, local_compute_backend_);
        }
        std::lock_guard<std::mutex> lock(decode_mu_);
        decode_early_.push_back(early_pin{ context->layer, slot, decode_gen, key, done });
        const uint64_t live = decode_early_.size();
        uint64_t cur = g_early_max_live.load(std::memory_order_relaxed);
        while (live > cur && !g_early_max_live.compare_exchange_weak(cur, live, std::memory_order_relaxed)) {
        }
        return;   // no wait pairing (mode 2) and no prefetch from the poller thread
    }
    if (decode) {
        // WP_ASYNC_DECODE_EARLY_RELEASE off only (the early path above returns for every decode prepare when it is on).
        // Decode publish: the previous prepare of this (layer, slot) is released here, before the new one. Its local
        // node ran before this prepare: the publish of this execution comes after the previous execution's local node
        // in device stream order, and the poller only sees it once the device has run that publish.
        const std::pair<int32_t, int> ls{ context->layer, slot };
        uint64_t prev = 0;
        {
            std::lock_guard<std::mutex> lock(decode_mu_);
            const auto it = decode_pin_key_.find(ls);
            if (it != decode_pin_key_.end()) {
                prev = it->second;
                decode_pin_key_.erase(it);
            }
        }
        if (prev != 0) {
            local->release(context->layer, prev, local_compute_backend_);
        }
        pipe_span::Scope span_local(pipe_span::S_ISS_LOCAL_PREP, context->layer, 0, context->group);
        pipe_local_experts::tl_prep_origin = pipe_local_experts::PREP_DECODE_PINKEY;
        local->prepare(context->layer, key, slot, ids.empty() ? nullptr : ids.data(), n_expert_used,
                       n_tokens, local_compute_backend_);
        std::lock_guard<std::mutex> lock(decode_mu_);
        decode_pin_key_[ls] = key;   // recorded only after prepare() returned: a throwing prepare holds no pins
        return;   // no wait pairing (mode 2) and no prefetch from the poller thread
    }
    {
        if (async_issue_decode_on() && async_decode_sized(n_tokens)) {
            // WP_ASYNC_ISSUE_DECODE: a sync-origin prepare of a decode-sized issue. A published decode step must not reach
            // here (its prepare is the decode one in async_consume); the counter should stay 0 for published steps.
            g_sync_prep_async_on.fetch_add(1, std::memory_order_relaxed);
            if (tl_in_async_consume) {
                // The poller thread must never take a sync-origin prepare (no fence/wait pairing there): one-time error.
                static std::atomic<bool> logged{ false };
                if (!logged.exchange(true)) {
                    std::fprintf(stderr, "WP_ASYNC_ISSUE_DECODE: ERROR sync-origin local prepare ran on the poller thread "
                                 "(layer=%d group=%d chunk=%d n_tokens=%lld); the decode prepare did not succeed\n",
                                 context->layer, (int) context->group, (int) context->chunk_index,
                                 (long long) n_tokens);
                }
            }
        }
        // WP_DECODE_HOST_OPT: hand the provider call to the caller as a closure (see the header). Not with the fallback
        // release (it walks op_contexts and synchronizes the backend, graph-thread only).
        if (defer != nullptr && !decode_fallback_release_on()) {
            *defer = [this, context, local, key, slot, n_expert_used, n_tokens, ids = std::move(ids)]() {
                {
                    pipe_span::Scope span_local(pipe_span::S_ISS_LOCAL_PREP, context->layer, 0, context->group);
                    pipe_local_experts::tl_prep_origin = pipe_local_experts::PREP_SYNC_CPU;
                    local->prepare(context->layer, key, slot, ids.empty() ? nullptr : ids.data(), n_expert_used,
                                   n_tokens, local_compute_backend_);
                }
                context->local_key      = key;
                context->local_prepared = true;
                local_predict_prefetch(context->layer);
            };
            return;
        }
        pipe_span::Scope span_local(pipe_span::S_ISS_LOCAL_PREP, context->layer, 0, context->group);
        pipe_local_experts::tl_prep_origin = pipe_local_experts::PREP_SYNC_CPU;
        try {
            local->prepare(context->layer, key, slot, ids.empty() ? nullptr : ids.data(), n_expert_used,
                           n_tokens, local_compute_backend_);
        } catch (const std::exception &) {
            // WP_ASYNC_DECODE_FALLBACK_RELEASE (default off): the throw took no pins, so free the lower layers' sync
            // prepares that are provably done, then retry once. Otherwise the error goes to the caller as before.
            if (!decode_fallback_release_on() || local_compute_backend_ == nullptr) {
                throw;
            }
            release_lower_sync_prepares(context);
            local->prepare(context->layer, key, slot, ids.empty() ? nullptr : ids.data(), n_expert_used,
                           n_tokens, local_compute_backend_);
        }
    }
    context->local_key      = key;
    context->local_prepared = true;
    local_predict_prefetch(context->layer);
}

void graph_dispatcher::local_release_wait(op_context * context) {
    if (!context->local_prepared) {
        return;
    }
    context->local_prepared = false;
    if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
        pipe_span::Scope span_rel(pipe_span::S_WAIT_LOCAL_REL, context->layer, 0, context->group);
        local->release(context->layer, context->local_key, local_compute_backend_);
    }
    local_predict_prefetch(context->layer);
}

void graph_dispatcher::local_predict_prefetch(int32_t layer) {
    if (!local_predict_prefetch_on()) {
        return;
    }
    pipe_local_experts::provider * local = pipe_local_experts::get_provider();
    if (local == nullptr) {
        return;
    }
    try {
        // Entries for (layer, layer + 2] are due now; entries at or before this layer are stale and dropped.
        std::vector<std::pair<int32_t, std::vector<int32_t>>> due;
        {
            std::lock_guard<std::mutex> lock(pred_mutex_);
            for (auto it = pred_ready_.begin(); it != pred_ready_.end(); ) {
                const int32_t target = it->first;
                if (target <= layer) {
                    it = pred_ready_.erase(it);
                } else if (target <= layer + 2) {
                    due.emplace_back(target, std::move(it->second.experts));
                    it = pred_ready_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto & d : due) {
            if (!local->has_layer(d.first)) {
                continue;
            }
            s_local_predict_calls.fetch_add(1, std::memory_order_relaxed);
            const size_t n = local->prefetch_experts(d.first, d.second);
            s_local_predict_submitted.fetch_add((uint64_t) n, std::memory_order_relaxed);
        }
    } catch (...) {
        // Prefetch is best-effort: never throw into the graph thread.
    }
}

// WP_ASYNC_DECODE_FALLBACK_RELEASE=1 (read once, default off): a sync prepare failed for pool slots. Release the open sync
// prepares of LOWER layers, whose pins no later graph work can still need, then the caller retries once.
// Safety: (1) ggml_backend_synchronize(local_compute_backend_) completes every op enqueued so far, so each local node
// already enqueued has finished. (2) For layer L' < L, local(L') was enqueued before this issue op: the residual
// stream feeds layer L from layer L' through its local node, so this issue's inputs depend on it and the scheduler
// enqueues it first. Same-layer contexts (other group/chunk) are excluded. Caveat: (2) assumes the chain of layers is
// linear in the graph; a side branch that skips local(L') would break it. Caveat: the synchronize waits for device
// gates of this step that are published later on this thread, so it can stall to a gate timeout. Diagnostic only.
void graph_dispatcher::release_lower_sync_prepares(op_context * context) {
    GGML_ASSERT(context != nullptr && local_compute_backend_ != nullptr);
    ggml_backend_synchronize(local_compute_backend_);
    uint64_t n = 0;
    for (auto & kv : op_contexts) {
        op_context * other = kv.second.get();
        if (other == nullptr || other == context || !other->local_prepared || other->layer >= context->layer) {
            continue;
        }
        local_release_wait(other);
        ++n;
    }
    g_fallback_released.fetch_add(n, std::memory_order_relaxed);
}

void graph_dispatcher::local_release_leaked() noexcept {
    // WP_ASYNC_ISSUE_DECODE: the open prepare of each decode (layer, slot) has no wait. They are NOT released here:
    // with the async issue the host finishes llama_decode while the GPU is still working through the step's layers
    // (seen live: end_decode ran at layer 41 of 48), so a release now would (a) drop pins of layers the GPU has not
    // computed yet and (b) record its fence on the compute stream behind the gates still spinning for this step,
    // stalling every later copy-stream page-in into those slots until a gate times out. Each pin is released by the
    // next prepare of the same (layer, slot), which only runs after this step's GPU work is complete.
    // UPDATE: end_decode now synchronizes the compute backend first under WP_ASYNC_ISSUE_DECODE, so the step's GPU
    // work IS complete here; release with NO fence (nullptr backend): a compute-stream fence is unnecessary, and the
    // pool would otherwise hold a whole step of pins (48 layers) on top of the next step's -> slot exhaustion.
    try {
        std::vector<std::pair<std::pair<int32_t, int>, uint64_t>> open;
        std::vector<early_pin> early;
        std::vector<std::pair<int32_t, uint64_t>> stale;
        {
            std::lock_guard<std::mutex> lock(decode_mu_);
            for (const auto & kv : decode_pin_key_) {
                open.push_back(kv);
            }
            decode_pin_key_.clear();
            // WP_ASYNC_DECODE_EARLY_RELEASE: entries still open here were not released by the sweep. Taken out under the
            // lock, so the sweep cannot release them a second time.
            early.swap(decode_early_);
            // WP_ASYNC_ISSUE_DECODE: stale sync prepares deferred by local_prepare_issue (no fence there).
            stale.swap(stale_pins_);
        }
        pipe_local_experts::provider * local = pipe_local_experts::get_provider();
        for (const auto & kv : open) {
            if (local != nullptr) {
                local->release(kv.first.first, kv.second, async_issue_decode_on() ? nullptr : local_compute_backend_);
            }
        }
        for (const early_pin & p : early) {
            if (local != nullptr) {
                local->release(p.layer, p.key, nullptr);
            }
        }
        for (const auto & p : stale) {
            if (local != nullptr) {
                local->release(p.first, p.second, nullptr);
            }
        }
    } catch (...) {
    }
    for (auto & kv : op_contexts) {
        op_context * context = kv.second.get();
        if (context == nullptr || !context->local_prepared) {
            continue;
        }
        const uint64_t n = ++local_leaked_releases_;
        // Local-only skip mode: the last layer of every forward is released here by design (no wait exists), not a leak.
        if (n <= 16 && !(remote.local_skip_wait_add() && !issue_offload_enabled())) {
            std::fprintf(stderr, "WP_LOCAL_EXPERT_OWNER: end_decode backstop released a prepare with no wait: "
                         "layer=%d group=%d chunk=%d count=%llu\n", context->layer, (int) context->group,
                         (int) context->chunk_index, (unsigned long long) n);
        }
        try {
            if (async_issue_decode_on()) {
                // WP_ASYNC_ISSUE_DECODE: the sync above completed the step's compute work, so no fence on compute.
                context->local_prepared = false;
                if (pipe_local_experts::provider * local = pipe_local_experts::get_provider()) {
                    local->release(context->layer, context->local_key, nullptr);
                }
                local_predict_prefetch(context->layer);
            } else {
                local_release_wait(context);
            }
        } catch (...) {
            context->local_prepared = false;
        }
    }
}

void graph_dispatcher::compute_issue_impl(ggml_tensor *       dst,
                                          const ggml_tensor * activations,
                                          const ggml_tensor * selected_experts,
                                          const ggml_tensor * weights,
                                          int                 ith,
                                          int                 nth,
                                          void *              userdata,
                                          const ggml_tensor * score_probs,
                                          issue_job *         job) {
    graph_dispatcher * owner = nullptr;
    try {
        // The op is registered with n_tasks=1, but ggml_graph_plan sizes the
        // split's thread pool from its WIDEST op: when the two chunk waits
        // share a split with their CONCAT (K=2), every pool thread calls in
        // with nth>1. Thread 0 does the work; the rest return to the barrier.
        // Throwing here (as before) fired before `owner` was set, so the
        // failure was never latched and the dispatch slots leaked silently.
        if (ith != 0) {
            return;
        }
        GGML_UNUSED(nth);
        op_context * context = static_cast<op_context *>(userdata);
        if (context == nullptr || context->owner == nullptr) {
            throw std::runtime_error("expert dispatch custom op has no dispatcher");
        }
        owner = context->owner;
        require_host_tensors("expert dispatch issue", { activations, selected_experts, weights, score_probs });
        context->local_only = false;
        if (dispatch_null_probe()) {
            // WP_DISPATCH_NULL timing probe: no plan, pack, send, offload, or open-dispatch state, so the
            // paired compute_wait (which also skips) has nothing to wait on. A GPU-flag (mode 2) slot is
            // published here with a zero result: the consuming kernel spins on that epoch, and no wait
            // node runs to publish it. Only the epoch store and the zero fill below touch shared state.
            // The local node still runs on this path, so its offsets are prepared here (released by the wait).
            owner->local_prepare_issue(context, selected_experts);
            wait_slot * gf_slot = nullptr;
            if (owner->wait_mode(context->layer, activations->ne[1], context->chunk_count, &gf_slot, context->group) == 2) {
                const int64_t n_floats = (context->wire_packed ? (int64_t) owner->remote.n_embd() : activations->ne[0]) *
                                         activations->ne[1];
                const uint64_t epoch = ++gf_slot->seq;
                __atomic_store_n(&gf_slot->ctrl->expect, epoch, __ATOMIC_RELEASE);
                owner->wait_publish_zero(gf_slot, epoch, n_floats);
            }
            if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
                *static_cast<float *>(dst->data) = 0.0f;
            }
            return;
        }
        if (job == nullptr) {
            // WP_ISSUE_OFFLOAD: copy on this thread and post the body to the issue thread, or run it here. The
            // synchronous path first waits for every posted job (one owner of the remote, in graph order).
            wait_slot * probe = nullptr;
            // S0 (WP_ASYNC_ISSUE_GPU=1): packed issues may offload when they carry no full-view tensors.
            const bool packed_offload_ok = !context->wire_packed ||
                (async_issue_gpu_enabled() && context->full_activations == nullptr &&
                 context->full_selected_experts == nullptr && context->full_weights == nullptr);
            if (packed_offload_ok && owner->issue_offload_ok(context, activations, score_probs) &&
                owner->wait_mode(context->layer, activations->ne[1], context->chunk_count, &probe, context->group) != 2) {
                owner->issue_post(context, dst, activations, selected_experts, weights);
                return;
            }
            owner->issue_drain();
        }
        pipe_span::Scope span_issue(pipe_span::S_ISS_OTHER, context->layer, 0, context->group);
        // WP_ISSUE_TRACE (default off): per-call issue timers, see pipe-issue-trace.h.
        wp_issue_trace::call_guard it_guard(context->layer, (uint32_t) activations->ne[1],
                                            (uint32_t) context->chunk_index);
        // WP_WAIT_GPU_FLAG: join the previous layer's background fold (happens-before
        // for the remote state it touched) and surface any GPU spin timeout BEFORE
        // this layer talks to the workers again.
        if (job == nullptr) {   // offloaded: issue_post() did these on the graph thread, before posting
            pipe_span::set_state(pipe_span::S_ISS_DRAIN, context->layer, 0, context->group);
            const uint64_t it_drain = wp_issue_trace::mark();
            owner->wait_drain();
            owner->check_wait_gpu_failures();
            wp_issue_trace::add(wp_issue_trace::PH_WAIT_DRAIN, it_drain);
        }
        // GPU-flag layers must publish exactly once per issue, on EVERY exit path
        // (the consuming kernel is already queued or about to be): armed here,
        // disarmed right before the real fold job is queued at the end of the try.
        // Offloaded issues are never GPU-flag (issue_offload_ok requires mode != 2).
        wait_slot * gf_slot = nullptr;
        // WP_ASYNC_ISSUE_GPU: a job carrying a device epoch is GPU-flag (mode 2) by construction.
        const bool async_job = job != nullptr && job->async_epoch != 0;
        int gf_mode = 0;
        if (async_job && job->async_slot != nullptr) {
            gf_mode = 2;
            gf_slot = job->async_slot;
        } else if (job == nullptr || async_job) {
            gf_mode = owner->wait_mode(context->layer, activations->ne[1], context->chunk_count, &gf_slot,
                                       context->group);
        }
        struct gf_guard_t {
            graph_dispatcher * o;
            wait_slot *        slot;
            uint64_t           epoch;
            int64_t            n_floats;
            bool               armed;
            ~gf_guard_t() {
                if (armed) {
                    o->wait_publish_zero(slot, epoch, n_floats);
                }
            }
        } gf_guard{ owner, gf_slot, 0, 0, false };
        if (gf_mode == 2) {
            gf_guard.n_floats = (context->wire_packed ? (int64_t) owner->remote.n_embd() : activations->ne[0]) *
                                activations->ne[1];
            if (async_job) {
                // The publish kernel already stored ctrl->expect = epoch on the device. Keep the host counter in step.
                gf_guard.epoch = job->async_epoch;
                gf_slot->seq   = job->async_epoch;
            } else {
                if (gf_slot->ring && gf_slot->seq > 0) {
                    // WP_WAIT_RING_SLOTS: the device must have consumed this slot's previous epoch before its data and
                    // expect are rewritten. Host spin on the device ack (pad[2]); a timeout latches and proceeds.
                    const auto t0 = std::chrono::steady_clock::now();
                    while (__atomic_load_n(&gf_slot->ctrl->pad[2], __ATOMIC_ACQUIRE) < gf_slot->seq) {
                        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(wait_timeout_ms())) {
                            owner->latch_failure("expert dispatch: WP_WAIT_RING_SLOTS ack timeout (ring slot not consumed by the device; output is invalid)");
                            std::fprintf(stderr, "expert dispatch: ring ack timeout layer=%d group=%d ring=%d epoch=%llu\n",
                                         context->layer, (int) context->group, gf_slot->ring_index,
                                         (unsigned long long) gf_slot->seq);
                            break;
                        }
                        std::this_thread::yield();
                    }
                }
                gf_guard.epoch = ++gf_slot->seq;
                // Read by the device when the consuming kernel starts; the kernel is
                // only launched after this issue op returns (shexp gate / data deps).
                __atomic_store_n(&gf_slot->ctrl->expect, gf_guard.epoch, __ATOMIC_RELEASE);
            }
            gf_guard.armed = true;
        }
        // WP_LOCAL_PREP_FIRST=1 (default off): the local prepare (page-in issue, tables) runs inline here, before the io
        // lock, the activation pack, the plan and the remote send, so the miss copies start as soon as the routing is on
        // the host. Synchronous issues only (job == nullptr: not offloaded, not a poller decode publish). The remote send
        // is then later by the prepare's host time (its result is off the critical path).
        static const bool local_prep_first = [] {
            const char * e = std::getenv("WP_LOCAL_PREP_FIRST");
            return e != nullptr && e[0] == '1';
        }();
        bool local_prep_done_first = false;
        if (local_prep_first && job == nullptr && owner->local_needs_host_ids(activations->ne[1])) {
            owner->local_prepare_issue(context, selected_experts);
            local_prep_done_first = true;
        }
        const bool trace_layer = owner->layer_trace_ != nullptr &&
                                 (context->chunk_count == 1 || context->chunk_index == 0);
        const bool trace_profile = owner->spine_profile_.active &&
                                   (context->chunk_count == 1 || context->chunk_index == 0);
        const bool layer_profile = owner->spine_layer_profile_.active;
        const bool layer_profile_span = layer_profile &&
                                        (context->chunk_count == 1 || context->chunk_index == 0);
        // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration.
        pipe_span::set_state(pipe_span::S_ISS_IO_LOCK, context->layer, 0, context->group);
        const uint64_t it_io = wp_issue_trace::mark();
        // Offloaded: io_mutex_ belongs to the graph thread for the whole decode (begin_decode), and that thread
        // waits on this job, so the issue thread must not take it.
        std::unique_lock<std::recursive_mutex> io_lock(owner->io_mutex_, std::defer_lock);
        if (job == nullptr) {
            io_lock.lock();
        }
        wp_issue_trace::add(wp_issue_trace::PH_IO_LOCK, it_io);
        if (trace_profile || layer_profile_span) {
            const auto issue_begin = dispatch_clock::now();
            if (trace_profile) {
                owner->spine_profile_issue_begin(issue_begin);
            }
            if (layer_profile_span) {
                owner->spine_layer_profile_issue_begin(context->layer, issue_begin);
            }
        }
        const bool collect_stats = owner->decode_active_;

        const bool wire_packed      = context->wire_packed;
        const int64_t n_embd        = wire_packed ? (int64_t) owner->remote.n_embd() : activations->ne[0];
        const int64_t n_tokens      = activations->ne[1];
        const int64_t n_expert_used = selected_experts->ne[0];
        // Packed: activations is the I8 carrier [row bytes, n_tokens]; dst keeps the f32 [n_embd, n_tokens] shape.
        const bool packed_dims_ok = !wire_packed ||
            (activations->type == GGML_TYPE_I8 &&
             activations->ne[0] == (int64_t) pipe_expert_wire_row_bytes((int32_t) n_embd) &&
             dst->type == GGML_TYPE_F32 && dst->ne[0] == n_embd && dst->ne[1] == n_tokens);
        const bool shapes_match =
            packed_dims_ok && n_embd == owner->remote.n_embd() && n_tokens > 0 &&
            activations->ne[2] == 1 && activations->ne[3] == 1 &&
            selected_experts->ne[1] == n_tokens &&
            selected_experts->ne[2] == 1 && selected_experts->ne[3] == 1 &&
            weights->ne[0] == 1 && weights->ne[1] == n_expert_used &&
            weights->ne[2] == n_tokens && weights->ne[3] == 1;
        if (!shapes_match) {
            throw std::runtime_error("expert dispatch issue op input shapes do not match");
        }

        context->deferred_hints = nullptr;   // never carry a stale deferred hint block into this issue
        // WP_ROUTING_COUNTS_DUMP (diagnostics only): count router selections. Before every early return below.
        static const bool routing_counts_on = routing_counts_enabled();
        if (routing_counts_on) {
            routing_counts_record(selected_experts, context->layer);
        }
        // WP_LOCAL_DEVTABLE_CACHE: the local provider's placement histogram (counting only; never throws out of here).
        if (pipe_local_experts::provider * lp = pipe_local_experts::get_provider();
                lp != nullptr && lp->wants_routing() && lp->has_layer(context->layer) &&
                selected_experts->type == GGML_TYPE_I32 && selected_experts->data != nullptr) {
            thread_local std::vector<int32_t> hist_ids;
            const int64_t k  = selected_experts->ne[0];
            const int64_t nt = selected_experts->ne[1];
            hist_ids.resize((size_t) (k * nt));
            const char * base = (const char *) selected_experts->data;
            for (int64_t t = 0; t < nt; ++t) {
                const char * row = base + (size_t) t * selected_experts->nb[1];
                for (int64_t j = 0; j < k; ++j) {
                    hist_ids[(size_t) (t * k + j)] = *(const int32_t *) (row + (size_t) j * selected_experts->nb[0]);
                }
            }
            lp->note_routing(context->layer, hist_ids.data(), k * nt);
        }

        // WP_LOCAL_EXPERT_OWNER (pipe-local-experts.h): make this chunk's local experts resident before the
        // local masked node runs. Runs for every chunk, including local_only (no remote assignment), and
        // before the remote-assignment path below. Also on the failed / open-dispatch returns that follow.
        // WP_ASYNC_ISSUE_GPU: no host ids needed when the provider is absent or needs_ids() is false.
        // WP_LOCAL_PREP_AFTER_SEND=1 (default off): defer the prepare until right after begin_dispatch (the worker
        // round trip is on the critical path). Every return between here and begin_dispatch runs run_local_prep().
        static const bool local_prep_after_send = [] {
            const char * e = std::getenv("WP_LOCAL_PREP_AFTER_SEND");
            return e != nullptr && e[0] == '1';
        }();
        bool local_prep_pending = false;
        auto run_local_prep = [&]() {
            if (local_prep_pending) {
                local_prep_pending = false;
                owner->local_prepare_issue(context, selected_experts);
            }
        };
        // WP_ASYNC_ISSUE_DECODE: a poller decode publish (async_consume) already ran its decode prepare (job->decode_prepared).
        // A second, sync prepare here would pin the same experts again with no wait to release it. Skipped on both branches.
        // WP_LOCAL_PREP_FIRST: a prepare that already ran above counts as done here (no second prepare, no pending one).
        const bool decode_prepared = (job != nullptr && job->decode_prepared) || local_prep_done_first;
        // WP_DECODE_HOST_OPT=1: the sync prepare runs on the prep helper thread, overlapped with ACT/PLAN/send of this layer.
        // Joined on EVERY exit of this scope (normal, early return, throw), before the op returns and the local node can run.
        // An error from the helper is rethrown here (as the inline prepare would have), unless another is already in flight.
        struct prep_join_t {
            std::shared_ptr<prep_helper::task> t;
            ~prep_join_t() noexcept(false) {
                if (!t) {
                    return;
                }
                const std::exception_ptr e = prep_helper::wait(t);
                t.reset();
                if (e && std::uncaught_exceptions() == 0) {
                    std::rethrow_exception(e);
                }
            }
        } prep_join;
        const bool host_opt_prep = decode_host_opt_on();
        if (host_opt_prep) {
            if (!decode_prepared && owner->local_needs_host_ids(activations->ne[1])) {
                std::function<void()> deferred;
                owner->local_prepare_issue(context, selected_experts, false, 0, &deferred);
                if (deferred) {
                    prep_join.t = prep_helper::get().submit(std::move(deferred));
                }
            }
        } else if (local_prep_after_send) {
            local_prep_pending = !decode_prepared && owner->local_needs_host_ids(activations->ne[1]);
        } else if (!decode_prepared && owner->local_needs_host_ids(activations->ne[1])) {
            owner->local_prepare_issue(context, selected_experts);
        }

        if (owner->failed()) {
            if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
                *static_cast<float *>(dst->data) = 0.0f;
            }
            run_local_prep();
            return;
        }
        if (context->handle != 0 && owner->remote.has_open_dispatch(context->handle)) {
            if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
                *static_cast<float *>(dst->data) = 0.0f;
            }
            run_local_prep();
            return;
        }

        pipe_span::set_state(pipe_span::S_ISS_ACT, context->layer, 0, context->group);
        const uint64_t it_act = wp_issue_trace::mark();
        // Reused across calls (it is only read synchronously, by reference, below): a fresh vector of a prefill
        // ubatch's activations (84 MiB at 8192 x 2560) is a new mmap, zero-filled and page-faulted on every layer.
        thread_local std::vector<float> sync_wire_activations;
        std::vector<float> & wire_activations = job != nullptr ? job->act : sync_wire_activations;
        // WP_ISSUE_GPU_PACK: the wire bytes come from the GPU pack node; no f32 copy is made (wire_activations stays
        // unused and begin_dispatch gets the empty vector below).
        static const std::vector<float> no_wire_activations;
        thread_local std::vector<uint8_t> sync_wire_packed;
        const uint8_t * wire_packed_ptr = nullptr;
        const dispatch_clock::time_point pack_start =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};
        if (wire_packed) {
            sync_wire_packed.resize((size_t) n_tokens * (size_t) pipe_expert_wire_row_bytes((int32_t) n_embd));
            std::memcpy(sync_wire_packed.data(), activations->data, sync_wire_packed.size());
            wire_packed_ptr = sync_wire_packed.data();
        } else if (job == nullptr) {   // offloaded: issue_post() copied the activations into job->act
            wire_activations.resize((size_t) n_embd * (size_t) n_tokens);
            if (ggml_is_contiguous(activations)) {
                std::memcpy(wire_activations.data(), activations->data,
                            wire_activations.size() * sizeof(float));
            } else {
                for (size_t i = 0; i < wire_activations.size(); ++i) {
                    wire_activations[i] = ggml_get_f32_1d(activations, (int) i);
                }
            }
        }
        const dispatch_clock::time_point pack_end =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};
        wp_issue_trace::add(wp_issue_trace::PH_ACT_COPY, it_act);

        const auto make_assignments = [&](const ggml_tensor * selected,
                                          const ggml_tensor * route_weights,
                                          int64_t             route_tokens,
                                          int64_t             token_offset) {
            // Flat build (same output as the former std::map/std::set version: experts in ascending id order,
            // one dense weight row per expert, zeros for tokens that did not pick it, phantom rows skipped,
            // repeated expert per token rejected). Direct reads when the inputs are contiguous I32/F32.
            // Strided direct reads (selected is usually a top-k VIEW of an argsort, so not contiguous): element
            // (slot, token) of selected [n_expert_used, n_tokens] and of weights [1, n_expert_used, n_tokens],
            // the same element ggml_get_*_1d(t, token * n_expert_used + slot) returns.
            const bool flat_ok = selected->type == GGML_TYPE_I32 && route_weights->type == GGML_TYPE_F32 &&
                                 selected->ne[0] == n_expert_used && route_weights->ne[0] == 1 &&
                                 route_weights->ne[1] == n_expert_used;
            const char * sel_base = (const char *) selected->data;
            const char * wt_base  = (const char *) route_weights->data;
            const size_t sel_nb0 = selected->nb[0], sel_nb1 = selected->nb[1];
            const size_t wt_nb1  = route_weights->nb[1], wt_nb2 = route_weights->nb[2];
            const auto sel_at = [&](int index) -> int32_t {
                if (!flat_ok) {
                    return ggml_get_i32_1d(selected, index);
                }
                const int64_t t = index / n_expert_used, k = index % n_expert_used;
                return *(const int32_t *) (sel_base + (size_t) k * sel_nb0 + (size_t) t * sel_nb1);
            };
            const auto wt_at = [&](int index) -> float {
                if (!flat_ok) {
                    return ggml_get_f32_1d(route_weights, index);
                }
                const int64_t t = index / n_expert_used, k = index % n_expert_used;
                return *(const float *) (wt_base + (size_t) k * wt_nb1 + (size_t) t * wt_nb2);
            };
            thread_local std::vector<int32_t> expert_slot;   // expert id -> index into `result`, -1 = unused
            thread_local std::vector<uint8_t> expert_used;
            // WP_LOCAL_EXPERT_OWNER: local experts are never assigned (empty table = none local).
            const std::vector<uint8_t> & local_table = owner->remote.local_expert_mask(context->layer);
            const auto is_local = [&local_table](int32_t e) {
                return !local_table.empty() && (size_t) e < local_table.size() && local_table[(size_t) e] != 0;
            };
            int32_t max_expert = -1;
            for (int64_t token = 0; token < route_tokens; ++token) {
                if (owner->is_phantom_row(token + token_offset)) {
                    continue;
                }
                for (int64_t slot = 0; slot < n_expert_used; ++slot) {
                    const int     index  = (int) (token * n_expert_used + slot);
                    const int32_t expert = sel_at(index);
                    if (expert < 0) {
                        throw std::runtime_error("expert dispatch received a negative expert id");
                    }
                    for (int64_t prev = 0; prev < slot; ++prev) {
                        if (sel_at((int) (token * n_expert_used + prev)) == expert) {
                            throw std::runtime_error("expert dispatch received a repeated expert for one token");
                        }
                    }
                    if (is_local(expert)) {
                        continue;
                    }
                    if (expert > max_expert) {
                        max_expert = expert;
                        if ((size_t) expert >= expert_used.size()) {
                            expert_used.resize((size_t) expert + 1, 0);
                        }
                    }
                    expert_used[(size_t) expert] = 1;
                }
            }
            std::vector<pipe_expert_assignment> result;
            if (expert_slot.size() < expert_used.size()) {
                expert_slot.resize(expert_used.size(), -1);
            }
            for (int32_t e = 0; e <= max_expert; ++e) {
                if (expert_used[(size_t) e] != 0) {
                    expert_slot[(size_t) e] = (int32_t) result.size();
                    pipe_expert_assignment a;
                    a.expert_id = e;
                    a.weights.assign((size_t) route_tokens, 0.0f);
                    result.push_back(std::move(a));
                }
            }
            for (int64_t token = 0; token < route_tokens; ++token) {
                if (owner->is_phantom_row(token + token_offset)) {
                    continue;
                }
                for (int64_t slot = 0; slot < n_expert_used; ++slot) {
                    const int index = (int) (token * n_expert_used + slot);
                    if (is_local(sel_at(index))) {
                        continue;
                    }
                    result[(size_t) expert_slot[(size_t) sel_at(index)]].weights[(size_t) token] = wt_at(index);
                }
            }
            for (int32_t e = 0; e <= max_expert; ++e) {   // leave the tables clean for the next call
                expert_used[(size_t) e] = 0;
                expert_slot[(size_t) e] = -1;
            }
            return result;
        };

        const uint64_t it_asg = wp_issue_trace::mark();
        std::vector<pipe_expert_assignment> assignments =
            make_assignments(selected_experts, weights, n_tokens, context->token_offset);
        wp_issue_trace::add(wp_issue_trace::PH_ASSIGN_CHUNK, it_asg);

        std::vector<pipe_expert_assignment> full_assignments;
        // WP_SPINE_ROW_GROUPS: keeps the group's own assignments for the request while
        // the hint block runs over the union (see rg_union below).
        std::vector<pipe_expert_assignment> rg_group_assignments;
        std::unique_ptr<ggml_context, void (*)(ggml_context *)> rg_union_ctx(nullptr, ggml_free);
        std::function<void()> post_send_hints; // WP_ISSUE_HINTS_AFTER_SEND
        bool hints_to_wait = false;            // WP_DECODE_DEFER_HINTS: post_send_hints runs in wait_core, not here
        const std::vector<pipe_expert_assignment> * layer_assignments = nullptr;
        uint32_t layer_n_tokens = 0;
        if (context->chunk_index == 0) {
            const ggml_tensor * ctx_full_activations = job != nullptr ? job->full_act_p : context->full_activations;
            const ggml_tensor * ctx_full_selected = job != nullptr ? job->full_sel_p : context->full_selected_experts;
            const ggml_tensor * ctx_full_weights = job != nullptr ? job->full_wts_p : context->full_weights;
            const ggml_tensor * full_activations = ctx_full_activations != nullptr
                ? ctx_full_activations : activations;
            const ggml_tensor * full_selected = ctx_full_selected != nullptr
                ? ctx_full_selected : selected_experts;
            const ggml_tensor * full_weights = ctx_full_weights != nullptr
                ? ctx_full_weights : weights;
            int64_t full_tokens = full_activations->ne[1];
            // One chunk, no row groups: the "full" layer view IS this chunk, so its activations and assignments are
            // the ones already built above. Reuse them instead of copying the activations and re-routing a second
            // time (at a prefill ubatch of 8192 tokens that was ~35 ms + ~12 ms per layer). The hint block only reads
            // the activation snapshot for the decode predictor and debug dumps, so a prefill-sized ubatch skips it.
            // A prefill-sized row group (WP_SPINE_ROW_GROUPS on a qwen4exp prefill ubatch) is treated the same: its
            // own rows are the request, and the per-layer hints (layer-ahead prefetch, routing notes) are emitted
            // by group A over A's rows, without the decode-sized A|B union the hint stash below builds.
            const bool rg_big = context->group >= 0 && context->chunk_count == 1 &&
                                (full_tokens > k_pipe_decode_max_tokens || context->async_decode_built) &&
                                full_activations == activations && full_selected == selected_experts &&
                                full_weights == weights;
            const bool single_full = (context->chunk_count == 1 && context->group < 0 &&
                                      full_activations == activations && full_selected == selected_experts &&
                                      full_weights == weights) || rg_big;
            // WP_ASYNC_ISSUE_DECODE: a decode publish is packed (no f32 wire view); its hint/trace consumers are
            // rejected at build time (async_publish_ok), so the full wire view is skipped like a prefill ubatch's.
            const bool skip_full_wire = single_full && (full_tokens > k_pipe_decode_max_tokens || context->async_decode_built);
            if (wire_packed && !skip_full_wire) {
                throw std::logic_error("expert dispatch packed issue needs the single full view");
            }
            const uint64_t it_fa = wp_issue_trace::mark();
            std::vector<float> full_wire_activations(skip_full_wire ? 0 : (size_t) n_embd * (size_t) full_tokens);
            if (skip_full_wire) {
            } else if (single_full) {
                std::memcpy(full_wire_activations.data(), wire_activations.data(),
                            full_wire_activations.size() * sizeof(float));
            } else if (ggml_is_contiguous(full_activations)) {
                std::memcpy(full_wire_activations.data(), full_activations->data,
                            full_wire_activations.size() * sizeof(float));
            } else {
                for (size_t i = 0; i < full_wire_activations.size(); ++i) {
                    full_wire_activations[i] = ggml_get_f32_1d(full_activations, (int) i);
                }
            }
            wp_issue_trace::add(wp_issue_trace::PH_FULL_ACT_COPY, it_fa);
            const uint64_t it_af = wp_issue_trace::mark();
            if (!single_full) {
                full_assignments = make_assignments(full_selected, full_weights, full_tokens, 0);
            }
            wp_issue_trace::add(wp_issue_trace::PH_ASSIGN_FULL, it_af);
            layer_assignments = single_full ? &assignments : &full_assignments;
            // what the hint block reads as the layer's assignments (row groups below may swap full_assignments)
            const std::vector<pipe_expert_assignment> * hint_assignments = single_full ? &assignments : &full_assignments;
            layer_n_tokens = (uint32_t) full_tokens;

            // WP_SPINE_ROW_GROUPS: predictor/hint bookkeeping is per LAYER, not per group.
            // Group A (issued first for the layer) stashes its routing and emits nothing.
            // The last group (issued last) emits the hints ONCE over the union of all groups'
            // rows (token order A then B). Without a stash (A not issued) B uses its own
            // rows only. The request (begin_dispatch) always carries the group's own rows.
            const bool rg_stage   = context->group >= 0 && !rg_big;
            const int32_t rg_last = row_group_lanes(full_tokens) - 1;
            const bool hint_owner = rg_big ? context->group == 0 : (!rg_stage || context->group >= rg_last);
            if (rg_stage && context->group == 0) {
                rg_hint_stash & st = owner->rg_hint_stash_;
                st.layer    = context->layer;
                st.n_tokens = full_tokens;
                st.wire     = full_wire_activations;
                st.selected.resize((size_t) ggml_nelements(full_selected));
                st.weights.resize((size_t) ggml_nelements(full_weights));
                for (size_t i = 0; i < st.selected.size(); ++i) {
                    st.selected[i] = ggml_get_i32_1d(full_selected, (int) i);
                }
                for (size_t i = 0; i < st.weights.size(); ++i) {
                    st.weights[i] = ggml_get_f32_1d(full_weights, (int) i);
                }
            }
            // Middle lanes (0 < group < last) append their rows to the stash that lane 0 started.
            if (rg_stage && context->group > 0 && context->group < rg_last && owner->rg_hint_stash_.layer == context->layer) {
                rg_hint_stash & st = owner->rg_hint_stash_;
                const size_t sel0 = st.selected.size();
                const size_t wt0  = st.weights.size();
                const size_t nsel = (size_t) ggml_nelements(full_selected);
                const size_t nwt  = (size_t) ggml_nelements(full_weights);
                st.n_tokens += full_tokens;
                st.wire.insert(st.wire.end(), full_wire_activations.begin(), full_wire_activations.end());
                st.selected.resize(sel0 + nsel);
                st.weights.resize(wt0 + nwt);
                for (size_t i = 0; i < nsel; ++i) {
                    st.selected[sel0 + i] = ggml_get_i32_1d(full_selected, (int) i);
                }
                for (size_t i = 0; i < nwt; ++i) {
                    st.weights[wt0 + i] = ggml_get_f32_1d(full_weights, (int) i);
                }
            }
            // The last lane emits over the union of the stashed lanes and its own rows (two lanes: A | B, as before).
            if (rg_stage && context->group >= rg_last && owner->rg_hint_stash_.layer == context->layer) {
                rg_hint_stash & st = owner->rg_hint_stash_;
                const int64_t n_a     = st.n_tokens;
                const int64_t n_b     = full_tokens;
                const int64_t R       = n_a + n_b;
                const int64_t n_sel_a = (int64_t) st.selected.size();
                const int64_t n_wt_a  = (int64_t) st.weights.size();
                const int64_t n_sel_b = ggml_nelements(full_selected);
                const int64_t n_wt_b  = ggml_nelements(full_weights);
                ggml_init_params ip = {};
                ip.mem_size = 4 * ggml_tensor_overhead() + (size_t) (n_sel_a + n_sel_b + n_wt_a + n_wt_b) * 4 + 4096;
                ip.no_alloc = false;
                ggml_context * uctx = ggml_init(ip);
                if (uctx != nullptr) {
                    rg_union_ctx.reset(uctx);
                    ggml_tensor * u_sel = ggml_new_tensor_2d(uctx, GGML_TYPE_I32, n_expert_used, R);
                    ggml_tensor * u_wt  = ggml_new_tensor_3d(uctx, GGML_TYPE_F32, 1, n_expert_used, R);
                    for (int64_t i = 0; i < n_sel_a; ++i) {
                        ggml_set_i32_1d(u_sel, (int) i, st.selected[(size_t) i]);
                    }
                    for (int64_t i = 0; i < n_sel_b; ++i) {
                        ggml_set_i32_1d(u_sel, (int) (n_sel_a + i), ggml_get_i32_1d(full_selected, (int) i));
                    }
                    for (int64_t i = 0; i < n_wt_a; ++i) {
                        ggml_set_f32_1d(u_wt, (int) i, st.weights[(size_t) i]);
                    }
                    for (int64_t i = 0; i < n_wt_b; ++i) {
                        ggml_set_f32_1d(u_wt, (int) (n_wt_a + i), ggml_get_f32_1d(full_weights, (int) i));
                    }
                    std::vector<pipe_expert_assignment> union_assignments = make_assignments(u_sel, u_wt, R, 0);
                    std::vector<float> union_wire(st.wire);
                    union_wire.insert(union_wire.end(), full_wire_activations.begin(), full_wire_activations.end());

                    rg_group_assignments   = std::move(full_assignments);
                    full_assignments       = std::move(union_assignments);
                    full_wire_activations  = std::move(union_wire);
                    full_selected          = u_sel;
                    full_weights           = u_wt;
                    full_tokens            = R;
                    layer_assignments      = &rg_group_assignments;
                }
                owner->rg_hint_stash_.layer = -1;
            }
            // WP_ISSUE_HINTS_AFTER_SEND (default ON, 0 restores the old order):
            // the hint bookkeeping used to sit in front of begin_dispatch (issue_v
            // mean 18.9 ms/step vs median 6). Move the parts that never touch a
            // worker socket -- enqueue_prediction (hands the snapshot to the scorer
            // thread), note_dispatched_experts (host state), the probe dump and the
            // routing capture -- to after the request is sent. flush_predicted_hints
            // and prefetch_layer_ahead DO send frames, and send_prefetch_hints
            // declines while a request is in flight unless WP_HINT_INFLIGHT=1, so
            // moving them would silently drop hints (different wire bytes); they
            // follow the send only when WP_HINT_INFLIGHT=1 makes that lossless.
            static const bool hints_after_send = [] {
                const char * e = std::getenv("WP_ISSUE_HINTS_AFTER_SEND");
                return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") != 0;
            }();
            static const bool hint_inflight = [] {
                const char * e = std::getenv("WP_HINT_INFLIGHT");
                return e != nullptr && e[0] == '1';
            }();
            // WP_HINT_FLUSH_AFTER_SEND=1 (default OFF): the pre-send flush and
            // layer-ahead prefetch (hint_pre_flush, ~179 us/call of blocking
            // socket sends) move to after the request frames are sent. Hints are
            // sent in the same order and with the same content; only the request
            // no longer waits behind them. Post-send hints go through the
            // WP_HINT_INFLIGHT path (hint_inflight_scope), because send_prefetch_hints
            // would otherwise decline them while the request is in flight.
            static const bool hint_flush_after_send = [] {
                const char * e = std::getenv("WP_HINT_FLUSH_AFTER_SEND");
                return e != nullptr && e[0] == '1';
            }();
            pipe_span::set_state(pipe_span::S_ISS_HINTS, context->layer, 0, context->group);
            // WP_DECODE_DEFER_HINTS=1: every hint step (pscore_note_step, flush, enqueue, trace, note_dispatched, prefetch)
            // moves, in the same order and with the same content, into wait_core right before it blocks on the worker.
            // Only for the plain graph-thread decode path (the wait runs on this thread, one chunk, no row group). The
            // frames go out via the WP_HINT_INFLIGHT path (as WP_HINT_FLUSH_AFTER_SEND), i.e. after the request frames.
            const bool defer_to_wait = decode_defer_hints_on() && hints_after_send && job == nullptr && gf_mode != 2 &&
                                       context->chunk_count == 1 && context->group < 0 && !rg_stage &&
                                       !context->async_decode_built;
            if (hint_owner && !defer_to_wait) {
                owner->pscore_note_step(context->layer, full_tokens);   // before any enqueue_prediction below
            }
            if (hint_owner) {
                if (!hints_after_send) {
                    if (owner->router2_topm() > 0) {
                        owner->flush_predicted_hints();
                        if (!full_wire_activations.empty()) {
                            owner->enqueue_prediction(context->layer, full_wire_activations, full_tokens);
                        }
                    }
                    if (!full_wire_activations.empty()) owner->trace_layer(context->layer, full_wire_activations, full_tokens, full_selected,
                                       full_weights, n_expert_used);
                    owner->pscore_note_routing(context->layer, full_selected, full_tokens, n_expert_used);
                    owner->note_dispatched_experts(context->layer, *hint_assignments, (uint32_t) full_tokens);
                    if (!full_wire_activations.empty()) ml8_probe_maybe_dump(context->layer, full_wire_activations, full_selected, full_weights,
                                         full_tokens, n_embd, n_expert_used);
                    if (const char * capture_prefix = std::getenv("WP_PREDICT_CAPTURE");
                        capture_prefix != nullptr && capture_prefix[0] != '\0' && !full_wire_activations.empty()) {
                        owner->capture_routing(capture_prefix, context->layer, full_wire_activations,
                                               full_selected, full_tokens, n_expert_used);
                    }
                    if (job == nullptr) {
                        owner->prefetch_layer_ahead(context->layer, (uint32_t) full_tokens);
                    }
                } else {
                    const bool defer_sock = hint_inflight || hint_flush_after_send || defer_to_wait;
                    if (!defer_sock) {
                        // socket-touching hints stay ahead of the send (in_flight == 0)
                        // flush before enqueue, as before
                        const uint64_t it_hf = wp_issue_trace::mark();
                        if (owner->router2_topm() > 0) {
                            owner->flush_predicted_hints();
                        }
                        wp_issue_trace::add(wp_issue_trace::PH_HINT_PRE_FLUSH, it_hf);
                        const uint64_t it_hp = wp_issue_trace::mark();
                        if (job == nullptr) {
                            owner->prefetch_layer_ahead(context->layer, (uint32_t) full_tokens);
                        }
                        wp_issue_trace::add(wp_issue_trace::PH_HINT_PRE_PREFETCH, it_hp);
                    }
                    const int32_t layer_id = context->layer;
                    // Deferred: the lambda runs after this scope's locals are gone, so it owns copies of what it reads
                    // (router ids / weights as tiny ggml tensors, the assignments, the activations).
                    std::shared_ptr<ggml_context>                       own_ctx;
                    std::shared_ptr<std::vector<pipe_expert_assignment>> own_assign;
                    const ggml_tensor * hint_sel = full_selected;
                    const ggml_tensor * hint_wts = full_weights;
                    if (defer_to_wait) {
                        const int64_t n_sel = ggml_nelements(full_selected);
                        const int64_t n_wt  = ggml_nelements(full_weights);
                        ggml_init_params dip = {};
                        dip.mem_size = 4 * ggml_tensor_overhead() + (size_t) (n_sel + n_wt) * 4 + 4096;
                        dip.no_alloc = false;
                        ggml_context * dctx = ggml_init(dip);
                        if (dctx != nullptr) {
                            own_ctx.reset(dctx, ggml_free);
                            ggml_tensor * d_sel = ggml_new_tensor_2d(dctx, GGML_TYPE_I32, n_expert_used, full_tokens);
                            ggml_tensor * d_wt  = ggml_new_tensor_3d(dctx, GGML_TYPE_F32, 1, n_expert_used, full_tokens);
                            for (int64_t i = 0; i < n_sel; ++i) {
                                ggml_set_i32_1d(d_sel, (int) i, ggml_get_i32_1d(full_selected, (int) i));
                            }
                            for (int64_t i = 0; i < n_wt; ++i) {
                                ggml_set_f32_1d(d_wt, (int) i, ggml_get_f32_1d(full_weights, (int) i));
                            }
                            own_assign = std::make_shared<std::vector<pipe_expert_assignment>>(*hint_assignments);
                            hint_sel = d_sel;
                            hint_wts = d_wt;
                        }
                    }
                    const bool run_in_wait = defer_to_wait && own_ctx != nullptr;
                    hints_to_wait = run_in_wait;
                    post_send_hints = [owner, layer_id, full_tokens, full_selected = hint_sel, full_weights = hint_wts,
                                       n_embd, n_expert_used, defer_sock, hint_assignments, defer_to_wait,
                                       own_ctx, own_assign, run_in_wait,
                                       wire = std::move(full_wire_activations), prefetch_ok = job == nullptr]() {
                        const uint64_t it_ph = wp_issue_trace::mark();
                        if (defer_to_wait) {
                            owner->pscore_note_step(layer_id, full_tokens);   // before any enqueue_prediction below
                        }
                        const std::vector<pipe_expert_assignment> * ha = run_in_wait ? own_assign.get() : hint_assignments;
                        if (owner->router2_topm() > 0) {
                            const uint64_t it_pf = wp_issue_trace::mark();
                            if (defer_sock) {
                                const hint_inflight_scope in_flight_ok;
                                owner->flush_predicted_hints();
                            }
                            wp_issue_trace::add(wp_issue_trace::PH_POST_FLUSH_HINTS, it_pf);
                            const uint64_t it_pe = wp_issue_trace::mark();
                            if (!wire.empty()) {
                                owner->enqueue_prediction(layer_id, wire, full_tokens);
                            }
                            wp_issue_trace::add(wp_issue_trace::PH_POST_ENQUEUE_PRED, it_pe);
                        }
                        if (!wire.empty()) {
                            owner->trace_layer(layer_id, wire, full_tokens, full_selected, full_weights, n_expert_used);
                        }
                        owner->pscore_note_routing(layer_id, full_selected, full_tokens, n_expert_used);
                        owner->note_dispatched_experts(layer_id, *ha, (uint32_t) full_tokens);
                        if (!wire.empty()) ml8_probe_maybe_dump(layer_id, wire, full_selected, full_weights,
                                             full_tokens, n_embd, n_expert_used);
                        if (const char * capture_prefix = std::getenv("WP_PREDICT_CAPTURE");
                            capture_prefix != nullptr && capture_prefix[0] != '\0' && !wire.empty()) {
                            owner->capture_routing(capture_prefix, layer_id, wire,
                                                   full_selected, full_tokens, n_expert_used);
                        }
                        if (defer_sock) {
                            const uint64_t it_pp = wp_issue_trace::mark();
                            const hint_inflight_scope in_flight_ok;
                            if (prefetch_ok) {
                                owner->prefetch_layer_ahead(layer_id, (uint32_t) full_tokens);
                            }
                            wp_issue_trace::add(wp_issue_trace::PH_POST_PREFETCH, it_pp);
                        }
                        wp_issue_trace::add(wp_issue_trace::PH_POST_SEND_HINTS, it_ph);
                    };
                }
            }
        }

        if (assignments.empty() && !owner->remote.local_expert_mask(context->layer).empty()) {
            // WP_LOCAL_EXPERT_OWNER: every expert of this chunk is local. Open no dispatch (no slot, no send).
            // The wait returns zeros. The GPU-flag guard (armed above) publishes the zero epoch on return.
            context->local_only = true;
            context->handle     = 0;
            context->stats      = dispatch_stats{};
            if (post_send_hints) {
                post_send_hints();
            }
            run_local_prep();
            if (async_job && job->skip_wait && gf_slot != nullptr) {
                // WP_LOCAL_SKIP_WAIT_ADD async: this epoch's wait was not built (skip_wait), so nothing reads the zero fill.
                // Disarm the guard (no 123 KB memset) and publish the two words it would have published, in wait_publish order.
                gf_guard.armed = false;
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&gf_slot->ctrl->flag, gf_guard.epoch, __ATOMIC_RELEASE);
                // Ring slots only. The ring-ack spin of the sync path (gf_mode==2, gf_slot->ring) waits for pad[2] to reach the
                // previous epoch of the entry; a skipped epoch has no device ack, so the host acks it here. Others never read it.
                if (gf_slot->ring) {
                    __atomic_store_n(&gf_slot->ctrl->pad[2], gf_guard.epoch, __ATOMIC_RELEASE);
                }
            }
            return;
        }
        const uint64_t seq_id = owner->next_seq_id.fetch_add(1, std::memory_order_relaxed);
        context->seq_id = seq_id;
        pipe_span::set_state(pipe_span::S_ISS_PLAN, context->layer, (uint32_t) seq_id, context->group);
        const uint64_t it_bd = wp_issue_trace::mark();
        context->handle = owner->remote.begin_dispatch(context->layer, seq_id, (uint32_t) n_tokens,
                                                       wire_packed ? no_wire_activations : wire_activations,
                                                       assignments, context->swiglu_clamp,
                                                       (uint32_t) context->chunk_index, layer_assignments,
                                                       layer_n_tokens, "graph_dispatcher::compute_issue",
                                                       context->devplane_slot, context->devplane_row0,
                                                       wire_packed_ptr);
        wp_issue_trace::add(wp_issue_trace::PH_BEGIN_DISPATCH, it_bd);
        run_local_prep();
        // WP_SCORE_SUMMARY=1 only: per-worker score summary, queued AFTER this
        // layer's request on the same writer FIFO (see send_score_summary).
        // Decode only (n_tokens <= k_score_summary_max_tokens), unchunked. The probs are read-only.
        // WP_SCORE_SUMMARY_NOSEND=1 (debug only): keep the scored issue op in the
        // graph but skip the frame send, to isolate "graph change" from "frame send"
        // in determinism investigations.
        pipe_span::set_state(pipe_span::S_ISS_SCORE, context->layer, (uint32_t) seq_id, context->group);
        static const bool score_summary_nosend = [] {
            const char * e = std::getenv("WP_SCORE_SUMMARY_NOSEND");
            return e != nullptr && e[0] == '1';
        }();
        if (!score_summary_nosend && score_probs != nullptr && context->chunk_count == 1 && n_tokens <= k_score_summary_max_tokens &&
                score_probs->type == GGML_TYPE_F32 && score_probs->ne[0] > 0 && score_probs->ne[1] > 0 &&
                score_probs->data != nullptr) {
            const int64_t n_e = score_probs->ne[0];
            const int64_t n_t = std::min<int64_t>(score_probs->ne[1], (int64_t) n_tokens);
            std::vector<float> row_max((size_t) n_e, 0.0f);
            for (int64_t t = 0; t < n_t; ++t) {
                for (int64_t e = 0; e < n_e; ++e) {
                    const float p = *(const float *) ((const char *) score_probs->data +
                                                      e * score_probs->nb[0] + t * score_probs->nb[1]);
                    const float c = std::isfinite(p) ? std::min(1.0f, std::max(0.0f, p)) : 0.0f;
                    row_max[(size_t) e] = std::max(row_max[(size_t) e], c);
                }
            }
            float layer_max = 0.0f;
            for (float v : row_max) {
                layer_max = std::max(layer_max, v);
            }
            std::vector<uint8_t> scores((size_t) n_e, 0);
            if (layer_max > 0.0f) {
                for (size_t e = 0; e < scores.size(); ++e) {
                    scores[e] = (uint8_t) std::lround(255.0f * row_max[e] / layer_max);
                }
            }
            owner->remote.send_score_summary(context->layer, scores);
        }
        if (post_send_hints && hints_to_wait) {
            context->deferred_hints = std::move(post_send_hints);   // run by wait_core before it blocks
            post_send_hints = nullptr;
        } else {
            pipe_span::set_state(pipe_span::S_ISS_HINTS, context->layer, (uint32_t) seq_id, context->group);
            if (post_send_hints) {
                post_send_hints();
            }
        }
        if (context->chunk_count > 1 && context->chunk_index == 1) {
            static const bool trace = [] {
                const char * e = std::getenv("WP_DISPATCH_CHUNKS_TRACE");
                return e != nullptr && e[0] == '1';
            }();
            static const int trace_layers = [] {
                const char * e = std::getenv("WP_DISPATCH_CHUNKS_TRACE_LAYERS");
                return e != nullptr && e[0] != '\0' ? std::max(1, std::atoi(e)) : 4;
            }();
            const auto first = owner->op_contexts.find(op_context_key(context->layer, -1, 0));
            if (trace && context->layer < trace_layers && first != owner->op_contexts.end() && first->second != nullptr) {
                std::fprintf(stderr,
                             "expert dispatch chunks trace: layer=%d chunk_widths=%lld,%lld "
                             "seq_ids=%llu,%llu order=issue_A issue_B wait_A wait_B\n",
                             context->layer,
                             (long long) first->second->issued->ne[1], (long long) n_tokens,
                             (unsigned long long) first->second->seq_id,
                             (unsigned long long) context->seq_id);
            }
        }
        if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
            *static_cast<float *>(dst->data) = 0.0f;
        }
        if (collect_stats || layer_profile) {
            const dispatch_stats layer_stats = owner->remote.stats_for(context->handle);
            if (collect_stats) {
                owner->decode_n_tokens_ = context->full_activations != nullptr
                    ? (uint32_t) context->full_activations->ne[1] : (uint32_t) n_tokens;
                owner->decode_ns_pack_ += elapsed_ns(pack_start, pack_end);
                owner->decode_ns_issue_ += layer_stats.ns_issue;
            }
            if (layer_profile) {
                owner->spine_layer_profile_issue(context->layer, layer_stats.ns_issue);
            }
        }
        if (trace_layer || trace_profile) {
            const auto issue_return = dispatch_clock::now();
            if (trace_layer) {
                owner->layer_trace_issue_return(context->layer, issue_return);
            }
            if (trace_profile) {
                owner->spine_profile_issue_end(context->layer, issue_return);
            }
        }
        if (gf_mode == 2) {
            // LAST statement: the fold job owns the publish from here on.
            gf_guard.armed = false;
            wait_job job;
            job.context  = context;
            job.slot     = gf_slot;
            job.epoch    = gf_guard.epoch;
            job.n_tokens = activations->ne[1];
            pipe_span::set_state(pipe_span::S_ISS_ENQUEUE, context->layer, (uint32_t) seq_id, context->group);
            owner->wait_enqueue(job);
        }
    } catch (const std::exception & error) {
        if (owner != nullptr) {
            owner->latch_failure(error.what());
        }
        if (job != nullptr) {
            job->error = error.what();
        }
        if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
            *static_cast<float *>(dst->data) = 0.0f;
        }
    } catch (...) {
        if (owner != nullptr) {
            owner->latch_failure("expert dispatch issue op failed with an unknown exception");
        }
        if (job != nullptr) {
            job->error = "expert dispatch issue op failed with an unknown exception";
        }
        if (dst->data != nullptr && dst->type == GGML_TYPE_F32 && ggml_nelements(dst) > 0) {
            *static_cast<float *>(dst->data) = 0.0f;
        }
    }
}

void graph_dispatcher::compute_wait(ggml_tensor *       dst,
                                    const ggml_tensor * issued,
                                    const ggml_tensor * shexp,
                                    int                 ith,
                                    int                 nth,
                                    void *              userdata) {
    GGML_UNUSED(issued);
    GGML_UNUSED(shexp);
    // The op is registered with n_tasks=1, but ggml_graph_plan sizes the
    // split's thread pool from its WIDEST op: when the two chunk waits
    // share a split with their CONCAT (K=2), every pool thread calls in
    // with nth>1. Thread 0 does the work; the rest return to the barrier.
    if (ith != 0) {
        return;
    }
    GGML_UNUSED(nth);
    op_context * context = static_cast<op_context *>(userdata);
    if (context == nullptr || context->owner == nullptr) {
        // No dispatcher to latch the failure on (as before): zero the output.
        ggml_set_zero(dst);
        return;
    }
    if (dispatch_null_probe()) {
        // WP_DISPATCH_NULL timing probe: the paired issue skipped everything, so there is nothing to wait for.
        // Zero the result (as the combined op does) and count the layer like the real wait does.
        ggml_set_zero(dst);
        graph_dispatcher * owner = context->owner;
        owner->local_release_wait(context);   // the probe issue still prepared the local node
        wait_slot * slot = nullptr;
        if (owner->wait_mode(context->layer, dst->ne[1], context->chunk_count, &slot, context->group) == 1 &&
            slot != nullptr) {
            // Zerocopy slot: the consuming wait-add reads the slot, not dst.
            std::memset(slot->data, 0, (size_t) dst->ne[1] * (size_t) owner->remote.n_embd() * sizeof(float));
        }
        if (owner->decode_active_ && (context->chunk_count == 1 || context->chunk_index == context->chunk_count - 1)) {
            ++owner->decode_layers_;
        }
        return;
    }
    // WP_ISSUE_OFFLOAD: the issue op for this context may still be running on the issue thread; its handle is
    // read below. A job error was latched there; latch it here too, and wait_core zeroes the output (failed()).
    try {
        context->owner->issue_join(context);
    } catch (const std::exception & error) {
        context->owner->latch_failure(error.what());
    }
    // WP_LOCAL_EXPERT_OWNER: the local node of this layer was enqueued before this CPU wait (sched order).
    context->owner->local_release_wait(context);
    // WP_WAIT_ZEROCOPY: fold into the persistent pinned slot instead of dst->data;
    // the GPU consumes the slot directly (GGML_OP_WAIT_ADD), no H2D copy.
    wait_slot * slot = nullptr;
    const int   mode = context->owner->wait_mode(context->layer, dst->ne[1], context->chunk_count, &slot,
                                                 context->group);
    if (context->local_only) {
        // WP_LOCAL_EXPERT_OWNER: no remote partial for this chunk. Zero the output, as the WP_DISPATCH_NULL wait does.
        ggml_set_zero(dst);
        if (mode == 1 && slot != nullptr) {
            std::memset(slot->data, 0, (size_t) dst->ne[1] * (size_t) context->owner->remote.n_embd() * sizeof(float));
        }
        if (context->owner->decode_active_ && (context->chunk_count == 1 || context->chunk_index == context->chunk_count - 1)) {
            ++context->owner->decode_layers_;
        }
        return;
    }
    context->owner->wait_core(context, dst, mode == 1 ? slot->data : nullptr, dst->ne[1], false);
}

void graph_dispatcher::wait_core(op_context * context,
                                 ggml_tensor * dst,
                                 float *       zc_out,
                                 int64_t       n_tokens,
                                 bool          bg) {
    graph_dispatcher * owner = this;
    const auto put_zero = [&]() {
        if (zc_out != nullptr) {
            std::memset(zc_out, 0, (size_t) n_tokens * (size_t) remote.n_embd() * sizeof(float));
        } else if (dst != nullptr) {
            ggml_set_zero(dst);
        }
    };
    pipe_span::Scope span_wait(pipe_span::S_WAIT_OTHER, context->layer, (uint32_t) context->seq_id, context->group);
    try {
        // Background (GPU-flag) jobs run concurrently with the dispatch thread's
        // split callbacks, so the diagnostic profilers (which are not
        // thread-safe) are skipped there.
        const bool trace_layer = !bg && owner->layer_trace_ != nullptr &&
                                 (context->chunk_count == 1 || context->chunk_index == 0);
        const bool trace_profile = !bg && owner->spine_profile_.active &&
                                   (context->chunk_count == 1 || context->chunk_index == 0);
        const bool layer_profile = !bg && owner->spine_layer_profile_.active;
        if (trace_layer || trace_profile) {
            const auto wait_entry = dispatch_clock::now();
            if (trace_layer) {
                owner->layer_trace_wait_entry(context->layer, wait_entry);
            }
            if (trace_profile) {
                owner->spine_profile_wait_begin(context->layer, wait_entry);
            }
        }
        // MAD-LAB DS4-Flash pipeline-streams: see io_mutex_'s declaration.
        // The bg job must NOT take io_mutex_: begin_decode() holds it for the whole
        // llama_decode() on the dispatch thread. The dispatch thread issues no
        // remote op between this layer's issue and the GPU consuming the result
        // (the next issue depends on it), and wait_drain() gives the happens-before.
        pipe_span::set_state(pipe_span::S_WAIT_LOCK, context->layer, (uint32_t) context->seq_id, context->group);
        std::unique_lock<std::recursive_mutex> io_lock(owner->io_mutex_, std::defer_lock);
        if (!bg) {
            io_lock.lock();
        }
        static const bool wait_trace = [] {
            const char * e = std::getenv("WP_DISPATCH_CHUNKS_TRACE");
            return e != nullptr && e[0] == '1';
        }();
        if (wait_trace && context->layer < 4) {
            std::fprintf(stderr,
                         "expert dispatch chunks trace: compute_wait ENTER layer=%d chunk=%d/%d handle=%llu failed=%d open=%d\n",
                         context->layer, context->chunk_index, context->chunk_count,
                         (unsigned long long) context->handle, owner->failed() ? 1 : 0,
                         owner->remote.has_open_dispatch(context->handle) ? 1 : 0);
        }
        if (context->deferred_hints) {
            // WP_DECODE_DEFER_HINTS: the issue op left its hint block for here (graph thread, request already sent).
            std::function<void()> hints = std::move(context->deferred_hints);
            context->deferred_hints = nullptr;
            if (!bg && !owner->failed()) {
                pipe_span::set_state(pipe_span::S_ISS_HINTS, context->layer, (uint32_t) context->seq_id, context->group);
                try {
                    hints();
                } catch (const std::exception & error) {
                    owner->latch_failure(error.what());
                }
            }
        }
        if (owner->failed()) {
            put_zero();
            return;
        }
        const bool collect_stats = owner->decode_active_;
        // finish_dispatch() reports the worker wait. Layer post timing starts
        // before the result unpack so that memcpy is outside dispatch wait.
        pipe_span::set_state(pipe_span::S_WAIT_BLOCK, context->layer, (uint32_t) context->seq_id, context->group);
        dispatch_stats layer_stats;
        std::vector<float> result = owner->remote.finish_dispatch(context->handle, &layer_stats);
        if (layer_profile) {
            owner->spine_layer_profile_finish_return(context->layer, dispatch_clock::now());
        }
        if (wait_trace && context->layer < 4) {
            std::fprintf(stderr,
                         "expert dispatch chunks trace: compute_wait DONE layer=%d chunk=%d/%d handle=%llu still_open=%d any_open=%d\n",
                         context->layer, context->chunk_index, context->chunk_count,
                         (unsigned long long) context->handle,
                         owner->remote.has_open_dispatch(context->handle) ? 1 : 0,
                         owner->remote.has_open_dispatch() ? 1 : 0);
        }
        owner->zero_phantom_rows(result, n_tokens, owner->remote.n_embd(), context->token_offset);
        context->stats = layer_stats;
        if (layer_profile) {
            owner->spine_layer_profile_wait(context->layer, layer_stats.ns_wait);
        }
        dispatch_stats layer_stats_total = layer_stats;
        if (context->chunk_count > 1 && context->chunk_index == 1) {
            const auto first = owner->op_contexts.find(op_context_key(context->layer, -1, 0));
            if (first != owner->op_contexts.end() && first->second != nullptr) {
                const dispatch_stats & first_stats = first->second->stats;
                layer_stats_total.requests_issued += first_stats.requests_issued;
                layer_stats_total.workers_used += first_stats.workers_used;
                layer_stats_total.ns_pack += first_stats.ns_pack;
                layer_stats_total.ns_issue += first_stats.ns_issue;
                layer_stats_total.ns_wait += first_stats.ns_wait;
                layer_stats_total.ns_unpack += first_stats.ns_unpack;
                layer_stats_total.ns_total += first_stats.ns_total;
                layer_stats_total.ns_fold_overlapped += first_stats.ns_fold_overlapped;
                layer_stats_total.n_partials_folded_early += first_stats.n_partials_folded_early;
                layer_stats_total.first_await_in_flight =
                    std::max(layer_stats_total.first_await_in_flight, first_stats.first_await_in_flight);
                layer_stats_total.first_await_recorded =
                    layer_stats_total.first_await_recorded || first_stats.first_await_recorded;
                layer_stats_total.max_in_flight = std::max(layer_stats_total.max_in_flight,
                                                           first_stats.max_in_flight);
                for (const worker_dispatch_stats & first_worker : first_stats.workers) {
                    for (worker_dispatch_stats & total_worker : layer_stats_total.workers) {
                        if (total_worker.endpoint != first_worker.endpoint) {
                            continue;
                        }
                        total_worker.ns_wait += first_worker.ns_wait;
                        total_worker.n_requests += first_worker.n_requests;
                        total_worker.n_experts_total += first_worker.n_experts_total;
                        break;
                    }
                }
            }
        }
        if (layer_profile && context->chunk_index == context->chunk_count - 1) {
            owner->spine_layer_profile_post_begin(context->layer, dispatch_clock::now());
        }
        pipe_span::set_state(pipe_span::S_WAIT_UNPACK, context->layer, (uint32_t) context->seq_id, context->group);
        const dispatch_clock::time_point unpack_start =
            collect_stats ? dispatch_clock::now() : dispatch_clock::time_point{};
        if (zc_out != nullptr) {
            // Pinned-slot target (WP_WAIT_ZEROCOPY / WP_WAIT_GPU_FLAG): the fold above
            // already happened in fixed worker order; this is the same flat copy.
            if (result.size() != (size_t) n_tokens * (size_t) owner->remote.n_embd()) {
                throw std::runtime_error("expert dispatch wait result size does not match the pinned slot");
            }
            std::memcpy(zc_out, result.data(), result.size() * sizeof(float));
        } else if (ggml_is_contiguous(dst) && dst->type == GGML_TYPE_F32) {
            std::memcpy(dst->data, result.data(), result.size() * sizeof(float));
        } else {
            for (size_t i = 0; i < result.size(); ++i) {
                ggml_set_f32_1d(dst, (int) i, result[i]);
            }
        }
        if (trace_profile) {
            owner->spine_profile_wait_end(dispatch_clock::now());
        }
        if (!bg && (context->chunk_count == 1 || context->chunk_index == context->chunk_count - 1)) {
            owner->write_layer_trace(context->layer);
        }
        if (collect_stats) {
            const dispatch_clock::time_point total_end = dispatch_clock::now();
            owner->decode_ns_wait_ += layer_stats.ns_wait;
            owner->decode_ns_unpack_ += elapsed_ns(unpack_start, total_end);
            owner->decode_ns_total_ += layer_stats.ns_issue + layer_stats.ns_wait +
                                       elapsed_ns(unpack_start, total_end);
            if (context->chunk_count == 1 || context->chunk_index == context->chunk_count - 1) {
                ++owner->decode_layers_;
                owner->decode_ns_fold_overlapped_ += layer_stats_total.ns_fold_overlapped;
                owner->decode_n_partials_folded_early_ += layer_stats_total.n_partials_folded_early;
                owner->decode_first_await_in_flight_ += layer_stats_total.first_await_in_flight;
                owner->decode_max_in_flight_ = std::max(owner->decode_max_in_flight_,
                                                        layer_stats_total.max_in_flight);
            }
            for (const worker_dispatch_stats & worker : layer_stats.workers) {
                for (worker_dispatch_stats & decode_worker : owner->decode_workers_) {
                    if (decode_worker.endpoint != worker.endpoint) {
                        continue;
                    }
                    decode_worker.ns_wait += worker.ns_wait;
                    decode_worker.n_requests += worker.n_requests;
                    decode_worker.n_experts_total += worker.n_experts_total;
                    break;
                }
            }
        }
    } catch (const std::exception & error) {
        std::fprintf(stderr, "expert dispatch: fold exception (bg=%d layer=%d group=%d): %s\n", bg ? 1 : 0,
                     context != nullptr ? context->layer : -1, context != nullptr ? (int) context->group : -1, error.what());
        owner->latch_failure(error.what());
        put_zero();
    } catch (...) {
        std::fprintf(stderr, "expert dispatch: fold exception (bg=%d layer=%d group=%d): unknown\n", bg ? 1 : 0,
                     context != nullptr ? context->layer : -1, context != nullptr ? (int) context->group : -1);
        owner->latch_failure("expert dispatch wait op failed with an unknown exception");
        put_zero();
    }
}

}  // namespace pipe_expert_dispatcher
