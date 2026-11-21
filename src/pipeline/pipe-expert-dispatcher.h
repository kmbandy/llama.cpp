#pragma once

#include "pipe-protocol.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct ggml_tensor;
class pipe_doorbell_segment;

namespace pipe_expert_dispatcher {

// WP_DOORBELL ring plan, read from the same env as the graph (defined in pipe-expert-dispatch-graph.cpp).
// depth = WP_WAIT_RING_SLOTS (ring entries); cap = tokens per ring entry. prereqs_ok: WP_ASYNC_ISSUE_DECODE and the
// GPU-flag wait mode are on, the only publish path a doorbell layer takes; on false, *why names the missing knob.
int64_t wp_doorbell_ring_depth();
int64_t wp_doorbell_ring_cap_tokens();
bool    wp_doorbell_prereqs_ok(std::string * why);
// Entries of the shm tag -> layer table (OPAQUE block, layer -1, group 0, ring_index 0): int32 layer per publish tag.
int64_t wp_doorbell_tag_slots();

struct endpoint {
    std::string host;
    int         port = 0;
    // The machine key groups workers that share shard storage. An empty key
    // defaults to host.
    std::string machine;
};

struct worker_info {
    std::string          endpoint;
    std::string          machine;
    int32_t              expert_first = -1;
    int32_t              expert_last  = -1;
    uint32_t             n_slots      = 0;
    std::vector<int32_t> layers;
    std::string          shard_identity;
};

struct worker_dispatch_stats {
    std::string endpoint;
    size_t      n_experts = 0;
    uint64_t    ns_wait = 0;
    uint64_t    n_requests = 0;
    uint64_t    n_experts_total = 0;
};

struct dispatch_stats {
    size_t                             workers_used          = 0;
    size_t                             requests_issued       = 0;
    size_t                             first_await_in_flight = 0;
    bool                               first_await_recorded  = false;
    // Peak value of the global in_flight counter observed anywhere during this
    // dispatch's issue/collect window (begin_dispatch through finish_dispatch),
    // not just at the first await. MECHANISM COUNTER, distinct from
    // first_await_in_flight: for a slice-mode layer with WP_DEFER_K == 0,
    // first_await_in_flight and max_in_flight are both just "how many workers
    // cover this layer" (in_flight rises to workers_used before the first
    // await and never higher after that). They diverge ONLY when a previous
    // layer's deferred requests (WP_DEFER_K > 0) are still outstanding when
    // this layer's requests are issued -- max_in_flight > workers_used is the
    // proof that cross-layer overlap actually happened, not just that this
    // layer fanned out to N workers.
    size_t                             max_in_flight         = 0;
    uint64_t                           ns_pack               = 0;
    uint64_t                           ns_issue              = 0;
    uint64_t                           ns_wait               = 0;
    uint64_t                           ns_unpack             = 0;
    uint64_t                           ns_total              = 0;
    uint64_t                           ns_fold_overlapped    = 0;
    uint64_t                           n_partials_folded_early = 0;
    std::vector<worker_dispatch_stats> workers;
};

// Per-layer spine-side transport timings for WP_DS4_LAYER_TRACE. Values are
// sums across the requests issued for a layer; tracing is otherwise off.
struct layer_trace_stats {
    uint64_t encode_ns = 0;
    uint64_t send_ns   = 0;
    uint64_t recv_ns   = 0;
    // decode_ns: wire dtype -> f32 (CPU expert_wire_unpack, or -- when
    // WP_EXPERT_WIRE_GPU_UNPACK=1 and eligible -- the upload+kernel+download
    // round trip in receive_partial). fold_ns: scatter_add() only, i.e. the
    // per-worker-partial add into the layer result (see WHAT TO DO item 1's
    // "keep decode_ns meaning 'unpack+fold'" ask -- both are kept separate
    // here since GPU unpack changes decode_ns's cost independently of fold's;
    // add them for the combined "unpack+fold" figure).
    uint64_t decode_ns = 0;
    uint64_t fold_ns   = 0;
    // copy_ns: the streamed-chunk and streamed-partial paths' combined
    // non-finite-scan + copy-into-`out` pass (receive_partial's stream_wire
    // and PIPE_EXPERT_PARTIAL_STREAM branches) -- previously untimed and not
    // inside decode_ns, this is what a 2026-09-25 live trace (decode_ns=168ms,
    // recv_ns=~600ms) needed to account for the ~430ms gap between them.
    uint64_t copy_ns   = 0;
    uint64_t plan_ns   = 0; // plan_requests(): routing plus building and encoding every worker's frames

    // WP_DISPATCH_RECV_AHEAD foldtail instrumentation (2026-09-26): all four
    // below are summed across requests folded for the layer and are zero
    // unless WP_DISPATCH_RECV_AHEAD=1 AND WP_DS4_LAYER_TRACE is set (gated
    // the same way as the fields above -- see fold_recv_ahead_result() /
    // run_recv_ahead_job() in pipe-expert-dispatcher.cpp).
    //
    // fold_block_ns: wall time the GRAPH thread spends blocked inside
    // fold_recv_ahead_result()'s `job->cv.wait(...)`, measured on the graph
    // thread's OWN clock. This is distinct from (and always >=) ns_wait,
    // which stops at the reader thread's recorded timestamp for the last
    // chunk (chunk_capture::await_finished_at) rather than at the moment the
    // graph thread actually wakes up -- see the note on tail_after_last_byte_ns
    // for where the rest of the gap between them lives.
    uint64_t fold_block_ns = 0;
    // tail_after_last_byte_ns: reader-thread time from the LAST chunk's frame
    // finishing arrival (pipe_recv_frame() returning, i.e. right before that
    // chunk's decode starts) to the reader thread actually publishing
    // job->done under job->mutex -- i.e. that chunk's decode_ns + copy_ns
    // (already counted separately above) PLUS the reader_loop() bookkeeping
    // (has_job reset, job mutex acquisition) that runs after
    // run_recv_ahead_job() returns and before the graph thread can observe
    // `done`. Together with fold_block_ns this accounts for the time between
    // ns_wait's stopping point and the graph thread actually resuming.
    uint64_t tail_after_last_byte_ns = 0;
    // recv_frame_ns: reader-thread time from starting to await one chunk's
    // frame (before pipe_recv_frame()) to that frame being fully parsed and
    // ready to decode -- summed across every chunk of every recv-ahead
    // request folded for this layer.
    uint64_t recv_frame_ns = 0;
    // assign_zero_ns: reader-thread time in run_recv_ahead_job()'s
    // `job.out.assign(total_values, 0.0f)` zero-fill -- once per recv-ahead
    // REQUEST (not per chunk), summed across requests folded for the layer.
    uint64_t assign_zero_ns = 0;
};

// Cumulative prefetch-hint counters. MECHANISM counters, not outcome ones:
// they answer "did the spine actually offer work" and nothing more. The outcome
// lives on the worker (n_pagein / bytes_read), because only the worker knows
// whether a hinted expert was already resident.
struct prefetch_hint_stats {
    // Hint frames handed to the transport.
    uint64_t n_frames = 0;
    // Expert ids across those frames (a frame carries >= 1).
    uint64_t n_experts = 0;
    // Frames the transport refused. A hint is advisory, so a failed send is
    // counted and swallowed rather than thrown -- but a nonzero value here means
    // every measurement in the run is understating what was offered.
    uint64_t n_send_failed = 0;
    // Calls that produced nothing because the layer has no tid2eid table.
    uint64_t n_no_oracle = 0;
    // Calls skipped because worker choice is not predictable this run
    // (WP_DISPATCH_STATIC_ASSIGN=0). Hinting the wrong worker costs a read on
    // the worker that was hinted AND a cold read on the one that was used, so
    // this path declines rather than guesses.
    uint64_t n_skipped_dynamic = 0;
    // Calls declined because a request was still outstanding on the sockets
    // (WP_DEFER_K > 0) while WP_HINT_INFLIGHT is off.
    uint64_t n_skipped_in_flight = 0;
    // Frames sent while at least one request response was outstanding.
    uint64_t n_sent_in_flight = 0;
    // WP_SCORE_SUMMARY: PIPE_EXPERT_SCORE_SUMMARY frames handed to the transport
    // (async enqueue or synchronous send), and per-worker summaries skipped
    // (no socket, poisoned, or transport refused).
    uint64_t n_score_frames  = 0;
    uint64_t n_score_skipped = 0;
};

// Cumulative expert-deferral mechanism counters (spec section 4).
struct deferral_stats {
    // Experts placed in the deferred set (cumulative over the process).
    uint64_t n_deferred = 0;
    // Deferred partials that arrived after their fold point (bug counter).
    uint64_t n_deferred_late = 0;
    // Nanoseconds spent with zero requests in flight (gap time).
    uint64_t ns_gap = 0;
    // Device busy fraction over the last begin_decode/end_decode window,
    // from /proc/diskstats io_ticks. -1 if unavailable.
    double nvme_util_pct = -1.0;
    // Runtime gate value: number of experts computed immediately per token.
    // 0 means feature off (defer nothing).
    int defer_k = 0;
};

// Optional same-process worker. When a factory is installed and returns a
// backend for an endpoint, the dispatcher skips TCP for that worker and
// calls dispatch() directly. Used to fold localhost trunk shards into the
// spine process (no 34-hop loopback RPC). Factory may return nullptr to
// keep the socket path. Called from llama-server via
// wp_expert_worker::install_inproc_factory().
//
// Async contract (WP_TRUNK_INPROC_ASYNC_MIN_TOKENS): try_submit() hands the request to the
// backend and returns at once with a ticket; collect() blocks until that job's partial is
// ready. try_submit() returns false (request untouched) when the backend declines -- lanes
// full, or a graph capture is open -- and the caller then uses dispatch(). dispatch() is
// submit + collect and must be called with no ticket outstanding on the same request.
class inproc_backend {
  public:
    virtual ~inproc_backend() = default;
    virtual pipe_expert_hello hello() = 0;
    // dispatch() CONSUMES the request (the engine moves its activations).
    virtual pipe_expert_partial dispatch(pipe_expert_dispatch_req & request) = 0;
    virtual bool try_submit(pipe_expert_dispatch_req & request, uint64_t & ticket,
                            const char ** decline_reason) = 0;
    virtual pipe_expert_partial collect(uint64_t ticket) = 0;
    // Capability: true only when try_submit()/collect() and dispatch() may run
    // concurrently from two threads on this backend. Default false. Read by
    // dispatcher::offload_safe().
    virtual bool thread_safe_submit() const { return false; }
};

using inproc_backend_factory = std::unique_ptr<inproc_backend> (*)(const endpoint &);
void set_inproc_backend_factory(inproc_backend_factory factory);

// RAII: while one of these is alive on this thread, send_prefetch_hints() may
// send even though a request is in flight -- the WP_HINT_INFLIGHT=1 rule, scoped
// to the call sites that opt in (compute_issue's WP_HINT_FLUSH_AFTER_SEND path).
// Frames are still enqueued/written in order behind the request on the same
// socket; the worker consumes complete frames and handles hints by type.
class hint_inflight_scope {
public:
    hint_inflight_scope();
    ~hint_inflight_scope();
    hint_inflight_scope(const hint_inflight_scope &) = delete;
    hint_inflight_scope & operator=(const hint_inflight_scope &) = delete;
};

class dispatcher {
  public:
    using dispatch_handle = uint64_t;

    // layer_n_expert: per-layer expert count for layers narrower than the
    // model-wide n_expert (e.g. MTP/NextN stages); absent = n_expert.
    // last_layer: last main-stack layer (n_layer-1); used only by WP_DISPATCH_ALLOW_LOCAL_ONLY=1, -1 = unknown.
    explicit dispatcher(const std::vector<endpoint> & endpoints,
                        const std::map<int32_t, int32_t> & layer_n_expert = {},
                        int32_t last_layer = -1,
                        int32_t n_embd_hint = 0, int32_t n_ff_exp_hint = 0,
                        int32_t n_expert_hint = 0, int32_t n_expert_used_hint = 0);
    ~dispatcher();

    dispatcher(const dispatcher &)             = delete;
    dispatcher & operator=(const dispatcher &) = delete;
    dispatcher(dispatcher &&) noexcept;
    dispatcher & operator=(dispatcher &&) noexcept;

    // Activations are F32 on the wire (since PIPE_VERSION 4). Router weights
    // remain F32, and the returned reduced block is F32. Calls on one
    // dispatcher are serialized.
    //
    // When WP_DEFER_K > 0 and this is not the last routed layer, the lowest
    // weight experts are issued but not awaited; their partials are folded
    // into the next dispatch's return value. Deferred reads are always issued
    // before this call returns.
    // swiglu_clamp: hparams.swiglu_clamp_exp[layer], <= 0 = no clamp. Travels
    // with every request because the spine's clamped SwiGLU is unreachable on
    // the dispatch path. See pipe_expert_dispatch_req::swiglu_clamp.
    std::vector<float> dispatch(int32_t                                     layer,
                                uint64_t                                    seq_id,
                                uint32_t                                    n_tokens,
                                const std::vector<float> &                  activations,
                                const std::vector<pipe_expert_assignment> & assignments,
                                float                                       swiglu_clamp,
                                uint32_t                                    chunk_index = 0);

    // Split of dispatch() so a sibling GPU op (shared expert) can run after
    // the sends and before the recvs. begin_dispatch issues every worker
    // request and returns with those requests in flight. finish_dispatch
    // awaits them and returns the folded partial. dispatch() is
    // begin+finish. Up to two explicit handles may be open; a third begin or
    // a finish with no matching handle throws.
    // WP_ISSUE_OFFLOAD: begin_dispatch may run on one thread while finish_dispatch
    // for the other open handle runs on another; that is allowed only when
    // offload_safe() is true. Shared state is locked as noted in impl.
    dispatch_handle begin_dispatch(int32_t                           layer,
                                   uint64_t                          seq_id,
                                   uint32_t                          n_tokens,
                                   const std::vector<float> &        activations,
                                   const std::vector<pipe_expert_assignment> & assignments,
                                   float                             swiglu_clamp,
                                   uint32_t                          chunk_index = 0,
                                   const std::vector<pipe_expert_assignment> * layer_assignments = nullptr,
                                   uint32_t                          layer_n_tokens = 0,
                                   const char *                      caller_tag = "dispatcher::begin_dispatch",
                                   int32_t                           devplane_slot_index = -1,
                                   int64_t                           devplane_row0 = 0,
                                   const uint8_t *                   prepacked_activations = nullptr);
    // WP_ISSUE_GPU_PACK: true when begin_dispatch can take activations already packed to the wire dtype
    // (prepacked_activations, n_tokens * pipe_expert_wire_row_bytes(n_embd) bytes, row-major) instead of f32.
    // False when any worker is in-process or shm (needs real f32 rows) or dedup_activations is latched.
    // Equal to prepacked_wire_dtype_ok() && prepacked_topology_ok(); the split lets the graph report a wire-dtype-only
    // rejection (AR_WIRE_DTYPE) separately from the topology reasons.
    bool accepts_prepacked_activations(int32_t n_embd) const;
    bool prepacked_wire_dtype_ok() const;
    bool prepacked_topology_ok(int32_t n_embd) const;
    std::vector<float> finish_dispatch();
    std::vector<float> finish_dispatch(dispatch_handle handle);
    std::vector<float> finish_dispatch(dispatch_handle handle, dispatch_stats * stats);
    bool               has_open_dispatch() const;
    bool               has_open_dispatch(dispatch_handle handle) const;

    // K=2 is the only supported chunking mode. The graph uses this latched
    // value to decide whether to emit the two-handle dispatch topology.
    int dispatch_chunks() const;
    dispatch_stats stats_for(dispatch_handle handle) const;

    // WP_DISPATCH_DEVICE_PLANE: the spine-side device slot for `slot` (0 = group 0 / non-lane, 1 = group 1), or
    // nullptr when the plane is off or no worker engaged. A real buffer tensor on the spine's GPU, n_embd x
    // devplane_max_tokens(). Engaged workers read rows from it through the IPC handle the attach frame sent.
    ggml_tensor * devplane_slot(int32_t slot) const;
    uint32_t      devplane_max_tokens() const;

    // Snapshot the transport timings for `layer`'s current dispatch. Zero when
    // WP_DS4_LAYER_TRACE is unset.
    layer_trace_stats layer_trace(int32_t layer) const;

    // Offer `experts` on `layer` to the workers that will actually be asked for
    // them, as PIPE_EXPERT_PREFETCH_HINT frames. `experts` must be ascending and
    // unique (what hash_oracle::experts_for produces).
    //
    // ADVISORY, NOT A REQUEST. No response is awaited, in_flight is untouched,
    // and a transport failure is counted rather than thrown -- a dropped hint
    // costs a page-in the run was going to pay anyway, so it must never be able
    // to fail a decode. Safe to call between dispatches; never call it while a
    // request is in flight on the same socket.
    //
    // Returns the number of frames sent.
    size_t send_prefetch_hints(int32_t layer, const std::vector<int32_t> & experts,
                               uint32_t provenance = PIPE_HINT_CERTAIN,
                               uint32_t n_tokens = 0);

    // WP_SCORE_SUMMARY=1 only: per-worker PIPE_EXPERT_SCORE_SUMMARY frames for
    // `layer`; scores_by_expert holds one u8 per global expert (0..n_expert-1).
    // Returns frames enqueued.
    size_t send_score_summary(int32_t layer, const std::vector<uint8_t> & scores_by_expert);

    const prefetch_hint_stats & get_prefetch_hint_stats() const;

    int32_t                          n_embd() const;
    int32_t                          n_ff_exp() const;
    int32_t                          n_expert() const;
    int32_t                          n_expert_used() const;
    const std::string &              model_identity() const;
    const std::vector<worker_info> & workers() const;

    // WP_DOORBELL (default off): the shm segment shared with the single worker, once its DOORBELL_ATTACH was accepted.
    // nullptr = socket path (flag off, or the attach refused; the reason is logged once at connect). Its ring blocks
    // (WAIT_CTRL, WAIT_DATA, RING_PACKED, RING_IDS, RING_WTS, RING_VALID per ring entry) are allocated eagerly at
    // connect. Owned by the dispatcher.
    pipe_doorbell_segment *          doorbell_segment() const;
    float                            doorbell_swiglu_clamp() const;

    // WP_LOCAL_EXPERT_OWNER=<owner> (with WP_LOCAL_EXPERT_PLACEMENT=<file>, optional
    // WP_LOCAL_EXPERT_PLACEMENT_DEFAULT=1): every (layer, expert) pair the placement
    // assigns to <owner> is LOCAL. Local pairs are never planned, packed, or sent to a
    // worker, and begin_dispatch() rejects them. Unset = feature off, nothing is local.
    // Returns a per-layer host table with n_expert(layer) entries (1 = local, 0 = remote),
    // or an empty vector when the feature is off or <layer> has no local pair. The
    // reference stays valid for the dispatcher's lifetime; it is built once in build_routes().
    bool                             local_experts_enabled() const;
    const std::vector<uint8_t> &     local_expert_mask(int32_t layer) const;
    // WP_LOCAL_SKIP_WAIT_ADD (default on, =0 opts out): true when the connect was skipped (WP_DISPATCH_ALLOW_LOCAL_ONLY,
    // no remote endpoint). The remote partial is then always zero, so the per-MoE-layer wait machinery is not built.
    bool                             local_skip_wait_add() const;

    size_t                 in_flight_requests() const;
    // WP_ISSUE_OFFLOAD: true when begin_dispatch (one thread) may interleave with
    // finish_dispatch (another thread) on this dispatcher. False with deferral
    // (WP_DEFER_K > 0), dedup activations, or an in-process worker whose
    // inproc_backend::thread_safe_submit() is false.
    bool                   offload_safe() const;
    const dispatch_stats & last_dispatch_stats() const;
    const deferral_stats & get_deferral_stats() const;
    int                    defer_k() const;
    int32_t                last_no_defer_layer() const;

    // Layer that must not leave deferred work pending (no successor in the
    // main graph to fold into). Pass hparams.n_layer()-1 from the host so
    // NextN/MTP layers advertised by workers are not treated as the fold
    // successor of the main stack. -1 keeps the worker-advertised max.
    void set_last_no_defer_layer(int32_t layer) noexcept;

    // Sample NVMe util window and reset per-window gap accounting.
    void begin_deferral_window() noexcept;
    void end_deferral_window() noexcept;

    // Drain any still-pending deferred partials (e.g. end of decode). Counts
    // them as late if they missed their fold point. Returns the folded sum
    // (may be empty if nothing was pending).
    std::vector<float> drain_deferred();

  private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

}  // namespace pipe_expert_dispatcher
