#pragma once

// Phase 2 cross-machine pipeline protocol: frame encode/decode.
//
// Implements docs/dev/2026-07-28-pipeline-protocol-design.md. Length-prefixed
// frames over TCP, all integers little-endian, 24-byte fixed header:
//
//   u32  magic   = 0x4C4C5050 ("LLPP")
//   u32  version = 1
//   u32  type    (pipe_frame_type)
//   u32  flags   (bit 0 = compressed; bits 1-2 = byte-shuffle mode for modes 2/3)
//   u64  seq_id
//   u64  length  (payload bytes following the header)
//   u8[] payload
//
// Encode/decode is byte-explicit (read_le32/write_le32 style), never a memcpy
// of a struct -- header layout is fixed on the wire and independent of host
// struct padding or endianness.
//
// HELLO is the consistency gate: on connect both sides exchange HELLO and
// validate the combined stage set with llama_pipeline_validate_stages(). Any
// inconsistency (gap, overlap, n_layer/n_embd/hidden_type mismatch) is
// rejected with PIPE_ERROR and close. A pipeline assembled from an
// inconsistent stage set must fail at connect, never produce output.

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "llama-pipeline.h"
#include "pipe-expert-shm.h"
#include "pipe-doorbell.h"

// ---------------------------------------------------------------------------
// wire constants

static constexpr uint32_t PIPE_MAGIC   = 0x4C4C5050u; // "LLPP"
// VERSION 2 (2026-08-04): expert partials are f32 on the wire, not f16. The bump is
// deliberate -- a spine and a worker built either side of this change MUST refuse each
// other loudly rather than silently mis-decode a 2-byte stream as 4-byte values.
// 2 -> 3 (2026-08-05): the dispatch request carries swiglu_clamp. A worker built
// before this change applies NO clamp, which is a silent correctness bug (see
// pipe_expert_dispatch_req below), so the version must reject it rather than let
// it compute an unclamped SwiGLU that looks perfectly healthy on the wire.
// 3 -> 4 (2026-08-05): request activations are f32, not f16. A stale binary would
// mis-decode a 2-byte stream as 4-byte values, so this MUST reject rather than
// reinterpret. Same reasoning as the 1 -> 2 bump on the partial-return path.
// 4 -> 5 (2026-08-05): PIPE_EXPERT_PREFETCH_HINT. This bump is NOT about decoding
// -- the hint is a new frame TYPE and adds no field to any existing payload, so a
// stale worker could never mis-read one. It is about the frame dispatch loop:
// wp-expert-worker.cpp answers any frame that is not PIPE_EXPERT_DISPATCH_REQ with
// PIPE_ERROR and CLOSES THE CONNECTION. A pre-hint worker would therefore not
// ignore the hint, it would kill the session on the first one -- mid-run, after a
// successful HELLO, looking exactly like a worker crash. Rejecting at HELLO turns
// that into one clear line at startup.
// 5 -> 6 (2026-08-08): expert dispatch may be split into BEGIN and ACTS frames.
// PIPE_EXPERT_DISPATCH_BEGIN carries the layer, token count, assignments and
// SwiGLU clamp; PIPE_EXPERT_DISPATCH_ACTS carries only f32 activations. Version
// 6 workers accept both this pair and the monolithic request for A/B compatibility.
// The prefetch hint also carries PROVENANCE. A hint derived from a token the
//    target will certainly process (id_last) and one derived from a PREDICTION
//    cost the same to send and are worth very different amounts to keep, and a
//    worker that cannot tell them apart has to lease them identically. Measured:
//    predicted hints displaced ~200 ground-truth pages precisely because they
//    held slots on equal terms.
// 6 -> 7 (2026-08-15): dense-segment frames. The segment HELLO, forward and
// control payloads have their own versions, but a pre-7 peer does not know
// their frame types and must fail during the connection handshake.
// 7 -> 8 (2026-08-15): the dense-segment HELLO and response now carry the
// vocabulary/output widths. A terminal response is logits, not hidden state,
// so using n_embd there would silently corrupt the server sampler.
// 8 -> 9 (2026-08-15): HELLO ACK reports recurrent snapshot depth so the
// head can clamp a speculative draft before it asks a segment to roll back.
// 9 -> 10 (2026-08-15): LOGITS-ON-HEAD. The terminal segment may now return the
// post-output_norm HIDDEN STATE (n_embd) instead of LOGITS (n_vocab), leaving the
// LM head projection to the head. That is 5120 vs 248320 f32 per token -- a 48x
// cut on the terminal leg, ~993 KB -> ~20 KB, worth ~9 ms/token of wire at the
// measured ~888 Mbps. The two payloads are BOTH f32 arrays of [n_tokens, W] with
// nothing self-describing about W, so a head and a tail that disagree about the
// kind do not fail -- they mis-slice the same bytes and the head samples from a
// buffer of hidden states. That is a silent, catastrophic correctness failure, so
// it MUST be rejected at the handshake. The negotiation lives in the segment HELLO
// (below) and this framing bump makes a pre-10 peer fail even earlier.
// 10 -> 11 (2026-08-16): INTERIOR TAPS. A segment may now be asked to extract the input
// hidden state of one or more layers INSIDE its band and return them alongside the
// forward response, so that a speculative draft running on the head can condition on
// target activations the head does not compute itself. A DFlash/DSpark draft taps fixed
// target layers (dflash.target_layers, e.g. [5,17,29,41,53]); with a 0-48 head those
// last taps live on another machine.
//
// This is version-gated for the same reason terminal_kind was, and the failure is even
// quieter. If a head expects taps and a peer does not send them, the head reads a stale
// or zero buffer as if it were the tap. Nothing mis-sizes and nothing crashes: the
// drafter simply conditions on garbage and proposes worse tokens. Speculative decoding
// is exact by construction -- the target verifies every draft token -- so the OUTPUT
// STAYS BIT-IDENTICAL and even a temp-0 parity test passes. The only symptom is a
// degraded acceptance rate, which is indistinguishable from an ordinary bad draft model.
// That is strictly harder to detect than the terminal_kind mis-slice, so it must be
// rejected at the handshake and the framing bump makes a pre-11 peer fail earlier still.
// 11 -> 12 (2026-08-16): NEXTN WIRE DEDUP. The terminal segment used to ship the
// nextn sideband on EVERY forward response, unconditionally, because nextn_width was
// a load-time property of the worker and was never negotiated. Measured on the
// dense-segment tail under the HIDDEN terminal payload: 2 x 40960 bytes per token at
// n_embd=5120 -- the post-output_norm hidden state travelled twice, once as
// `activations` and once as `nextn`, and on every arm except draft-mtp the second copy
// was read by nobody (server-context.cpp gates the consume on
// common_speculative_need_embd_nextn(), which only draft-mtp answers true).
//
// Version 12 negotiates it: the segment HELLO carries nextn_need, the ACK answers with
// the nextn_width the segment WILL send (0 when the head declared no need), and the
// forward response carries nextn_aliased so a tail whose nextn is bit-identical to the
// terminal hidden state can ship it ONCE and let the head reconstruct.
//
// This MUST be version-gated. The response encodes nextn as a bare f32 run whose length
// is implied by nextn_width and nextn_aliased; a pre-12 tail sends the run
// unconditionally and knows no aliasing flag, so a v12 head that negotiated
// nextn_width=0 would read the tail's 40960 extra bytes per token as part of the frame
// and fail the length check -- loudly, but only after a successful HELLO, which looks
// exactly like a worker crash mid-run. Worse in the other direction: a pre-12 HEAD
// cannot express need, so a v12 tail would default it to "no need" and silently starve
// draft-mtp of the sideband it verifies against. Rejecting at the handshake turns both
// into one clear line at startup.
// 12 -> 13 (2026-08-17): PARTIAL DTYPE TAG. pipe_expert_partial now carries an
// explicit `dtype` field (pipe_hidden_type: F32=0 default, F16=1) ahead of the
// partial array, so the SPINE decodes whatever a worker actually sent rather
// than assuming f32. This is what made WP_EXPERT_PARTIAL_DTYPE=f16 (worker-side,
// per-process, default OFF -- see wp-expert-worker.cpp) safe to enable on some
// workers and not others: the tag is self-describing, so a spine that has never
// heard of the env var still decodes correctly, and a worker/spine version
// mismatch cannot silently reinterpret one dtype's bytes as the other's.
//
// This MUST still be version-gated even though the tag is self-describing,
// because the tag itself is a NEW field: a pre-13 peer's decoder expects the
// partial array to start immediately after (layer, n_tokens) and has no idea a
// dtype word was inserted. Without the bump, a v13 worker talking to a pre-13
// spine would have its `dtype` word (0 for the default f32 case) misread as the
// first 4 bytes of the partial's row 0 -- a silent off-by-4-bytes corruption of
// exactly the kind this file's whole version history exists to prevent. The
// bump makes that pairing fail loudly at HELLO instead. Once both peers are on
// version 13, the tag alone is what keeps a WORKER-side config knob from ever
// being able to corrupt the SPINE's sum: the spine does not need to know or
// agree with a worker's dtype choice, it only needs to trust the tag on the
// frame it just received, which it always can because the tag was written by
// the same process that wrote the bytes after it.
//
// REMOVED 2026-08-19: WP_EXPERT_PARTIAL_DTYPE=f16 (the worker-side knob that
// opted a partial into f16) has been deleted -- see the struct comment on
// `dtype` below for why. PIPE_VERSION stays at 13 and the wire format is
// UNCHANGED: `dtype` remains on the wire and decoders (this file and the
// spine) still accept and correctly widen an f16 partial, because a worker
// built from an older commit can still be running against a newer spine
// during a rolling restart. What is gone is this process's ability to ever
// WRITE dtype=F16 into a frame it sends -- see pipe_encode_expert_partial()
// in pipe-protocol.cpp.
// 13 -> 14 (2026-08-19): WP_DISPATCH_DEDUP_ACTIVATIONS. Measured 2026-08-19 on a
// 2322-token prefill: s1 and s2 are two SEPARATE worker processes on the SAME
// remote machine (192.168.1.33), each holding a width slice of every expert, so
// WP_DISPATCH_UNION showed tokens_needed==100.0% for both -- the existing
// spine-side gather (WP_DISPATCH_GATHER) never fires on this layout and each
// process receives its own full 1633 MB copy of the activation tensor, i.e. the
// SAME bytes cross the 1 GbE link twice to reach two processes on one host.
//
// Three new frame types let the spine send those bytes to ONE process on the
// machine (PIPE_EXPERT_DISPATCH_ACTS_PUBLISH) and hand the other a reference
// (PIPE_EXPERT_DISPATCH_ACTS_REF) that resolves to a local POSIX shm segment
// instead of a second wire copy; PIPE_EXPERT_ACTS_PUBLISH_ACK is the publisher's
// synchronous confirmation, which the spine waits for BEFORE it ever sends a REF
// -- see the long comment on dedup_publish_and_ref() in
// pipe-expert-dispatcher.cpp for why that ordering is what keeps this safe.
// A pre-14 worker has no idea any of these three types exist and would answer
// PIPE_EXPERT_DISPATCH_ACTS_PUBLISH with PIPE_ERROR + close the connection (the
// same "unknown frame kills the session" behaviour every prior bump in this file
// documents), which would look exactly like a worker crash mid-prefill instead
// of one clear line at HELLO. The feature is ALSO gated OFF by default via
// WP_DISPATCH_DEDUP_ACTIVATIONS (unset spine never emits the new frame types,
// so an old worker is never actually exposed to this even pre-bump), but the
// version bump is the load-bearing guarantee for the case where the spine is
// upgraded and the env var flipped on before every worker in the fleet has been
// rebuilt -- exactly the "spine and workers cycle independently" scenario this
// whole file exists to make safe.
// 14 -> 15 (2026-09-01): WP_LOCAL_SHM. A worker HELLO now carries the name of
// its per-worker POSIX shared-memory ring. The version bump prevents an older
// peer from treating the new trailing field as malformed identity bytes.
static constexpr uint32_t PIPE_VERSION = 15u;

static constexpr uint32_t PIPE_FRAME_FLAG_COMPRESSED = 1u << 0;
static constexpr uint32_t PIPE_FRAME_FLAG_COMPRESS_MODE_SHIFT = 1;
static constexpr uint32_t PIPE_FRAME_FLAG_COMPRESS_MODE_MASK = 3u << PIPE_FRAME_FLAG_COMPRESS_MODE_SHIFT;
static constexpr uint32_t PIPE_FRAME_FLAG_SUPPORTED =
    PIPE_FRAME_FLAG_COMPRESSED | PIPE_FRAME_FLAG_COMPRESS_MODE_MASK;

// Mode 1 keeps the original compressed-frame flag form. Modes 2 and 3 add
// their value to the frame flags so receivers can select the inverse exactly.
enum pipe_wire_compress_mode : uint32_t {
    PIPE_WIRE_COMPRESS_OFF       = 0,
    PIPE_WIRE_COMPRESS_RAW_LZ4   = 1,
    PIPE_WIRE_COMPRESS_SHUFFLE   = 2,
    PIPE_WIRE_COMPRESS_SELECTIVE = 3,
};

// NOTE: the design doc says "24-byte fixed header" but its own field list
// (4x u32 + u64 seq_id + u64 length = 16 + 8 + 8) sums to 32 bytes. The field
// list is the contract -- magic/version/type/flags/seq_id/length are all
// required -- so the header is 32 bytes on the wire. The "24" is an arithmetic
// slip in the doc; flagged in the implementation report.
static constexpr size_t   PIPE_HEADER_SIZE = 32;

// Hard cap on a frame payload. A FWD_REQ is n_ubatch * n_embd * 4 bytes of
// hidden plus position arrays; even 8192 tokens * 8192 embd * 4 = 256 MiB.
// A peer claiming more than this is rejected before any allocation.
static constexpr uint64_t PIPE_MAX_PAYLOAD = 512ull * 1024ull * 1024ull; // 512 MiB

enum pipe_frame_type : uint32_t {
    PIPE_HELLO               = 1,
    PIPE_FWD_REQ             = 2,
    PIPE_FWD_RESP            = 3,
    PIPE_TOKEN               = 4,
    PIPE_ERROR               = 5,
    PIPE_PING                = 6,
    PIPE_PONG                = 7,
    PIPE_EXPERT_DISPATCH_REQ = 8,
    PIPE_EXPERT_PARTIAL      = 9,
    PIPE_EXPERT_HELLO_ACK    = 10,
    PIPE_EXPERT_PREFETCH_HINT = 11,
    PIPE_EXPERT_DISPATCH_BEGIN = 12,
    PIPE_EXPERT_DISPATCH_ACTS  = 13,
    PIPE_SEGMENT_HELLO         = 14,
    PIPE_SEGMENT_HELLO_ACK     = 15,
    PIPE_SEGMENT_FWD_REQ       = 16,
    PIPE_SEGMENT_FWD_RESP      = 17,
    PIPE_SEGMENT_CTRL          = 18,
    PIPE_SEGMENT_CTRL_ACK      = 19,
    // WP_DISPATCH_DEDUP_ACTIVATIONS (PIPE_VERSION 14). Spine -> primary worker:
    // full activations, same as PIPE_EXPERT_DISPATCH_ACTS, plus a request to
    // publish them to a local shm segment for co-located siblings.
    PIPE_EXPERT_DISPATCH_ACTS_PUBLISH = 20,
    // Primary worker -> spine, sent BEFORE the worker's PIPE_EXPERT_PARTIAL,
    // same seq_id: did the shm publish succeed? The spine will not send a
    // REF frame to any sibling until it has this in hand -- see
    // dedup_publish_and_ref() in pipe-expert-dispatcher.cpp.
    PIPE_EXPERT_ACTS_PUBLISH_ACK      = 21,
    // Spine -> secondary (co-located) worker: activations already published by
    // the primary are available locally; no activation bytes on this frame.
    PIPE_EXPERT_DISPATCH_ACTS_REF     = 22,
    // Worker -> spine: one device-group partial from a streamed response.
    // This opt-in type keeps the legacy PIPE_EXPERT_PARTIAL frame unchanged.
    PIPE_EXPERT_PARTIAL_STREAM        = 23,
    // WP_LOCAL_SHM: TCP carries only this control frame. The request payload
    // is a record in the worker-advertised shared-memory ring.
    PIPE_EXPERT_SHM_DISPATCH_REQ     = 24,
    // WP_LOCAL_SHM: the response payload is a ring reference to the existing
    // PIPE_EXPERT_PARTIAL payload bytes.
    PIPE_EXPERT_SHM_PARTIAL          = 25,
    // WP_DISPATCH_STREAM: payload is five u32 values (chunk_index,
    // chunk_count, total_tokens, token_start, token_end), followed by the
    // regular pipe_expert_dispatch_req payload. These opt-in frame types use
    // PIPE_VERSION 14; an older worker rejects the unknown type instead of
    // decoding it as a legacy request.
    PIPE_EXPERT_DISPATCH_CHUNK        = 26,
    // WP_DISPATCH_STREAM: payload has the same five-u32 prefix, followed by a
    // regular f32 pipe_expert_partial payload.
    PIPE_EXPERT_PARTIAL_CHUNK         = 27,
    // Spine -> worker, FIRE AND FORGET (no response), sent after a layer's
    // request frames only when WP_SCORE_SUMMARY=1 on the spine. An older worker
    // rejects this unknown type, so the knob must stay off until workers are rebuilt.
    PIPE_EXPERT_SCORE_SUMMARY         = 28,
    // WP_DISPATCH_DEVICE_PLANE (same-GPU HIP IPC slots; default off, nothing sends these unless gated on).
    // Spine -> worker: the spine's request slots as IPC handles. See pipe_expert_devplane_attach.
    PIPE_EXPERT_DEVPLANE_ATTACH       = 29,
    // Worker -> spine: attach accepted (slots opened) or refused with a reason. Same seq_id as the attach.
    PIPE_EXPERT_DEVPLANE_ATTACH_ACK   = 30,
    // Spine -> worker: a stream chunk whose activations are in the spine's device slot. Same five-u32
    // prefix as PIPE_EXPERT_DISPATCH_CHUNK, then a pipe_expert_devplane_req body (no activation bytes).
    PIPE_EXPERT_DEVPLANE_CHUNK        = 31,
    // Spine -> worker: a plain (non-stream) request whose activations are in the device slot.
    PIPE_EXPERT_DEVPLANE_REQ          = 32,
    // WP_DOORBELL: spine -> worker, once per connection (and again to replace the table with a larger one).
    // Carries the shm segment name, its size, the slot table and swiglu_clamp. See pipe_expert_doorbell_attach.
    PIPE_EXPERT_DOORBELL_ATTACH       = 33,
    // Worker -> spine: attach accepted or refused with a reason. Same seq_id as the attach. The spine uses the
    // socket path for the whole connection unless this is accepted.
    PIPE_EXPERT_DOORBELL_ATTACH_ACK   = 34,
};

enum pipe_role : uint32_t {
    PIPE_ROLE_HEAD   = 0,
    PIPE_ROLE_MIDDLE = 1,
    PIPE_ROLE_TAIL   = 2,
};

enum pipe_hidden_type : int32_t {
    PIPE_HIDDEN_F32  = 0,
    PIPE_HIDDEN_F16  = 1,
    // Expert dispatch only (WP_EXPERT_WIRE). Not a segment hidden type.
    // BF16 is 2 bytes/value. Q8_0 is the standard 32-wide block (34 bytes).
    // ML8_4 is the AllReduce wire block: fp16 absmax + 16x 4-bit E4M3 indices
    // per 32 values (18 bytes). Same codebook as allreduce-ml8-centroids.cuh.
    PIPE_HIDDEN_BF16  = 2,
    PIPE_HIDDEN_Q8_0  = 3,
    PIPE_HIDDEN_ML8_4 = 4,
};

enum pipe_segment_wire_precision : uint32_t {
    PIPE_SEGMENT_WIRE_F32 = 1,
};

// What the TERMINAL (tail) segment puts in pipe_segment_fwd_resp::activations.
// Non-terminal segments always return hidden state and ignore this entirely.
enum pipe_segment_terminal_kind : uint32_t {
    // Legacy: the tail runs output_norm AND the LM head and returns
    // [n_tokens, n_vocab] logits. Kept for A/B (WP_SEGMENT_TAIL_LOGITS=1).
    PIPE_SEGMENT_TERMINAL_LOGITS = 1,
    // Logits-on-head: the tail runs output_norm and STOPS, returning
    // [n_tokens, n_embd] normed hidden state. The head does the projection.
    PIPE_SEGMENT_TERMINAL_HIDDEN = 2,
};

enum pipe_segment_capability : uint64_t {
    PIPE_SEGMENT_CAP_FWD          = 1ull << 0,
    PIPE_SEGMENT_CAP_RESET        = 1ull << 1,
    PIPE_SEGMENT_CAP_KV_TRIM      = 1ull << 2,
    PIPE_SEGMENT_CAP_PROMPT_REUSE = 1ull << 3,
    PIPE_SEGMENT_CAP_RECURRENT    = 1ull << 4,
};

enum pipe_segment_ctrl_type : uint32_t {
    PIPE_SEGMENT_CTRL_RESET        = 1,
    PIPE_SEGMENT_CTRL_KV_TRIM      = 2,
    PIPE_SEGMENT_CTRL_PROMPT_REUSE = 3,
};

enum pipe_segment_ctrl_status : uint32_t {
    PIPE_SEGMENT_CTRL_APPLIED = 1,
    PIPE_SEGMENT_CTRL_MISS    = 2,
};

enum pipe_error_code : uint32_t {
    PIPE_ERR_GENERIC       = 0,
    PIPE_ERR_HELLO         = 1, // handshake / stage-set inconsistency
    PIPE_ERR_BAD_FRAME     = 2, // malformed frame (magic/version/length)
    PIPE_ERR_STALE_SEQ     = 3, // seq_id from a dead session
    PIPE_ERR_DECODE        = 4, // llama_decode failed on a stage
    PIPE_ERR_EXPERT_RANGE  = 5, // requested expert is not owned by this worker
    PIPE_ERR_EXPERT_LAYER  = 6, // requested layer is not served by this worker
    PIPE_ERR_EXPERT_COMPUTE = 7,
    // WP_DISPATCH_DEDUP_ACTIVATIONS: a secondary worker could not resolve the
    // shm reference in PIPE_EXPERT_DISPATCH_ACTS_REF within its bounded local
    // wait (segment never appeared, wrong size, or never reached ready state).
    // Sent INSTEAD OF a partial, same seq_id. NOT necessarily connection-fatal
    // -- see the PIPE_EXPERT_DISPATCH_ACTS_REF handler in wp-expert-worker.cpp
    // and the retry in receive_partial() in pipe-expert-dispatcher.cpp. The
    // worker must never compute on a segment that is not confirmed ready; this
    // code exists so that requirement never has to be satisfied by guessing.
    PIPE_ERR_ACTS_UNAVAILABLE = 8,
};

// ---------------------------------------------------------------------------
// parsed payloads

struct pipe_hello {
    uint32_t role        = 0;
    int32_t  layer_first = -1;
    int32_t  layer_last  = -1;
    int32_t  n_layer     = 0;
    int32_t  n_embd      = 0;
    int32_t  hidden_type = PIPE_HIDDEN_F32;
    uint32_t model_hash  = 0;

    static constexpr size_t WIRE_SIZE = 6 * 4 + 4; // 28 bytes
};

struct pipe_fwd_req {
    uint32_t              n_tokens = 0;
    uint32_t              n_pos_per_embd = 1;
    std::vector<int32_t>  pos;         // n_tokens * n_pos_per_embd
    // Phase 2: n_seqs fixed to 1; the field is reserved on the wire.
    std::vector<int32_t>  seq_tokens;  // n_seqs entries, sums to n_tokens
    std::vector<uint8_t>  hidden;      // n_embd * n_tokens * elt_size(hidden_type)
};

struct pipe_fwd_resp {
    uint32_t             n_tokens = 0;
    std::vector<uint8_t> hidden;   // n_embd * n_tokens * elt_size
};

struct pipe_token {
    std::vector<int32_t> token_ids; // n_tokens sampled ids
};

struct pipe_error {
    uint32_t    code = 0;
    std::string msg;
};

enum pipe_expert_role : uint32_t {
    PIPE_EXPERT_ROLE_CLIENT = 0,
    PIPE_EXPERT_ROLE_WORKER = 1,
};

// Expert endpoints still exchange PIPE_HELLO frames. The expert payload is
// separate from pipe_hello so the existing stage protocol remains byte-for-byte
// compatible. A worker advertises the exact layer set and inclusive expert
// range it can serve. model_identity identifies the logical source model and
// is common to all shards made from it. shard_identity is the shard manifest
// content hash. The client sends the same identities and hparams with an empty
// layer set.
struct pipe_expert_hello {
    uint32_t             role          = PIPE_EXPERT_ROLE_CLIENT;
    int32_t              hidden_type   = PIPE_HIDDEN_F16;
    int32_t              n_embd        = 0;
    int32_t              n_ff_exp      = 0;
    int32_t              n_expert      = 0;
    int32_t              n_expert_used = 0;
    int32_t              expert_first  = -1;
    int32_t              expert_last   = -1;
    uint32_t             n_slots       = 0;
    std::vector<int32_t> layers;
    // Explicit (layer, expert) coverage (placement). Empty = the rectangular
    // advertisement layers x [expert_first, expert_last] (EXP2 wire, unchanged).
    // Non-empty = the worker serves exactly these pairs (EXP3 wire, workers only).
    std::vector<std::pair<int32_t, int32_t>> coverage;
    std::string          model_identity;
    std::string          shard_identity;
    uint32_t             shm_tokens   = 0;
    // Empty for clients and workers with WP_LOCAL_SHM disabled.
    std::string          shm_name;
    // WP_DISPATCH_DEVICE_PLANE optional tail. Encoded only when devplane_flags != 0 or pci_bus_id is non-empty,
    // so a default-off HELLO is byte-identical to the pre-devplane encoding. Decoding an old HELLO (no tail)
    // leaves both at their defaults.
    uint32_t             devplane_flags = 0;   // bit 0: this endpoint can serve device-plane slots
    std::string          pci_bus_id;           // "dddd:bb:dd.f" of the endpoint's GPU; empty when unknown
};

struct pipe_expert_hello_ack {
    bool        accepted = false;
    std::string reason;
};

struct pipe_expert_assignment {
    int32_t            expert_id = -1;
    std::vector<float> weights; // one final router weight per token
};

// seq_id in the fixed frame header is the request's step/sequence id.
//
// Payload:
//   i32 layer
//   u32 n_tokens
//   u32 n_assignments
//   f32 swiglu_clamp
//   repeated { i32 expert_id; f32 weights[n_tokens] }
//   f32 activations[n_tokens * n_embd]
struct pipe_expert_dispatch_req {
    int32_t                             layer    = -1;
    uint32_t                            n_tokens = 0;
    std::vector<pipe_expert_assignment> assignments;
    // *** f32, NOT f16. CHANGED 2026-08-05 -- THIS WAS A CORRECTNESS BUG. ***
    // The 2026-08-04 fix repaired only the RETURN direction (pipe_expert_partial).
    // The REQUEST direction stayed f16, so every routed expert RECEIVED f16(x)
    // (~3e-4 relative) while attention, the shared expert and the residual all saw
    // f32 x -- an asymmetric, deterministic perturbation on every single layer.
    // WP_SELFCHECK could never see it: gather and dense both consume the SAME
    // already-rounded activation, so the probe compares two equally-wrong paths.
    // Costs 2x bytes on the request path; decode is page-in bound, so measure
    // rather than assume that costs anything.
    // mutable: filled on first activation_data() when the decode was deferred (activations_lazy_n)
    mutable std::vector<float>          activations;
    // > 0: the f32 decode of the packed ml8_4 activation was deferred (WP_WORKER_WIRE_GPU_UNPACK, the device
    // dequantizes the packed bytes itself); activation_data() decodes this many values on first use.
    size_t                              activations_lazy_n = 0;
    void materialize_activations() const;   // pipe-protocol.cpp
    // Set only by the local shm decoder on little-endian hosts. The ring owns
    // this storage until the worker finishes the request.
    const float *                       activations_view = nullptr;
    size_t                              activations_view_size = 0;

    // WP_DISPATCH_DEVICE_PLANE (item 6): the rows live in a spine-owned device slot, not in this struct. devplane_base
    // is this worker's IPC mapping of the slot (set by the frame loop); devplane_row0 is the slot row of this request's
    // first token; devplane_count is n_tokens * n_embd. activation_data() must never be reached for these requests.
    bool                                devplane = false;
    uint32_t                            devplane_slot = 0;
    uint32_t                            devplane_row0 = 0;
    size_t                              devplane_count = 0;
    const void *                        devplane_base = nullptr;

    const float * activation_data() const {
        if (devplane) {
            throw std::logic_error("pipe: activation_data() called on a device-plane request (rows are in the device slot)");
        }
        if (activations_view != nullptr) {
            return activations_view;
        }
        if (activations_lazy_n != 0 && activations.size() != activations_lazy_n) {
            materialize_activations();
        }
        return activations.data();
    }
    size_t activation_size() const {
        if (devplane) {
            return devplane_count;
        }
        return activations_view != nullptr ? activations_view_size
                                           : (activations_lazy_n != 0 ? activations_lazy_n : activations.size());
    }

    // WP_WORKER_WIRE_GPU_UNPACK=1 with an ml8_4 wire: the activation's packed wire bytes as received, so the
    // worker can upload those (0.5625 B/value) and dequantize on the device instead of uploading the f32
    // copy above (4 B/value; 63 MB per 8k-token layer, 23 ms over the 9070 XT's TB3 link). The f32 copy is
    // still decoded for the CPU consumers. View into the shm ring (owned as activations_view is) or a copy.
    const uint8_t *                     activations_ml8_4_view = nullptr;
    std::vector<uint8_t>                activations_ml8_4;
    const uint8_t * activation_ml8_4() const {
        return activations_ml8_4_view != nullptr ? activations_ml8_4_view
                                                 : (activations_ml8_4.empty() ? nullptr : activations_ml8_4.data());
    }

    // *** ADDED 2026-08-05 -- THIS WAS A CORRECTNESS BUG. ***
    // hparams.swiglu_clamp_exp[layer] for this layer; <= 0 means "no clamp".
    // DS4-Flash-0731 ships deepseek4.swiglu_clamp_exp = 10.0, and in the
    // DISTRIBUTED configuration that clamp was applied NOWHERE:
    //   1. llama-graph.cpp build_moe_ffn() returns at the `expert_dispatch != nullptr`
    //      branch BEFORE reaching the clamped SwiGLU switch, so the spine never
    //      applies it -- the clamp is dead code whenever --expert-dispatch is on.
    //   2. wp-expert-worker.cpp computed a bare ggml_swiglu_split(gate, up).
    //   3. There was no field on the wire, so the limit could not even REACH a worker.
    // Net effect: every routed expert on every layer computed silu(g)*u instead of
    // silu(min(g, limit)) * clamp(u, -limit, limit). Deterministic, backend- and
    // width-independent, and invisible to WP_SELFCHECK (which compares gather vs
    // dense -- both arms unclamped) and to WP_EXPERT_GATHER=0 (which only changes
    // the graph shape INSIDE a worker, not the FFN nonlinearity).
    // The shared expert is computed on the spine and goes through the normal
    // build_ffn path, so swiglu_clamp_shexp was never affected.
    float                               swiglu_clamp = 0.0f;
};

// Split dispatch: the BEGIN payload is the dispatch metadata without the
// activation tensor. The ACTS payload is the f32 activation tensor only.
struct pipe_expert_dispatch_begin {
    int32_t                            layer = -1;
    uint32_t                           n_tokens = 0;
    std::vector<pipe_expert_assignment> assignments;
    float                              swiglu_clamp = 0.0f;
};

struct pipe_expert_dispatch_acts {
    std::vector<float> activations;
};

// WP_DOORBELL: PIPE_EXPERT_DOORBELL_ATTACH payload (type 33). Byte-explicit, little-endian:
//   u32 tag "DBA1"
//   u32 name_len;  u8 name[name_len]     POSIX shm name, leading '/'
//   u64 shm_size                         segment size in bytes (page multiple)
//   f32 swiglu_clamp                     static per connection
//   u32 table_len; u8 table[table_len]   pipe_doorbell_encode_table() blob (see pipe-doorbell.h)
// Decoding checks the name, the table blob, and every slot against shm_size (pipe_doorbell_validate_table).
// Attaching and mapping the segment is the worker's job; this struct carries only what it needs to do so.
struct pipe_expert_doorbell_attach {
    std::string                      shm_name;
    uint64_t                         shm_size = 0;
    float                            swiglu_clamp = 0.0f;
    std::vector<pipe_doorbell_slot>  slots;
};

// PIPE_EXPERT_DOORBELL_ATTACH_ACK payload (type 34):
//   u32 tag "DBA2"; u32 accepted (0/1); u32 reason_len; u8 reason[reason_len]
struct pipe_expert_doorbell_attach_ack {
    bool        accepted = false;
    std::string reason;
};

// WP_DISPATCH_DEVICE_PLANE: PIPE_EXPERT_DEVPLANE_ATTACH payload (type 29):
//   u32 tag            "DPA1"
//   u32 n_slots        1..PIPE_DEVPLANE_MAX_SLOTS
//   u32 max_tokens     slot capacity in tokens (the spine's max ubatch)
//   u32 n_embd
//   u32 handle_bytes   always 64 (hipIpcMemHandle_t)
//   repeated n_slots: u8 handle[handle_bytes]   slot index = position
// The spine owns the slot allocations; the worker opens each handle on its own device.
constexpr uint32_t PIPE_DEVPLANE_MAX_SLOTS   = 8;
constexpr uint32_t PIPE_DEVPLANE_HANDLE_BYTES = 64;
struct pipe_expert_devplane_attach {
    uint32_t                                  max_tokens = 0;
    uint32_t                                  n_embd     = 0;
    std::vector<std::array<uint8_t, 64>>      handles;   // one per slot; handles.size() == n_slots
};

// PIPE_EXPERT_DEVPLANE_ATTACH_ACK payload (type 30):
//   u32 tag "DPA2"; u32 accepted (0/1); u32 reason_len; u8 reason[reason_len]
struct pipe_expert_devplane_attach_ack {
    bool        accepted = false;
    std::string reason;
};

// PIPE_EXPERT_DEVPLANE_REQ (type 32) and the body of PIPE_EXPERT_DEVPLANE_CHUNK (type 31):
// the regular dispatch-request header and assignments, with activation_bytes == 0, then
//   u32 slot        index into the attach's handles
//   u32 row_offset  first row of the slot holding this request's n_tokens activation rows
// Chunk frames prepend the five-u32 chunk prefix (pipe_expert_devplane_chunk).
struct pipe_expert_devplane_req {
    pipe_expert_dispatch_req request;   // request.activations stays empty; n_tokens/assignments/swiglu_clamp/layer set
    uint32_t                 slot       = 0;
    uint32_t                 row_offset = 0;
};

struct pipe_expert_devplane_chunk {
    uint32_t                 chunk_index = 0;
    uint32_t                 chunk_count = 0;
    uint32_t                 total_tokens = 0;
    uint32_t                 token_start = 0;
    uint32_t                 token_end = 0;
    pipe_expert_devplane_req request;
};

// WP_DISPATCH_STREAM. The token range is half-open [token_start, token_end).
// The embedded request carries the assignments and activations for that range.
struct pipe_expert_dispatch_chunk {
    uint32_t                 chunk_index = 0;
    uint32_t                 chunk_count = 0;
    uint32_t                 total_tokens = 0;
    uint32_t                 token_start = 0;
    uint32_t                 token_end = 0;
    pipe_expert_dispatch_req request;
};

// WP_DISPATCH_DEDUP_ACTIVATIONS. Payload: u32 n_subscribers, f32
// activations[n_tokens * n_embd] (n_tokens from the matching BEGIN, same
// validation as pipe_expert_dispatch_acts). n_subscribers is the number of
// co-located secondaries that will be told to read this segment; the worker
// seeds its shm refcount with n_subscribers + 1 (itself) so the LAST reader
// out -- publisher or a subscriber, whichever finishes last -- unlinks it.
// n_subscribers == 0 is legal (a "primary" with no siblings this round, e.g.
// residency made a normally-secondary worker cheapest to dispatch through) and
// just means the worker publishes for no one and unlinks once it is done with
// its own compute.
struct pipe_expert_dispatch_acts_publish {
    uint32_t            n_subscribers = 0;
    std::vector<float>  activations;
};

// Primary -> spine, before the primary's PIPE_EXPERT_PARTIAL. success=false on
// ANY publish failure (shm_open/ftruncate/mmap/short write) -- the primary
// still computes its own partial from the activations it already has in hand
// either way, so a publish failure costs a sibling's fallback, never the
// primary's own correctness.
struct pipe_expert_acts_publish_ack {
    bool success = false;
};

// Spine -> secondary. Payload: u32 n_tokens (redundant with BEGIN; a sanity
// check the worker uses against the shm segment's own header rather than
// trusting either source alone).
struct pipe_expert_dispatch_acts_ref {
    uint32_t n_tokens = 0;
};

// A prefetch hint: "you are about to be asked for these experts on this layer".
//
// FIRE AND FORGET. There is no response frame and no seq_id correlation; the
// header's seq_id is informational only. A worker is free to ignore the hint
// entirely, act on part of it, or be interrupted mid-warm by a real request --
// the hint carries NO correctness weight. That is deliberate and it is the
// property that makes this safe to add: the dispatch path is unchanged, so a
// hint that is wrong, late, or dropped can only cost I/O, never an answer.
// Workers receive complete frames and dispatch by type, so this frame may occur
// between request frames, including between split BEGIN and ACTS frames.
//
// EXPERT IDS, NOT PAGES. The spine cannot resolve a page: under cross-machine
// dispatch deepseek4.cpp marks the routed experts TENSOR_SKIP, so the spine has
// no routed-expert catalog to resolve against (and in the config of record it has
// no WeightPager at all -- llama-server runs the dense spine without
// --weight-paging, so llama_wp_on_draft_tokens returns 0 at its null check before
// doing anything). Each worker owns the shard, so each worker does its own
// expert -> page resolution against its own catalog. This is why the hint stops
// at expert ids: it is the last representation both sides can agree on.
//
// The ids are ascending and unique on the wire. Ascending is not cosmetic --
// it is the ORDER the reads should be issued in, which is the whole point on the
// prefill path (a sorted stream is the only regime where the drive's sequential
// bandwidth is reachable), and it lets the decoder validate dedup in one pass
// instead of building a set.
//
// Payload:
//   i32 layer
//   u32 n_experts
//   u32 provenance                (PIPE_HINT_*)
//   i32 expert_id[n_experts]      (strictly ascending, all >= 0)
//
// PROVENANCE IS NOT A HINT ABOUT QUALITY, IT IS A STATEMENT ABOUT CERTAINTY.
// CERTAIN ids come from a token the target is already committed to processing --
// they cannot be wrong. PREDICTED ids come from the previous draft block, which
// is right about 40% of the time per expert. The worker keeps both, but it must
// not spend the same residency on them: a predicted page that outranks a certain
// one converts a free guess into a displaced fact.
enum pipe_hint_provenance : uint32_t {
    PIPE_HINT_CERTAIN   = 0,
    PIPE_HINT_PREDICTED = 1,
};

struct pipe_expert_prefetch_hint {
    int32_t              layer      = -1;
    uint32_t             provenance = PIPE_HINT_CERTAIN;
    std::vector<int32_t> expert_ids;
};

// Payload:
//   i32 layer
//   u32 n_tokens
//   i32 dtype                        (pipe_hidden_type: F32=0 default, F16=1)
//   u8[] partial   n_tokens*n_embd elements, elt_size(dtype) bytes each,
//                  f32 or f16 per IEEE754 depending on dtype
struct pipe_expert_partial {
    int32_t            layer    = -1;
    uint32_t           n_tokens = 0;
    // *** f32 ON THE WIRE, ALWAYS. CHANGED 2026-08-04 -- THIS WAS A CORRECTNESS
    // BUG (see the full history below); f32 is the safe default and, as of
    // 2026-08-19, the ONLY thing this process will ever encode here.
    //
    // Each worker sums ITS OWN subset of a layer's experts in f32 and the spine adds
    // the per-worker subtotals. Sending the subtotal as f16 rounded it to an 11-bit
    // mantissa (~5e-4 relative) AT THE PARTITION BOUNDARY, so the final MoE output
    // depended on WHICH WORKER GOT WHICH EXPERT -- and that assignment is chosen by
    // choose_worker() from residency, in-request assigned counts, and a rotating
    // machine cursor, all of which move with batch width. Net effect: changing the
    // speculative draft length (i.e. conf_min) silently changed the generated text at
    // temperature 0, because moving one expert between workers re-rounded two
    // subtotals and perturbed the layer output by ~1e-3 relative -- four orders of
    // magnitude above f32 reordering noise -- which the hyper-connection gates and the
    // discontinuous router top-k then amplified into a different trajectory.
    // f32 removes the amplifier entirely; what remains is ordinary f32 reordering
    // (~1e-7). Costs 2x bytes on the partial-return path only.
    //
    // *** dtype ADDED 2026-08-17 (WP_EXPERT_PARTIAL_DTYPE), REMOVED 2026-08-19. ***
    // The correctness bug above was about f16 being UNCONDITIONAL and UN-TAGGED: the
    // spine had no way to know a partial had been rounded, so a partition-dependent
    // subtotal error looked like ordinary noise. The dtype tag fixed the DETECTION
    // problem -- `dtype` says exactly what `partial`'s bytes mean on THIS frame, so
    // the spine always decodes correctly regardless of what any worker's env var
    // says -- but it never fixed the underlying risk: an f16 partial reintroduces
    // the SAME quantization amplification the 2026-08-04 note above describes
    // (~5e-4 relative per worker, amplified by hyper-connection gates and the
    // discontinuous router top-k), which still makes a temperature-0 trajectory depend on worker
    // assignment. Measured savings were ~16 KB per layer per remote worker (~0.13 ms)
    // against that risk, and f16 partials independently measured at -10% decode
    // throughput anyway -- worst cost/risk ratio in the codebase per external review.
    // WP_EXPERT_PARTIAL_DTYPE=f16 has been DELETED: this process can no longer
    // PRODUCE an f16 partial (see pipe_encode_expert_partial() in
    // pipe-protocol.cpp, which now rejects any dtype other than PIPE_HIDDEN_F32).
    // DO NOT REINTRODUCE A WORKER-SIDE F16-ENCODE KNOB FOR THIS FIELD.
    //
    // The `dtype` field itself and PIPE_HIDDEN_F16 stay on the wire and in
    // pipe_decode_expert_partial() on purpose: a worker built from an older
    // commit may still be running against a newer spine during a rolling
    // restart (and vice versa), and it must keep decoding correctly rather than
    // erroring on a frame a stale peer legitimately sent.
    int32_t             dtype = PIPE_HIDDEN_F32;
    std::vector<float> partial;
    // Already-packed ML8-4 payload for `partial`. Encode writes these bytes
    // and does not pack again. Empty unless the worker packed on device.
    std::vector<uint8_t> wire_bytes;
};

void pipe_expert_wire_unpack_ml8_4(float * dst, const uint8_t * src, size_t n);

// WP_EXPERT_WIRE_UNPACK_THREADS=N (default 1). Shared knob: the ml8_4 CPU
// unpack (pipe-protocol.cpp) and the spine's row-range fold (scatter_add,
// pipe-expert-dispatcher.cpp) both read it, so one setting controls both
// halves of "unpack+fold" for the kernel-free CPU-threaded A/B path.
int pipe_expert_wire_unpack_threads();

// Payload: u32 part_index, u32 part_count, then a pipe_expert_partial payload.
struct pipe_expert_partial_stream {
    uint32_t             part_index = 0;
    uint32_t             part_count = 0;
    pipe_expert_partial  partial;
};

// WP_DISPATCH_STREAM. The partial contains only the rows in
// [token_start, token_end).
struct pipe_expert_partial_chunk {
    uint32_t             chunk_index = 0;
    uint32_t             chunk_count = 0;
    uint32_t             total_tokens = 0;
    uint32_t             token_start = 0;
    uint32_t             token_end = 0;
    pipe_expert_partial  partial;
};

// ---------------------------------------------------------------------------
// dense-segment payloads

// The fixed framing version is PIPE_VERSION. Each segment payload starts with
// its own version so fields can evolve without ambiguity once the segment
// family is deployed.
// HELLO 3 -> 4 (2026-08-15): terminal_kind negotiation (logits-on-head).
// HELLO 4 -> 5 (2026-08-16): interior tap negotiation (tap_layers / tap_width).
// HELLO 5 -> 6 (2026-08-16): nextn sideband negotiation (nextn_need / nextn_width).
static constexpr uint32_t PIPE_SEGMENT_HELLO_VERSION    = 6;
// FWD 2 -> 3 (2026-08-16): the response may carry interior tap rows after `nextn`.
// FWD 3 -> 4 (2026-08-16): nextn_aliased. When set, the `nextn` run is OMITTED from the
// payload and is bit-identical to `activations`; the head reconstructs it locally.
static constexpr uint32_t PIPE_SEGMENT_FWD_VERSION      = 4;
static constexpr uint32_t PIPE_SEGMENT_CTRL_VERSION     = 1;
static constexpr uint32_t PIPE_SEGMENT_CTRL_ACK_VERSION = 1;

struct pipe_segment_hello {
    uint32_t    version                 = PIPE_SEGMENT_HELLO_VERSION;
    uint32_t    segment_id              = 0;
    int32_t     layer_first              = -1;
    int32_t     layer_last               = -1;
    std::string model_identity_sha256;
    int32_t     n_embd                  = 0;
    uint32_t    n_vocab                 = 0;
    uint32_t    wire_precision          = PIPE_SEGMENT_WIRE_F32;
    uint64_t    capabilities            = 0;
    uint64_t    cache_epoch             = 0;
    // What the head REQUIRES the terminal segment to return. A tail that cannot
    // serve this kind must reject the HELLO, never quietly send the other one.
    uint32_t    terminal_kind           = PIPE_SEGMENT_TERMINAL_HIDDEN;
    // INTERIOR TAPS the head REQUIRES this segment to extract, ascending, all inside
    // the segment's band. A segment that was not configured to extract exactly these
    // must reject the HELLO: silently returning none leaves the head conditioning a
    // speculative draft on a stale buffer, which does not change the verified output
    // and therefore cannot be caught by any parity test.
    std::vector<uint32_t> tap_layers;
    // Whether the head will actually READ the terminal segment's nextn sideband. True
    // only under --spec-type draft-mtp, whose drafter verifies against the target's
    // pre-LM-head hidden state; draft-dspark conditions on interior taps plus its own
    // draft context's nextn, and a no-spec run reads nothing. A tail must serialize the
    // sideband ONLY when this is set -- shipping it unasked cost a full duplicate
    // n_embd f32 run per token on the production arm.
    //
    // Declared as a need rather than inferred from terminal_kind because the two are
    // independent: the LOGITS arm also has a nextn sideband, and it is the only arm
    // where the sideband is genuinely different data from the terminal payload.
    uint32_t              nextn_need = 0;
};

struct pipe_segment_hello_ack {
    uint32_t    version = PIPE_SEGMENT_HELLO_VERSION;
    bool        accepted = false;
    uint32_t    n_vocab = 0;
    uint32_t    rs_snapshots = 0;
    // What this segment WILL return. On an accepted HELLO the head asserts this
    // equals what it asked for; terminal_width is the f32 column count that
    // implies (n_vocab for LOGITS, n_embd for HIDDEN) and is what the head sizes
    // its decode against. Non-terminal segments echo the request and report
    // terminal_width = n_embd.
    uint32_t    terminal_kind = PIPE_SEGMENT_TERMINAL_HIDDEN;
    uint32_t    terminal_width = 0;
    std::string reason;
    // Interior taps this segment WILL extract, echoing the request, plus the f32 column
    // count of one tap row (n_embd). tap_width is negotiated rather than assumed --
    // nextn_width is hardcoded on both sides today and only fails safe by accident.
    //
    // Declared AFTER `reason` on purpose, even though the wire order puts them before
    // it: this struct is aggregate-initialized positionally at several call sites, and
    // appending keeps every existing 7-field initializer valid.
    std::vector<uint32_t> tap_layers;
    uint32_t    tap_width = 0;
    // The f32 column count this segment WILL put in pipe_segment_fwd_resp::nextn, or 0
    // when it will send none. A terminal segment answers n_embd_out if the head declared
    // nextn_need and 0 otherwise; a non-terminal segment always answers 0. The head
    // asserts this against what it asked for, so a worker that ignores the need flag
    // fails at the handshake instead of appending bytes the head's frame-length check
    // would reject on the first forward.
    //
    // Appended for the same positional-initializer reason as tap_layers/tap_width above,
    // even though the wire puts it in the fixed region next to tap_width.
    uint32_t    nextn_width = 0;
};

// F32 activations are [n_tokens, n_embd] in token-major order. The header's
// seq_id and this payload seq_id must agree; carrying it in both places makes
// a bad or stale forwarding implementation detectable before it computes.
struct pipe_segment_fwd_req {
    uint32_t             version          = PIPE_SEGMENT_FWD_VERSION;
    uint64_t             session_id       = 0;
    uint64_t             seq_id           = 0;
    uint32_t             n_tokens         = 0;
    uint32_t             n_pos_per_token  = 1;
    uint32_t             n_seqs           = 1;
    std::vector<int32_t> positions;
    std::vector<uint32_t> seq_token_counts;
    std::vector<float>   activations;
};

struct pipe_segment_fwd_resp {
    uint32_t           version    = PIPE_SEGMENT_FWD_VERSION;
    uint64_t           session_id = 0;
    uint64_t           seq_id     = 0;
    uint32_t           n_tokens   = 0;
    uint32_t           output_width = 0;
    uint32_t           nextn_width = 0;
    // Interior taps: n_taps rows-blocks of [n_tokens, tap_width] f32, concatenated in
    // the ascending tap_layers order negotiated at HELLO. n_taps is carried explicitly
    // so the decoder can check the exact length without a second out-of-band value.
    uint32_t           tap_width = 0;
    uint32_t           n_taps = 0;
    std::vector<float> activations;
    std::vector<float> nextn;
    std::vector<float> taps;
    // NEXTN DEDUP. When set, `nextn` is bit-identical to `activations` and its f32 run is
    // OMITTED from the payload entirely -- the frame carries one copy, not two. Requires
    // nextn_width == output_width and nextn_width != 0.
    //
    // Decided PER RESPONSE by the tail, by comparing the two buffers it already holds,
    // NOT by assuming they must match. They coincide only under the HIDDEN terminal
    // payload and only for architectures whose t_h_nextn is the post-output_norm tensor
    // that t_embd is also taken from (qwen35.cpp:350-361 is the production case). Under
    // LOGITS they are categorically different (n_vocab logits vs n_embd hidden), and
    // architectures such as deepseek4.cpp:373 / dflash.cpp:418 set t_h_nextn to a
    // confidence vector instead. An equality TEST covers all of them without the
    // protocol having to know which model is loaded, and the reconstruction is exact by
    // construction, so nothing here can perturb a token.
    //
    // The DECODER leaves `nextn` empty and only reports the flag; reconstruction happens
    // in pipe-dense-segment-client, so encode/decode stays a pure byte transform and a
    // round-trip test still compares like with like.
    uint32_t           nextn_aliased = 0;
};

// RESET starts an empty cache epoch. KV_TRIM makes speculative rollback
// ordered at every segment. PROMPT_REUSE asks whether a content-addressed
// prefix of n_past tokens is available in this epoch.
struct pipe_segment_ctrl {
    uint32_t               version                = PIPE_SEGMENT_CTRL_VERSION;
    uint32_t               control                = PIPE_SEGMENT_CTRL_RESET;
    uint64_t               session_id             = 0;
    uint64_t               cache_epoch            = 0;
    uint32_t               n_past                 = 0;
    std::string            prompt_identity_sha256;
};

struct pipe_segment_ctrl_ack {
    uint32_t version     = PIPE_SEGMENT_CTRL_ACK_VERSION;
    uint32_t control     = PIPE_SEGMENT_CTRL_RESET;
    uint64_t session_id  = 0;
    uint64_t cache_epoch = 0;
    uint32_t status      = PIPE_SEGMENT_CTRL_APPLIED;
    uint32_t n_past      = 0;
};

// ---------------------------------------------------------------------------
// header + frame primitives (byte-explicit, little-endian)

struct pipe_frame_header {
    uint32_t magic   = 0;
    uint32_t version = 0;
    uint32_t type    = 0;
    uint32_t flags   = 0;
    uint64_t seq_id  = 0;
    uint64_t length  = 0;
};

// Serialise `h` into exactly PIPE_HEADER_SIZE bytes (little-endian).
void pipe_encode_header(uint8_t out[PIPE_HEADER_SIZE], const pipe_frame_header & h);

// Parse a header from exactly PIPE_HEADER_SIZE bytes. Throws
// pipe_protocol_error on bad magic, wrong version, or length >
// PIPE_MAX_PAYLOAD. Does NOT allocate.
pipe_frame_header pipe_decode_header(const uint8_t in[PIPE_HEADER_SIZE]);

// Thrown on any framing/validation error. Carries the PIPE_ERROR code the
// peer should be sent when the error surfaces on a live connection.
struct pipe_protocol_error : std::runtime_error {
    explicit pipe_protocol_error(pipe_error_code code, const std::string & m)
        : std::runtime_error(m), code(code) {}
    pipe_protocol_error(pipe_error_code code, const char * m)
        : std::runtime_error(m), code(code) {}
    pipe_error_code code;
};

// ---------------------------------------------------------------------------
// payload encode/decode (pure buffers; no sockets here)

std::vector<uint8_t> pipe_encode_hello     (const pipe_hello    & p);
std::vector<uint8_t> pipe_encode_fwd_req   (const pipe_fwd_req  & p, int32_t hidden_type);
std::vector<uint8_t> pipe_encode_fwd_resp  (const pipe_fwd_resp & p);
std::vector<uint8_t> pipe_encode_token     (const pipe_token    & p);
std::vector<uint8_t> pipe_encode_error     (const pipe_error    & p);
std::vector<uint8_t> pipe_encode_expert_hello(const pipe_expert_hello & p);
std::vector<uint8_t> pipe_encode_expert_hello_ack(const pipe_expert_hello_ack & p);
std::vector<uint8_t> pipe_encode_expert_dispatch_req(const pipe_expert_dispatch_req & p);
std::vector<uint8_t> pipe_encode_expert_shm_ref(const pipe_expert_shm_ref & p);
std::vector<uint8_t> pipe_encode_expert_dispatch_begin(const pipe_expert_dispatch_begin & p);
std::vector<uint8_t> pipe_encode_expert_dispatch_acts(const pipe_expert_dispatch_acts & p);
std::vector<uint8_t> pipe_encode_expert_dispatch_chunk(const pipe_expert_dispatch_chunk & p);
// WP_DISPATCH_DEVICE_PLANE encoders/decoders (types 29, 30, 31 body, 32 body). Default off: nothing calls them yet.
std::vector<uint8_t> pipe_encode_expert_devplane_attach(const pipe_expert_devplane_attach & p);
std::vector<uint8_t> pipe_encode_expert_devplane_attach_ack(const pipe_expert_devplane_attach_ack & p);
std::vector<uint8_t> pipe_encode_expert_devplane_req(const pipe_expert_devplane_req & p);
std::vector<uint8_t> pipe_encode_expert_devplane_chunk(const pipe_expert_devplane_chunk & p);
// WP_DOORBELL encoders/decoders (types 33, 34). Default off: nothing calls them unless WP_DOORBELL=1.
std::vector<uint8_t> pipe_encode_expert_doorbell_attach(const pipe_expert_doorbell_attach & p);
std::vector<uint8_t> pipe_encode_expert_doorbell_attach_ack(const pipe_expert_doorbell_attach_ack & p);

// ---------------------------------------------------------------------------
// prepacked expert-dispatch encoding (WP_DISPATCH_STREAM / plan_requests()
// pack-once path).
//
// Every worker on a layer is sent the SAME activation values -- only the
// expert assignments differ -- so packing the wire dtype once per
// plan_requests() call and slicing it per worker/chunk saves the redundant
// re-pack pipe_encode_expert_dispatch_req() would otherwise do per frame.
// These entry points take activations that are ALREADY packed in the current
// WP_EXPERT_WIRE dtype and produce frames byte-identical to what the
// f32-in encoders above would produce for the same logical request.
//
// Row-separability (why slicing a whole-matrix pack is valid): f32 and bf16
// pack one value at a time, so any row range packs independently of any
// other. q8_0 and ml8_4 pack independent 32-value blocks; with n_embd a
// multiple of 32, a token row is an integer number of blocks, so a block
// never straddles a row boundary and packing the whole matrix agrees byte-
// for-byte with packing any contiguous row range (or any row subset, applied
// one row at a time) of it. This does NOT hold when n_embd % 32 != 0 for a
// block dtype -- callers must fall back to the f32-in path in that case.

// The current WP_EXPERT_WIRE dtype (PIPE_HIDDEN_*) and the packed byte count
// for one row of `n_embd` values in it. Exposed so callers can size and
// validate a prepacked buffer without duplicating expert_wire_bytes().
int32_t  pipe_expert_wire_dtype();
uint64_t pipe_expert_wire_row_bytes(int32_t n_embd);

// WP_EXPERT_ENCODE_THREADS=N (default 1, current single-threaded behaviour
// byte-for-byte): thread count used by pipe_expert_wire_pack_matrix's row-block
// packing and write_expert_dispatch_req_header's per-assignment weight writes,
// both in pipe-protocol.cpp. Exposed so callers (e.g. the dispatcher's own
// stream-chunk encode loop) can share the same knob and pool sizing.
int pipe_expert_encode_threads();

// Packs `n_tokens` rows of `n_embd` f32 values (row-major, [n_tokens, n_embd])
// into `dst` in the current WP_EXPERT_WIRE dtype. `dst` must hold at least
// n_tokens * pipe_expert_wire_row_bytes(n_embd) bytes. Row-separable per the
// note above.
void pipe_expert_wire_pack_matrix(uint8_t * dst, const float * src, uint32_t n_tokens, int32_t n_embd);

// pipe_encode_expert_dispatch_req(), but the activation tail is supplied
// already packed rather than packed from f32 here. `packed_len` must equal
// expert_wire_bytes(n_tokens * n_embd, expert_wire_dtype()) or this fails
// exactly like the existing encoders do on a size mismatch.
std::vector<uint8_t> pipe_encode_expert_dispatch_req_prepacked(
    int32_t layer, uint32_t n_tokens, int32_t n_embd,
    const std::vector<pipe_expert_assignment> & assignments, float swiglu_clamp,
    const uint8_t * packed_activations, size_t packed_len);

// pipe_encode_expert_dispatch_chunk(), but writes the 20-byte chunk header and
// the request directly into `out` (resized to fit) instead of building an
// intermediate request buffer and memcpy'ing it in. `chunk_assignments` must
// already be sliced to the chunk's [token_start, token_end) width (weights of
// length token_end - token_start). `packed_activations`/`packed_len` are this
// chunk's row range only, already packed -- typically a byte slice of a
// whole-layer pack via pipe_expert_wire_row_bytes().
void pipe_encode_expert_dispatch_chunk_prepacked(
    std::vector<uint8_t> & out,
    uint32_t chunk_index, uint32_t chunk_count, uint32_t total_tokens,
    uint32_t token_start, uint32_t token_end,
    int32_t layer, int32_t n_embd,
    const std::vector<pipe_expert_assignment> & chunk_assignments, float swiglu_clamp,
    const uint8_t * packed_activations, size_t packed_len);

// pipe_encode_expert_dispatch_acts(), but the activations are already packed.
// The ACTS payload has no header -- it is exactly the packed bytes -- so this
// only validates `packed_len` and hands them back as the payload vector.
std::vector<uint8_t> pipe_encode_expert_dispatch_acts_prepacked(
    uint32_t n_tokens, int32_t n_embd, const uint8_t * packed_activations, size_t packed_len);

std::vector<uint8_t> pipe_encode_expert_dispatch_acts_publish(const pipe_expert_dispatch_acts_publish & p);
std::vector<uint8_t> pipe_encode_expert_acts_publish_ack(const pipe_expert_acts_publish_ack & p);
std::vector<uint8_t> pipe_encode_expert_dispatch_acts_ref(const pipe_expert_dispatch_acts_ref & p);
std::vector<uint8_t> pipe_encode_expert_prefetch_hint(const pipe_expert_prefetch_hint & p);
std::vector<uint8_t> pipe_encode_expert_partial(const pipe_expert_partial & p);
std::vector<uint8_t> pipe_encode_expert_partial_stream(const pipe_expert_partial_stream & p);
std::vector<uint8_t> pipe_encode_expert_partial_chunk(const pipe_expert_partial_chunk & p);
void pipe_encode_expert_partial_stream_into(
        std::vector<uint8_t> & out, uint32_t part_index, uint32_t part_count,
        const pipe_expert_partial & p);

// Same encoding, written into a caller-owned buffer instead of a fresh one.
// `out` is resized to the exact frame length and every byte of it is written,
// so the RESULT is byte-for-byte identical to pipe_encode_expert_partial() --
// this is an allocation strategy, not a format change, and the two are
// interchangeable on the wire.
//
// Why it exists. The worker encodes one of these per response, on every layer
// of every token, and the vector-returning form pays twice for that: a fresh
// heap allocation, and -- because std::vector's sized construction
// VALUE-INITIALISES -- a full zero-fill of the payload that the very next
// statement overwrites completely. Handing in a buffer that is already the
// right size makes resize() a no-op: no allocation, and no zero-fill, since
// resize only zeroes bytes it ADDS. Decode is fixed-shape across a run, so
// after the first response the buffer stops changing size and both costs go to
// zero.
//
// The caller owns the lifetime and the aliasing: `out` must not be the source
// of anything still in flight, and a reused buffer must not be shared between
// threads. Contents before the call are irrelevant and are not read.
// Host-side wall times of one ml8_4 pack (instrumentation). Filled only when a
// non-null pointer is passed to pipe_encode_expert_partial_into; the layout must
// match the struct of the same name that ggml_cuda_expert_wire_pack_ml8_4_timed
// (ggml/src/ggml-cuda/allreduce.cu) fills.
struct pipe_ml8_pack_timing {
    uint64_t ns_lock        = 0;   // waiting for the process-global pack mutex
    uint64_t ns_h2d         = 0;   // H2D enqueue calls
    uint64_t ns_kernel_sync = 0;   // pack-kernel launch calls + cudaStreamSynchronize
    uint64_t ns_d2h         = 0;   // D2H enqueue calls
};
void pipe_encode_expert_partial_into(std::vector<uint8_t> & out, const pipe_expert_partial & p,
                                     pipe_ml8_pack_timing * ml8_timing = nullptr);
std::vector<uint8_t> pipe_encode_segment_hello(const pipe_segment_hello & p);
std::vector<uint8_t> pipe_encode_segment_hello_ack(const pipe_segment_hello_ack & p);
std::vector<uint8_t> pipe_encode_segment_fwd_req(const pipe_segment_fwd_req & p, int32_t n_embd);
std::vector<uint8_t> pipe_encode_segment_fwd_resp(const pipe_segment_fwd_resp & p);
std::vector<uint8_t> pipe_encode_segment_ctrl(const pipe_segment_ctrl & p);
std::vector<uint8_t> pipe_encode_segment_ctrl_ack(const pipe_segment_ctrl_ack & p);
// PING/PONG carry no payload.

pipe_hello     pipe_decode_hello     (const uint8_t * buf, size_t len);
pipe_fwd_req   pipe_decode_fwd_req   (const uint8_t * buf, size_t len, int32_t n_embd, int32_t hidden_type);
pipe_fwd_resp  pipe_decode_fwd_resp  (const uint8_t * buf, size_t len, int32_t n_embd, int32_t hidden_type);
pipe_token     pipe_decode_token     (const uint8_t * buf, size_t len);
pipe_error     pipe_decode_error     (const uint8_t * buf, size_t len);
pipe_expert_hello pipe_decode_expert_hello(const uint8_t * buf, size_t len);
pipe_expert_hello_ack pipe_decode_expert_hello_ack(const uint8_t * buf, size_t len);
pipe_expert_devplane_attach     pipe_decode_expert_devplane_attach(const uint8_t * buf, size_t len);
pipe_expert_devplane_attach_ack pipe_decode_expert_devplane_attach_ack(const uint8_t * buf, size_t len);
// No n_embd: the body carries no activations; the caller validates slot and row_offset against its slot size.
pipe_expert_devplane_req        pipe_decode_expert_devplane_req(const uint8_t * buf, size_t len);
pipe_expert_devplane_chunk      pipe_decode_expert_devplane_chunk(const uint8_t * buf, size_t len);
pipe_expert_doorbell_attach     pipe_decode_expert_doorbell_attach(const uint8_t * buf, size_t len);
pipe_expert_doorbell_attach_ack pipe_decode_expert_doorbell_attach_ack(const uint8_t * buf, size_t len);
// reuse_activations (WP_WORKER_ACT_POOL=1 callers only): when non-null, its
// contents are moved into the returned request's `activations` BEFORE the
// resize() that sizes it for this frame, so a buffer with enough existing
// capacity (e.g. from a pool of same-shape chunks) is resized in place
// instead of the vector allocating a fresh block. `*reuse_activations` is
// left moved-from (empty) either way. Every existing caller passes nullptr
// and gets byte-identical behaviour to before this parameter existed.
pipe_expert_dispatch_req pipe_decode_expert_dispatch_req(
    const uint8_t * buf, size_t len, int32_t n_embd,
    std::vector<float> * reuse_activations = nullptr);
pipe_expert_dispatch_req pipe_decode_expert_dispatch_req_view(
    const uint8_t * buf, size_t len, int32_t n_embd);
pipe_expert_shm_ref pipe_decode_expert_shm_ref(const uint8_t * buf, size_t len);
pipe_expert_dispatch_begin pipe_decode_expert_dispatch_begin(
    const uint8_t * buf, size_t len);
pipe_expert_dispatch_acts pipe_decode_expert_dispatch_acts(
    const uint8_t * buf, size_t len, uint32_t n_tokens, int32_t n_embd);
// reuse_activations: forwarded as-is to the pipe_decode_expert_dispatch_req()
// call this makes internally -- see that function's doc comment. nullptr
// (every existing caller) is byte-identical to before this parameter existed.
pipe_expert_dispatch_chunk pipe_decode_expert_dispatch_chunk(
    const uint8_t * buf, size_t len, int32_t n_embd,
    std::vector<float> * reuse_activations = nullptr);
pipe_expert_dispatch_acts_publish pipe_decode_expert_dispatch_acts_publish(
    const uint8_t * buf, size_t len, uint32_t n_tokens, int32_t n_embd);
pipe_expert_acts_publish_ack pipe_decode_expert_acts_publish_ack(
    const uint8_t * buf, size_t len);
pipe_expert_dispatch_acts_ref pipe_decode_expert_dispatch_acts_ref(
    const uint8_t * buf, size_t len);
pipe_expert_prefetch_hint pipe_decode_expert_prefetch_hint(
    const uint8_t * buf, size_t len);

// PIPE_EXPERT_SCORE_SUMMARY payload (type 28):
//   i32 layer
//   i32 expert_first        global id of scores[0]; the worker's range start
//   u32 n                   number of experts covered (>= 1)
//   u8  scores[n]           per-expert router score, 0..255, relative to the
//                           layer's max (rank signal only)
struct pipe_expert_score_summary {
    int32_t              layer        = -1;
    int32_t              expert_first = -1;
    std::vector<uint8_t> scores;
};
std::vector<uint8_t> pipe_encode_expert_score_summary(const pipe_expert_score_summary & p);
pipe_expert_score_summary pipe_decode_expert_score_summary(const uint8_t * buf, size_t len);
// keep_ml8_4_packed=true (WP_EXPERT_WIRE_GPU_UNPACK's decode side): when the
// frame's dtype is PIPE_HIDDEN_ML8_4, skip the CPU dequant and return the raw
// 18-byte-per-32-value blocks in `wire_bytes` instead, with `dtype` left at
// PIPE_HIDDEN_ML8_4 (not forced to F32) and `partial` empty -- the caller
// (pipe-expert-dispatcher.cpp) is responsible for dequantizing, on GPU or by
// falling back to expert_wire_unpack_ml8_4 on CPU. Any other dtype decodes
// exactly as before (this flag only ever changes ML8_4 handling), so a caller
// that always passes false gets byte-for-byte the old behaviour.
pipe_expert_partial pipe_decode_expert_partial(
    const uint8_t * buf, size_t len, int32_t n_embd, bool keep_ml8_4_packed = false);
pipe_expert_partial_stream pipe_decode_expert_partial_stream(
    const uint8_t * buf, size_t len, int32_t n_embd);
// keep_ml8_4_packed: same meaning as on pipe_decode_expert_partial() above,
// forwarded to the embedded pipe_expert_partial. WP_DISPATCH_STREAM's chunk
// frames (PIPE_EXPERT_PARTIAL_CHUNK) are the actual wire shape for a streamed
// request -- WP_EXPERT_WIRE_GPU_UNPACK has to reach this decoder, not just
// pipe_decode_expert_partial(), or it never engages for a chunked response.
pipe_expert_partial_chunk pipe_decode_expert_partial_chunk(
    const uint8_t * buf, size_t len, int32_t n_embd, bool keep_ml8_4_packed = false);
pipe_segment_hello pipe_decode_segment_hello(const uint8_t * buf, size_t len);
pipe_segment_hello_ack pipe_decode_segment_hello_ack(const uint8_t * buf, size_t len);
pipe_segment_fwd_req pipe_decode_segment_fwd_req(const uint8_t * buf, size_t len, int32_t n_embd);
// tap_width / n_taps are what the head negotiated with THIS segment at HELLO; the
// decoder rejects a response that does not match, so a segment that silently stopped
// extracting fails here rather than leaving the head on a stale buffer.
//
// Deliberately NOT defaulted to 0. Defaults let an existing call site keep compiling
// while silently claiming "no taps negotiated", which turns a caller's oversight into a
// runtime frame mismatch instead of a compile error -- exactly how the tap-enabled
// worker roundtrip first failed. Every caller must state what it negotiated.
pipe_segment_fwd_resp pipe_decode_segment_fwd_resp(const uint8_t * buf, size_t len,
                                                    int32_t output_width, int32_t nextn_width,
                                                    int32_t tap_width, int32_t n_taps);
pipe_segment_ctrl pipe_decode_segment_ctrl(const uint8_t * buf, size_t len);
pipe_segment_ctrl_ack pipe_decode_segment_ctrl_ack(const uint8_t * buf, size_t len);

// ---------------------------------------------------------------------------
// HELLO validation

// Validate a peer's HELLO against our own identity and the full stage set we
// believe the pipeline has. `stages` must be the complete ordered set
// (head .. tail) assembled from every connected peer plus our own band, and
// is checked with llama_pipeline_validate_stages(). Also enforces the
// cross-machine invariants a single process cannot check alone:
//   - bands contiguous, non-overlapping, covering [0, n_layer-1]  (via helper)
//   - peer.n_layer == ours, peer.n_embd == ours
//   - peer.hidden_type == ours (one negotiated value per pipeline)
//   - the peer's declared band actually appears in `stages`
// Throws pipe_protocol_error(PIPE_ERR_HELLO, ...) on any mismatch.
void pipe_validate_hello(const pipe_hello & peer,
                         int32_t our_n_layer, int32_t our_n_embd, int32_t our_hidden_type,
                         const std::vector<llama_pipeline_stage> & stages);

// element size in bytes for a hidden_type (4 for F32, 2 for F16). Throws on
// an unknown type.
uint32_t pipe_hidden_elt_size(int32_t hidden_type);

// Encode/decode one compressed payload. The payload includes the PLC1 header
// and is independent of the frame header, which lets offline tools exercise
// the same codec as pipe_send_frame/pipe_recv_frame.
void pipe_wire_compress_payload(const uint8_t * src, size_t size,
                                pipe_wire_compress_mode mode,
                                std::vector<uint8_t> & out);
void pipe_wire_decompress_payload(const uint8_t * src, size_t size,
                                  pipe_wire_compress_mode mode,
                                  std::vector<uint8_t> & out);

// ---------------------------------------------------------------------------
// connection-level frame IO (needs pipe-transport; declared here so callers
// have one header for the whole protocol)

struct pipe_socket_t;

// Send one frame (header + payload) on `sock`. Returns false on transport
// error. `payload` may be empty (PING/PONG).
bool pipe_send_frame(pipe_socket_t & sock, pipe_frame_type type, uint64_t seq_id,
                     const uint8_t * payload, size_t payload_len);

// Receive one frame. On success fills `type`, `seq_id`, and `payload`
// (resized to the frame length; empty for PING/PONG). Returns false on
// transport error. Throws pipe_protocol_error on a malformed frame (bad
// magic/version/oversized length) -- the caller should send PIPE_ERROR and
// close. Never allocates before the header's length field is validated.
//
// `hdr_done_ns` (optional) closes the ONE gap in the pipeline's timing that no
// counter has ever bracketed. Every worker-side clock starts at or after
// pipe_recv_frame RETURNS -- i.e. after the whole body has landed -- so the
// interval between "the peer's bytes woke this thread" and "the frame is
// complete" is invisible to both ends: it is inside the requester's measured
// wait and outside the responder's service clock. When non-null, this is
// stamped the instant the 32-byte header recv returns, BEFORE the header is
// decoded and before the payload recv is issued, giving callers
//     body transfer = (time after pipe_recv_frame returns) - *hdr_done_ns
// The value is steady_clock nanoseconds since its epoch; compare it only
// against another steady_clock reading taken in the same process. Pass nullptr
// (the default) and NO clock is read at all -- the instrumentation is
// genuinely absent, not merely discarded, so a build with stats off is
// unchanged.
//
// Note this brackets header-recv-RETURN to body-complete, not NIC arrival to
// body-complete: time the frame spent in the socket buffer before this thread
// got to the recv is upstream of the first stamp and still not measured here.
bool pipe_recv_frame(pipe_socket_t & sock, pipe_frame_type & type, uint64_t & seq_id,
                     std::vector<uint8_t> & payload, uint64_t * hdr_done_ns = nullptr);

// Convenience: send a PIPE_ERROR frame. Best-effort; returns false if the
// transport is already broken.
bool pipe_send_error(pipe_socket_t & sock, uint64_t seq_id, pipe_error_code code,
                     const std::string & msg);
