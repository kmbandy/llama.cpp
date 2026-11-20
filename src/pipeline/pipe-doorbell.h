#pragma once

// WP_DOORBELL shared-memory region (design: ~/scratch/decode/struct/doorbell_integ_notes.txt, step 2).
//
// One POSIX shm segment per spine<->worker connection. The spine (owner) creates it, bump-allocates
// wait-slot and ring blocks out of it, and describes every block in a slot table that travels to the
// worker in PIPE_EXPERT_DOORBELL_ATTACH. The worker (attacher) maps the same bytes and, on GPU
// request, sees the same memory through a host pointer and (after register_device) a device pointer.
//
// Byte layout of a block (wait ctrl, f32 data, ring packed/ids/wts/valid) is owned by the GPU ops and the
// worker. This library only allocates, aligns, names and bounds-checks blocks; it never interprets bytes.
//
// Threading: alloc() and register_device() are called on the owner's setup thread. set_table() is called
// on the attacher's connection thread before the doorbell thread starts. After that the table is read-only
// and may be read from any thread. Byte synchronization between GPU and CPU is the caller's protocol
// (release/acquire on the ctrl block), not this library's.
//
// Build: the HIP registration path is compiled only under GGML_USE_HIP. Other builds return false from
// register_device() with an explanation, so callers fall back to the socket path.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Fixed sizes. Slots are aligned to PIPE_DOORBELL_ALIGN; the first PIPE_DOORBELL_HEADER_BYTES of every
// segment hold the segment header (magic, version, size) and no slot is ever placed there.
static constexpr size_t   PIPE_DOORBELL_ALIGN        = 64;
static constexpr size_t   PIPE_DOORBELL_HEADER_BYTES = 64;
static constexpr size_t   PIPE_DOORBELL_PAGE         = 4096;
static constexpr size_t   PIPE_DOORBELL_MAX_NAME     = 200;   // including the leading '/'
static constexpr uint32_t PIPE_DOORBELL_MAX_SLOTS    = 1u << 16;

// Kind of block. Values are part of the wire format; do not renumber.
enum pipe_doorbell_kind : uint32_t {
    PIPE_DOORBELL_KIND_NONE        = 0,  // invalid, never stored in a table
    // 64-byte wait control block (ggml_wait_ctrl layout: expect, flag, fail, pad[0..4]). Written by the
    // publish op (expect) and the worker (flag). Alignment 64 is mandatory.
    PIPE_DOORBELL_KIND_WAIT_CTRL   = 1,
    // f32 response rows, [n_embd x cap_tokens]. Written by the worker, read by WAIT_ADD.
    PIPE_DOORBELL_KIND_WAIT_DATA   = 2,
    // Packed activation wire bytes, [row_bytes x cap_tokens]. Written by the publish op.
    PIPE_DOORBELL_KIND_RING_PACKED = 3,
    // I32 expert ids, [k x cap_tokens], dense per token. Written by the publish op.
    PIPE_DOORBELL_KIND_RING_IDS    = 4,
    // F32 router weights, [k x cap_tokens]. Written by the publish op.
    PIPE_DOORBELL_KIND_RING_WTS    = 5,
    // uint8 valid mask, [cap_tokens]: 1 = real token row, 0 = phantom padding row (DFlash verify ubatches).
    // The worker skips rows with 0 when it rebuilds assignments. Written by the publish op's host setup.
    PIPE_DOORBELL_KIND_RING_VALID  = 6,
    // Anything else (tests, future blocks). Still bounds-checked and aligned.
    PIPE_DOORBELL_KIND_OPAQUE      = 15,
};

// One block inside the segment. Serialized verbatim by pipe_doorbell_encode_table().
struct pipe_doorbell_slot {
    uint64_t offset      = 0;   // byte offset from the segment base; multiple of PIPE_DOORBELL_ALIGN
    uint64_t bytes       = 0;   // logical size; the allocator reserves round_up(bytes, PIPE_DOORBELL_ALIGN)
    uint32_t kind        = PIPE_DOORBELL_KIND_NONE;  // pipe_doorbell_kind
    int32_t  layer       = -1;  // model layer, or -1 when not layer-specific
    uint32_t group       = 0;   // row group (PAR3 lane), 0 when not applicable
    uint32_t ring_index  = 0;   // ring entry (WP_WAIT_RING_SLOTS), 0 when not applicable
};

// Key identifying a block: (kind, layer, group, ring_index). Unique within a segment.
// Owner alloc() rejects duplicate keys. find() looks up by key.

class pipe_doorbell_segment {
public:
    pipe_doorbell_segment(const pipe_doorbell_segment &) = delete;
    pipe_doorbell_segment & operator=(const pipe_doorbell_segment &) = delete;
    ~pipe_doorbell_segment();

    // Spine (owner). Creates POSIX shm object `name` (must start with '/', no other '/', <= PIPE_DOORBELL_MAX_NAME
    // bytes, O_EXCL so a stale name fails rather than being reused). size_bytes is rounded up to
    // PIPE_DOORBELL_PAGE and must be >= PIPE_DOORBELL_HEADER_BYTES. The owner unlinks the name on destruction.
    // Returns nullptr and sets *err on failure.
    static std::unique_ptr<pipe_doorbell_segment> create(const std::string & name, size_t size_bytes, std::string * err);

    // Worker (attacher). Maps an existing segment. size_bytes must equal the size in the DOORBELL_ATTACH frame
    // and the size recorded in the segment header; otherwise the attach fails. Does not unlink on destruction.
    static std::unique_ptr<pipe_doorbell_segment> attach(const std::string & name, size_t size_bytes, std::string * err);

    const std::string & name() const { return name_; }
    size_t              size() const { return size_; }
    bool                is_owner() const { return owner_; }

    // Host address of the segment base in this process.
    uint8_t * host_base() const { return base_; }

    // Bytes in use: owner -> bump high-water mark; attacher -> end of the installed table's last block.
    size_t bytes_used() const;

    // ---- device side -------------------------------------------------------------------------------------
    // Registers the whole segment with hipHostRegister(hipHostRegisterMapped | hipHostRegisterPortable) and
    // resolves the device pointer valid on `device` (hipHostGetDevicePointer). Call once per process.
    // Single device per segment: a second call for a different device returns false. Idempotent for the same
    // device. Restores the calling thread's current device before returning.
    // Returns false and sets *err if the build has no HIP, the device cannot map host memory, or
    // registration fails. Callers treat false as "no doorbell" and fall back to the socket path.
    bool register_device(int device, std::string * err);
    bool     registered() const { return device_ >= 0; }
    int      device() const { return device_; }           // -1 when not registered
    uint8_t * device_base() const { return dbase_; }      // nullptr when not registered

    // ---- owner: allocation ------------------------------------------------------------------------------------
    // Reserves bytes (>0) at PIPE_DOORBELL_ALIGN. Fails (false, *err) when: not the owner, bytes == 0, the key
    // (kind, layer, group, ring_index) already exists, kind is NONE, the table is full (PIPE_DOORBELL_MAX_SLOTS),
    // or the segment has no room left. A failed alloc changes nothing. On success *out receives the new slot.
    // Registration covers the whole segment, so slots allocated after register_device() are device-visible.
    bool alloc(size_t bytes, uint32_t kind, int32_t layer, uint32_t group, uint32_t ring_index,
               pipe_doorbell_slot * out, std::string * err);

    // ---- attacher: table install -------------------------------------------------------------------------------
    // Validates the table against this segment (see pipe_doorbell_validate_table) and replaces the current table.
    // Re-attach with the same name is therefore just set_table() with the larger table. Owner: returns false.
    bool set_table(const std::vector<pipe_doorbell_slot> & table, std::string * err);

    // ---- both ---------------------------------------------------------------------------------------------------
    // The current table: owner = blocks allocated so far, attacher = last installed table.
    const std::vector<pipe_doorbell_slot> & slots() const { return slots_; }

    // Lookup by key. nullptr if absent.
    const pipe_doorbell_slot * find(uint32_t kind, int32_t layer, uint32_t group, uint32_t ring_index) const;

    // Host pointer for a block of this segment. The slot must lie inside the segment (not checked in release
    // builds; callers take slots from slots() or find()).
    void * host_ptr(const pipe_doorbell_slot & s) const { return base_ + s.offset; }

    // Device pointer for a block: nullptr when not registered.
    void * device_ptr(const pipe_doorbell_slot & s) const { return dbase_ ? dbase_ + s.offset : nullptr; }

private:
    pipe_doorbell_segment() = default;

    std::string                      name_;
    uint8_t *                        base_   = nullptr;
    size_t                           size_   = 0;
    bool                             owner_  = false;
    bool                             mapped_ = false;   // base_ is a live mmap (for destructor)
    int                              device_ = -1;
    uint8_t *                        dbase_  = nullptr;
    size_t                           bump_   = 0;       // owner only
    std::vector<pipe_doorbell_slot>  slots_;
};

// ---- table codec (the body carried by PIPE_EXPERT_DOORBELL_ATTACH) ----------------------------------------------
//
// All integers little-endian. Layout:
//   u32 magic = 0x31544244 ("DBT1")
//   u32 n_slots (<= PIPE_DOORBELL_MAX_SLOTS)
//   n_slots x { u32 kind; i32 layer; u32 group; u32 ring_index; u64 offset; u64 bytes }   (32 bytes each)
// Total length = 8 + 32 * n_slots.
std::vector<uint8_t> pipe_doorbell_encode_table(const std::vector<pipe_doorbell_slot> & slots);

// Decodes a table blob. Checks magic, n_slots, exact length, and non-zero kinds. Does NOT check bounds against
// a segment; call pipe_doorbell_validate_table() for that. Returns false and sets *err on malformed input.
bool pipe_doorbell_decode_table(const uint8_t * buf, size_t len, std::vector<pipe_doorbell_slot> * out, std::string * err);

// Checks, against a segment of `size` bytes: each block has kind != NONE, bytes > 0, offset aligned to
// PIPE_DOORBELL_ALIGN, offset >= PIPE_DOORBELL_HEADER_BYTES, offset + bytes <= size (overflow-safe), no two
// blocks overlap, and no duplicate (kind, layer, group, ring_index) key.
bool pipe_doorbell_validate_table(const std::vector<pipe_doorbell_slot> & slots, size_t size, std::string * err);

// Rounds v up to a multiple of a (a > 0).
static inline size_t pipe_doorbell_round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }
