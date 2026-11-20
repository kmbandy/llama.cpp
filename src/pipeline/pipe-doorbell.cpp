#include "pipe-doorbell.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#endif

// ---------------------------------------------------------------------------
// internal helpers

namespace {

constexpr uint32_t SEG_MAGIC   = 0x42444C50u; // "PLDB"
constexpr uint32_t SEG_VERSION = 1u;
constexpr uint32_t TABLE_MAGIC = 0x31544244u; // "DBT1"
constexpr size_t   TABLE_HDR   = 8;
constexpr size_t   TABLE_ENTRY = 32;

void set_err(std::string * err, const std::string & msg) {
    if (err) {
        *err = msg;
    }
}

std::string errno_str(const char * what) {
    return std::string(what) + ": " + std::strerror(errno);
}

void wr_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = (uint8_t) (v >> (8 * i));
    }
}

void wr_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t) (v >> (8 * i));
    }
}

uint32_t rd_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

uint64_t rd_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= (uint64_t) p[i] << (8 * i);
    }
    return v;
}

bool valid_name(const std::string & name, std::string * err) {
    if (name.size() < 2 || name.size() > PIPE_DOORBELL_MAX_NAME || name[0] != '/' ||
        name.find('/', 1) != std::string::npos) {
        set_err(err, "doorbell: shm name must start with '/', contain no other '/', and be 2..200 bytes: '" + name + "'");
        return false;
    }
    return true;
}

// Header lives in the first PIPE_DOORBELL_HEADER_BYTES: u32 magic, u32 version, u64 size, zero padding.
void write_header(uint8_t * base, uint64_t size) {
    std::memset(base, 0, PIPE_DOORBELL_HEADER_BYTES);
    wr_u32(base + 0, SEG_MAGIC);
    wr_u32(base + 4, SEG_VERSION);
    wr_u64(base + 8, size);
}

bool check_header(const uint8_t * base, uint64_t size, std::string * err) {
    if (rd_u32(base + 0) != SEG_MAGIC) {
        set_err(err, "doorbell: segment header magic mismatch");
        return false;
    }
    if (rd_u32(base + 4) != SEG_VERSION) {
        set_err(err, "doorbell: segment version mismatch");
        return false;
    }
    if (rd_u64(base + 8) != size) {
        set_err(err, "doorbell: segment header size does not match the attach size");
        return false;
    }
    return true;
}

bool same_key(const pipe_doorbell_slot & a, const pipe_doorbell_slot & b) {
    return a.kind == b.kind && a.layer == b.layer && a.group == b.group && a.ring_index == b.ring_index;
}

} // namespace

// ---------------------------------------------------------------------------
// segment

pipe_doorbell_segment::~pipe_doorbell_segment() {
#if defined(GGML_USE_HIP)
    if (device_ >= 0 && base_) {
        (void) hipHostUnregister(base_);
        (void) hipGetLastError();
    }
#endif
    if (mapped_) {
        munmap(base_, size_);
    }
    if (owner_ && !name_.empty()) {
        shm_unlink(name_.c_str());
    }
}

std::unique_ptr<pipe_doorbell_segment> pipe_doorbell_segment::create(const std::string & name, size_t size_bytes,
                                                                     std::string * err) {
    if (!valid_name(name, err)) {
        return nullptr;
    }
    const size_t size = pipe_doorbell_round_up(std::max(size_bytes, PIPE_DOORBELL_HEADER_BYTES), PIPE_DOORBELL_PAGE);

    const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        set_err(err, errno_str(("doorbell: shm_open(create) " + name).c_str()));
        return nullptr;
    }
    if (ftruncate(fd, (off_t) size) != 0) {
        set_err(err, errno_str("doorbell: ftruncate"));
        close(fd);
        shm_unlink(name.c_str());
        return nullptr;
    }
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        set_err(err, errno_str("doorbell: mmap(create)"));
        shm_unlink(name.c_str());
        return nullptr;
    }

    std::unique_ptr<pipe_doorbell_segment> seg(new pipe_doorbell_segment());
    seg->name_   = name;
    seg->base_   = (uint8_t *) p;
    seg->size_   = size;
    seg->owner_  = true;
    seg->mapped_ = true;
    seg->bump_   = PIPE_DOORBELL_HEADER_BYTES;
    write_header(seg->base_, size);
    return seg;
}

std::unique_ptr<pipe_doorbell_segment> pipe_doorbell_segment::attach(const std::string & name, size_t size_bytes,
                                                                     std::string * err) {
    if (!valid_name(name, err)) {
        return nullptr;
    }
    if (size_bytes < PIPE_DOORBELL_HEADER_BYTES || size_bytes % PIPE_DOORBELL_PAGE != 0) {
        set_err(err, "doorbell: attach size must be a non-zero multiple of the page size");
        return nullptr;
    }
    const int fd = shm_open(name.c_str(), O_RDWR, 0);
    if (fd < 0) {
        set_err(err, errno_str(("doorbell: shm_open(attach) " + name).c_str()));
        return nullptr;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t) st.st_size != size_bytes) {
        set_err(err, "doorbell: segment '" + name + "' size does not match the attach frame");
        close(fd);
        return nullptr;
    }
    void * p = mmap(nullptr, size_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        set_err(err, errno_str("doorbell: mmap(attach)"));
        return nullptr;
    }
    std::unique_ptr<pipe_doorbell_segment> seg(new pipe_doorbell_segment());
    seg->name_   = name;
    seg->base_   = (uint8_t *) p;
    seg->size_   = size_bytes;
    seg->owner_  = false;
    seg->mapped_ = true;
    if (!check_header(seg->base_, size_bytes, err)) {
        return nullptr; // destructor unmaps
    }
    return seg;
}

size_t pipe_doorbell_segment::bytes_used() const {
    if (owner_) {
        return bump_;
    }
    size_t end = PIPE_DOORBELL_HEADER_BYTES;
    for (const pipe_doorbell_slot & s : slots_) {
        end = std::max<size_t>(end, (size_t) (s.offset + pipe_doorbell_round_up(s.bytes, PIPE_DOORBELL_ALIGN)));
    }
    return end;
}

bool pipe_doorbell_segment::register_device(int device, std::string * err) {
#if defined(GGML_USE_HIP)
    if (device < 0) {
        set_err(err, "doorbell: invalid device index");
        return false;
    }
    if (device_ >= 0) {
        if (device_ == device) {
            return true;
        }
        set_err(err, "doorbell: segment already registered on device " + std::to_string(device_) +
                     ", refusing device " + std::to_string(device));
        return false;
    }
    int prev = 0;
    if (hipGetDevice(&prev) != hipSuccess) {
        (void) hipGetLastError();
        prev = -1;
    }
    auto restore = [&]() {
        if (prev >= 0) {
            (void) hipSetDevice(prev);
        }
    };
    if (hipSetDevice(device) != hipSuccess) {
        set_err(err, "doorbell: hipSetDevice(" + std::to_string(device) + ") failed: " +
                     hipGetErrorString(hipGetLastError()));
        restore();
        return false;
    }
    hipError_t e = hipHostRegister(base_, size_, hipHostRegisterMapped | hipHostRegisterPortable);
    if (e != hipSuccess) {
        set_err(err, std::string("doorbell: hipHostRegister(Mapped|Portable) failed: ") + hipGetErrorString(e));
        (void) hipGetLastError();
        restore();
        return false;
    }
    void * dptr = nullptr;
    e = hipHostGetDevicePointer(&dptr, base_, 0);
    if (e != hipSuccess || dptr == nullptr) {
        set_err(err, std::string("doorbell: hipHostGetDevicePointer failed: ") + hipGetErrorString(e));
        (void) hipHostUnregister(base_);
        (void) hipGetLastError();
        restore();
        return false;
    }
    device_ = device;
    dbase_  = (uint8_t *) dptr;
    restore();
    return true;
#else
    (void) device;
    set_err(err, "doorbell: this build has no HIP; register_device is unavailable");
    return false;
#endif
}

bool pipe_doorbell_segment::alloc(size_t bytes, uint32_t kind, int32_t layer, uint32_t group, uint32_t ring_index,
                                  pipe_doorbell_slot * out, std::string * err) {
    if (!owner_) {
        set_err(err, "doorbell: alloc on an attached (non-owner) segment");
        return false;
    }
    if (bytes == 0) {
        set_err(err, "doorbell: alloc of zero bytes");
        return false;
    }
    if (kind == PIPE_DOORBELL_KIND_NONE) {
        set_err(err, "doorbell: alloc with kind NONE");
        return false;
    }
    if (slots_.size() >= PIPE_DOORBELL_MAX_SLOTS) {
        set_err(err, "doorbell: slot table is full");
        return false;
    }
    pipe_doorbell_slot cand;
    cand.kind       = kind;
    cand.layer      = layer;
    cand.group      = group;
    cand.ring_index = ring_index;
    if (find(kind, layer, group, ring_index)) {
        set_err(err, "doorbell: duplicate key (kind, layer, group, ring_index)");
        return false;
    }
    const size_t off = pipe_doorbell_round_up(bump_, PIPE_DOORBELL_ALIGN);
    const size_t reserve = pipe_doorbell_round_up(bytes, PIPE_DOORBELL_ALIGN);
    if (reserve > size_ || off > size_ - reserve) {
        set_err(err, "doorbell: segment full (need " + std::to_string(reserve) + " bytes at " +
                     std::to_string(off) + ", size " + std::to_string(size_) + ")");
        return false;
    }
    cand.offset = off;
    cand.bytes  = bytes;
    slots_.push_back(cand);
    bump_ = off + reserve;
    if (out) {
        *out = cand;
    }
    return true;
}

bool pipe_doorbell_segment::set_table(const std::vector<pipe_doorbell_slot> & table, std::string * err) {
    if (owner_) {
        set_err(err, "doorbell: set_table on the owner segment");
        return false;
    }
    if (!pipe_doorbell_validate_table(table, size_, err)) {
        return false;
    }
    slots_ = table;
    return true;
}

const pipe_doorbell_slot * pipe_doorbell_segment::find(uint32_t kind, int32_t layer, uint32_t group,
                                                       uint32_t ring_index) const {
    for (const pipe_doorbell_slot & s : slots_) {
        if (s.kind == kind && s.layer == layer && s.group == group && s.ring_index == ring_index) {
            return &s;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// table codec and validation

std::vector<uint8_t> pipe_doorbell_encode_table(const std::vector<pipe_doorbell_slot> & slots) {
    std::vector<uint8_t> out(TABLE_HDR + TABLE_ENTRY * slots.size());
    uint8_t * w = out.data();
    wr_u32(w, TABLE_MAGIC);
    wr_u32(w + 4, (uint32_t) slots.size());
    w += TABLE_HDR;
    for (const pipe_doorbell_slot & s : slots) {
        wr_u32(w + 0,  s.kind);
        wr_u32(w + 4,  (uint32_t) s.layer);
        wr_u32(w + 8,  s.group);
        wr_u32(w + 12, s.ring_index);
        wr_u64(w + 16, s.offset);
        wr_u64(w + 24, s.bytes);
        w += TABLE_ENTRY;
    }
    return out;
}

bool pipe_doorbell_decode_table(const uint8_t * buf, size_t len, std::vector<pipe_doorbell_slot> * out,
                                std::string * err) {
    if (!buf || !out) {
        set_err(err, "doorbell: decode_table null argument");
        return false;
    }
    if (len < TABLE_HDR) {
        set_err(err, "doorbell: table blob too small");
        return false;
    }
    if (rd_u32(buf) != TABLE_MAGIC) {
        set_err(err, "doorbell: table blob magic mismatch");
        return false;
    }
    const uint32_t n = rd_u32(buf + 4);
    if (n > PIPE_DOORBELL_MAX_SLOTS || (size_t) len != TABLE_HDR + (size_t) TABLE_ENTRY * n) {
        set_err(err, "doorbell: table blob length " + std::to_string(len) + " does not match " +
                     std::to_string(n) + " slots");
        return false;
    }
    out->clear();
    out->reserve(n);
    const uint8_t * r = buf + TABLE_HDR;
    for (uint32_t i = 0; i < n; ++i, r += TABLE_ENTRY) {
        pipe_doorbell_slot s;
        s.kind       = rd_u32(r + 0);
        s.layer      = (int32_t) rd_u32(r + 4);
        s.group      = rd_u32(r + 8);
        s.ring_index = rd_u32(r + 12);
        s.offset     = rd_u64(r + 16);
        s.bytes      = rd_u64(r + 24);
        if (s.kind == PIPE_DOORBELL_KIND_NONE) {
            set_err(err, "doorbell: table entry " + std::to_string(i) + " has kind NONE");
            out->clear();
            return false;
        }
        out->push_back(s);
    }
    return true;
}

bool pipe_doorbell_validate_table(const std::vector<pipe_doorbell_slot> & slots, size_t size, std::string * err) {
    if (slots.size() > PIPE_DOORBELL_MAX_SLOTS) {
        set_err(err, "doorbell: table has too many slots");
        return false;
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        const pipe_doorbell_slot & s = slots[i];
        if (s.kind == PIPE_DOORBELL_KIND_NONE) {
            set_err(err, "doorbell: slot " + std::to_string(i) + " has kind NONE");
            return false;
        }
        if (s.bytes == 0) {
            set_err(err, "doorbell: slot " + std::to_string(i) + " has zero bytes");
            return false;
        }
        if (s.offset % PIPE_DOORBELL_ALIGN != 0 || s.offset < PIPE_DOORBELL_HEADER_BYTES) {
            set_err(err, "doorbell: slot " + std::to_string(i) + " offset is misaligned or inside the header");
            return false;
        }
        if (s.bytes > size || s.offset > (uint64_t) size - s.bytes) {
            set_err(err, "doorbell: slot " + std::to_string(i) + " exceeds the segment");
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (same_key(slots[j], s)) {
                set_err(err, "doorbell: duplicate key at slots " + std::to_string(j) + " and " + std::to_string(i));
                return false;
            }
        }
    }
    // Overlap check on a sorted copy of the extents.
    std::vector<std::pair<uint64_t, uint64_t>> ext;
    ext.reserve(slots.size());
    for (const pipe_doorbell_slot & s : slots) {
        ext.emplace_back(s.offset, s.offset + pipe_doorbell_round_up(s.bytes, PIPE_DOORBELL_ALIGN));
    }
    std::sort(ext.begin(), ext.end());
    for (size_t i = 1; i < ext.size(); ++i) {
        if (ext[i].first < ext[i - 1].second) {
            set_err(err, "doorbell: overlapping slots");
            return false;
        }
    }
    return true;
}
