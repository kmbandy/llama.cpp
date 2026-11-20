#include "pipe-protocol.h"
#include "pipe-ml8-pack-cpu.h"
#include "pipe-transport.h"
#include "pipe-reduce-simd.h"
#include "pipe-thread-pool.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

// ---------------------------------------------------------------------------
// little-endian read/write helpers (byte-explicit; no struct memcpy, no
// host-endianness assumptions)

static void wr_u32(uint8_t * & p, uint32_t v) {
    p[0] = (uint8_t) (v >>  0);
    p[1] = (uint8_t) (v >>  8);
    p[2] = (uint8_t) (v >> 16);
    p[3] = (uint8_t) (v >> 24);
    p += 4;
}

static void wr_u64(uint8_t * & p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = (uint8_t) (v >> (8 * i));
    }
    p += 8;
}

static void wr_i32(uint8_t * & p, int32_t v) {
    wr_u32(p, (uint32_t) v);
}

static void wr_f32(uint8_t * & p, float v) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(v), "f32 wire size");
    std::memcpy(&bits, &v, sizeof(bits));
    wr_u32(p, bits);
}

static uint32_t rd_u32(const uint8_t * & p) {
    uint32_t v = (uint32_t) p[0]
               | ((uint32_t) p[1] <<  8)
               | ((uint32_t) p[2] << 16)
               | ((uint32_t) p[3] << 24);
    p += 4;
    return v;
}

static uint64_t rd_u64(const uint8_t * & p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= ((uint64_t) p[i]) << (8 * i);
    }
    p += 8;
    return v;
}

static uint16_t rd_u16(const uint8_t * & p) {
    const uint16_t v = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    p += 2;
    return v;
}

static int32_t rd_i32(const uint8_t * & p) {
    return (int32_t) rd_u32(p);
}

static float rd_f32(const uint8_t * & p) {
    const uint32_t bits = rd_u32(p);
    float          value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

// ---------------------------------------------------------------------------
// BULK f32 fast path (2026-08-05).
//
// The scalar wr_f32/rd_f32 loops are byte-explicit and host-endianness
// independent, which is the right default for a wire format. But the BULK
// arrays -- request activations and returned partials -- are millions of values
// per layer, and at prefill (n_tokens 2048 x n_embd 4096) that is ~8.4M scalar
// reads per worker per layer, ~1.08e9 across a single prefill once you multiply
// by 43 layers and 3 workers, plus an equally sized accumulate.
//
// On a little-endian host the wire representation IS the host representation,
// so the whole loop is a memcpy and the result is BIT-IDENTICAL -- this cannot
// change any number the model computes. The scalar path is retained verbatim for
// big-endian, so the format stays portable; only the cost changes.
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#  define PIPE_F32_WIRE_IS_HOST 1
#else
#  define PIPE_F32_WIRE_IS_HOST 0
#endif

static void wr_f32_bulk(uint8_t * & p, const float * src, size_t n) {
#if PIPE_F32_WIRE_IS_HOST
    if (n != 0) {
        std::memcpy(p, src, n * sizeof(float));
        p += n * sizeof(float);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        wr_f32(p, src[i]);
    }
#endif
}

static void rd_f32_bulk(const uint8_t * & p, float * dst, size_t n) {
#if PIPE_F32_WIRE_IS_HOST
    if (n != 0) {
        std::memcpy(dst, p, n * sizeof(float));
        p += n * sizeof(float);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        dst[i] = rd_f32(p);
    }
#endif
}

// ---------------------------------------------------------------------------
// BULK f16 wire path (added 2026-08-17 for WP_EXPERT_PARTIAL_DTYPE).
//
// Only the READ side survives here. The knob that let this process WRITE an
// f16 expert partial (wr_u16_bulk, plus the encode-side fp32->fp16 branch in
// pipe_encode_expert_partial()) was removed 2026-08-19 -- see the struct
// comment on pipe_expert_partial::dtype in pipe-protocol.h for why. The read
// side stays: a worker built from an older commit may still send dtype=F16
// during a rolling restart, and this spine (and any future spine) must keep
// decoding it correctly rather than erroring, so pipe_decode_expert_partial()
// below still needs a bulk f16 reader.
//
// ggml_fp16_t is a plain uint16_t holding an IEEE754 binary16, which is
// exactly the wire representation this struct's comment promises. On a
// little-endian host that IS the wire byte order, so -- same reasoning as
// PIPE_F32_WIRE_IS_HOST above -- the bulk path is a memcpy and the scalar
// byte-explicit path is kept for big-endian portability only. This never
// touches VALUE precision: the fp16->fp32 widening happens once, in
// ggml_fp16_to_fp32_row / pipe_simd_convert_f16_to_f32 (bulk row conversions,
// not a hand-rolled per-element loop), after these bytes have moved.
static void rd_u16_bulk(const uint8_t * & p, uint16_t * dst, size_t n) {
#if PIPE_F32_WIRE_IS_HOST
    if (n != 0) {
        std::memcpy(dst, p, n * sizeof(uint16_t));
        p += n * sizeof(uint16_t);
    }
#else
    for (size_t i = 0; i < n; ++i) {
        dst[i] = rd_u16(p);
    }
#endif
}

// ---------------------------------------------------------------------------
// error helper

[[noreturn]] static void fail(pipe_error_code code, const char * fmt, ...) {
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    throw pipe_protocol_error(code, buf);
}

// ---------------------------------------------------------------------------
// optional wire compression

static constexpr size_t   PIPE_WIRE_COMPRESS_MIN_SIZE = 1024;
static constexpr size_t   PIPE_WIRE_SHUFFLE_MIN_SIZE = 64 * 1024;
static constexpr size_t   PIPE_WIRE_COMPRESS_HEADER_SIZE = 8;
static constexpr uint32_t PIPE_WIRE_COMPRESS_TAG = 0x31434C50u; // "PLC1"

static uint32_t pipe_lz4_hash(const uint8_t * p) {
    uint32_t value = 0;
    std::memcpy(&value, p, sizeof(value));
    return (value * 2654435761u) >> 16;
}

static void pipe_lz4_append_length(std::vector<uint8_t> & out, size_t length) {
    while (length >= 255) {
        out.push_back(255);
        length -= 255;
    }
    out.push_back((uint8_t) length);
}

static void pipe_lz4_append_sequence(std::vector<uint8_t> & out,
                                     const uint8_t * src, size_t anchor, size_t match,
                                     size_t match_len, size_t offset) {
    const size_t literal_len = match - anchor;
    const size_t match_code  = match_len - 4;
    uint8_t token = (uint8_t) (std::min<size_t>(literal_len, 15) << 4);
    token |= (uint8_t) std::min<size_t>(match_code, 15);
    out.push_back(token);
    if (literal_len >= 15) {
        pipe_lz4_append_length(out, literal_len - 15);
    }
    out.insert(out.end(), src + anchor, src + match);
    out.push_back((uint8_t) offset);
    out.push_back((uint8_t) (offset >> 8));
    if (match_code >= 15) {
        pipe_lz4_append_length(out, match_code - 15);
    }
}

static void pipe_lz4_append_last_literals(std::vector<uint8_t> & out,
                                          const uint8_t * src, size_t anchor, size_t size) {
    const size_t literal_len = size - anchor;
    out.push_back((uint8_t) (std::min<size_t>(literal_len, 15) << 4));
    if (literal_len >= 15) {
        pipe_lz4_append_length(out, literal_len - 15);
    }
    if (literal_len != 0) {
        out.insert(out.end(), src + anchor, src + size);
    }
}

static void pipe_lz4_compress(const uint8_t * src, size_t size, std::vector<uint8_t> & out) {
    static thread_local std::array<int32_t, 1 << 16> hash_table;
    std::fill(hash_table.begin(), hash_table.end(), -1);
    out.clear();
    out.reserve(size + size / 255 + 16);

    size_t anchor = 0;
    size_t pos = 0;
    while (pos + 9 <= size) {
        const uint32_t hash = pipe_lz4_hash(src + pos);
        const int32_t previous = hash_table[hash];
        hash_table[hash] = (int32_t) pos;
        if (previous < 0 || pos - (size_t) previous > 65535 ||
            std::memcmp(src + previous, src + pos, 4) != 0) {
            ++pos;
            continue;
        }

        const size_t match = pos;
        size_t match_len = 4;
        while (pos + match_len < size - 5 && src[previous + match_len] == src[pos + match_len]) {
            ++match_len;
        }
        pipe_lz4_append_sequence(out, src, anchor, match, match_len, match - (size_t) previous);
        pos += match_len;
        anchor = pos;

        const size_t match_start = match + 1;
        for (size_t p = match_start; p < pos && p + 4 <= size; ++p) {
            hash_table[pipe_lz4_hash(src + p)] = (int32_t) p;
        }
    }
    pipe_lz4_append_last_literals(out, src, anchor, size);
}

static size_t pipe_lz4_read_length(const uint8_t * src, size_t size, size_t & pos,
                                   size_t length) {
    if (length != 15) {
        return length;
    }
    for (;;) {
        if (pos >= size) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: truncated LZ4 length");
        }
        const size_t extra = src[pos++];
        if (length > std::numeric_limits<size_t>::max() - extra) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: LZ4 length overflows");
        }
        length += extra;
        if (extra != 255) {
            return length;
        }
    }
}

static void pipe_lz4_decompress(const uint8_t * src, size_t size,
                                uint8_t * dst, size_t expected_size) {
    size_t src_pos = 0;
    size_t dst_pos = 0;
    while (src_pos < size) {
        const uint8_t token = src[src_pos++];
        const size_t literal_len = pipe_lz4_read_length(src, size, src_pos, token >> 4);
        if (literal_len > size - src_pos || literal_len > expected_size - dst_pos) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: invalid LZ4 literal length");
        }
        if (literal_len != 0) {
            std::memcpy(dst + dst_pos, src + src_pos, literal_len);
            src_pos += literal_len;
            dst_pos += literal_len;
        }
        if (src_pos == size) {
            break;
        }
        if (size - src_pos < 2) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: truncated LZ4 offset");
        }
        const size_t offset = (size_t) src[src_pos] | ((size_t) src[src_pos + 1] << 8);
        src_pos += 2;
        if (offset == 0 || offset > dst_pos) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: invalid LZ4 offset");
        }
        const size_t match_code = pipe_lz4_read_length(src, size, src_pos, token & 15);
        if (match_code > std::numeric_limits<size_t>::max() - 4) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: LZ4 match length overflows");
        }
        const size_t match_len = match_code + 4;
        if (match_len > expected_size - dst_pos) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: invalid LZ4 match length");
        }
        for (size_t i = 0; i < match_len; ++i) {
            dst[dst_pos] = dst[dst_pos - offset];
            ++dst_pos;
        }
    }
    if (dst_pos != expected_size) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: LZ4 output size %zu, want %zu", dst_pos, expected_size);
    }
}

static void pipe_wire_shuffle(const uint8_t * src, size_t size, uint8_t * dst) {
    const size_t n = size / 4;
    size_t dst_pos = 0;
    for (size_t plane = 0; plane < 4; ++plane) {
        for (size_t i = 0; i < n; ++i) {
            dst[dst_pos++] = src[4 * i + plane];
        }
    }
}

static void pipe_wire_unshuffle(const uint8_t * src, size_t size, uint8_t * dst) {
    const size_t n = size / 4;
    size_t src_pos = 0;
    for (size_t plane = 0; plane < 4; ++plane) {
        for (size_t i = 0; i < n; ++i) {
            dst[4 * i + plane] = src[src_pos++];
        }
    }
}

static void pipe_wire_write_header(std::vector<uint8_t> & out, size_t original_size) {
    out.resize(PIPE_WIRE_COMPRESS_HEADER_SIZE);
    uint8_t * p = out.data();
    wr_u32(p, PIPE_WIRE_COMPRESS_TAG);
    wr_u32(p, (uint32_t) original_size);
}

static void pipe_wire_compress_impl(const uint8_t * src, size_t size,
                                    pipe_wire_compress_mode mode,
                                    std::vector<uint8_t> & out) {
    if (size > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: compressed payload is too large");
    }
    if (mode != PIPE_WIRE_COMPRESS_RAW_LZ4 &&
        mode != PIPE_WIRE_COMPRESS_SHUFFLE &&
        mode != PIPE_WIRE_COMPRESS_SELECTIVE) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: unsupported compression mode %u", (unsigned) mode);
    }

    if (size % 4 != 0 && mode != PIPE_WIRE_COMPRESS_RAW_LZ4) {
        mode = PIPE_WIRE_COMPRESS_RAW_LZ4;
    }

    if (mode == PIPE_WIRE_COMPRESS_RAW_LZ4) {
        std::vector<uint8_t> compressed;
        pipe_lz4_compress(src, size, compressed);
        pipe_wire_write_header(out, size);
        out.insert(out.end(), compressed.begin(), compressed.end());
        return;
    }

    const size_t n = size / 4;
    if (mode == PIPE_WIRE_COMPRESS_SHUFFLE) {
        std::vector<uint8_t> shuffled(size);
        pipe_wire_shuffle(src, size, shuffled.data());
        std::vector<uint8_t> compressed;
        pipe_lz4_compress(shuffled.data(), shuffled.size(), compressed);
        pipe_wire_write_header(out, size);
        out.insert(out.end(), compressed.begin(), compressed.end());
        return;
    }

    std::array<std::vector<uint8_t>, 4> planes;
    std::array<uint32_t, 4> plane_sizes = {};
    uint32_t compressed_mask = 0;
    for (size_t plane = 0; plane < 4; ++plane) {
        planes[plane].resize(n);
        for (size_t i = 0; i < n; ++i) {
            planes[plane][i] = src[4 * i + plane];
        }
        if (plane >= 2) {
            std::vector<uint8_t> compressed;
            pipe_lz4_compress(planes[plane].data(), n, compressed);
            if (compressed.size() < n) {
                planes[plane] = std::move(compressed);
                compressed_mask |= 1u << plane;
            }
        }
        plane_sizes[plane] = (uint32_t) planes[plane].size();
    }

    pipe_wire_write_header(out, size);
    const size_t old_size = out.size();
    out.resize(old_size + 4 + 4 * 4);
    uint8_t * p = out.data() + old_size;
    wr_u32(p, compressed_mask);
    for (size_t plane = 0; plane < 4; ++plane) {
        wr_u32(p, plane_sizes[plane]);
    }
    for (const auto & plane : planes) {
        out.insert(out.end(), plane.begin(), plane.end());
    }
}

void pipe_wire_compress_payload(const uint8_t * src, size_t size,
                                pipe_wire_compress_mode mode,
                                std::vector<uint8_t> & out) {
    pipe_wire_compress_impl(src, size, mode, out);
}

void pipe_wire_decompress_payload(const uint8_t * src, size_t size,
                                  pipe_wire_compress_mode mode,
                                  std::vector<uint8_t> & out) {
    if (size < PIPE_WIRE_COMPRESS_HEADER_SIZE) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: compressed frame is too small");
    }
    const uint8_t * p = src;
    const uint32_t tag = rd_u32(p);
    const uint32_t original_size = rd_u32(p);
    if (tag != PIPE_WIRE_COMPRESS_TAG || original_size > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid compressed frame header");
    }
    if (mode != PIPE_WIRE_COMPRESS_RAW_LZ4 &&
        mode != PIPE_WIRE_COMPRESS_SHUFFLE &&
        mode != PIPE_WIRE_COMPRESS_SELECTIVE) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: unsupported compression mode %u", (unsigned) mode);
    }
    out.resize(original_size);
    if (mode == PIPE_WIRE_COMPRESS_RAW_LZ4 || original_size % 4 != 0) {
        pipe_lz4_decompress(p, size - PIPE_WIRE_COMPRESS_HEADER_SIZE,
                            out.data(), out.size());
        return;
    }
    if (mode == PIPE_WIRE_COMPRESS_SHUFFLE) {
        std::vector<uint8_t> shuffled(original_size);
        pipe_lz4_decompress(p, size - PIPE_WIRE_COMPRESS_HEADER_SIZE,
                            shuffled.data(), shuffled.size());
        pipe_wire_unshuffle(shuffled.data(), shuffled.size(), out.data());
        return;
    }
    const size_t n = original_size / 4;
    if (size - PIPE_WIRE_COMPRESS_HEADER_SIZE < 20) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: truncated selective compression header");
    }
    const uint32_t compressed_mask = rd_u32(p);
    if ((compressed_mask & ~0xFu) != 0 || (compressed_mask & 0x3u) != 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid selective compression mask");
    }
    std::array<uint32_t, 4> plane_sizes;
    for (size_t plane = 0; plane < 4; ++plane) {
        plane_sizes[plane] = rd_u32(p);
    }
    size_t remaining = size - (size_t) (p - src);
    std::array<std::vector<uint8_t>, 4> planes;
    for (size_t plane = 0; plane < 4; ++plane) {
        if (plane_sizes[plane] > remaining) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: selective plane exceeds payload");
        }
        planes[plane].resize(n);
        if ((compressed_mask & (1u << plane)) != 0) {
            pipe_lz4_decompress(p, plane_sizes[plane], planes[plane].data(), n);
        } else {
            if (plane_sizes[plane] != n) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: invalid raw selective plane size");
            }
            if (n != 0) {
                std::memcpy(planes[plane].data(), p, n);
            }
        }
        p += plane_sizes[plane];
        remaining -= plane_sizes[plane];
    }
    if (remaining != 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: trailing selective compression data");
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t plane = 0; plane < 4; ++plane) {
            out[4 * i + plane] = planes[plane][i];
        }
    }
}

static bool pipe_try_compress(const uint8_t * src, size_t size,
                              pipe_wire_compress_mode requested_mode,
                              pipe_wire_compress_mode & actual_mode,
                              std::vector<uint8_t> & out, uint64_t & elapsed_ns) {
    const auto start = std::chrono::steady_clock::now();
    actual_mode = requested_mode;
    if (requested_mode != PIPE_WIRE_COMPRESS_RAW_LZ4 &&
        (size <= PIPE_WIRE_SHUFFLE_MIN_SIZE || size % 4 != 0)) {
        actual_mode = PIPE_WIRE_COMPRESS_RAW_LZ4;
    }
    pipe_wire_compress_payload(src, size, actual_mode, out);
    const bool worthwhile = out.size() <= size * 19 / 20;
    if (!worthwhile) {
        out.clear();
    }
    elapsed_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return worthwhile;
}

static pipe_wire_compress_mode pipe_wire_compress_enabled() {
    const char * value = std::getenv("WP_WIRE_COMPRESS");
    if (value == nullptr || value[0] == '\0' || value[1] != '\0') {
        return PIPE_WIRE_COMPRESS_OFF;
    }
    switch (value[0]) {
        case '1': return PIPE_WIRE_COMPRESS_RAW_LZ4;
        case '2': return PIPE_WIRE_COMPRESS_SHUFFLE;
        case '3': return PIPE_WIRE_COMPRESS_SELECTIVE;
        default:  return PIPE_WIRE_COMPRESS_OFF;
    }
}

struct pipe_wire_stats {
    struct mode_stats {
        uint64_t frames_compressed = 0;
        uint64_t bytes_in = 0;
        uint64_t bytes_out = 0;
        uint64_t ns_compress = 0;
        uint64_t ns_decompress = 0;
    } modes[4];
};

struct pipe_wire_stats_registry {
    std::mutex mutex;
    std::unordered_map<const pipe_socket_t *, pipe_wire_stats> values;
};

static pipe_wire_stats_registry & pipe_wire_registry() {
    static pipe_wire_stats_registry * registry = new pipe_wire_stats_registry;
    return *registry;
}

static void pipe_wire_dump_stats();

static void pipe_wire_register_stats_dump() {
    static const bool registered = [] {
        std::atexit(pipe_wire_dump_stats);
        return true;
    }();
    (void) registered;
}

static void pipe_wire_record(const pipe_socket_t & sock, pipe_wire_compress_mode mode,
                             size_t bytes_in, size_t bytes_out, uint64_t elapsed_ns,
                             bool decompressing) {
    pipe_wire_register_stats_dump();
    pipe_wire_stats_registry & registry = pipe_wire_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (mode <= PIPE_WIRE_COMPRESS_OFF || mode > PIPE_WIRE_COMPRESS_SELECTIVE) {
        return;
    }
    pipe_wire_stats::mode_stats & stats = registry.values[&sock].modes[mode];
    ++stats.frames_compressed;
    stats.bytes_in += (uint64_t) bytes_in;
    stats.bytes_out += (uint64_t) bytes_out;
    if (decompressing) {
        stats.ns_decompress += elapsed_ns;
    } else {
        stats.ns_compress += elapsed_ns;
    }
}

static void pipe_wire_dump_socket(const pipe_socket_t & sock) {
    pipe_wire_stats_registry & registry = pipe_wire_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    const auto it = registry.values.find(&sock);
    if (it == registry.values.end()) {
        return;
    }
    const pipe_wire_stats & stats = it->second;
    for (uint32_t mode = PIPE_WIRE_COMPRESS_RAW_LZ4;
         mode <= PIPE_WIRE_COMPRESS_SELECTIVE; ++mode) {
        const pipe_wire_stats::mode_stats & mode_stats = stats.modes[mode];
        if (mode_stats.frames_compressed == 0) {
            continue;
        }
        std::fprintf(stderr,
                     "pipe wire compression: socket=%p mode=%u frames_compressed=%llu "
                     "bytes_in=%llu bytes_out=%llu ns_compress=%llu ns_decompress=%llu\n",
                     (const void *) &sock, mode,
                     (unsigned long long) mode_stats.frames_compressed,
                     (unsigned long long) mode_stats.bytes_in,
                     (unsigned long long) mode_stats.bytes_out,
                     (unsigned long long) mode_stats.ns_compress,
                     (unsigned long long) mode_stats.ns_decompress);
    }
    registry.values.erase(it);
}

static void pipe_wire_dump_stats() {
    pipe_wire_stats_registry & registry = pipe_wire_registry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    for (const auto & item : registry.values) {
        const pipe_wire_stats & stats = item.second;
        for (uint32_t mode = PIPE_WIRE_COMPRESS_RAW_LZ4;
             mode <= PIPE_WIRE_COMPRESS_SELECTIVE; ++mode) {
            const pipe_wire_stats::mode_stats & mode_stats = stats.modes[mode];
            if (mode_stats.frames_compressed == 0) {
                continue;
            }
            std::fprintf(stderr,
                         "pipe wire compression: socket=%p mode=%u frames_compressed=%llu "
                         "bytes_in=%llu bytes_out=%llu ns_compress=%llu ns_decompress=%llu\n",
                         (const void *) item.first, mode,
                         (unsigned long long) mode_stats.frames_compressed,
                         (unsigned long long) mode_stats.bytes_in,
                         (unsigned long long) mode_stats.bytes_out,
                         (unsigned long long) mode_stats.ns_compress,
                         (unsigned long long) mode_stats.ns_decompress);
        }
    }
}

static void pipe_wire_dump_payload(const char * direction, const uint8_t * payload, size_t size) {
    if (size <= PIPE_WIRE_SHUFFLE_MIN_SIZE) {
        return;
    }

    struct dump_state {
        std::mutex mutex;
        std::string prefix;
        uint32_t counts[2] = {};
        bool initialized = false;
    };
    static dump_state state;
    const size_t direction_index = direction[0] == 'i' ? 1 : 0;
    std::lock_guard<std::mutex> lock(state.mutex);
    if (!state.initialized) {
        const char * value = std::getenv("WP_WIRE_DUMP");
        state.prefix = value == nullptr ? "" : value;
        state.initialized = true;
    }
    if (state.prefix.empty() || state.counts[direction_index] >= 4) {
        return;
    }

    const uint32_t index = state.counts[direction_index]++;
    const std::string path = state.prefix + "-" + direction + "-" + std::to_string(index) + ".bin";
    std::FILE * file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "pipe wire dump: cannot open %s\n", path.c_str());
        return;
    }
    const size_t written = std::fwrite(payload, 1, size, file);
    std::fclose(file);
    if (written != size) {
        std::fprintf(stderr, "pipe wire dump: short write to %s\n", path.c_str());
    }
}

uint32_t pipe_hidden_elt_size(int32_t hidden_type) {
    switch (hidden_type) {
        case PIPE_HIDDEN_F32: return 4;
        case PIPE_HIDDEN_F16: return 2;
        default:
            fail(PIPE_ERR_HELLO, "pipe: unknown hidden_type %d", (int) hidden_type);
    }
}

// ---------------------------------------------------------------------------
// header

void pipe_encode_header(uint8_t out[PIPE_HEADER_SIZE], const pipe_frame_header & h) {
    uint8_t * p = out;
    wr_u32(p, h.magic);
    wr_u32(p, h.version);
    wr_u32(p, h.type);
    wr_u32(p, h.flags);
    wr_u64(p, h.seq_id);
    wr_u64(p, h.length);
}

pipe_frame_header pipe_decode_header(const uint8_t in[PIPE_HEADER_SIZE]) {
    const uint8_t * p = in;
    pipe_frame_header h;
    h.magic   = rd_u32(p);
    h.version = rd_u32(p);
    h.type    = rd_u32(p);
    h.flags   = rd_u32(p);
    h.seq_id  = rd_u64(p);
    h.length  = rd_u64(p);

    if (h.magic != PIPE_MAGIC) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: bad frame magic 0x%08x (want 0x%08x)",
             h.magic, PIPE_MAGIC);
    }
    if (h.version != PIPE_VERSION) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: unsupported protocol version %u (want %u)",
             h.version, PIPE_VERSION);
    }
    if ((h.flags & ~PIPE_FRAME_FLAG_SUPPORTED) != 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: unsupported frame flags 0x%08x", h.flags);
    }
    if ((h.flags & PIPE_FRAME_FLAG_COMPRESS_MODE_MASK) != 0 &&
        (h.flags & PIPE_FRAME_FLAG_COMPRESSED) == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: compression mode set without compressed flag");
    }
    if (h.length > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: frame length %llu exceeds max payload %llu; refusing to allocate",
             (unsigned long long) h.length, (unsigned long long) PIPE_MAX_PAYLOAD);
    }
    return h;
}

// ---------------------------------------------------------------------------
// HELLO

std::vector<uint8_t> pipe_encode_hello(const pipe_hello & p) {
    std::vector<uint8_t> out(pipe_hello::WIRE_SIZE);
    uint8_t * w = out.data();
    wr_u32(w, p.role);
    wr_i32(w, p.layer_first);
    wr_i32(w, p.layer_last);
    wr_i32(w, p.n_layer);
    wr_i32(w, p.n_embd);
    wr_i32(w, p.hidden_type);
    wr_u32(w, p.model_hash);
    return out;
}

pipe_hello pipe_decode_hello(const uint8_t * buf, size_t len) {
    if (len != pipe_hello::WIRE_SIZE) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: HELLO payload %zu bytes, want %zu",
             len, pipe_hello::WIRE_SIZE);
    }
    const uint8_t * p = buf;
    pipe_hello h;
    h.role        = rd_u32(p);
    h.layer_first = rd_i32(p);
    h.layer_last  = rd_i32(p);
    h.n_layer     = rd_i32(p);
    h.n_embd      = rd_i32(p);
    h.hidden_type = rd_i32(p);
    h.model_hash  = rd_u32(p);

    if (h.role > PIPE_ROLE_TAIL) {
        fail(PIPE_ERR_HELLO, "pipe: HELLO role %u out of range", h.role);
    }
    // hidden_type validity is enforced via elt_size in validate_hello; an
    // unknown type there throws before any tensor buffer is sized from it.
    return h;
}

// ---------------------------------------------------------------------------
// expert HELLO
//
//   u32 tag = "EXP2"
//   u32 role
//   i32 hidden_type
//   i32 n_embd, n_ff_exp, n_expert, n_expert_used
//   i32 expert_first, expert_last
//   u32 n_slots
//   u32 n_layers
//   i32 layers[n_layers]
//   u32 model_identity_len
//   u8  model_identity[model_identity_len]
//   u32 shard_identity_len
//   u8  shard_identity[shard_identity_len]
//   u32 shm_tokens
//   u32 shm_name_len
//   u8  shm_name[shm_name_len]

static constexpr uint32_t PIPE_EXPERT_HELLO_TAG = 0x32505845u;    // "EXP2"
// "EXP3" = EXP2 plus an explicit coverage block after shard_identity:
//   u32 n_pairs; { i32 layer; i32 expert; } [n_pairs]
// Written ONLY when p.coverage is non-empty (placement workers), so every
// rectangular worker still emits byte-identical EXP2 frames.
static constexpr uint32_t PIPE_EXPERT_HELLO_TAG3 = 0x33505845u;    // "EXP3"

std::vector<uint8_t> pipe_encode_expert_hello(const pipe_expert_hello & p) {
    if (p.model_identity.size() > std::numeric_limits<uint32_t>::max() ||
        p.shard_identity.size() > std::numeric_limits<uint32_t>::max() ||
        p.shm_name.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO identity is too long");
    }
    const bool explicit_coverage = !p.coverage.empty();
    // WP_DISPATCH_DEVICE_PLANE tail: present only when there is something to say, so a default HELLO is unchanged.
    const bool devplane_tail = p.devplane_flags != 0 || !p.pci_bus_id.empty();
    if (p.pci_bus_id.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO pci bus id is too long");
    }
    const uint64_t total = 15 * 4ull + (uint64_t) p.layers.size() * 4ull +
                           (explicit_coverage ? 4ull + (uint64_t) p.coverage.size() * 8ull : 0ull) +
                           p.model_identity.size() + p.shard_identity.size() + p.shm_name.size() +
                           (devplane_tail ? 8ull + p.pci_bus_id.size() : 0ull);
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO encode size %llu exceeds max payload",
             (unsigned long long) total);
    }

    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, explicit_coverage ? PIPE_EXPERT_HELLO_TAG3 : PIPE_EXPERT_HELLO_TAG);
    wr_u32(w, p.role);
    wr_i32(w, p.hidden_type);
    wr_i32(w, p.n_embd);
    wr_i32(w, p.n_ff_exp);
    wr_i32(w, p.n_expert);
    wr_i32(w, p.n_expert_used);
    wr_i32(w, p.expert_first);
    wr_i32(w, p.expert_last);
    wr_u32(w, p.n_slots);
    wr_u32(w, (uint32_t) p.layers.size());
    for (int32_t layer : p.layers) {
        wr_i32(w, layer);
    }
    wr_u32(w, (uint32_t) p.model_identity.size());
    if (!p.model_identity.empty()) {
        std::memcpy(w, p.model_identity.data(), p.model_identity.size());
        w += p.model_identity.size();
    }
    wr_u32(w, (uint32_t) p.shard_identity.size());
    if (!p.shard_identity.empty()) {
        std::memcpy(w, p.shard_identity.data(), p.shard_identity.size());
        w += p.shard_identity.size();
    }
    if (explicit_coverage) {
        wr_u32(w, (uint32_t) p.coverage.size());
        for (const auto & pair : p.coverage) {
            wr_i32(w, pair.first);
            wr_i32(w, pair.second);
        }
    }
    wr_u32(w, p.shm_tokens);
    wr_u32(w, (uint32_t) p.shm_name.size());
    if (!p.shm_name.empty()) {
        std::memcpy(w, p.shm_name.data(), p.shm_name.size());
        w += p.shm_name.size();
    }
    if (devplane_tail) {
        wr_u32(w, p.devplane_flags);
        wr_u32(w, (uint32_t) p.pci_bus_id.size());
        if (!p.pci_bus_id.empty()) {
            std::memcpy(w, p.pci_bus_id.data(), p.pci_bus_id.size());
        }
    }
    return out;
}

pipe_expert_hello pipe_decode_expert_hello(const uint8_t * buf, size_t len) {
    if (len < 15 * 4ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    const uint32_t tag = rd_u32(p);
    if (tag != PIPE_EXPERT_HELLO_TAG && tag != PIPE_EXPERT_HELLO_TAG3) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO has the wrong payload tag");
    }

    pipe_expert_hello h;
    h.role          = rd_u32(p);
    h.hidden_type   = rd_i32(p);
    h.n_embd        = rd_i32(p);
    h.n_ff_exp      = rd_i32(p);
    h.n_expert      = rd_i32(p);
    h.n_expert_used = rd_i32(p);
    h.expert_first  = rd_i32(p);
    h.expert_last   = rd_i32(p);
    h.n_slots       = rd_u32(p);
    const uint32_t n_layers = rd_u32(p);

    if (h.role > PIPE_EXPERT_ROLE_WORKER) {
        fail(PIPE_ERR_HELLO, "pipe: expert HELLO role %u out of range", h.role);
    }
    if (h.hidden_type != PIPE_HIDDEN_F16) {
        fail(PIPE_ERR_HELLO, "pipe: expert HELLO hidden type %d is not F16", h.hidden_type);
    }
    if (h.n_embd <= 0 || h.n_ff_exp <= 0 || h.n_expert <= 0 || h.n_expert_used <= 0 ||
        h.n_expert_used > h.n_expert) {
        fail(PIPE_ERR_HELLO, "pipe: expert HELLO has invalid hparams");
    }
    if ((uint64_t) (end - p) < (uint64_t) n_layers * 4ull + 8ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO layer array is truncated");
    }
    h.layers.reserve(n_layers);
    std::set<int32_t> seen_layers;
    for (uint32_t i = 0; i < n_layers; ++i) {
        const int32_t layer = rd_i32(p);
        if (layer < 0 || !seen_layers.insert(layer).second) {
            fail(PIPE_ERR_HELLO, "pipe: expert HELLO has an invalid or repeated layer");
        }
        h.layers.push_back(layer);
    }

    const uint32_t identity_len = rd_u32(p);
    if ((uint64_t) (end - p) < (uint64_t) identity_len + 4ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO model identity is truncated");
    }
    h.model_identity.assign((const char *) p, identity_len);
    p += identity_len;
    const uint32_t shard_identity_len = rd_u32(p);
    if ((uint64_t) (end - p) < (uint64_t) shard_identity_len + 8ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO shard identity bytes %lld, want %u",
             (long long) (end - p), shard_identity_len);
    }
    h.shard_identity.assign((const char *) p, shard_identity_len);
    p += shard_identity_len;
    if (tag == PIPE_EXPERT_HELLO_TAG3) {
        if ((uint64_t) (end - p) < 4ull) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO coverage count is truncated");
        }
        const uint32_t n_pairs = rd_u32(p);
        if (n_pairs == 0 || (uint64_t) (end - p) < (uint64_t) n_pairs * 8ull + 8ull) {
            fail(PIPE_ERR_HELLO, "pipe: expert HELLO coverage block is empty or truncated");
        }
        std::set<std::pair<int32_t, int32_t>> seen_pairs;
        h.coverage.reserve(n_pairs);
        for (uint32_t i = 0; i < n_pairs; ++i) {
            const int32_t layer  = rd_i32(p);
            const int32_t expert = rd_i32(p);
            if (!seen_layers.count(layer) || expert < 0 || expert >= h.n_expert ||
                !seen_pairs.insert({ layer, expert }).second) {
                fail(PIPE_ERR_HELLO, "pipe: expert HELLO coverage pair is out of range or repeated");
            }
            h.coverage.emplace_back(layer, expert);
        }
    }
    h.shm_tokens = rd_u32(p);
    const uint32_t shm_name_len = rd_u32(p);
    if ((uint64_t) (end - p) < shm_name_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO shared-memory name bytes %lld, want %u",
             (long long) (end - p), shm_name_len);
    }
    h.shm_name.assign((const char *) p, shm_name_len);
    p += shm_name_len;
    // WP_DISPATCH_DEVICE_PLANE tail (optional): a HELLO from an encoder without it ends exactly here.
    if (p != end) {
        if ((uint64_t) (end - p) < 8ull) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO devplane tail is truncated");
        }
        h.devplane_flags = rd_u32(p);
        const uint32_t pci_len = rd_u32(p);
        if ((uint64_t) (end - p) != pci_len) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO pci bus id bytes %lld, want %u",
                 (long long) (end - p), pci_len);
        }
        h.pci_bus_id.assign((const char *) p, pci_len);
    }
    if (h.model_identity.empty()) {
        fail(PIPE_ERR_HELLO, "pipe: expert HELLO model identity is empty");
    }
    if (h.shard_identity.empty()) {
        fail(PIPE_ERR_HELLO, "pipe: expert HELLO shard identity is empty");
    }

    if (h.role == PIPE_EXPERT_ROLE_WORKER) {
        if (h.layers.empty() || h.expert_first < 0 || h.expert_last < h.expert_first ||
            h.expert_last >= h.n_expert || h.n_slots == 0) {
            fail(PIPE_ERR_HELLO, "pipe: expert worker HELLO has an invalid service range");
        }
    }
    return h;
}

// ---------------------------------------------------------------------------
// expert HELLO acknowledgement
//
//   u32 tag = "EXA1"
//   u32 accepted
//   u32 reason_len
//   u8  reason[reason_len]

static constexpr uint32_t PIPE_EXPERT_HELLO_ACK_TAG = 0x31415845u; // "EXA1"

std::vector<uint8_t> pipe_encode_expert_hello_ack(const pipe_expert_hello_ack & p) {
    if (p.reason.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO acknowledgement reason is too long");
    }
    if (p.accepted && !p.reason.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: accepted expert HELLO has a rejection reason");
    }
    if (!p.accepted && p.reason.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: rejected expert HELLO has no reason");
    }
    const uint64_t total = 12ull + p.reason.size();
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO acknowledgement exceeds max payload");
    }

    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, PIPE_EXPERT_HELLO_ACK_TAG);
    wr_u32(w, p.accepted ? 1u : 0u);
    wr_u32(w, (uint32_t) p.reason.size());
    if (!p.reason.empty()) {
        std::memcpy(w, p.reason.data(), p.reason.size());
    }
    return out;
}

pipe_expert_hello_ack pipe_decode_expert_hello_ack(const uint8_t * buf, size_t len) {
    if (len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO acknowledgement payload is too small");
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    if (rd_u32(p) != PIPE_EXPERT_HELLO_ACK_TAG) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO acknowledgement has the wrong payload tag");
    }

    const uint32_t accepted = rd_u32(p);
    if (accepted > 1) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO acknowledgement has an invalid result");
    }
    const uint32_t reason_len = rd_u32(p);
    if ((uint64_t) (end - p) != reason_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert HELLO acknowledgement reason bytes %lld, want %u",
             (long long) (end - p), reason_len);
    }

    pipe_expert_hello_ack result;
    result.accepted = accepted != 0;
    result.reason.assign((const char *) p, reason_len);
    if (result.accepted && !result.reason.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: accepted expert HELLO has a rejection reason");
    }
    if (!result.accepted && result.reason.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: rejected expert HELLO has no reason");
    }
    return result;
}

// ---------------------------------------------------------------------------
// WP_EXPERT_WIRE=f32|bf16|q8_0|ml8_4. Expert activations (spine -> worker) and
// the partial summed back (worker -> spine). Default f32, byte-identical to
// the historical frame. Both processes must agree: the activation tail has no
// dtype tag, so a mismatch fails the size check. Partials do carry dtype.
// This is not the removed f16 partial knob.
// ml8_4 is the tensor-parallel AllReduce wire codec (18 bytes / 32 values),
// not the weight-sidecar ML8_4 GGUF type.

enum class expert_wire_kind { f32, bf16, q8_0, ml8_4 };

// Baked codebook from ggml/src/ggml-cuda/allreduce-ml8-centroids.cuh.
// That table is __device__ __constant__, so the values are copied here.
static const float k_ml8_4_centroids[16] = {
    -0.93750000f, -0.75000000f, -0.56250000f, -0.43750000f, -0.31250000f, -0.21875000f, -0.12500000f, -0.03906250f,
    +0.04296875f, +0.12500000f, +0.21875000f, +0.31250000f, +0.43750000f, +0.56250000f, +0.75000000f, +0.93750000f,
};

// ml8_4 wire scale with the sign-bit escape (see the pack site below): payload is the
// upper 16 bits of a float32, so the decoded scale is that float with low bits zero.
static float ml8_4_wire_scale_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) (h & 0x7fffu) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static int ml8_4_nearest(float v) {
    int   best = 0;
    float bd   = std::fabs(v - k_ml8_4_centroids[0]);
    for (int i = 1; i < 16; ++i) {
        const float d = std::fabs(v - k_ml8_4_centroids[i]);
        if (d < bd) {
            bd   = d;
            best = i;
        }
    }
    return best;
}

extern "C" {
__attribute__((weak)) bool ggml_cuda_expert_wire_pack_ml8_4(const float * src, void * dst, int64_t ne);
__attribute__((weak)) bool ggml_cuda_expert_wire_pack_ml8_4_timed(const float * src, void * dst, int64_t ne,
                                                                  pipe_ml8_pack_timing * timing);
}

static void expert_wire_pack_ml8_4(uint8_t * dst, const float * src, size_t n,
                                   pipe_ml8_pack_timing * ml8_timing) {
    if (ml8_timing != nullptr && ggml_cuda_expert_wire_pack_ml8_4_timed != nullptr &&
        ggml_cuda_expert_wire_pack_ml8_4_timed(src, dst, (int64_t) n, ml8_timing)) {
        return;
    }
    if (ggml_cuda_expert_wire_pack_ml8_4 != nullptr &&
        ggml_cuda_expert_wire_pack_ml8_4(src, dst, (int64_t) n)) {
        return;
    }
    static bool warned = false;
    if (!warned) {
        std::fprintf(stderr, "pipe: ml8_4 wire pack fell back to CPU\n");
        warned = true;
    }
    const size_t nb = n / 32ull;
    for (size_t b = 0; b < nb; ++b) {
        const float * v = src + b * 32ull;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(v[j]));
        }
        ggml_fp16_t h = ggml_fp32_to_fp16(amax);
        if (std::isfinite(amax) && (h & 0x7fffu) == 0x7c00u) {
            // fp16 overflow (amax > 65504): sign-bit escape, 0x8000 | bf16(amax) rounded up.
            uint32_t u;
            std::memcpy(&u, &amax, sizeof(u));
            h = (ggml_fp16_t) (0x8000u | ((u >> 16) + ((u & 0xffffu) != 0u)));
        }
        const float d = (h & 0x8000u) ? ml8_4_wire_scale_to_f32(h) : ggml_fp16_to_fp32(h);
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t * blk = dst + b * 18ull;
        std::memcpy(blk, &h, sizeof(h));
        uint8_t * qs = blk + sizeof(h);
        for (int j = 0; j < 32; j += 2) {
            const int i0 = ml8_4_nearest(v[j + 0] * inv);
            const int i1 = ml8_4_nearest(v[j + 1] * inv);
            qs[j / 2] = (uint8_t) (i0 | (i1 << 4));
        }
    }
}

// Unpacks blocks [b0, b1) only -- the row-range slice a worker thread in
// expert_wire_unpack_ml8_4() below operates on. Split out so the threaded and
// single-threaded callers run the exact same per-block arithmetic; threading
// only changes which thread executes which block, never the math, so the
// result is bit-identical regardless of thread count.
static void expert_wire_unpack_ml8_4_blocks(float * dst, const uint8_t * src, size_t b0, size_t b1) {
    for (size_t b = b0; b < b1; ++b) {
        const uint8_t * blk = src + b * 18ull;
        ggml_fp16_t h;
        std::memcpy(&h, blk, sizeof(h));
        const float d = (h & 0x8000u) ? ml8_4_wire_scale_to_f32(h) : ggml_fp16_to_fp32(h);
        const uint8_t * qs = blk + sizeof(h);
        float * y = dst + b * 32ull;
        for (int j = 0; j < 32; j += 2) {
            const uint8_t p = qs[j / 2];
            y[j + 0] = k_ml8_4_centroids[p & 0xF] * d;
            y[j + 1] = k_ml8_4_centroids[p >>  4] * d;
        }
    }
}

// WP_EXPERT_WIRE_UNPACK_THREADS=N (default 1 = current single-threaded
// behaviour, byte-for-byte). Each block is independent (its own 2-byte scale
// + 16-byte codes -> 32 floats), so splitting the block range across threads
// changes nothing about the arithmetic, only which thread does which blocks --
// the output is identical to the N=1 loop for every element. N<=1 or too few
// blocks to bother (<4096, ~0.5 ms of work at single-thread scalar rates)
// takes the plain loop with no thread-pool overhead.
int pipe_expert_wire_unpack_threads() {
    static const int n = [] {
        const char * v = std::getenv("WP_EXPERT_WIRE_UNPACK_THREADS");
        if (v == nullptr || v[0] == '\0') {
            return 1;
        }
        const int parsed = std::atoi(v);
        return parsed > 1 ? parsed : 1;
    }();
    return n;
}

static void expert_wire_unpack_ml8_4(float * dst, const uint8_t * src, size_t n) {
    const size_t nb = n / 32ull;
    const int    nt = pipe_expert_wire_unpack_threads();
    if (nt <= 1 || nb < 4096ull) {
        expert_wire_unpack_ml8_4_blocks(dst, src, 0, nb);
        return;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        std::fprintf(stderr, "pipe: WP_EXPERT_WIRE_UNPACK_THREADS=%d engaged (CPU ml8_4 unpack)\n", nt);
    }
    const size_t per = (nb + (size_t) nt - 1) / (size_t) nt;
    std::vector<std::thread> pool;
    pool.reserve((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        const size_t b0 = (size_t) t * per;
        if (b0 >= nb) {
            break;
        }
        const size_t b1 = std::min(nb, b0 + per);
        pool.emplace_back(expert_wire_unpack_ml8_4_blocks, dst, src, b0, b1);
    }
    for (std::thread & th : pool) {
        th.join();
    }
}

static expert_wire_kind expert_wire_mode() {
    static const expert_wire_kind mode = [] {
        const char * v = std::getenv("WP_EXPERT_WIRE");
        expert_wire_kind kind = expert_wire_kind::f32;
        const char * name = "f32";
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "f32") != 0) {
            if (std::strcmp(v, "bf16") == 0) {
                kind = expert_wire_kind::bf16;
                name = "bf16";
            } else if (std::strcmp(v, "q8_0") == 0 || std::strcmp(v, "q8") == 0) {
                kind = expert_wire_kind::q8_0;
                name = "q8_0";
            } else if (std::strcmp(v, "ml8_4") == 0 || std::strcmp(v, "ml8-4") == 0) {
                kind = expert_wire_kind::ml8_4;
                name = "ml8_4";
            } else {
                fail(PIPE_ERR_BAD_FRAME, "pipe: WP_EXPERT_WIRE=%s (expected f32, bf16, q8_0, ml8_4)", v);
            }
        }
        std::fprintf(stderr, "pipe: WP_EXPERT_WIRE=%s\n", name);
        return kind;
    }();
    return mode;
}

static int32_t expert_wire_dtype() {
    switch (expert_wire_mode()) {
        case expert_wire_kind::bf16:  return PIPE_HIDDEN_BF16;
        case expert_wire_kind::q8_0:  return PIPE_HIDDEN_Q8_0;
        case expert_wire_kind::ml8_4: return PIPE_HIDDEN_ML8_4;
        case expert_wire_kind::f32:   return PIPE_HIDDEN_F32;
    }
    return PIPE_HIDDEN_F32;
}

static uint64_t expert_wire_bytes(size_t n, int32_t dtype) {
    if (n == 0) {
        return 0;
    }
    switch (dtype) {
        case PIPE_HIDDEN_F32:  return (uint64_t) n * 4ull;
        case PIPE_HIDDEN_BF16: return (uint64_t) n * 2ull;
        case PIPE_HIDDEN_Q8_0:
            if (n % 32ull != 0) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: q8_0 wire length %zu is not a multiple of 32", n);
            }
            return (uint64_t) (n / 32ull) * 34ull;
        case PIPE_HIDDEN_ML8_4:
            if (n % 32ull != 0) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: ml8_4 wire length %zu is not a multiple of 32", n);
            }
            return (uint64_t) (n / 32ull) * 18ull;
        default:
            fail(PIPE_ERR_BAD_FRAME, "pipe: unknown expert wire dtype %d", dtype);
    }
}

static void expert_wire_pack(uint8_t * dst, const float * src, size_t n, int32_t dtype,
                             pipe_ml8_pack_timing * ml8_timing = nullptr) {
    if (n == 0) {
        return;
    }
    if (dtype == PIPE_HIDDEN_F32) {
        wr_f32_bulk(dst, src, n);
        return;
    }
    if (dtype == PIPE_HIDDEN_BF16) {
        ggml_fp32_to_bf16_row(src, reinterpret_cast<ggml_bf16_t *>(dst), (int64_t) n);
        return;
    }
    if (dtype == PIPE_HIDDEN_ML8_4) {
        expert_wire_pack_ml8_4(dst, src, n, ml8_timing);
        return;
    }
    const size_t wrote = ggml_quantize_chunk(GGML_TYPE_Q8_0, src, dst, 0, 1, (int64_t) n, nullptr);
    if (wrote != (size_t) expert_wire_bytes(n, PIPE_HIDDEN_Q8_0)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: q8_0 pack wrote %zu bytes, want %llu",
             wrote, (unsigned long long) expert_wire_bytes(n, PIPE_HIDDEN_Q8_0));
    }
}

static void expert_wire_unpack(float * dst, const uint8_t * src, size_t n, int32_t dtype) {
    if (n == 0) {
        return;
    }
    if (dtype == PIPE_HIDDEN_F32) {
        std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    if (dtype == PIPE_HIDDEN_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), dst, (int64_t) n);
        return;
    }
    if (dtype == PIPE_HIDDEN_ML8_4) {
        expert_wire_unpack_ml8_4(dst, src, n);
        return;
    }
    const size_t nb = n / 32ull;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t * blk = src + b * 34ull;
        ggml_fp16_t h;
        std::memcpy(&h, blk, sizeof(h));
        const float d = ggml_fp16_to_fp32(h);
        const int8_t * qs = reinterpret_cast<const int8_t *>(blk + sizeof(h));
        float * y = dst + b * 32ull;
        for (int i = 0; i < 32; ++i) {
            y[i] = d * (float) qs[i];
        }
    }
}

// ---------------------------------------------------------------------------
// expert dispatch request

// Shared by pipe_encode_expert_dispatch_req() and the *_prepacked() encoders
// below: validates dimensions/weights/clamp exactly like the original single
// function did, sizes `out` for header + assignments + `activation_bytes`,
// and writes everything except the activation region. Returns a pointer at
// the start of that (still unwritten) region so the caller can either pack
// f32 into it or memcpy already-packed bytes -- either way the header and
// assignment bytes are produced by this ONE code path, so the two encoders
// can never drift apart on the non-activation part of the frame.
static uint8_t * write_expert_dispatch_req_header(
        std::vector<uint8_t> & out, int32_t layer, uint32_t n_tokens,
        const std::vector<pipe_expert_assignment> & assignments, float swiglu_clamp,
        uint64_t activation_bytes) {
    if (n_tokens == 0 || assignments.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch requires tokens and assignments");
    }
    if (!std::isfinite(swiglu_clamp) || swiglu_clamp < 0.0f) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has an invalid swiglu clamp");
    }
    // 16, not 12: + f32 swiglu_clamp as of PIPE_VERSION 3.
    uint64_t total = 16;
    for (const pipe_expert_assignment & assignment : assignments) {
        if (assignment.weights.size() != n_tokens) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch weight count does not match n_tokens");
        }
        total += 4ull + (uint64_t) assignment.weights.size() * 4ull;
    }
    total += activation_bytes;
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch encode size %llu exceeds max payload",
             (unsigned long long) total);
    }

    out.resize((size_t) total);
    uint8_t * w = out.data();
    wr_i32(w, layer);
    wr_u32(w, n_tokens);
    wr_u32(w, (uint32_t) assignments.size());
    wr_f32(w, swiglu_clamp);
    // Per-assignment byte offset from `w` is 16 (header, already written above)
    // does not apply here -- w has already been advanced past the 16-byte
    // header by the four wr_*() calls above, so assignment i starts at
    // i * (4 + n_tokens*4) from HERE. That is a pure function of i, so any
    // subset of assignments can be written by any thread without touching
    // another thread's bytes -- see WP_EXPERT_ENCODE_THREADS above.
    const uint64_t per_assignment_bytes = 4ull + (uint64_t) n_tokens * 4ull;
    const int      nt = pipe_expert_encode_threads();
    // Below ~64 assignments the per-thread slice is not worth a pool hop.
    if (nt <= 1 || assignments.size() < 64) {
        for (const pipe_expert_assignment & assignment : assignments) {
            wr_i32(w, assignment.expert_id);
            for (float weight : assignment.weights) {
                wr_f32(w, weight);
            }
        }
    } else {
        pipe_parallel_for(assignments.size(), (size_t) nt, [&](size_t a0, size_t a1) {
            uint8_t * aw = w + a0 * per_assignment_bytes;
            for (size_t i = a0; i < a1; ++i) {
                const pipe_expert_assignment & assignment = assignments[i];
                wr_i32(aw, assignment.expert_id);
                for (float weight : assignment.weights) {
                    wr_f32(aw, weight);
                }
            }
        });
        // The threaded branch above writes through per-thread-local `aw`
        // copies, not through `w` itself (each thread's slice is a pure
        // function of its own a0/a1, deliberately -- see the offset comment),
        // so `w` never advanced past the header the way the serial loop's
        // in-place wr_*() calls do. Advance it here by the exact byte count
        // just written, or the caller's activation memcpy below lands at the
        // wrong offset and overwrites the assignments it just wrote.
        w += assignments.size() * per_assignment_bytes;
    }
    return w;
}

std::vector<uint8_t> pipe_encode_expert_dispatch_req(const pipe_expert_dispatch_req & p) {
    // f32 unless WP_EXPERT_WIRE says otherwise. n_embd is implicit: the
    // activation vector length is n_tokens * n_embd.
    const uint64_t activation_bytes = expert_wire_bytes(p.activation_size(), expert_wire_dtype());
    std::vector<uint8_t> out;
    uint8_t * w = write_expert_dispatch_req_header(out, p.layer, p.n_tokens, p.assignments,
                                                    p.swiglu_clamp, activation_bytes);
    expert_wire_pack(w, p.activation_data(), p.activation_size(), expert_wire_dtype());
    return out;
}

int32_t pipe_expert_wire_dtype() {
    return expert_wire_dtype();
}

uint64_t pipe_expert_wire_row_bytes(int32_t n_embd) {
    if (n_embd <= 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert wire row bytes requires positive n_embd");
    }
    return expert_wire_bytes((size_t) n_embd, expert_wire_dtype());
}

// WP_EXPERT_ENCODE_THREADS=N (default 1, current single-threaded behaviour
// byte-for-byte). Shared by the two spine-side hot loops profiled 2026-09-25
// as the bulk of plan_ns/encode_ns on an 8192-token ubatch: packing the whole
// activation matrix to the wire dtype once per layer (pipe_expert_wire_pack_matrix,
// row-separable so any row range is independent), and writing each assignment's
// per-token weight array into its fixed byte offset in the request header
// (write_expert_dispatch_req_header below, offsets are a pure function of
// assignment index so any subset of assignments can be written by any thread).
// Uses the persistent pool in pipe-thread-pool.h, not per-call std::thread --
// a layer's issue phase runs every ~200 ms across 40 layers x up to 3 ubatches
// per prefill, so spawn/join overhead is not noise at that cadence.
int pipe_expert_encode_threads() {
    static const int n = [] {
        const char * v = std::getenv("WP_EXPERT_ENCODE_THREADS");
        if (v == nullptr || v[0] == '\0') {
            return 1;
        }
        const int parsed = std::atoi(v);
        return parsed > 1 ? parsed : 1;
    }();
    return n;
}

// WP_SPINE_WIRE_CPU_PACK=1 (default OFF): the spine's per-layer activation pack
// for small row counts (decode/verify/draft, n_tokens <= WP_SPINE_WIRE_CPU_PACK_MAX, default 16) runs the bit-exact
// CPU ml8_4 pack (pipe-ml8-pack-cpu.h) instead of the CUDA pack, whose global
// mutex, pageable H2D/D2H and stream sync cost ~264 us/call for ~6 rows. Output
// bytes are identical (tests/test-ml8-4-pack-cpu-vs-gpu.cpp). Prefill keeps the
// GPU path. Only meaningful when the wire dtype is ml8_4.
static bool spine_wire_cpu_pack_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("WP_SPINE_WIRE_CPU_PACK");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// Row cap for the CPU pack path, from WP_SPINE_WIRE_CPU_PACK_MAX. Unset, empty,
// unparsable or 0 falls back to 16.
static uint32_t spine_wire_cpu_pack_max_rows() {
    static const uint32_t max_rows = [] {
        const char * e = std::getenv("WP_SPINE_WIRE_CPU_PACK_MAX");
        const unsigned long v = e != nullptr ? std::strtoul(e, nullptr, 10) : 0;
        return (v > 0 && v <= 0xFFFFFFFFul) ? (uint32_t) v : 16u;
    }();
    return max_rows;
}

void pipe_expert_wire_pack_matrix(uint8_t * dst, const float * src, uint32_t n_tokens, int32_t n_embd) {
    if (n_embd <= 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert wire pack requires positive n_embd");
    }
    const int32_t  dtype     = expert_wire_dtype();
    const size_t   row_bytes = (size_t) expert_wire_bytes((size_t) n_embd, dtype);
    if (dtype == PIPE_HIDDEN_ML8_4 && n_tokens <= spine_wire_cpu_pack_max_rows() && (n_embd % 32) == 0 &&
        spine_wire_cpu_pack_enabled()) {
        // ml8_4 blocks are independent 32-value groups, so one call over the
        // whole [n_tokens x n_embd] matrix gives the same bytes as the GPU pack.
        pipe_ml8::pack_ml8_4(dst, src, (size_t) n_tokens * (size_t) n_embd);
        return;
    }
    const int      nt        = pipe_expert_encode_threads();
    // Below ~256 rows the per-thread slice is too small to be worth a pool
    // hop (matches the >=4096-block threshold expert_wire_unpack_ml8_4 uses
    // for the same reason, scaled by row width instead of block count).
    if (nt <= 1 || n_tokens < 256) {
        expert_wire_pack(dst, src, (size_t) n_tokens * (size_t) n_embd, dtype);
        return;
    }
    pipe_parallel_for((size_t) n_tokens, (size_t) nt, [&](size_t t0, size_t t1) {
        expert_wire_pack(dst + t0 * row_bytes, src + t0 * (size_t) n_embd,
                         (t1 - t0) * (size_t) n_embd, dtype);
    });
}

std::vector<uint8_t> pipe_encode_expert_dispatch_req_prepacked(
        int32_t layer, uint32_t n_tokens, int32_t n_embd,
        const std::vector<pipe_expert_assignment> & assignments, float swiglu_clamp,
        const uint8_t * packed_activations, size_t packed_len) {
    if (n_embd <= 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch prepacked requires positive n_embd");
    }
    const size_t   n_values     = (size_t) n_tokens * (size_t) n_embd;
    const uint64_t expect_bytes = expert_wire_bytes(n_values, expert_wire_dtype());
    if ((uint64_t) packed_len != expect_bytes) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch prepacked activation bytes %zu, want %llu",
             packed_len, (unsigned long long) expect_bytes);
    }
    std::vector<uint8_t> out;
    uint8_t * w = write_expert_dispatch_req_header(out, layer, n_tokens, assignments, swiglu_clamp,
                                                    expect_bytes);
    if (expect_bytes > 0) {
        std::memcpy(w, packed_activations, (size_t) expect_bytes);
    }
    return out;
}

std::vector<uint8_t> pipe_encode_expert_shm_ref(const pipe_expert_shm_ref & p) {
    if (p.length == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: shared-memory reference has zero length");
    }
    std::vector<uint8_t> out(16);
    uint8_t * w = out.data();
    wr_u64(w, p.offset);
    wr_u64(w, p.length);
    return out;
}

pipe_expert_shm_ref pipe_decode_expert_shm_ref(const uint8_t * buf, size_t len) {
    if (len != 16) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: shared-memory reference has the wrong size");
    }
    const uint8_t * p = buf;
    pipe_expert_shm_ref result;
    result.offset = rd_u64(p);
    result.length = rd_u64(p);
    if (result.length == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: shared-memory reference has zero length");
    }
    return result;
}

// WP_WORKER_WIRE_GPU_UNPACK=1: keep the packed ml8_4 request activation for the worker's device dequant
// (pipe_expert_dispatch_req::activation_ml8_4). Default off.
static bool worker_wire_gpu_unpack_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("WP_WORKER_WIRE_GPU_UNPACK");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

void pipe_expert_dispatch_req::materialize_activations() const {
    const uint8_t * packed = activation_ml8_4();
    if (packed == nullptr) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: deferred activation decode has no packed bytes");
    }
    activations.resize(activations_lazy_n);
    expert_wire_unpack(activations.data(), packed, activations_lazy_n, PIPE_HIDDEN_ML8_4);
}

static pipe_expert_dispatch_req pipe_decode_expert_dispatch_req_impl(
        const uint8_t * buf, size_t len, int32_t n_embd, bool borrow_activations,
        std::vector<float> * reuse_activations) {
    if (n_embd <= 0 || len < 16) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch payload is too small");
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;

    pipe_expert_dispatch_req r;
    r.layer               = rd_i32(p);
    r.n_tokens            = rd_u32(p);
    const uint32_t n_assignments = rd_u32(p);
    r.swiglu_clamp        = rd_f32(p);
    if (r.layer < 0 || r.n_tokens == 0 || n_assignments == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has invalid dimensions");
    }
    if (!std::isfinite(r.swiglu_clamp) || r.swiglu_clamp < 0.0f) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has an invalid swiglu clamp");
    }

    const uint64_t assignment_bytes =
        (uint64_t) n_assignments * (4ull + (uint64_t) r.n_tokens * 4ull);
    const size_t n_activations_expect = (size_t) r.n_tokens * (size_t) n_embd;
    const int32_t wire_dtype = expert_wire_dtype();
    const uint64_t activation_bytes = expert_wire_bytes(n_activations_expect, wire_dtype);
    if ((uint64_t) (end - p) != assignment_bytes + activation_bytes) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: expert dispatch payload bytes %lld do not match dimensions",
             (long long) (end - p));
    }

    std::set<int32_t> seen_experts;
    r.assignments.reserve(n_assignments);
    for (uint32_t i = 0; i < n_assignments; ++i) {
        pipe_expert_assignment assignment;
        assignment.expert_id = rd_i32(p);
        if (assignment.expert_id < 0 || !seen_experts.insert(assignment.expert_id).second) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has an invalid or repeated expert");
        }
        assignment.weights.reserve(r.n_tokens);
        for (uint32_t t = 0; t < r.n_tokens; ++t) {
            const float weight = rd_f32(p);
            if (!std::isfinite(weight)) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has a non-finite weight");
            }
            assignment.weights.push_back(weight);
        }
        r.assignments.push_back(std::move(assignment));
    }

    const size_t n_activations = n_activations_expect;
#if PIPE_F32_WIRE_IS_HOST
    if (borrow_activations && wire_dtype == PIPE_HIDDEN_F32) {
        r.activations_view = reinterpret_cast<const float *>(p);
        r.activations_view_size = n_activations;
        for (size_t i = 0; i < n_activations; ++i) {
            if (!std::isfinite(r.activations_view[i])) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has a non-finite activation");
            }
        }
        return r;
    }
#else
    (void) borrow_activations;
#endif
    // WP_WORKER_ACT_POOL=1: move the caller's pooled buffer in before sizing
    // it for this frame, so a buffer whose capacity already fits n_activations
    // (the common case -- chunk shape is constant across a run) resizes in
    // place instead of the vector freeing an old block and mmap'ing a new
    // one. nullptr (every caller before this knob existed) takes the exact
    // same resize()+unpack() path as before, byte-identical.
    if (reuse_activations != nullptr) {
        r.activations = std::move(*reuse_activations);
    }
    if (wire_dtype == PIPE_HIDDEN_ML8_4 && worker_wire_gpu_unpack_enabled()) {
        if (borrow_activations) {
            r.activations_ml8_4_view = p;
        } else {
            r.activations_ml8_4.assign(p, p + activation_bytes);
        }
        // the f32 copy only feeds CPU-side consumers; decode it when one asks (activation_data()).
        // WP_WORKER_LAZY_ACT=0 decodes eagerly (A/B).
        static const bool s_lazy = [] { const char * e = std::getenv("WP_WORKER_LAZY_ACT"); return e == nullptr || e[0] != '0'; }();
        if (s_lazy) {
            r.activations.clear();
            r.activations_lazy_n = n_activations;
            return r;
        }
    }
    r.activations.resize(n_activations);
    expert_wire_unpack(r.activations.data(), p, n_activations, wire_dtype);
    return r;
}

pipe_expert_dispatch_req pipe_decode_expert_dispatch_req(
        const uint8_t * buf, size_t len, int32_t n_embd,
        std::vector<float> * reuse_activations) {
    return pipe_decode_expert_dispatch_req_impl(buf, len, n_embd, false, reuse_activations);
}

pipe_expert_dispatch_req pipe_decode_expert_dispatch_req_view(
        const uint8_t * buf, size_t len, int32_t n_embd) {
    return pipe_decode_expert_dispatch_req_impl(buf, len, n_embd, true, nullptr);
}

// ---------------------------------------------------------------------------
// WP_DISPATCH_DEVICE_PLANE frames (types 29-32). See pipe-protocol.h.

static constexpr uint32_t PIPE_DEVPLANE_ATTACH_TAG     = 0x31415044u; // "DPA1"
static constexpr uint32_t PIPE_DEVPLANE_ATTACH_ACK_TAG = 0x32415044u; // "DPA2"

std::vector<uint8_t> pipe_encode_expert_devplane_attach(const pipe_expert_devplane_attach & p) {
    const size_t n_slots = p.handles.size();
    if (n_slots == 0 || n_slots > PIPE_DEVPLANE_MAX_SLOTS || p.max_tokens == 0 || p.n_embd == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach has invalid dimensions");
    }
    const uint64_t total = 20ull + (uint64_t) n_slots * PIPE_DEVPLANE_HANDLE_BYTES;
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, PIPE_DEVPLANE_ATTACH_TAG);
    wr_u32(w, (uint32_t) n_slots);
    wr_u32(w, p.max_tokens);
    wr_u32(w, p.n_embd);
    wr_u32(w, PIPE_DEVPLANE_HANDLE_BYTES);
    for (const std::array<uint8_t, 64> & handle : p.handles) {
        std::memcpy(w, handle.data(), handle.size());
        w += handle.size();
    }
    return out;
}

pipe_expert_devplane_attach pipe_decode_expert_devplane_attach(const uint8_t * buf, size_t len) {
    if (len < 20) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    if (rd_u32(p) != PIPE_DEVPLANE_ATTACH_TAG) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach has the wrong payload tag");
    }
    const uint32_t n_slots = rd_u32(p);
    pipe_expert_devplane_attach a;
    a.max_tokens = rd_u32(p);
    a.n_embd     = rd_u32(p);
    const uint32_t handle_bytes = rd_u32(p);
    if (n_slots == 0 || n_slots > PIPE_DEVPLANE_MAX_SLOTS || a.max_tokens == 0 || a.n_embd == 0 ||
        handle_bytes != PIPE_DEVPLANE_HANDLE_BYTES) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach has invalid dimensions");
    }
    if ((uint64_t) (end - p) != (uint64_t) n_slots * PIPE_DEVPLANE_HANDLE_BYTES) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach handle bytes %lld do not match %u slots",
             (long long) (end - p), n_slots);
    }
    a.handles.resize(n_slots);
    for (uint32_t i = 0; i < n_slots; ++i) {
        std::memcpy(a.handles[i].data(), p, PIPE_DEVPLANE_HANDLE_BYTES);
        p += PIPE_DEVPLANE_HANDLE_BYTES;
    }
    return a;
}

std::vector<uint8_t> pipe_encode_expert_devplane_attach_ack(const pipe_expert_devplane_attach_ack & p) {
    if (p.reason.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach ack reason is too long");
    }
    std::vector<uint8_t> out(12 + p.reason.size());
    uint8_t * w = out.data();
    wr_u32(w, PIPE_DEVPLANE_ATTACH_ACK_TAG);
    wr_u32(w, p.accepted ? 1u : 0u);
    wr_u32(w, (uint32_t) p.reason.size());
    if (!p.reason.empty()) {
        std::memcpy(w, p.reason.data(), p.reason.size());
    }
    return out;
}

pipe_expert_devplane_attach_ack pipe_decode_expert_devplane_attach_ack(const uint8_t * buf, size_t len) {
    if (len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach ack payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    if (rd_u32(p) != PIPE_DEVPLANE_ATTACH_ACK_TAG) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach ack has the wrong payload tag");
    }
    const uint32_t accepted = rd_u32(p);
    const uint32_t reason_len = rd_u32(p);
    if (accepted > 1u) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach ack has an invalid accepted flag");
    }
    if ((uint64_t) (end - p) != reason_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane attach ack reason bytes %lld, want %u",
             (long long) (end - p), reason_len);
    }
    pipe_expert_devplane_attach_ack ack;
    ack.accepted = accepted == 1u;
    ack.reason.assign((const char *) p, reason_len);
    return ack;
}

// WP_DOORBELL frames (types 33, 34). See pipe-protocol.h.

static constexpr uint32_t PIPE_DOORBELL_ATTACH_TAG     = 0x31414244u; // "DBA1"
static constexpr uint32_t PIPE_DOORBELL_ATTACH_ACK_TAG = 0x32414244u; // "DBA2"

std::vector<uint8_t> pipe_encode_expert_doorbell_attach(const pipe_expert_doorbell_attach & p) {
    if (p.shm_name.empty() || p.shm_name.size() > PIPE_DOORBELL_MAX_NAME || p.shm_name[0] != '/' ||
        p.shm_name.find('/', 1) != std::string::npos || p.shm_size == 0 ||
        p.shm_size % PIPE_DOORBELL_PAGE != 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach has an invalid name or size");
    }
    const std::vector<uint8_t> table = pipe_doorbell_encode_table(p.slots);
    std::vector<uint8_t> out(4 + 4 + p.shm_name.size() + 8 + 4 + 4 + table.size());
    uint8_t * w = out.data();
    wr_u32(w, PIPE_DOORBELL_ATTACH_TAG);
    wr_u32(w, (uint32_t) p.shm_name.size());
    std::memcpy(w, p.shm_name.data(), p.shm_name.size());
    w += p.shm_name.size();
    wr_u64(w, p.shm_size);
    wr_f32(w, p.swiglu_clamp);
    wr_u32(w, (uint32_t) table.size());
    std::memcpy(w, table.data(), table.size());
    return out;
}

pipe_expert_doorbell_attach pipe_decode_expert_doorbell_attach(const uint8_t * buf, size_t len) {
    if (len < 24) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    if (rd_u32(p) != PIPE_DOORBELL_ATTACH_TAG) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach has the wrong payload tag");
    }
    const uint32_t name_len = rd_u32(p);
    if (name_len == 0 || name_len > PIPE_DOORBELL_MAX_NAME || (uint64_t) (end - p) < (uint64_t) name_len + 16) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach name length %u is invalid", name_len);
    }
    pipe_expert_doorbell_attach a;
    a.shm_name.assign((const char *) p, name_len);
    p += name_len;
    a.shm_size = rd_u64(p);
    a.swiglu_clamp = rd_f32(p);
    const uint32_t table_len = rd_u32(p);
    if ((uint64_t) (end - p) != table_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach table bytes %lld, want %u", (long long) (end - p), table_len);
    }
    std::string err;
    if (a.shm_name[0] != '/' || a.shm_name.find('/', 1) != std::string::npos || a.shm_size == 0 ||
        a.shm_size % PIPE_DOORBELL_PAGE != 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach has an invalid name or size");
    }
    if (!pipe_doorbell_decode_table(p, table_len, &a.slots, &err) ||
        !pipe_doorbell_validate_table(a.slots, (size_t) a.shm_size, &err)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach table rejected: %s", err.c_str());
    }
    return a;
}

std::vector<uint8_t> pipe_encode_expert_doorbell_attach_ack(const pipe_expert_doorbell_attach_ack & p) {
    if (p.reason.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach ack reason is too long");
    }
    std::vector<uint8_t> out(12 + p.reason.size());
    uint8_t * w = out.data();
    wr_u32(w, PIPE_DOORBELL_ATTACH_ACK_TAG);
    wr_u32(w, p.accepted ? 1u : 0u);
    wr_u32(w, (uint32_t) p.reason.size());
    if (!p.reason.empty()) {
        std::memcpy(w, p.reason.data(), p.reason.size());
    }
    return out;
}

pipe_expert_doorbell_attach_ack pipe_decode_expert_doorbell_attach_ack(const uint8_t * buf, size_t len) {
    if (len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach ack payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    if (rd_u32(p) != PIPE_DOORBELL_ATTACH_ACK_TAG) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach ack has the wrong payload tag");
    }
    const uint32_t accepted = rd_u32(p);
    const uint32_t reason_len = rd_u32(p);
    if (accepted > 1u) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach ack has an invalid accepted flag");
    }
    if ((uint64_t) (end - p) != reason_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: doorbell attach ack reason bytes %lld, want %u",
             (long long) (end - p), reason_len);
    }
    pipe_expert_doorbell_attach_ack ack;
    ack.accepted = accepted == 1u;
    ack.reason.assign((const char *) p, reason_len);
    return ack;
}

// Shared body of PIPE_EXPERT_DEVPLANE_REQ and PIPE_EXPERT_DEVPLANE_CHUNK: the regular dispatch-request header and
// assignments with activation_bytes == 0, then u32 slot and u32 row_offset. write_expert_dispatch_req_header
// reserves the 8 trailing bytes (passed as activation_bytes) and returns the pointer just past the assignments.
static std::vector<uint8_t> encode_devplane_req_body(const pipe_expert_devplane_req & p) {
    const pipe_expert_dispatch_req & r = p.request;
    if (!r.activations.empty() || r.activations_view != nullptr || r.activations_lazy_n != 0 ||
        r.activations_ml8_4_view != nullptr || !r.activations_ml8_4.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request must not carry activation bytes");
    }
    std::vector<uint8_t> out;
    uint8_t * w = write_expert_dispatch_req_header(out, r.layer, r.n_tokens, r.assignments, r.swiglu_clamp, 8ull);
    wr_u32(w, p.slot);
    wr_u32(w, p.row_offset);
    return out;
}

std::vector<uint8_t> pipe_encode_expert_devplane_req(const pipe_expert_devplane_req & p) {
    return encode_devplane_req_body(p);
}

std::vector<uint8_t> pipe_encode_expert_devplane_chunk(const pipe_expert_devplane_chunk & p) {
    const std::vector<uint8_t> body = encode_devplane_req_body(p.request);
    std::vector<uint8_t> out(20 + body.size());
    uint8_t * w = out.data();
    wr_u32(w, p.chunk_index);
    wr_u32(w, p.chunk_count);
    wr_u32(w, p.total_tokens);
    wr_u32(w, p.token_start);
    wr_u32(w, p.token_end);
    std::memcpy(w, body.data(), body.size());
    return out;
}

static pipe_expert_devplane_req decode_devplane_req_body(const uint8_t * buf, size_t len) {
    if (len < 16ull + 8ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    pipe_expert_devplane_req out;
    pipe_expert_dispatch_req & r = out.request;
    r.layer        = rd_i32(p);
    r.n_tokens     = rd_u32(p);
    const uint32_t n_assignments = rd_u32(p);
    r.swiglu_clamp = rd_f32(p);
    if (r.layer < 0 || r.n_tokens == 0 || n_assignments == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request has invalid dimensions");
    }
    if (!std::isfinite(r.swiglu_clamp) || r.swiglu_clamp < 0.0f) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request has an invalid swiglu clamp");
    }
    const uint64_t assignment_bytes = (uint64_t) n_assignments * (4ull + (uint64_t) r.n_tokens * 4ull);
    if ((uint64_t) (end - p) != assignment_bytes + 8ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request payload bytes %lld do not match dimensions",
             (long long) (end - p));
    }
    std::set<int32_t> seen_experts;
    r.assignments.reserve(n_assignments);
    for (uint32_t i = 0; i < n_assignments; ++i) {
        pipe_expert_assignment assignment;
        assignment.expert_id = rd_i32(p);
        if (assignment.expert_id < 0 || !seen_experts.insert(assignment.expert_id).second) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request has an invalid or repeated expert");
        }
        assignment.weights.reserve(r.n_tokens);
        for (uint32_t t = 0; t < r.n_tokens; ++t) {
            const float weight = rd_f32(p);
            if (!std::isfinite(weight)) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: devplane request has a non-finite weight");
            }
            assignment.weights.push_back(weight);
        }
        r.assignments.push_back(std::move(assignment));
    }
    out.slot       = rd_u32(p);
    out.row_offset = rd_u32(p);
    return out;
}

pipe_expert_devplane_req pipe_decode_expert_devplane_req(const uint8_t * buf, size_t len) {
    return decode_devplane_req_body(buf, len);
}

pipe_expert_devplane_chunk pipe_decode_expert_devplane_chunk(const uint8_t * buf, size_t len) {
    if (len < 20ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane chunk payload %zu bytes too small", len);
    }
    const uint8_t * p = buf;
    pipe_expert_devplane_chunk c;
    c.chunk_index  = rd_u32(p);
    c.chunk_count  = rd_u32(p);
    c.total_tokens = rd_u32(p);
    c.token_start  = rd_u32(p);
    c.token_end    = rd_u32(p);
    if (c.chunk_count == 0 || c.chunk_index >= c.chunk_count || c.token_end <= c.token_start ||
        c.token_end > c.total_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane chunk has an invalid token range");
    }
    c.request = decode_devplane_req_body(p, len - 20);
    if (c.request.request.n_tokens != c.token_end - c.token_start) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: devplane chunk n_tokens does not match its token range");
    }
    return c;
}

std::vector<uint8_t> pipe_encode_expert_dispatch_begin(
        const pipe_expert_dispatch_begin & p) {
    pipe_expert_dispatch_req request;
    request.layer = p.layer;
    request.n_tokens = p.n_tokens;
    request.assignments = p.assignments;
    request.swiglu_clamp = p.swiglu_clamp;
    std::vector<uint8_t> out = pipe_encode_expert_dispatch_req(request);
    return out;
}

pipe_expert_dispatch_begin pipe_decode_expert_dispatch_begin(
        const uint8_t * buf, size_t len) {
    if (len < 16) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch BEGIN payload is too small");
    }
    const uint8_t * p = buf;
    const uint8_t * end = buf + len;
    pipe_expert_dispatch_begin r;
    r.layer = rd_i32(p);
    r.n_tokens = rd_u32(p);
    const uint32_t n_assignments = rd_u32(p);
    r.swiglu_clamp = rd_f32(p);
    if (r.layer < 0 || r.n_tokens == 0 || n_assignments == 0 ||
        !std::isfinite(r.swiglu_clamp) || r.swiglu_clamp < 0.0f) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch BEGIN has invalid dimensions");
    }
    const uint64_t assignment_bytes =
        (uint64_t) n_assignments * (4ull + (uint64_t) r.n_tokens * 4ull);
    if ((uint64_t) (end - p) != assignment_bytes) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch BEGIN payload has trailing bytes");
    }
    std::set<int32_t> seen_experts;
    r.assignments.reserve(n_assignments);
    for (uint32_t i = 0; i < n_assignments; ++i) {
        pipe_expert_assignment assignment;
        assignment.expert_id = rd_i32(p);
        if (assignment.expert_id < 0 || !seen_experts.insert(assignment.expert_id).second) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch BEGIN has an invalid or repeated expert");
        }
        assignment.weights.reserve(r.n_tokens);
        for (uint32_t t = 0; t < r.n_tokens; ++t) {
            const float weight = rd_f32(p);
            if (!std::isfinite(weight)) {
                fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch BEGIN has a non-finite weight");
            }
            assignment.weights.push_back(weight);
        }
        r.assignments.push_back(std::move(assignment));
    }
    return r;
}

std::vector<uint8_t> pipe_encode_expert_dispatch_acts(
        const pipe_expert_dispatch_acts & p) {
    const int32_t dtype = expert_wire_dtype();
    const uint64_t total = expert_wire_bytes(p.activations.size(), dtype);
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS exceeds max payload");
    }
    std::vector<uint8_t> out((size_t) total);
    expert_wire_pack(out.data(), p.activations.data(), p.activations.size(), dtype);
    return out;
}

pipe_expert_dispatch_acts pipe_decode_expert_dispatch_acts(
        const uint8_t * buf, size_t len, uint32_t n_tokens, int32_t n_embd) {
    const size_t n_act = (size_t) n_tokens * (size_t) n_embd;
    const int32_t dtype = expert_wire_dtype();
    if (n_embd <= 0 || n_tokens == 0 || expert_wire_bytes(n_act, dtype) != len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS dimensions do not match BEGIN");
    }
    pipe_expert_dispatch_acts r;
    r.activations.resize(n_act);
    expert_wire_unpack(r.activations.data(), buf, n_act, dtype);
    for (float value : r.activations) {
        if (!std::isfinite(value)) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS has a non-finite activation");
        }
    }
    return r;
}

std::vector<uint8_t> pipe_encode_expert_dispatch_chunk(
        const pipe_expert_dispatch_chunk & p) {
    if (p.chunk_count == 0 || p.chunk_count > 64 || p.chunk_index >= p.chunk_count ||
        p.total_tokens == 0 || p.token_start >= p.token_end ||
        p.token_end > p.total_tokens || p.request.n_tokens != p.token_end - p.token_start) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid expert dispatch chunk range");
    }
    const std::vector<uint8_t> request = pipe_encode_expert_dispatch_req(p.request);
    if (request.size() > PIPE_MAX_PAYLOAD - 20ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch chunk exceeds max payload");
    }
    std::vector<uint8_t> out(20ull + request.size());
    uint8_t * w = out.data();
    wr_u32(w, p.chunk_index);
    wr_u32(w, p.chunk_count);
    wr_u32(w, p.total_tokens);
    wr_u32(w, p.token_start);
    wr_u32(w, p.token_end);
    std::memcpy(w, request.data(), request.size());
    return out;
}

void pipe_encode_expert_dispatch_chunk_prepacked(
        std::vector<uint8_t> & out,
        uint32_t chunk_index, uint32_t chunk_count, uint32_t total_tokens,
        uint32_t token_start, uint32_t token_end,
        int32_t layer, int32_t n_embd,
        const std::vector<pipe_expert_assignment> & chunk_assignments, float swiglu_clamp,
        const uint8_t * packed_activations, size_t packed_len) {
    if (chunk_count == 0 || chunk_count > 64 || chunk_index >= chunk_count ||
        total_tokens == 0 || token_start >= token_end || token_end > total_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid expert dispatch chunk range");
    }
    if (n_embd <= 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch chunk prepacked requires positive n_embd");
    }
    const uint32_t chunk_n_tokens = token_end - token_start;
    // Same validation pipe_encode_expert_dispatch_req() (via
    // write_expert_dispatch_req_header) applies to a request with n_tokens ==
    // chunk_n_tokens, done here up front so a bad frame is rejected before
    // anything is written -- matching the old chunk encoder, which validated
    // through that same call before touching its output buffer.
    if (chunk_assignments.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch requires tokens and assignments");
    }
    if (!std::isfinite(swiglu_clamp) || swiglu_clamp < 0.0f) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch has an invalid swiglu clamp");
    }
    uint64_t assignment_bytes = 0;
    for (const pipe_expert_assignment & assignment : chunk_assignments) {
        if (assignment.weights.size() != chunk_n_tokens) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch weight count does not match n_tokens");
        }
        assignment_bytes += 4ull + (uint64_t) assignment.weights.size() * 4ull;
    }
    const size_t   n_values     = (size_t) chunk_n_tokens * (size_t) n_embd;
    const uint64_t expect_bytes = expert_wire_bytes(n_values, expert_wire_dtype());
    if ((uint64_t) packed_len != expect_bytes) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch chunk prepacked activation bytes %zu, want %llu",
             packed_len, (unsigned long long) expect_bytes);
    }
    const uint64_t request_bytes = 16ull + assignment_bytes + expect_bytes;
    if (request_bytes > PIPE_MAX_PAYLOAD - 20ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch chunk exceeds max payload");
    }

    // Everything above only validates/computes sizes; `out` (the caller's one
    // output buffer) is written from here on, directly -- no intermediate
    // request vector and no whole-request memcpy, unlike
    // pipe_encode_expert_dispatch_chunk().
    out.resize((size_t) (20ull + request_bytes));
    uint8_t * w = out.data();
    wr_u32(w, chunk_index);
    wr_u32(w, chunk_count);
    wr_u32(w, total_tokens);
    wr_u32(w, token_start);
    wr_u32(w, token_end);
    wr_i32(w, layer);
    wr_u32(w, chunk_n_tokens);
    wr_u32(w, (uint32_t) chunk_assignments.size());
    wr_f32(w, swiglu_clamp);
    for (const pipe_expert_assignment & assignment : chunk_assignments) {
        wr_i32(w, assignment.expert_id);
        for (float weight : assignment.weights) {
            wr_f32(w, weight);
        }
    }
    if (expect_bytes > 0) {
        std::memcpy(w, packed_activations, (size_t) expect_bytes);
    }
}

std::vector<uint8_t> pipe_encode_expert_dispatch_acts_prepacked(
        uint32_t n_tokens, int32_t n_embd, const uint8_t * packed_activations, size_t packed_len) {
    if (n_embd <= 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS prepacked requires positive n_embd");
    }
    const size_t   n_values     = (size_t) n_tokens * (size_t) n_embd;
    const uint64_t expect_bytes = expert_wire_bytes(n_values, expert_wire_dtype());
    if ((uint64_t) packed_len != expect_bytes) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS prepacked bytes %zu, want %llu",
             packed_len, (unsigned long long) expect_bytes);
    }
    return std::vector<uint8_t>(packed_activations, packed_activations + packed_len);
}

pipe_expert_dispatch_chunk pipe_decode_expert_dispatch_chunk(
        const uint8_t * buf, size_t len, int32_t n_embd,
        std::vector<float> * reuse_activations) {
    if (len < 20) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch chunk is too small");
    }
    const uint8_t * p = buf;
    pipe_expert_dispatch_chunk r;
    r.chunk_index  = rd_u32(p);
    r.chunk_count  = rd_u32(p);
    r.total_tokens = rd_u32(p);
    r.token_start  = rd_u32(p);
    r.token_end    = rd_u32(p);
    if (r.chunk_count == 0 || r.chunk_count > 64 || r.chunk_index >= r.chunk_count ||
        r.total_tokens == 0 || r.token_start >= r.token_end ||
        r.token_end > r.total_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid expert dispatch chunk range");
    }
    r.request = pipe_decode_expert_dispatch_req(p, len - 20, n_embd, reuse_activations);
    if (r.request.n_tokens != r.token_end - r.token_start) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch chunk token count does not match range");
    }
    return r;
}

// ---------------------------------------------------------------------------
// WP_DISPATCH_DEDUP_ACTIVATIONS (PIPE_VERSION 14)

std::vector<uint8_t> pipe_encode_expert_dispatch_acts_publish(
        const pipe_expert_dispatch_acts_publish & p) {
    const int32_t dtype = expert_wire_dtype();
    const uint64_t total = 4ull + expert_wire_bytes(p.activations.size(), dtype);
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS_PUBLISH exceeds max payload");
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.n_subscribers);
    expert_wire_pack(w, p.activations.data(), p.activations.size(), dtype);
    return out;
}

pipe_expert_dispatch_acts_publish pipe_decode_expert_dispatch_acts_publish(
        const uint8_t * buf, size_t len, uint32_t n_tokens, int32_t n_embd) {
    const size_t n_act = (size_t) n_tokens * (size_t) n_embd;
    const int32_t dtype = expert_wire_dtype();
    if (n_embd <= 0 || n_tokens == 0 || len < 4 ||
        expert_wire_bytes(n_act, dtype) != (uint64_t) len - 4ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS_PUBLISH dimensions do not match BEGIN");
    }
    pipe_expert_dispatch_acts_publish r;
    const uint8_t * p = buf;
    r.n_subscribers = rd_u32(p);
    r.activations.resize(n_act);
    expert_wire_unpack(r.activations.data(), p, n_act, dtype);
    for (float value : r.activations) {
        if (!std::isfinite(value)) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS_PUBLISH has a non-finite activation");
        }
    }
    return r;
}

std::vector<uint8_t> pipe_encode_expert_acts_publish_ack(const pipe_expert_acts_publish_ack & p) {
    std::vector<uint8_t> out(1);
    out[0] = p.success ? 1 : 0;
    return out;
}

pipe_expert_acts_publish_ack pipe_decode_expert_acts_publish_ack(const uint8_t * buf, size_t len) {
    if (len != 1) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert acts publish ack has the wrong size");
    }
    pipe_expert_acts_publish_ack r;
    r.success = buf[0] != 0;
    return r;
}

std::vector<uint8_t> pipe_encode_expert_dispatch_acts_ref(const pipe_expert_dispatch_acts_ref & p) {
    std::vector<uint8_t> out(4);
    uint8_t * w = out.data();
    wr_u32(w, p.n_tokens);
    return out;
}

pipe_expert_dispatch_acts_ref pipe_decode_expert_dispatch_acts_ref(const uint8_t * buf, size_t len) {
    if (len != 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS_REF has the wrong size");
    }
    pipe_expert_dispatch_acts_ref r;
    const uint8_t * p = buf;
    r.n_tokens = rd_u32(p);
    if (r.n_tokens == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert dispatch ACTS_REF has n_tokens == 0");
    }
    return r;
}

// ---------------------------------------------------------------------------
// expert prefetch hint (fire and forget; no response frame)

std::vector<uint8_t> pipe_encode_expert_prefetch_hint(
        const pipe_expert_prefetch_hint & p) {
    // An empty hint is a wasted frame, not a valid "nothing to prefetch" signal:
    // the caller already knows the set is empty and should simply not send. Making
    // it an error here keeps the idle path free of frames that mean nothing, which
    // matters because the worker's keepalive pump wakes on every arrival.
    if (p.layer < 0 || p.expert_ids.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert prefetch hint needs a layer and experts");
    }
    for (size_t i = 0; i < p.expert_ids.size(); ++i) {
        if (p.expert_ids[i] < 0 ||
            (i > 0 && p.expert_ids[i] <= p.expert_ids[i - 1])) {
            fail(PIPE_ERR_BAD_FRAME,
                 "pipe: expert prefetch hint ids must be non-negative and strictly ascending");
        }
    }
    if (p.provenance != PIPE_HINT_CERTAIN && p.provenance != PIPE_HINT_PREDICTED) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert prefetch hint has an unknown provenance %u",
             p.provenance);
    }
    const uint64_t total = 12ull + (uint64_t) p.expert_ids.size() * 4ull;
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert prefetch hint encode size %llu exceeds max payload",
             (unsigned long long) total);
    }

    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_i32(w, p.layer);
    wr_u32(w, (uint32_t) p.expert_ids.size());
    wr_u32(w, p.provenance);
    for (int32_t expert_id : p.expert_ids) {
        wr_i32(w, expert_id);
    }
    return out;
}

std::vector<uint8_t> pipe_encode_expert_score_summary(const pipe_expert_score_summary & p) {
    if (p.layer < 0 || p.expert_first < 0 || p.scores.empty()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert score summary needs a layer, a range and scores");
    }
    const uint64_t total = 12ull + (uint64_t) p.scores.size();
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert score summary encode size %llu exceeds max payload",
             (unsigned long long) total);
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_i32(w, p.layer);
    wr_i32(w, p.expert_first);
    wr_u32(w, (uint32_t) p.scores.size());
    if (!p.scores.empty()) {
        std::memcpy(w, p.scores.data(), p.scores.size());
    }
    return out;
}

pipe_expert_score_summary pipe_decode_expert_score_summary(const uint8_t * buf, size_t len) {
    if (len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert score summary payload is too small");
    }
    const uint8_t * p = buf;
    pipe_expert_score_summary r;
    r.layer        = rd_i32(p);
    r.expert_first = rd_i32(p);
    const uint32_t n = rd_u32(p);
    if (r.layer < 0 || r.expert_first < 0 || n == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert score summary has invalid dimensions");
    }
    if ((uint64_t) (buf + len - p) != (uint64_t) n) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: expert score summary payload bytes %lld do not match n %u",
             (long long) (buf + len - p), n);
    }
    r.scores.assign(p, p + n);
    return r;
}

pipe_expert_prefetch_hint pipe_decode_expert_prefetch_hint(
        const uint8_t * buf, size_t len) {
    if (len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert prefetch hint payload is too small");
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;

    pipe_expert_prefetch_hint r;
    r.layer = rd_i32(p);
    const uint32_t n_experts = rd_u32(p);
    r.provenance = rd_u32(p);
    if (r.provenance != PIPE_HINT_CERTAIN && r.provenance != PIPE_HINT_PREDICTED) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert prefetch hint has an unknown provenance %u",
             r.provenance);
    }
    if (r.layer < 0 || n_experts == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert prefetch hint has invalid dimensions");
    }
    if ((uint64_t) (end - p) != (uint64_t) n_experts * 4ull) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: expert prefetch hint payload bytes %lld do not match n_experts %u",
             (long long) (end - p), n_experts);
    }

    // Strictly ascending is the dedup check: it costs one comparison per id and
    // no allocation, where a std::set would cost both. A worker that trusted an
    // unchecked list could queue the same page twice and count the second read
    // as a page-in, which would corrupt the one counter this whole feature is
    // measured by.
    r.expert_ids.reserve(n_experts);
    for (uint32_t i = 0; i < n_experts; ++i) {
        const int32_t expert_id = rd_i32(p);
        if (expert_id < 0 ||
            (i > 0 && expert_id <= r.expert_ids.back())) {
            fail(PIPE_ERR_BAD_FRAME,
                 "pipe: expert prefetch hint ids must be non-negative and strictly ascending");
        }
        r.expert_ids.push_back(expert_id);
    }
    return r;
}

// ---------------------------------------------------------------------------
// expert partial response

void pipe_expert_wire_unpack_ml8_4(float * dst, const uint8_t * src, size_t n) {
    expert_wire_unpack_ml8_4(dst, src, n);
}

void pipe_encode_expert_partial_into(std::vector<uint8_t> & out, const pipe_expert_partial & p,
                                     pipe_ml8_pack_timing * ml8_timing) {
    if (!p.wire_bytes.empty()) {
        const uint64_t expect = expert_wire_bytes(p.partial.size(), PIPE_HIDDEN_ML8_4);
        if (p.wire_bytes.size() != (size_t) expect || p.n_tokens == 0 || 12ull + expect > PIPE_MAX_PAYLOAD) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: prepacked ml8_4 partial has the wrong size");
        }
        out.resize((size_t) (12ull + expect));
        uint8_t * w = out.data();
        wr_i32(w, p.layer);
        wr_u32(w, p.n_tokens);
        wr_i32(w, PIPE_HIDDEN_ML8_4);
        std::memcpy(w, p.wire_bytes.data(), p.wire_bytes.size());
        return;
    }
    // f16 production stays removed (2026-08-19): rounding a per-worker subtotal
    // to f16 made temperature-0 text depend on which worker held the expert.
    // WP_EXPERT_WIRE may still send bf16 or q8_0. Those are a separate trial,
    // tagged in the dtype field, and the spine dequantizes back to f32 before
    // the sum. Default f32 is the historical encoding.
    if (p.dtype != PIPE_HIDDEN_F32) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: expert partial encode only accepts an f32 source (got dtype %d)", p.dtype);
    }
    const int32_t dtype = expert_wire_dtype();
    const uint64_t total = 12ull + expert_wire_bytes(p.partial.size(), dtype);
    if (p.n_tokens == 0 || total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid expert partial response");
    }
    out.resize((size_t) total);
    uint8_t * w = out.data();
    wr_i32(w, p.layer);
    wr_u32(w, p.n_tokens);
    wr_i32(w, dtype);
    expert_wire_pack(w, p.partial.data(), p.partial.size(), dtype, ml8_timing);
}

std::vector<uint8_t> pipe_encode_expert_partial(const pipe_expert_partial & p) {
    std::vector<uint8_t> out;
    pipe_encode_expert_partial_into(out, p);
    return out;
}

static constexpr uint32_t PIPE_EXPERT_PARTIAL_STREAM_TAG = 0x31505357u; // "WSP1"

void pipe_encode_expert_partial_stream_into(
        std::vector<uint8_t> & out, uint32_t part_index, uint32_t part_count,
        const pipe_expert_partial & partial) {
    if (part_count == 0 || part_index >= part_count) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid streamed expert partial index");
    }
    if (!partial.wire_bytes.empty()) {
        const uint64_t expect = expert_wire_bytes(partial.partial.size(), PIPE_HIDDEN_ML8_4);
        const uint64_t total = 24ull + expect;
        if (partial.wire_bytes.size() != (size_t) expect || partial.n_tokens == 0 || total > PIPE_MAX_PAYLOAD) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: prepacked streamed ml8_4 partial has the wrong size");
        }
        out.resize((size_t) total);
        uint8_t * w = out.data();
        wr_u32(w, PIPE_EXPERT_PARTIAL_STREAM_TAG);
        wr_u32(w, part_index);
        wr_u32(w, part_count);
        wr_i32(w, partial.layer);
        wr_u32(w, partial.n_tokens);
        wr_i32(w, PIPE_HIDDEN_ML8_4);
        std::memcpy(w, partial.wire_bytes.data(), partial.wire_bytes.size());
        return;
    }
    if (partial.dtype != PIPE_HIDDEN_F32) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: streamed expert partial encode only accepts an f32 source");
    }
    const int32_t dtype = expert_wire_dtype();
    const uint64_t total = 24ull + expert_wire_bytes(partial.partial.size(), dtype);
    if (partial.n_tokens == 0 || total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid streamed expert partial response");
    }
    out.resize((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, PIPE_EXPERT_PARTIAL_STREAM_TAG);
    wr_u32(w, part_index);
    wr_u32(w, part_count);
    wr_i32(w, partial.layer);
    wr_u32(w, partial.n_tokens);
    wr_i32(w, dtype);
    expert_wire_pack(w, partial.partial.data(), partial.partial.size(), dtype);
}

std::vector<uint8_t> pipe_encode_expert_partial_stream(
        const pipe_expert_partial_stream & p) {
    std::vector<uint8_t> out;
    pipe_encode_expert_partial_stream_into(out, p.part_index, p.part_count, p.partial);
    return out;
}

pipe_expert_partial pipe_decode_expert_partial(
        const uint8_t * buf, size_t len, int32_t n_embd, bool keep_ml8_4_packed) {
    if (n_embd <= 0 || len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial payload is too small");
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    pipe_expert_partial r;
    r.layer    = rd_i32(p);
    r.n_tokens = rd_u32(p);
    r.dtype    = rd_i32(p);
    if (r.dtype != PIPE_HIDDEN_F32 && r.dtype != PIPE_HIDDEN_F16 &&
        r.dtype != PIPE_HIDDEN_BF16 && r.dtype != PIPE_HIDDEN_Q8_0 &&
        r.dtype != PIPE_HIDDEN_ML8_4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial has unknown dtype %d", r.dtype);
    }
    const uint64_t n_values = (uint64_t) r.n_tokens * (uint64_t) n_embd;
    const uint64_t payload_bytes = (r.dtype == PIPE_HIDDEN_BF16 || r.dtype == PIPE_HIDDEN_Q8_0 ||
                                    r.dtype == PIPE_HIDDEN_ML8_4)
        ? expert_wire_bytes((size_t) n_values, r.dtype)
        : n_values * (uint64_t) pipe_hidden_elt_size(r.dtype);
    if (r.layer < 0 || r.n_tokens == 0 || (uint64_t) (end - p) != payload_bytes) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial dimensions do not match payload");
    }
    if (keep_ml8_4_packed && r.dtype == PIPE_HIDDEN_ML8_4) {
        // Leave dtype == PIPE_HIDDEN_ML8_4 and `partial` empty: the caller
        // (pipe-expert-dispatcher.cpp) dequantizes -- on GPU, or by calling
        // pipe_expert_wire_unpack_ml8_4() on CPU -- once it decides whether
        // this request qualifies for the GPU fold path.
        r.wire_bytes.assign(p, p + (size_t) payload_bytes);
        return r;
    }
    r.partial.resize((size_t) n_values);
    if (r.dtype == PIPE_HIDDEN_BF16 || r.dtype == PIPE_HIDDEN_Q8_0 || r.dtype == PIPE_HIDDEN_ML8_4) {
        expert_wire_unpack(r.partial.data(), p, (size_t) n_values, r.dtype);
        r.dtype = PIPE_HIDDEN_F32;
        return r;
    }
    if (r.dtype == PIPE_HIDDEN_F16) {
        std::vector<ggml_fp16_t> half((size_t) n_values);
        rd_u16_bulk(p, half.data(), half.size());
        // Convert to f32 HERE, once, on the receive side -- the caller (spine
        // scatter_add) must never sum in f16. Vectorized convert
        // (pipe_simd_convert_f16_to_f32: AVX-512/AVX2+F16C with a scalar
        // fallback, see pipe-reduce-simd.h) -- bit-identical to the previous
        // ggml_fp16_to_fp32_row bulk conversion since f16->f32 widening is
        // exact, but ~4-5x faster on the unpack hot path (measured
        // 2026-08-17: this convert is ~48% of a decode token's wall time
        // across 43 layers x 3 workers). ggml_fp16_t and uint16_t are the
        // same 16-bit wire representation, so no reinterpretation is needed.
        if (!half.empty()) {
            if (pipe_simd_unpack_enabled()) {
                pipe_simd_convert_f16_to_f32(r.partial.data(), half.data(), half.size());
            } else {
                // Legacy bulk convert (scalar). Bit-identical to the SIMD path
                // (f16->f32 widening is exact); WP_SIMD_UNPACK toggles which runs.
                ggml_fp16_to_fp32_row(half.data(), r.partial.data(), (int64_t) half.size());
            }
        }
    } else {
        rd_f32_bulk(p, r.partial.data(), (size_t) n_values);
    }
    return r;
}

pipe_expert_partial_stream pipe_decode_expert_partial_stream(
        const uint8_t * buf, size_t len, int32_t n_embd) {
    if (len < 24) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: streamed expert partial payload is too small");
    }
    const uint8_t * p = buf;
    if (rd_u32(p) != PIPE_EXPERT_PARTIAL_STREAM_TAG) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: streamed expert partial has the wrong payload tag");
    }
    pipe_expert_partial_stream result;
    result.part_index = rd_u32(p);
    result.part_count = rd_u32(p);
    if (result.part_count == 0 || result.part_index >= result.part_count) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: streamed expert partial has an invalid index");
    }
    result.partial = pipe_decode_expert_partial(p, len - 12, n_embd);
    return result;
}

std::vector<uint8_t> pipe_encode_expert_partial_chunk(
        const pipe_expert_partial_chunk & p) {
    if (p.chunk_count == 0 || p.chunk_count > 64 || p.chunk_index >= p.chunk_count ||
        p.total_tokens == 0 || p.token_start >= p.token_end ||
        p.token_end > p.total_tokens || p.partial.n_tokens != p.token_end - p.token_start) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid expert partial chunk range");
    }
    if (!p.partial.wire_bytes.empty()) {
        const uint64_t expect = expert_wire_bytes(p.partial.partial.size(), PIPE_HIDDEN_ML8_4);
        if (p.partial.wire_bytes.size() != (size_t) expect) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: prepacked ml8_4 partial chunk has the wrong size");
        }
        const size_t partial_size = 12ull + (size_t) expect;
        std::vector<uint8_t> out(20ull + partial_size);
        uint8_t * w = out.data();
        wr_u32(w, p.chunk_index);
        wr_u32(w, p.chunk_count);
        wr_u32(w, p.total_tokens);
        wr_u32(w, p.token_start);
        wr_u32(w, p.token_end);
        wr_i32(w, p.partial.layer);
        wr_u32(w, p.partial.n_tokens);
        wr_i32(w, PIPE_HIDDEN_ML8_4);
        std::memcpy(w, p.partial.wire_bytes.data(), p.partial.wire_bytes.size());
        return out;
    }
    if (p.partial.dtype != PIPE_HIDDEN_F32) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial chunk encode only supports PIPE_HIDDEN_F32");
    }
    if (p.partial.n_tokens == 0 || p.partial.partial.size() >
            (PIPE_MAX_PAYLOAD - 20ull - 12ull) / sizeof(float)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial chunk exceeds max payload");
    }
    const size_t partial_size = 12ull + p.partial.partial.size() * sizeof(float);
    std::vector<uint8_t> out(20ull + partial_size);
    uint8_t * w = out.data();
    wr_u32(w, p.chunk_index);
    wr_u32(w, p.chunk_count);
    wr_u32(w, p.total_tokens);
    wr_u32(w, p.token_start);
    wr_u32(w, p.token_end);
    wr_i32(w, p.partial.layer);
    wr_u32(w, p.partial.n_tokens);
    wr_i32(w, p.partial.dtype);
    wr_f32_bulk(w, p.partial.partial.data(), p.partial.partial.size());
    return out;
}

pipe_expert_partial_chunk pipe_decode_expert_partial_chunk(
        const uint8_t * buf, size_t len, int32_t n_embd, bool keep_ml8_4_packed) {
    if (len < 20) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial chunk is too small");
    }
    const uint8_t * p = buf;
    pipe_expert_partial_chunk r;
    r.chunk_index  = rd_u32(p);
    r.chunk_count  = rd_u32(p);
    r.total_tokens = rd_u32(p);
    r.token_start  = rd_u32(p);
    r.token_end    = rd_u32(p);
    if (r.chunk_count == 0 || r.chunk_count > 64 || r.chunk_index >= r.chunk_count ||
        r.total_tokens == 0 || r.token_start >= r.token_end ||
        r.token_end > r.total_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid expert partial chunk range");
    }
    r.partial = pipe_decode_expert_partial(p, len - 20, n_embd, keep_ml8_4_packed);
    // Kept packed (dtype still PIPE_HIDDEN_ML8_4, `partial.partial` empty) is
    // the expected shape when keep_ml8_4_packed was requested AND honoured --
    // only reject the ORIGINAL invariant this function always enforced: every
    // chunk is either that, or plain f32.
    if (r.partial.dtype != PIPE_HIDDEN_F32 && r.partial.dtype != PIPE_HIDDEN_ML8_4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: streamed expert partial chunk is not f32");
    }
    if (r.partial.n_tokens != r.token_end - r.token_start) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: expert partial chunk token count does not match range");
    }
    return r;
}

// ---------------------------------------------------------------------------
// FWD_REQ
//
//   u32  n_tokens
//   u32  n_pos_per_embd
//   i32  pos[n_tokens * n_pos_per_embd]
//   u32  n_seqs
//   i32  seq_tokens[n_seqs]
//   u8[] hidden, n_embd * n_tokens * elt_size

std::vector<uint8_t> pipe_encode_fwd_req(const pipe_fwd_req & p, int32_t hidden_type) {
    (void) hidden_type; // hidden is already bytes by the time it reaches here
    const uint64_t total = 4 + 4
        + (uint64_t) p.pos.size() * 4
        + 4
        + (uint64_t) p.seq_tokens.size() * 4
        + (uint64_t) p.hidden.size();
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ encode size %llu exceeds max payload",
             (unsigned long long) total);
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.n_tokens);
    wr_u32(w, p.n_pos_per_embd);
    for (int32_t v : p.pos)        { wr_i32(w, v); }
    wr_u32(w, (uint32_t) p.seq_tokens.size());
    for (int32_t v : p.seq_tokens) { wr_i32(w, v); }
    if (!p.hidden.empty()) {
        std::memcpy(w, p.hidden.data(), p.hidden.size());
    }
    return out;
}

pipe_fwd_req pipe_decode_fwd_req(const uint8_t * buf, size_t len, int32_t n_embd, int32_t hidden_type) {
    const uint32_t elt = pipe_hidden_elt_size(hidden_type);
    if (len < 12) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;

    pipe_fwd_req r;
    r.n_tokens       = rd_u32(p);
    r.n_pos_per_embd = rd_u32(p);
    if (r.n_pos_per_embd == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ n_pos_per_embd is 0");
    }

    const uint64_t n_pos = (uint64_t) r.n_tokens * r.n_pos_per_embd;
    if ((uint64_t) (end - p) < n_pos * 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ pos array truncated");
    }
    r.pos.reserve((size_t) n_pos);
    for (uint64_t i = 0; i < n_pos; ++i) { r.pos.push_back(rd_i32(p)); }

    if (end - p < 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ missing n_seqs");
    }
    const uint32_t n_seqs = rd_u32(p);
    if ((uint64_t) (end - p) < (uint64_t) n_seqs * 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ seq_tokens array truncated");
    }
    int64_t sum = 0;
    r.seq_tokens.reserve(n_seqs);
    for (uint32_t i = 0; i < n_seqs; ++i) {
        const int32_t v = rd_i32(p);
        if (v < 0) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_REQ seq_tokens[%u] = %d < 0", i, v);
        }
        sum += v;
        r.seq_tokens.push_back(v);
    }
    if (n_seqs > 0 && sum != (int64_t) r.n_tokens) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: FWD_REQ seq_tokens sum %lld != n_tokens %u",
             (long long) sum, r.n_tokens);
    }

    const uint64_t n_hidden = (uint64_t) n_embd * r.n_tokens * elt;
    if ((uint64_t) (end - p) != n_hidden) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: FWD_REQ hidden bytes %lld, want %lld (n_embd=%d, n_tokens=%u, elt=%u)",
             (long long) (end - p), (long long) n_hidden, n_embd, r.n_tokens, elt);
    }
    r.hidden.assign(p, end);
    return r;
}

// ---------------------------------------------------------------------------
// FWD_RESP
//
//   u32  n_tokens
//   u8[] hidden, n_embd * n_tokens * elt_size

std::vector<uint8_t> pipe_encode_fwd_resp(const pipe_fwd_resp & p) {
    const uint64_t total = 4 + (uint64_t) p.hidden.size();
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_RESP encode size %llu exceeds max payload",
             (unsigned long long) total);
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.n_tokens);
    if (!p.hidden.empty()) {
        std::memcpy(w, p.hidden.data(), p.hidden.size());
    }
    return out;
}

pipe_fwd_resp pipe_decode_fwd_resp(const uint8_t * buf, size_t len, int32_t n_embd, int32_t hidden_type) {
    const uint32_t elt = pipe_hidden_elt_size(hidden_type);
    if (len < 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: FWD_RESP payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    pipe_fwd_resp r;
    r.n_tokens = rd_u32(p);
    const uint64_t n_hidden = (uint64_t) n_embd * r.n_tokens * elt;
    if ((uint64_t) (end - p) != n_hidden) {
        fail(PIPE_ERR_BAD_FRAME,
             "pipe: FWD_RESP hidden bytes %lld, want %lld",
             (long long) (end - p), (long long) n_hidden);
    }
    r.hidden.assign(p, end);
    return r;
}

// ---------------------------------------------------------------------------
// TOKEN
//
//   u32  n_tokens
//   i32  token_ids[n_tokens]

std::vector<uint8_t> pipe_encode_token(const pipe_token & p) {
    const uint64_t total = 4 + (uint64_t) p.token_ids.size() * 4;
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: TOKEN encode size %llu exceeds max payload",
             (unsigned long long) total);
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, (uint32_t) p.token_ids.size());
    for (int32_t v : p.token_ids) { wr_i32(w, v); }
    return out;
}

pipe_token pipe_decode_token(const uint8_t * buf, size_t len) {
    if (len < 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: TOKEN payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    pipe_token r;
    const uint32_t n = rd_u32(p);
    if ((uint64_t) (end - p) != (uint64_t) n * 4) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: TOKEN ids bytes %lld, want %lld",
             (long long) (end - p), (long long) n * 4);
    }
    r.token_ids.reserve(n);
    for (uint32_t i = 0; i < n; ++i) { r.token_ids.push_back(rd_i32(p)); }
    return r;
}

// ---------------------------------------------------------------------------
// ERROR
//
//   u32  code
//   u16  msg_len
//   u8[] msg

std::vector<uint8_t> pipe_encode_error(const pipe_error & p) {
    if (p.msg.size() > 0xffff) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: ERROR msg %zu bytes exceeds u16", p.msg.size());
    }
    std::vector<uint8_t> out(4 + 2 + p.msg.size());
    uint8_t * w = out.data();
    wr_u32(w, p.code);
    // u16 msg_len, little-endian
    w[0] = (uint8_t) (p.msg.size() & 0xff);
    w[1] = (uint8_t) ((p.msg.size() >> 8) & 0xff);
    w += 2;
    if (!p.msg.empty()) {
        std::memcpy(w, p.msg.data(), p.msg.size());
    }
    return out;
}

pipe_error pipe_decode_error(const uint8_t * buf, size_t len) {
    if (len < 6) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: ERROR payload %zu bytes too small", len);
    }
    const uint8_t * p   = buf;
    const uint8_t * end = buf + len;
    pipe_error r;
    r.code = rd_u32(p);
    const uint32_t msg_len = (uint32_t) p[0] | ((uint32_t) p[1] << 8);
    p += 2;
    if ((uint64_t) (end - p) != msg_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: ERROR msg bytes %lld, want %u",
             (long long) (end - p), msg_len);
    }
    r.msg.assign((const char *) p, msg_len);
    return r;
}

// ---------------------------------------------------------------------------
// dense-segment payloads

static void validate_segment_fwd_shape(uint32_t n_tokens, uint32_t n_pos_per_token,
                                       uint32_t n_seqs, size_t n_positions,
                                       size_t n_seq_token_counts, size_t n_activations,
                                       int32_t n_embd) {
    if (n_embd <= 0 || n_tokens == 0 || n_pos_per_token == 0 || n_seqs == 0 ||
        n_seqs > n_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward shape");
    }
    const uint64_t want_positions = (uint64_t) n_tokens * n_pos_per_token;
    const uint64_t want_activations = (uint64_t) n_tokens * (uint32_t) n_embd;
    if (want_positions != n_positions || n_seq_token_counts != n_seqs ||
        want_activations != n_activations) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward dimensions do not match payload");
    }
}

static void validate_segment_seq_token_counts(const std::vector<uint32_t> & counts,
                                              uint32_t n_tokens) {
    uint64_t sum = 0;
    for (uint32_t count : counts) {
        if (count == 0) {
            fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward has an empty sequence");
        }
        sum += count;
    }
    if (sum != n_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward sequence tokens do not sum to n_tokens");
    }
}

static bool segment_terminal_kind_valid(uint32_t kind) {
    return kind == PIPE_SEGMENT_TERMINAL_LOGITS || kind == PIPE_SEGMENT_TERMINAL_HIDDEN;
}

// Interior taps must be strictly ascending (hence unique) and, where the band is known,
// inside it. Ascending order is the wire contract: the response concatenates one
// [n_tokens, tap_width] block per tap in this order and carries no per-block layer id,
// so both peers must derive the same mapping from the negotiated list alone.
// The HELLO ACK does not carry a band, and passes the widest range.
static bool segment_tap_layers_valid(const std::vector<uint32_t> & taps,
                                     int32_t layer_first, int32_t layer_last) {
    for (size_t i = 0; i < taps.size(); ++i) {
        if (i > 0 && taps[i] <= taps[i - 1]) {
            return false;
        }
        if ((int64_t) taps[i] < (int64_t) layer_first || (int64_t) taps[i] > (int64_t) layer_last) {
            return false;
        }
    }
    return true;
}

std::vector<uint8_t> pipe_encode_segment_hello(const pipe_segment_hello & p) {
    if (p.version != PIPE_SEGMENT_HELLO_VERSION || p.layer_first < 0 ||
        p.layer_last < p.layer_first || p.model_identity_sha256.empty() ||
        p.n_embd <= 0 || p.n_vocab == 0 || p.wire_precision != PIPE_SEGMENT_WIRE_F32 ||
        !segment_terminal_kind_valid(p.terminal_kind) ||
        !segment_tap_layers_valid(p.tap_layers, p.layer_first, p.layer_last)) {
        fail(PIPE_ERR_HELLO, "pipe: invalid segment HELLO");
    }
    if (p.model_identity_sha256.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO identity is too long");
    }
    if (p.tap_layers.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO tap list is too long");
    }
    if (p.nextn_need > 1) {
        fail(PIPE_ERR_HELLO, "pipe: invalid segment HELLO");
    }
    // 52 -> 56: the tap count. The tap ids follow it, and nextn_need follows those.
    // 56 -> 60: nextn_need.
    const uint64_t total = 60ull + p.model_identity_sha256.size() + (uint64_t) p.tap_layers.size() * 4ull;
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO exceeds max payload");
    }

    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.version);
    wr_u32(w, p.segment_id);
    wr_i32(w, p.layer_first);
    wr_i32(w, p.layer_last);
    wr_u32(w, (uint32_t) p.model_identity_sha256.size());
    std::memcpy(w, p.model_identity_sha256.data(), p.model_identity_sha256.size());
    w += p.model_identity_sha256.size();
    wr_i32(w, p.n_embd);
    wr_u32(w, p.n_vocab);
    wr_u32(w, p.wire_precision);
    wr_u64(w, p.capabilities);
    wr_u64(w, p.cache_epoch);
    wr_u32(w, p.terminal_kind);
    wr_u32(w, (uint32_t) p.tap_layers.size());
    for (const uint32_t lid : p.tap_layers) {
        wr_u32(w, lid);
    }
    wr_u32(w, p.nextn_need);
    return out;
}

pipe_segment_hello pipe_decode_segment_hello(const uint8_t * buf, size_t len) {
    if (len < 60) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO payload is too small");
    }
    const uint8_t * p = buf;
    const uint8_t * end = buf + len;
    pipe_segment_hello r;
    r.version = rd_u32(p);
    r.segment_id = rd_u32(p);
    r.layer_first = rd_i32(p);
    r.layer_last = rd_i32(p);
    const uint32_t identity_len = rd_u32(p);
    // The tap list makes the tail variable-length, so this can only be a lower bound
    // (40 = the post-identity fixed fields, including the tap count and nextn_need). The
    // exact length is settled once the count is known, below.
    if ((uint64_t) (end - p) < (uint64_t) identity_len + 40ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO identity bytes do not match payload");
    }
    r.model_identity_sha256.assign((const char *) p, identity_len);
    p += identity_len;
    r.n_embd = rd_i32(p);
    r.n_vocab = rd_u32(p);
    r.wire_precision = rd_u32(p);
    r.capabilities = rd_u64(p);
    r.cache_epoch = rd_u64(p);
    r.terminal_kind = rd_u32(p);
    const uint32_t n_taps = rd_u32(p);
    // taps, then the fixed nextn_need trailer
    if ((uint64_t) (end - p) != (uint64_t) n_taps * 4ull + 4ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO tap bytes do not match payload");
    }
    r.tap_layers.reserve(n_taps);
    for (uint32_t i = 0; i < n_taps; ++i) {
        r.tap_layers.push_back(rd_u32(p));
    }
    r.nextn_need = rd_u32(p);
    if (r.version != PIPE_SEGMENT_HELLO_VERSION || r.layer_first < 0 ||
        r.layer_last < r.layer_first || r.model_identity_sha256.empty() ||
        r.n_embd <= 0 || r.n_vocab == 0 || r.wire_precision != PIPE_SEGMENT_WIRE_F32 ||
        !segment_terminal_kind_valid(r.terminal_kind) || r.nextn_need > 1 ||
        !segment_tap_layers_valid(r.tap_layers, r.layer_first, r.layer_last)) {
        fail(PIPE_ERR_HELLO, "pipe: invalid segment HELLO");
    }
    return r;
}

std::vector<uint8_t> pipe_encode_segment_hello_ack(const pipe_segment_hello_ack & p) {
    if (p.version != PIPE_SEGMENT_HELLO_VERSION ||
        (p.accepted && (p.n_vocab == 0 || !p.reason.empty())) || (!p.accepted && p.reason.empty()) ||
        (p.accepted && (!segment_terminal_kind_valid(p.terminal_kind) || p.terminal_width == 0)) ||
        // A tap list is only meaningful with a width to slice it by; requiring the pair
        // keeps a width/kind disagreement from reaching the decode path, the same way
        // terminal_width does for the terminal payload.
        (p.accepted && !p.tap_layers.empty() && p.tap_width == 0) ||
        !segment_tap_layers_valid(p.tap_layers, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max()) ||
        p.reason.size() > std::numeric_limits<uint32_t>::max() ||
        p.tap_layers.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_HELLO, "pipe: invalid segment HELLO acknowledgement");
    }
    // 28 -> 36: tap_width and the tap count. 36 -> 40: nextn_width.
    const uint64_t total = 40ull + (uint64_t) p.tap_layers.size() * 4ull + p.reason.size();
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO acknowledgement exceeds max payload");
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.version);
    wr_u32(w, p.accepted ? 1u : 0u);
    wr_u32(w, p.n_vocab);
    wr_u32(w, p.rs_snapshots);
    wr_u32(w, p.terminal_kind);
    wr_u32(w, p.terminal_width);
    wr_u32(w, p.tap_width);
    wr_u32(w, p.nextn_width);
    wr_u32(w, (uint32_t) p.tap_layers.size());
    for (const uint32_t lid : p.tap_layers) {
        wr_u32(w, lid);
    }
    wr_u32(w, (uint32_t) p.reason.size());
    std::memcpy(w, p.reason.data(), p.reason.size());
    return out;
}

pipe_segment_hello_ack pipe_decode_segment_hello_ack(const uint8_t * buf, size_t len) {
    if (len < 40) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO acknowledgement is too small");
    }
    const uint8_t * p = buf;
    const uint8_t * end = buf + len;
    pipe_segment_hello_ack r;
    r.version = rd_u32(p);
    const uint32_t accepted = rd_u32(p);
    r.n_vocab = rd_u32(p);
    r.rs_snapshots = rd_u32(p);
    r.terminal_kind = rd_u32(p);
    r.terminal_width = rd_u32(p);
    r.tap_width = rd_u32(p);
    r.nextn_width = rd_u32(p);
    const uint32_t n_taps = rd_u32(p);
    // Two variable-length tails now (taps, then reason), so bound the first before
    // reading it and settle the exact length on the second.
    if ((uint64_t) (end - p) < (uint64_t) n_taps * 4ull + 4ull) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment HELLO acknowledgement tap bytes do not match payload");
    }
    r.tap_layers.reserve(n_taps);
    for (uint32_t i = 0; i < n_taps; ++i) {
        r.tap_layers.push_back(rd_u32(p));
    }
    const uint32_t reason_len = rd_u32(p);
    if ((accepted != 0 && accepted != 1) || (uint64_t) (end - p) != reason_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment HELLO acknowledgement payload");
    }
    r.accepted = accepted != 0;
    r.reason.assign((const char *) p, reason_len);
    if (r.version != PIPE_SEGMENT_HELLO_VERSION ||
        (r.accepted && (r.n_vocab == 0 || !r.reason.empty())) || (!r.accepted && r.reason.empty()) ||
        (r.accepted && (!segment_terminal_kind_valid(r.terminal_kind) || r.terminal_width == 0)) ||
        (r.accepted && !r.tap_layers.empty() && r.tap_width == 0) ||
        !segment_tap_layers_valid(r.tap_layers, std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::max())) {
        fail(PIPE_ERR_HELLO, "pipe: invalid segment HELLO acknowledgement");
    }
    return r;
}

std::vector<uint8_t> pipe_encode_segment_fwd_req(const pipe_segment_fwd_req & p, int32_t n_embd) {
    validate_segment_fwd_shape(p.n_tokens, p.n_pos_per_token, p.n_seqs,
                               p.positions.size(), p.seq_token_counts.size(), p.activations.size(), n_embd);
    if (p.version != PIPE_SEGMENT_FWD_VERSION || p.seq_id == 0) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward request version or sequence");
    }
    validate_segment_seq_token_counts(p.seq_token_counts, p.n_tokens);
    const uint64_t total = 32ull + (uint64_t) p.positions.size() * 4ull +
                           (uint64_t) p.seq_token_counts.size() * 4ull +
                           (uint64_t) p.activations.size() * 4ull;
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward request exceeds max payload");
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.version);
    wr_u64(w, p.session_id);
    wr_u64(w, p.seq_id);
    wr_u32(w, p.n_tokens);
    wr_u32(w, p.n_pos_per_token);
    wr_u32(w, p.n_seqs);
    for (int32_t pos : p.positions) {
        wr_i32(w, pos);
    }
    for (uint32_t count : p.seq_token_counts) {
        wr_u32(w, count);
    }
    wr_f32_bulk(w, p.activations.data(), p.activations.size());
    return out;
}

pipe_segment_fwd_req pipe_decode_segment_fwd_req(const uint8_t * buf, size_t len, int32_t n_embd) {
    if (len < 32) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward request is too small");
    }
    const uint8_t * p = buf;
    pipe_segment_fwd_req r;
    r.version = rd_u32(p);
    r.session_id = rd_u64(p);
    r.seq_id = rd_u64(p);
    r.n_tokens = rd_u32(p);
    r.n_pos_per_token = rd_u32(p);
    r.n_seqs = rd_u32(p);
    if (r.version != PIPE_SEGMENT_FWD_VERSION || r.seq_id == 0 || n_embd <= 0 ||
        r.n_tokens == 0 || r.n_pos_per_token == 0 || r.n_seqs == 0 || r.n_seqs > r.n_tokens) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward request header");
    }
    const uint64_t n_positions = (uint64_t) r.n_tokens * r.n_pos_per_token;
    const uint64_t n_activations = (uint64_t) r.n_tokens * (uint32_t) n_embd;
    const uint64_t want = 32ull + n_positions * 4ull + (uint64_t) r.n_seqs * 4ull + n_activations * 4ull;
    if (want != len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward request dimensions do not match payload");
    }
    r.positions.reserve((size_t) n_positions);
    for (uint64_t i = 0; i < n_positions; ++i) {
        r.positions.push_back(rd_i32(p));
    }
    r.seq_token_counts.reserve(r.n_seqs);
    for (uint32_t i = 0; i < r.n_seqs; ++i) {
        r.seq_token_counts.push_back(rd_u32(p));
    }
    validate_segment_seq_token_counts(r.seq_token_counts, r.n_tokens);
    r.activations.resize((size_t) n_activations);
    rd_f32_bulk(p, r.activations.data(), r.activations.size());
    return r;
}

std::vector<uint8_t> pipe_encode_segment_fwd_resp(const pipe_segment_fwd_resp & p) {
    // NEXTN DEDUP: when nextn_aliased is set the nextn run is omitted from the payload
    // and the head rebuilds it from `activations`, so the two must be the same shape and
    // the caller must have cleared `nextn` -- a non-empty vector here means the producer
    // set the flag without dropping the copy, which would encode a length the decoder
    // cannot reproduce.
    if (p.nextn_aliased > 1 ||
        (p.nextn_aliased != 0 &&
         (p.nextn_width == 0 || p.nextn_width != p.output_width || !p.nextn.empty()))) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward response nextn aliasing");
    }
    if (p.version != PIPE_SEGMENT_FWD_VERSION || p.seq_id == 0 || p.n_tokens == 0 ||
        p.output_width == 0 ||
        p.activations.size() != (uint64_t) p.n_tokens * p.output_width ||
        (p.nextn_aliased == 0 && p.nextn.size() != (uint64_t) p.n_tokens * p.nextn_width) ||
        // one [n_tokens, tap_width] block per negotiated tap, concatenated
        p.taps.size() != (uint64_t) p.n_tokens * p.tap_width * p.n_taps ||
        (p.n_taps != 0 && p.tap_width == 0)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward response");
    }
    // 32 -> 40: tap_width and the tap count. 40 -> 44: nextn_aliased.
    const uint64_t total = 44ull + ((uint64_t) p.activations.size() + p.nextn.size() + p.taps.size()) * 4ull;
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward response exceeds max payload");
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.version);
    wr_u64(w, p.session_id);
    wr_u64(w, p.seq_id);
    wr_u32(w, p.n_tokens);
    wr_u32(w, p.output_width);
    wr_u32(w, p.nextn_width);
    wr_u32(w, p.tap_width);
    wr_u32(w, p.n_taps);
    wr_u32(w, p.nextn_aliased);
    wr_f32_bulk(w, p.activations.data(), p.activations.size());
    wr_f32_bulk(w, p.nextn.data(), p.nextn.size());
    wr_f32_bulk(w, p.taps.data(), p.taps.size());
    return out;
}

pipe_segment_fwd_resp pipe_decode_segment_fwd_resp(
        const uint8_t * buf, size_t len, int32_t output_width, int32_t nextn_width,
        int32_t tap_width, int32_t n_taps) {
    if (len < 44) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward response is too small");
    }
    const uint8_t * p = buf;
    pipe_segment_fwd_resp r;
    r.version = rd_u32(p);
    r.session_id = rd_u64(p);
    r.seq_id = rd_u64(p);
    r.n_tokens = rd_u32(p);
    r.output_width = rd_u32(p);
    r.nextn_width = rd_u32(p);
    r.tap_width = rd_u32(p);
    r.n_taps = rd_u32(p);
    r.nextn_aliased = rd_u32(p);
    // The tap width and count are what the head negotiated at HELLO for THIS hop. A
    // segment that quietly stopped extracting would otherwise leave the head reading a
    // stale buffer, which changes no verified output and so cannot be caught later.
    // nextn_width is now negotiated the same way, so a tail that ignored the head's
    // nextn_need and appended the sideband anyway fails here rather than desynchronising
    // the stream.
    if (r.version != PIPE_SEGMENT_FWD_VERSION || r.seq_id == 0 || output_width <= 0 || nextn_width < 0 ||
        tap_width < 0 || n_taps < 0 ||
        r.n_tokens == 0 || r.output_width != (uint32_t) output_width ||
        r.nextn_width != (uint32_t) nextn_width ||
        r.tap_width != (uint32_t) tap_width || r.n_taps != (uint32_t) n_taps) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward response header");
    }
    // Aliasing is decided per response by the tail, so it is not negotiated -- but it is
    // only representable when the two runs have the same shape, and claiming it with no
    // negotiated sideband would leave the head rebuilding a buffer nobody asked for.
    if (r.nextn_aliased > 1 ||
        (r.nextn_aliased != 0 && (r.nextn_width == 0 || r.nextn_width != r.output_width))) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment forward response nextn aliasing");
    }
    const uint64_t n_activations = (uint64_t) r.n_tokens * r.output_width;
    // aliased => the run is not on the wire at all; the client rebuilds it
    const uint64_t n_nextn = r.nextn_aliased != 0 ? 0ull : (uint64_t) r.n_tokens * r.nextn_width;
    const uint64_t n_tap_floats = (uint64_t) r.n_tokens * r.tap_width * r.n_taps;
    if (44ull + (n_activations + n_nextn + n_tap_floats) * 4ull != len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment forward response dimensions do not match payload");
    }
    r.activations.resize((size_t) n_activations);
    rd_f32_bulk(p, r.activations.data(), r.activations.size());
    r.nextn.resize((size_t) n_nextn);
    rd_f32_bulk(p, r.nextn.data(), r.nextn.size());
    r.taps.resize((size_t) n_tap_floats);
    rd_f32_bulk(p, r.taps.data(), r.taps.size());
    return r;
}

static void validate_segment_ctrl(uint32_t version, uint32_t control, uint32_t n_past,
                                  const std::string & prompt_identity_sha256) {
    if (version != PIPE_SEGMENT_CTRL_VERSION ||
        (control != PIPE_SEGMENT_CTRL_RESET && control != PIPE_SEGMENT_CTRL_KV_TRIM &&
         control != PIPE_SEGMENT_CTRL_PROMPT_REUSE)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment control version or type");
    }
    if ((control == PIPE_SEGMENT_CTRL_RESET && (n_past != 0 || !prompt_identity_sha256.empty())) ||
        (control == PIPE_SEGMENT_CTRL_KV_TRIM && !prompt_identity_sha256.empty()) ||
        (control == PIPE_SEGMENT_CTRL_PROMPT_REUSE && prompt_identity_sha256.empty())) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment control payload");
    }
}

std::vector<uint8_t> pipe_encode_segment_ctrl(const pipe_segment_ctrl & p) {
    validate_segment_ctrl(p.version, p.control, p.n_past, p.prompt_identity_sha256);
    if (p.prompt_identity_sha256.size() > std::numeric_limits<uint32_t>::max()) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment control prompt identity is too long");
    }
    const uint64_t total = 32ull + p.prompt_identity_sha256.size();
    if (total > PIPE_MAX_PAYLOAD) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment control exceeds max payload");
    }
    std::vector<uint8_t> out((size_t) total);
    uint8_t * w = out.data();
    wr_u32(w, p.version);
    wr_u32(w, p.control);
    wr_u64(w, p.session_id);
    wr_u64(w, p.cache_epoch);
    wr_u32(w, p.n_past);
    wr_u32(w, (uint32_t) p.prompt_identity_sha256.size());
    std::memcpy(w, p.prompt_identity_sha256.data(), p.prompt_identity_sha256.size());
    return out;
}

pipe_segment_ctrl pipe_decode_segment_ctrl(const uint8_t * buf, size_t len) {
    if (len < 32) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment control is too small");
    }
    const uint8_t * p = buf;
    const uint8_t * end = buf + len;
    pipe_segment_ctrl r;
    r.version = rd_u32(p);
    r.control = rd_u32(p);
    r.session_id = rd_u64(p);
    r.cache_epoch = rd_u64(p);
    r.n_past = rd_u32(p);
    const uint32_t identity_len = rd_u32(p);
    if ((uint64_t) (end - p) != identity_len) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment control identity bytes do not match payload");
    }
    r.prompt_identity_sha256.assign((const char *) p, identity_len);
    validate_segment_ctrl(r.version, r.control, r.n_past, r.prompt_identity_sha256);
    return r;
}

std::vector<uint8_t> pipe_encode_segment_ctrl_ack(const pipe_segment_ctrl_ack & p) {
    if (p.version != PIPE_SEGMENT_CTRL_ACK_VERSION ||
        (p.control != PIPE_SEGMENT_CTRL_RESET && p.control != PIPE_SEGMENT_CTRL_KV_TRIM &&
         p.control != PIPE_SEGMENT_CTRL_PROMPT_REUSE) ||
        (p.status != PIPE_SEGMENT_CTRL_APPLIED && p.status != PIPE_SEGMENT_CTRL_MISS)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment control acknowledgement");
    }
    std::vector<uint8_t> out(32);
    uint8_t * w = out.data();
    wr_u32(w, p.version);
    wr_u32(w, p.control);
    wr_u64(w, p.session_id);
    wr_u64(w, p.cache_epoch);
    wr_u32(w, p.status);
    wr_u32(w, p.n_past);
    return out;
}

pipe_segment_ctrl_ack pipe_decode_segment_ctrl_ack(const uint8_t * buf, size_t len) {
    if (len != 32) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: segment control acknowledgement has the wrong size");
    }
    const uint8_t * p = buf;
    pipe_segment_ctrl_ack r;
    r.version = rd_u32(p);
    r.control = rd_u32(p);
    r.session_id = rd_u64(p);
    r.cache_epoch = rd_u64(p);
    r.status = rd_u32(p);
    r.n_past = rd_u32(p);
    if (r.version != PIPE_SEGMENT_CTRL_ACK_VERSION ||
        (r.control != PIPE_SEGMENT_CTRL_RESET && r.control != PIPE_SEGMENT_CTRL_KV_TRIM &&
         r.control != PIPE_SEGMENT_CTRL_PROMPT_REUSE) ||
        (r.status != PIPE_SEGMENT_CTRL_APPLIED && r.status != PIPE_SEGMENT_CTRL_MISS)) {
        fail(PIPE_ERR_BAD_FRAME, "pipe: invalid segment control acknowledgement");
    }
    return r;
}

// ---------------------------------------------------------------------------
// HELLO validation

void pipe_validate_hello(const pipe_hello & peer,
                         int32_t our_n_layer, int32_t our_n_embd, int32_t our_hidden_type,
                         const std::vector<llama_pipeline_stage> & stages) {
    if (peer.n_layer != our_n_layer) {
        fail(PIPE_ERR_HELLO,
             "pipe: HELLO n_layer mismatch: peer=%d ours=%d (stages of different models?)",
             peer.n_layer, our_n_layer);
    }
    if (peer.n_embd != our_n_embd) {
        fail(PIPE_ERR_HELLO,
             "pipe: HELLO n_embd mismatch: peer=%d ours=%d",
             peer.n_embd, our_n_embd);
    }
    if (peer.hidden_type != our_hidden_type) {
        fail(PIPE_ERR_HELLO,
             "pipe: HELLO hidden_type mismatch: peer=%d ours=%d (one negotiated value per pipeline)",
             peer.hidden_type, our_hidden_type);
    }
    // reject an unknown hidden_type before anyone sizes a tensor from it
    pipe_hidden_elt_size(peer.hidden_type);

    // the peer's declared band must be one of the stages we believe in
    bool found = false;
    for (const auto & s : stages) {
        if (s.first == peer.layer_first && s.last == peer.layer_last) {
            found = true;
            break;
        }
    }
    if (!found) {
        fail(PIPE_ERR_HELLO,
             "pipe: HELLO peer band [%d, %d] not in the agreed stage set",
             peer.layer_first, peer.layer_last);
    }

    // the combined stage set must cover [0, n_layer-1] exactly once.
    // llama_pipeline_validate_stages throws std::runtime_error; wrap it as a
    // HELLO error so the caller sends PIPE_ERROR and closes.
    try {
        llama_pipeline_validate_stages(stages, our_n_layer);
    } catch (const std::runtime_error & e) {
        fail(PIPE_ERR_HELLO, "pipe: HELLO stage-set inconsistent: %s", e.what());
    }
}

// ---------------------------------------------------------------------------
// connection-level frame IO

bool pipe_send_frame(pipe_socket_t & sock, pipe_frame_type type, uint64_t seq_id,
                     const uint8_t * payload, size_t payload_len) {
    pipe_wire_dump_payload("out", payload, payload_len);
    std::vector<uint8_t> wire_payload;
    const uint8_t * wire_data = payload;
    size_t wire_len = payload_len;
    uint32_t wire_flags = 0;
    uint64_t compress_ns = 0;
    pipe_wire_compress_mode actual_mode = PIPE_WIRE_COMPRESS_OFF;
    static const pipe_wire_compress_mode wire_compress = pipe_wire_compress_enabled();
    if (wire_compress != PIPE_WIRE_COMPRESS_OFF && !sock.peer_is_loopback() &&
        payload_len >= PIPE_WIRE_COMPRESS_MIN_SIZE &&
        payload_len <= std::numeric_limits<uint32_t>::max() &&
        pipe_try_compress(payload, payload_len, wire_compress, actual_mode,
                          wire_payload, compress_ns)) {
        wire_data = wire_payload.data();
        wire_len = wire_payload.size();
        wire_flags = PIPE_FRAME_FLAG_COMPRESSED;
        if (actual_mode != PIPE_WIRE_COMPRESS_RAW_LZ4) {
            wire_flags |= (uint32_t) actual_mode << PIPE_FRAME_FLAG_COMPRESS_MODE_SHIFT;
        }
        pipe_wire_record(sock, actual_mode, payload_len, wire_len, compress_ns, false);
    }

    pipe_frame_header h;
    h.magic   = PIPE_MAGIC;
    h.version = PIPE_VERSION;
    h.type    = (uint32_t) type;
    h.flags   = wire_flags;
    h.seq_id  = seq_id;
    h.length  = (uint64_t) wire_len;

    uint8_t hdr[PIPE_HEADER_SIZE];
    pipe_encode_header(hdr, h);

    // WP_SEND_COALESCE: put the header and the payload on the wire with a
    // single gathered write instead of two sends. See the mode table below.
    //
    // Why this is not cosmetic. Every pipeline socket has TCP_NODELAY set
    // (pipe-transport.cpp set_no_delay, applied on connect AND on accept), so
    // the send of the 32-byte header is pushed out on its own as a standalone
    // TCP segment ahead of the payload. The peer sitting in
    // pipe_recv_frame -> recv_data(hdr, 32) is woken by that segment, decodes
    // the header, and then blocks AGAIN in recv_data for the body -- a second
    // kernel wakeup that only exists because the header travelled alone. On a
    // decode-layer round trip that happens four times (spine->worker request
    // header, worker->spine response header, on each of the two legs), and all
    // four sit inside the requester's measured wait while landing outside the
    // responder's own after-recv-to-result-ready service clock. That is exactly
    // the shape of an unattributed requester/responder timing gap.
    //
    // That reasoning is sound about the WIRE and was WRONG about loopback --
    // the mode table below records what the A/B actually said.
    //
    // WP_SEND_COALESCE is a MODE, not a flag, because the measurement came back
    // split (2026-08-29):
    //   0  off              -- two sends, the long-standing behaviour (DEFAULT)
    //   1  all sockets      -- what the original flag did
    //   2  non-loopback only-- gathered write on wire legs, two sends on 127.x
    // Any other value parses as 0. Legacy "=1" therefore keeps its old meaning
    // exactly, so an existing A/B script does not silently change behaviour.
    //
    // WHY A MODE. Turning this on GLOBALLY measured as a LOSS on the spine's
    // loopback leg: 0.79 -> 0.95 ms/req. That is a real result and it is not
    // evidence against coalescing on the wire -- loopback and 1 GbE are
    // different machines to optimise for. On loopback there is no wire, no
    // segmentation, and no per-packet cost worth saving: a send() is a memcpy
    // into the peer's receive queue plus a wakeup, and the peer's blocked
    // recv_data(hdr, 32) is very often ALREADY RUNNABLE on another core by the
    // time the payload send starts. The two-send shape hands the receiver its
    // 32 bytes early, so header decode overlaps the payload copy; the gathered
    // shape serialises them and hands over one larger buffer at the end, and
    // pays sendmsg's iovec setup on top of it. Coalescing converts a pipelined
    // pair into one bigger critical section -- on loopback there was never a
    // packet to save, so only the serialisation is left, and it shows up as a
    // loss.
    //
    // On a real 1 GbE leg the trade reverses: the lone 32-byte header becomes a
    // genuine standalone Ethernet frame with its own ~1.2 us serialisation plus
    // interrupt/NAPI wakeup at the far end, and the receiver cannot start on
    // the payload until a SECOND wakeup arrives. That is the cost the gathered
    // write removes, and it is per frame per direction. Mode 2 keeps the
    // measured loopback loss avoidable while letting the LAN legs take it.
    //
    // Bit-exactness (unchanged from the original note): the byte STREAM is
    // identical in every mode -- same header bytes, same payload bytes, same
    // order. Only the segmentation the kernel chooses differs. The receive side
    // is untouched and cannot tell the difference, so no decoded value anywhere
    // can differ. NOTE: pipe_send_frame is linked by the worker too, so both
    // the spine and the workers must be rebuilt for the response direction to
    // benefit.
    static const int coalesce_mode = [] {
        const char * value = std::getenv("WP_SEND_COALESCE");
        if (value == nullptr) {
            return 0;
        }
        if (value[0] == '1' && value[1] == '\0') {
            return 1;
        }
        if (value[0] == '2' && value[1] == '\0') {
            return 2;
        }
        return 0;
    }();

    // peer_is_loopback() is a bool read off the socket, stamped once at
    // connect/accept -- no syscall, no lookup, per frame.
    bool sent = false;
    if (coalesce_mode == 1 || (coalesce_mode == 2 && !sock.peer_is_loopback())) {
        sent = sock.send_data2(hdr, PIPE_HEADER_SIZE, wire_data, wire_len);
    } else {
        sent = sock.send_data(hdr, PIPE_HEADER_SIZE) &&
               (wire_len == 0 || sock.send_data(wire_data, wire_len));
    }
    if (!sent) {
        pipe_wire_dump_socket(sock);
    }
    return sent;
}

bool pipe_recv_frame(pipe_socket_t & sock, pipe_frame_type & type, uint64_t & seq_id,
                     std::vector<uint8_t> & payload, uint64_t * hdr_done_ns) {
    uint8_t hdr[PIPE_HEADER_SIZE];
    if (!sock.recv_data(hdr, PIPE_HEADER_SIZE)) {
        return false;
    }
    // Stamped here and nowhere else: after the header bytes are in hand, before
    // decode and before the body recv. See the note on the declaration.
    if (hdr_done_ns != nullptr) {
        *hdr_done_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    // throws pipe_protocol_error on bad magic/version/oversized length, before
    // any allocation is made from the untrusted length field
    const pipe_frame_header h = pipe_decode_header(hdr);

    if ((h.flags & PIPE_FRAME_FLAG_COMPRESSED) != 0) {
        std::vector<uint8_t> wire_payload((size_t) h.length);
        if (!sock.recv_data(wire_payload.data(), wire_payload.size())) {
            pipe_wire_dump_socket(sock);
            return false;
        }
        const auto start = std::chrono::steady_clock::now();
        const uint32_t mode_bits =
            (h.flags & PIPE_FRAME_FLAG_COMPRESS_MODE_MASK) >> PIPE_FRAME_FLAG_COMPRESS_MODE_SHIFT;
        const pipe_wire_compress_mode mode = mode_bits == 0
            ? PIPE_WIRE_COMPRESS_RAW_LZ4
            : (pipe_wire_compress_mode) mode_bits;
        pipe_wire_decompress_payload(wire_payload.data(), wire_payload.size(), mode, payload);
        const uint64_t decompress_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - start).count();
        pipe_wire_record(sock, mode, wire_payload.size(), payload.size(), decompress_ns, true);
    } else {
        payload.resize((size_t) h.length);
        if (h.length > 0 && !sock.recv_data(payload.data(), (size_t) h.length)) {
            pipe_wire_dump_socket(sock);
            return false;
        }
    }
    pipe_wire_dump_payload("in", payload.data(), payload.size());
    type   = (pipe_frame_type) h.type;
    seq_id = h.seq_id;
    return true;
}

bool pipe_send_error(pipe_socket_t & sock, uint64_t seq_id, pipe_error_code code,
                     const std::string & msg) {
    pipe_error e;
    e.code = (uint32_t) code;
    e.msg  = msg;
    std::vector<uint8_t> payload;
    try {
        payload = pipe_encode_error(e);
    } catch (const pipe_protocol_error &) {
        return false;
    }
    return pipe_send_frame(sock, PIPE_ERROR, seq_id, payload.data(), payload.size());
}
