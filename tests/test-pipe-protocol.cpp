// Unit tests for the Phase 2 pipeline protocol framing (src/pipeline/pipe-protocol.*).
//
// No model or inference: buffer encode/decode round-trips, malformed-frame
// rejection, the HELLO mismatch matrix, and a closed-peer loopback send.
// Endianness is exercised by decoding hand-built little-endian byte strings.
//
// Standalone build (pipe-protocol.cpp calls ggml_fp32_to_fp16_row /
// ggml_fp16_to_fp32_row for the WP_EXPERT_PARTIAL_DTYPE=f16 path, so this needs
// libggml on the link line too -- point -L/-lggml at your build directory):
//   g++ -std=c++17 -I include -I ggml/include -I src -I src/pipeline
//       tests/test-pipe-protocol.cpp src/pipeline/pipe-protocol.cpp
//       src/pipeline/pipe-transport.cpp src/llama-pipeline.cpp -lggml -o /tmp/t

#include "pipe-protocol.h"
#include "pipe-channel.h"
#include "pipe-transport.h"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef _WIN32
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <signal.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

static int g_failed = 0;

static_assert(PIPE_HELLO == 1 && PIPE_FWD_REQ == 2 && PIPE_FWD_RESP == 3 &&
              PIPE_TOKEN == 4 && PIPE_ERROR == 5 && PIPE_PING == 6 &&
              PIPE_PONG == 7, "stage frame values changed");
static_assert(PIPE_ERR_GENERIC == 0 && PIPE_ERR_HELLO == 1 &&
              PIPE_ERR_BAD_FRAME == 2 && PIPE_ERR_STALE_SEQ == 3 &&
              PIPE_ERR_DECODE == 4, "stage error values changed");
static_assert(pipe_hello::WIRE_SIZE == 28, "stage HELLO wire size changed");

#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed;                                                         \
        }                                                                       \
    } while (0)

#define CHECK_THROWS_PROTO(expr, want_code)                                     \
    do {                                                                        \
        bool threw = false;                                                     \
        try { expr; }                                                           \
        catch (const pipe_protocol_error & e) {                                 \
            threw = true;                                                       \
            if (e.code != (want_code)) {                                        \
                std::fprintf(stderr,                                            \
                    "FAIL %s:%d: %s threw code %d, want %d\n",                  \
                    __FILE__, __LINE__, #expr, (int) e.code, (int) (want_code)); \
                ++g_failed;                                                     \
            }                                                                   \
        }                                                                       \
        if (!threw) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: expected throw: %s\n",            \
                         __FILE__, __LINE__, #expr);                            \
            ++g_failed;                                                         \
        }                                                                       \
    } while (0)

// little-endian builders for hand-crafted byte strings
static void put_u32(std::vector<uint8_t> & v, uint32_t x) {
    v.push_back((uint8_t) (x >>  0));
    v.push_back((uint8_t) (x >>  8));
    v.push_back((uint8_t) (x >> 16));
    v.push_back((uint8_t) (x >> 24));
}
static void put_i32(std::vector<uint8_t> & v, int32_t x) { put_u32(v, (uint32_t) x); }

// ---------------------------------------------------------------------------
// header round-trip and rejection

static void test_header_roundtrip() {
    pipe_frame_header h;
    h.magic   = PIPE_MAGIC;
    h.version = PIPE_VERSION;
    h.type    = (uint32_t) PIPE_FWD_REQ;
    h.flags   = 0;
    h.seq_id  = 0x0102030405060708ull;
    h.length  = 12345;

    uint8_t buf[PIPE_HEADER_SIZE];
    pipe_encode_header(buf, h);

    // magic is little-endian "LLPP": 0x50 0x50 0x4C 0x4C on the wire
    CHECK(buf[0] == 0x50 && buf[1] == 0x50 && buf[2] == 0x4C && buf[3] == 0x4C);

    pipe_frame_header d = pipe_decode_header(buf);
    CHECK(d.magic   == h.magic);
    CHECK(d.version == h.version);
    CHECK(d.type    == h.type);
    CHECK(d.flags   == h.flags);
    CHECK(d.seq_id  == h.seq_id);
    CHECK(d.length  == h.length);
}

static void test_header_rejects() {
    uint8_t buf[PIPE_HEADER_SIZE];

    // bad magic
    {
        pipe_frame_header h{0xDEADBEEF, PIPE_VERSION, 1, 0, 0, 0};
        pipe_encode_header(buf, h);
        CHECK_THROWS_PROTO(pipe_decode_header(buf), PIPE_ERR_BAD_FRAME);
    }
    // wrong version
    {
        pipe_frame_header h{PIPE_MAGIC, 2, 1, 0, 0, 0};
        pipe_encode_header(buf, h);
        CHECK_THROWS_PROTO(pipe_decode_header(buf), PIPE_ERR_BAD_FRAME);
    }
    // PIPE v12 (nextn wire dedup): the IMMEDIATELY PRECEDING version must be rejected
    // too, not just an ancient one. A v11 tail ships the nextn sideband unconditionally
    // and knows no aliasing flag, so a v12 head that negotiated it away would read those
    // bytes as frame body -- and a v11 head cannot declare need at all, which would
    // silently starve draft-mtp of the sideband it verifies against.
    {
        pipe_frame_header h{PIPE_MAGIC, PIPE_VERSION - 1, 1, 0, 0, 0};
        pipe_encode_header(buf, h);
        CHECK_THROWS_PROTO(pipe_decode_header(buf), PIPE_ERR_BAD_FRAME);
    }
    // oversized length: must be rejected, never honored with an allocation
    {
        pipe_frame_header h{PIPE_MAGIC, PIPE_VERSION, 2, 0, 0, 4ull * 1024 * 1024 * 1024};
        pipe_encode_header(buf, h);
        CHECK_THROWS_PROTO(pipe_decode_header(buf), PIPE_ERR_BAD_FRAME);
    }
    // exactly PIPE_MAX_PAYLOAD is allowed (the boundary is the payload alloc,
    // which the caller controls)
    {
        pipe_frame_header h{PIPE_MAGIC, PIPE_VERSION, 2, 0, 0, PIPE_MAX_PAYLOAD};
        pipe_encode_header(buf, h);
        pipe_frame_header d = pipe_decode_header(buf);
        CHECK(d.length == PIPE_MAX_PAYLOAD);
    }
    // truncated header: only testable via the socket path, but decode of a
    // short logical frame is covered by the payload decoders below
    {
        pipe_frame_header h{PIPE_MAGIC, PIPE_VERSION, 2,
                            PIPE_FRAME_FLAG_COMPRESS_MODE_MASK, 0, 0};
        pipe_encode_header(buf, h);
        CHECK_THROWS_PROTO(pipe_decode_header(buf), PIPE_ERR_BAD_FRAME);
    }
}

static void test_wire_compression_roundtrips() {
    const pipe_wire_compress_mode modes[] = {
        PIPE_WIRE_COMPRESS_RAW_LZ4,
        PIPE_WIRE_COMPRESS_SHUFFLE,
        PIPE_WIRE_COMPRESS_SELECTIVE,
    };
    auto check = [&](const std::vector<uint8_t> & input) {
        for (const pipe_wire_compress_mode mode : modes) {
            std::vector<uint8_t> encoded;
            std::vector<uint8_t> decoded;
            pipe_wire_compress_payload(input.data(), input.size(), mode, encoded);
            if (mode == PIPE_WIRE_COMPRESS_SELECTIVE && input.size() % 4 == 0) {
                const uint32_t compressed_mask =
                    (uint32_t) encoded[8] | ((uint32_t) encoded[9] << 8) |
                    ((uint32_t) encoded[10] << 16) | ((uint32_t) encoded[11] << 24);
                CHECK((compressed_mask & 0x3u) == 0);
            }
            pipe_wire_decompress_payload(encoded.data(), encoded.size(), mode, decoded);
            CHECK(decoded == input);
        }
    };

    std::mt19937 rng(0x5EEDu);
    std::vector<uint8_t> random_f32(32768 * sizeof(float));
    for (size_t i = 0; i < random_f32.size(); i += sizeof(uint32_t)) {
        const uint32_t bits = rng();
        std::memcpy(random_f32.data() + i, &bits, sizeof(bits));
    }
    check(random_f32);

    std::normal_distribution<float> gaussian(0.0f, 1.0f);
    std::vector<float> activations(16384);
    double sum_squares = 0.0;
    for (float & value : activations) {
        value = gaussian(rng);
        sum_squares += (double) value * value;
    }
    const float scale = (float) (1.0 / std::sqrt(sum_squares / activations.size()));
    for (float & value : activations) {
        value *= scale;
    }
    std::vector<uint8_t> activation_bytes(activations.size() * sizeof(float));
    std::memcpy(activation_bytes.data(), activations.data(), activation_bytes.size());
    check(activation_bytes);

    check(std::vector<uint8_t>{});
    check(std::vector<uint8_t>{0xA5});
    check(std::vector<uint8_t>{0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07});
}

// ---------------------------------------------------------------------------
// HELLO round-trip

static void test_hello_roundtrip() {
    pipe_hello h;
    h.role        = PIPE_ROLE_HEAD;
    h.layer_first = 0;
    h.layer_last  = 56;
    h.n_layer     = 78;
    h.n_embd      = 6144;
    h.hidden_type = PIPE_HIDDEN_F32;
    h.model_hash  = 0xA5A5A5A5u;

    std::vector<uint8_t> enc = pipe_encode_hello(h);
    CHECK(enc.size() == pipe_hello::WIRE_SIZE);

    pipe_hello d = pipe_decode_hello(enc.data(), enc.size());
    CHECK(d.role        == h.role);
    CHECK(d.layer_first == h.layer_first);
    CHECK(d.layer_last  == h.layer_last);
    CHECK(d.n_layer     == h.n_layer);
    CHECK(d.n_embd      == h.n_embd);
    CHECK(d.hidden_type == h.hidden_type);
    CHECK(d.model_hash  == h.model_hash);

    // wrong size
    std::vector<uint8_t> short_buf(enc.begin(), enc.end() - 1);
    CHECK_THROWS_PROTO(pipe_decode_hello(short_buf.data(), short_buf.size()), PIPE_ERR_BAD_FRAME);
    // bad role
    std::vector<uint8_t> bad = enc;
    bad[0] = 9; bad[1] = 0; bad[2] = 0; bad[3] = 0;
    CHECK_THROWS_PROTO(pipe_decode_hello(bad.data(), bad.size()), PIPE_ERR_HELLO);
}

// Explicit placement coverage (EXP3): the pair list survives the wire, and the
// decoder refuses a pair whose layer is not advertised, whose expert is out of
// range, or that repeats. A rectangular hello keeps an empty coverage list.
static void test_expert_hello_explicit_coverage() {
    pipe_expert_hello h;
    h.role           = PIPE_EXPERT_ROLE_WORKER;
    h.hidden_type    = PIPE_HIDDEN_F16;
    h.n_embd         = 64;
    h.n_ff_exp       = 32;
    h.n_expert       = 256;
    h.n_expert_used  = 8;
    h.expert_first   = 0;
    h.expert_last    = 255;
    h.n_slots        = 4;
    h.layers         = { 3, 4 };
    h.model_identity = "sha256:logical-model";
    h.shard_identity = "sha256:shard-0-255";
    h.coverage       = { { 3, 85 }, { 4, 85 }, { 3, 200 } };

    const std::vector<uint8_t> enc = pipe_encode_expert_hello(h);
    const pipe_expert_hello d = pipe_decode_expert_hello(enc.data(), enc.size());
    CHECK(d.coverage == h.coverage);
    CHECK(d.layers == h.layers);
    CHECK(d.shard_identity == h.shard_identity);

    pipe_expert_hello rectangular = h;
    rectangular.coverage.clear();
    const pipe_expert_hello rd = pipe_decode_expert_hello(
        pipe_encode_expert_hello(rectangular).data(), pipe_encode_expert_hello(rectangular).size());
    CHECK(rd.coverage.empty());

    pipe_expert_hello bad_layer = h;
    bad_layer.coverage = { { 9, 85 } };
    CHECK_THROWS_PROTO(pipe_decode_expert_hello(
        pipe_encode_expert_hello(bad_layer).data(), pipe_encode_expert_hello(bad_layer).size()),
        PIPE_ERR_HELLO);

    pipe_expert_hello bad_expert = h;
    bad_expert.coverage = { { 3, 256 } };
    CHECK_THROWS_PROTO(pipe_decode_expert_hello(
        pipe_encode_expert_hello(bad_expert).data(), pipe_encode_expert_hello(bad_expert).size()),
        PIPE_ERR_HELLO);

    pipe_expert_hello repeated = h;
    repeated.coverage = { { 3, 85 }, { 3, 85 } };
    CHECK_THROWS_PROTO(pipe_decode_expert_hello(
        pipe_encode_expert_hello(repeated).data(), pipe_encode_expert_hello(repeated).size()),
        PIPE_ERR_HELLO);
}

static void test_expert_hello_roundtrip() {
    pipe_expert_hello h;
    h.role           = PIPE_EXPERT_ROLE_WORKER;
    h.hidden_type    = PIPE_HIDDEN_F16;
    h.n_embd         = 6144;
    h.shm_tokens     = 2048;
    h.shm_name       = "/llama_test_pipe_expert_shm";
    h.n_ff_exp       = 2048;
    h.n_expert       = 256;
    h.n_expert_used  = 8;
    h.expert_first   = 85;
    h.expert_last    = 255;
    h.n_slots        = 4;
    h.layers         = { 3, 4 };
    h.model_identity = "sha256:logical-model";
    h.shard_identity = "sha256:shard-85-255";

    const std::vector<uint8_t> enc = pipe_encode_expert_hello(h);
    const pipe_expert_hello d = pipe_decode_expert_hello(enc.data(), enc.size());
    CHECK(d.role           == h.role);
    CHECK(d.layers         == h.layers);
    CHECK(d.model_identity == h.model_identity);
    CHECK(d.shard_identity == h.shard_identity);
    CHECK(d.shm_tokens     == h.shm_tokens);
    CHECK(d.shm_name       == h.shm_name);

    const pipe_expert_hello_ack accepted{ true, "" };
    const std::vector<uint8_t> accepted_enc =
        pipe_encode_expert_hello_ack(accepted);
    const pipe_expert_hello_ack accepted_dec =
        pipe_decode_expert_hello_ack(accepted_enc.data(), accepted_enc.size());
    CHECK(accepted_dec.accepted);
    CHECK(accepted_dec.reason.empty());

    const pipe_expert_hello_ack rejected{ false, "logical model mismatch" };
    const std::vector<uint8_t> rejected_enc =
        pipe_encode_expert_hello_ack(rejected);
    const pipe_expert_hello_ack rejected_dec =
        pipe_decode_expert_hello_ack(rejected_enc.data(), rejected_enc.size());
    CHECK(!rejected_dec.accepted);
    CHECK(rejected_dec.reason == rejected.reason);

    test_expert_hello_explicit_coverage();
}

#ifndef _WIN32
static int reserve_transport_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    if (fd < 0) {
        return -1;
    }
    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port        = 0;
    CHECK(bind(fd, (sockaddr *) &address, sizeof(address)) == 0);
    socklen_t length = sizeof(address);
    CHECK(getsockname(fd, (sockaddr *) &address, &length) == 0);
    const int port = ntohs(address.sin_port);
    close(fd);
    return port;
}

static void test_closed_peer_is_transport_error() {
    const int port = reserve_transport_port();
    int ready[2];
    CHECK(port > 0);
    CHECK(pipe(ready) == 0);
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        close(ready[0]);
        signal(SIGPIPE, SIG_DFL);
        pipe_socket_ptr server =
            pipe_socket_t::create_server("127.0.0.1", port);
        if (!server) {
            _exit(2);
        }
        const uint8_t marker = 1;
        if (write(ready[1], &marker, 1) != 1) {
            _exit(3);
        }
        close(ready[1]);
        pipe_socket_ptr peer = server->accept();
        if (!peer) {
            _exit(4);
        }
        uint8_t byte = 0;
        if (peer->recv_data(&byte, 1)) {
            _exit(5);
        }
        for (int attempt = 0; attempt < 4; ++attempt) {
            if (!peer->send_data(&byte, 1)) {
                _exit(0);
            }
            usleep(10000);
        }
        _exit(6);
    }
    if (child < 0) {
        close(ready[0]);
        close(ready[1]);
        return;
    }

    close(ready[1]);
    uint8_t marker = 0;
    CHECK(read(ready[0], &marker, 1) == 1);
    close(ready[0]);

    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(fd >= 0);
    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port        = htons(port);
    CHECK(connect(fd, (sockaddr *) &address, sizeof(address)) == 0);
    shutdown(fd, SHUT_RDWR);
    close(fd);

    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status));
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void test_channel_fifo_and_harvest() {
    const int port = reserve_transport_port();
    int ready[2];
    CHECK(port > 0);
    CHECK(pipe(ready) == 0);
    const pid_t child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        close(ready[0]);
        pipe_socket_ptr server = pipe_socket_t::create_server("127.0.0.1", port);
        if (!server) {
            _exit(2);
        }
        const uint8_t marker = 1;
        if (write(ready[1], &marker, 1) != 1) {
            _exit(3);
        }
        close(ready[1]);
        pipe_socket_ptr peer = server->accept();
        if (!peer) {
            _exit(4);
        }
        pipe_frame_type type;
        uint64_t seq_id = 0;
        std::vector<uint8_t> payload;
        if (!pipe_recv_frame(*peer, type, seq_id, payload) || type != PIPE_PING || seq_id != 1) {
            _exit(5);
        }
        if (!pipe_recv_frame(*peer, type, seq_id, payload) || type != PIPE_PONG || seq_id != 0) {
            _exit(6);
        }
        if (!pipe_recv_frame(*peer, type, seq_id, payload) || type != PIPE_TOKEN || seq_id != 2) {
            _exit(7);
        }
        if (!pipe_send_frame(*peer, PIPE_PONG, 1, nullptr, 0) ||
            !pipe_send_frame(*peer, PIPE_TOKEN, 2, nullptr, 0)) {
            _exit(8);
        }
        _exit(0);
    }
    if (child < 0) {
        close(ready[0]);
        close(ready[1]);
        return;
    }

    close(ready[1]);
    uint8_t marker = 0;
    CHECK(read(ready[0], &marker, 1) == 1);
    close(ready[0]);

    {
        pipe_channel::channel channel({ "127.0.0.1", port });
        CHECK(channel.send_request(PIPE_PING, {}) == 1);
        channel.send_frame(PIPE_PONG, 0, {});
        CHECK(channel.send_request(PIPE_TOKEN, {}) == 2);
        channel.flush();

        pipe_channel::received_frame received;
        const std::vector<pipe_channel::channel *> channels = { &channel };
        CHECK(pipe_channel::channel::harvest(channels, received, 5000));
        CHECK(received.source == &channel);
        CHECK(received.type == PIPE_PONG);
        CHECK(received.seq_id == 1);
        CHECK(pipe_channel::channel::harvest(channels, received, 5000));
        CHECK(received.type == PIPE_TOKEN);
        CHECK(received.seq_id == 2);
    }

    int status = 0;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(WIFEXITED(status));
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
#endif

// ---------------------------------------------------------------------------
// FWD_REQ round-trip incl. empty and large payloads

static void test_fwd_req_roundtrip() {
    const int32_t n_embd = 8;
    pipe_fwd_req r;
    r.n_tokens       = 3;
    r.n_pos_per_embd = 1;
    r.pos            = {10, 11, 12};
    r.seq_tokens     = {3};
    r.hidden.resize((size_t) n_embd * 3 * 4);
    for (size_t i = 0; i < r.hidden.size(); ++i) {
        r.hidden[i] = (uint8_t) (i & 0xff);
    }

    std::vector<uint8_t> enc = pipe_encode_fwd_req(r, PIPE_HIDDEN_F32);
    pipe_fwd_req d = pipe_decode_fwd_req(enc.data(), enc.size(), n_embd, PIPE_HIDDEN_F32);
    CHECK(d.n_tokens       == r.n_tokens);
    CHECK(d.n_pos_per_embd == r.n_pos_per_embd);
    CHECK(d.pos            == r.pos);
    CHECK(d.seq_tokens     == r.seq_tokens);
    CHECK(d.hidden         == r.hidden);

    // hidden byte count must match exactly; a truncated hidden is an error
    std::vector<uint8_t> trunc(enc.begin(), enc.end() - 1);
    CHECK_THROWS_PROTO(pipe_decode_fwd_req(trunc.data(), trunc.size(), n_embd, PIPE_HIDDEN_F32),
                       PIPE_ERR_BAD_FRAME);
}

static void test_fwd_req_empty_and_max() {
    const int32_t n_embd = 4;

    // empty (n_tokens = 0): legal shape, hidden is empty
    {
        pipe_fwd_req r;
        r.n_tokens       = 0;
        r.n_pos_per_embd = 1;
        r.seq_tokens     = {}; // n_seqs = 0: the sum check is skipped
        std::vector<uint8_t> enc = pipe_encode_fwd_req(r, PIPE_HIDDEN_F32);
        pipe_fwd_req d = pipe_decode_fwd_req(enc.data(), enc.size(), n_embd, PIPE_HIDDEN_F32);
        CHECK(d.n_tokens == 0);
        CHECK(d.hidden.empty());
    }

    // large-but-legal payload
    {
        pipe_fwd_req r;
        r.n_tokens       = 1024;
        r.n_pos_per_embd = 1;
        r.pos.assign(1024, 7);
        r.seq_tokens     = {1024};
        r.hidden.assign((size_t) n_embd * 1024 * 4, 0xAB);
        std::vector<uint8_t> enc = pipe_encode_fwd_req(r, PIPE_HIDDEN_F32);
        pipe_fwd_req d = pipe_decode_fwd_req(enc.data(), enc.size(), n_embd, PIPE_HIDDEN_F32);
        CHECK(d.hidden.size() == r.hidden.size());
        CHECK(d.pos.size() == 1024);
    }

    // seq_tokens that do not sum to n_tokens -> reject
    {
        pipe_fwd_req r;
        r.n_tokens       = 4;
        r.n_pos_per_embd = 1;
        r.pos            = {0, 1, 2, 3};
        r.seq_tokens     = {2, 1}; // sums to 3 != 4
        r.hidden.assign((size_t) n_embd * 4 * 4, 0);
        std::vector<uint8_t> enc = pipe_encode_fwd_req(r, PIPE_HIDDEN_F32);
        CHECK_THROWS_PROTO(pipe_decode_fwd_req(enc.data(), enc.size(), n_embd, PIPE_HIDDEN_F32),
                           PIPE_ERR_BAD_FRAME);
    }

    // n_pos_per_embd == 0 -> reject
    {
        std::vector<uint8_t> buf;
        put_u32(buf, 4); // n_tokens
        put_u32(buf, 0); // n_pos_per_embd = 0
        put_i32(buf, 0); put_i32(buf, 0); put_i32(buf, 0); put_i32(buf, 0);
        put_u32(buf, 1); // n_seqs
        put_i32(buf, 4);
        for (int i = 0; i < n_embd * 4 * 4; ++i) buf.push_back(0);
        CHECK_THROWS_PROTO(pipe_decode_fwd_req(buf.data(), buf.size(), n_embd, PIPE_HIDDEN_F32),
                           PIPE_ERR_BAD_FRAME);
    }
}

// ---------------------------------------------------------------------------
// FWD_RESP / TOKEN / ERROR round-trips

static void test_fwd_resp_roundtrip() {
    const int32_t n_embd = 4;
    pipe_fwd_resp r;
    r.n_tokens = 2;
    r.hidden.assign((size_t) n_embd * 2 * 4, 0x5A);
    std::vector<uint8_t> enc = pipe_encode_fwd_resp(r);
    pipe_fwd_resp d = pipe_decode_fwd_resp(enc.data(), enc.size(), n_embd, PIPE_HIDDEN_F32);
    CHECK(d.n_tokens == r.n_tokens);
    CHECK(d.hidden   == r.hidden);

    std::vector<uint8_t> trunc(enc.begin(), enc.end() - 1);
    CHECK_THROWS_PROTO(pipe_decode_fwd_resp(trunc.data(), trunc.size(), n_embd, PIPE_HIDDEN_F32),
                       PIPE_ERR_BAD_FRAME);
}

// ---------------------------------------------------------------------------
// EXPERT_PARTIAL dtype tag (2026-08-17, WP_EXPERT_PARTIAL_DTYPE)
//
// Three properties matter here, matching the design requirements this field
// was added for:
//   1. default (PIPE_HIDDEN_F32) is bit-identical to the pre-dtype wire format
//      for the numeric payload -- only the new 4-byte tag itself is added.
//   2. the f16 path round-trips through the REAL ggml conversion (not a
//      hand-rolled approximation) within the documented ~1e-3 relative
//      tolerance, and a spine-side sum built from f16-encoded partials still
//      lands within that tolerance of the all-f32 reference sum.
//   3. an unrecognised dtype tag is rejected as a bad frame, both on encode
//      (a buggy caller) and on decode (a corrupt or hostile peer) -- this is
//      what makes the self-describing tag safe: the spine never blindly
//      trusts a value it cannot interpret.

static void test_expert_partial_f32_default_bit_identical() {
    const int32_t n_embd = 6;
    pipe_expert_partial r;
    CHECK(r.dtype == PIPE_HIDDEN_F32); // struct default, not just a test choice
    r.layer    = 7;
    r.n_tokens = 3;
    r.partial  = {
        0.0f, -0.0f, 1.0f, -1.0f, 3.14159265f, -2.71828f,
        1e-30f, -1e30f, 123456.789f, -0.000123f, 42.0f, -42.0f,
        std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
        1.0f, 2.0f, 3.0f, 4.0f,
    };
    CHECK(r.partial.size() == (size_t) r.n_tokens * n_embd);

    std::vector<uint8_t> enc = pipe_encode_expert_partial(r);
    // 4 (layer) + 4 (n_tokens) + 4 (dtype) + 4 bytes/value -- the ONLY new bytes
    // versus the pre-dtype wire format are the 4-byte tag itself.
    CHECK(enc.size() == 12 + r.partial.size() * 4);

    // The bytes AFTER the 12-byte header are a bare memcpy of the f32 array on
    // this (little-endian) host -- i.e. numerically identical to what
    // pipe_encode_expert_partial produced before PIPE_VERSION 13 added the tag.
    CHECK(std::memcmp(enc.data() + 12, r.partial.data(), r.partial.size() * 4) == 0);

    pipe_expert_partial d = pipe_decode_expert_partial(enc.data(), enc.size(), n_embd);
    CHECK(d.dtype    == PIPE_HIDDEN_F32);
    CHECK(d.layer    == r.layer);
    CHECK(d.n_tokens == r.n_tokens);
    // Bit-exact, not approximately-equal: f32-in must equal f32-out exactly.
    CHECK(d.partial.size() == r.partial.size());
    CHECK(std::memcmp(d.partial.data(), r.partial.data(), r.partial.size() * 4) == 0);

    // Truncated payload is still rejected the same way it always was.
    std::vector<uint8_t> trunc(enc.begin(), enc.end() - 1);
    CHECK_THROWS_PROTO(pipe_decode_expert_partial(trunc.data(), trunc.size(), n_embd),
                       PIPE_ERR_BAD_FRAME);
}

// Renamed in spirit 2026-08-19: encode-side f16 is gone; this now guards the
// backward-compatible DECODE path plus the encoder's refusal.
static void test_expert_partial_f16_roundtrip_tolerance() {
    const int32_t n_embd = 8;
    pipe_expert_partial r;
    r.dtype    = PIPE_HIDDEN_F16;
    r.layer    = 12;
    r.n_tokens = 2;
    // Representative of a real partial sum: mixed sign, mixed magnitude,
    // including values that do NOT round trip exactly through f16.
    // Deliberately excludes subnormal-range values (below ~6.1e-5): f16's
    // relative precision degrades sharply there by construction (that is what
    // "subnormal" means), which would fail the ~1e-3 relative bound below for
    // reasons that have nothing to do with this code being correct. A partial
    // activation subtotal is never going to be O(1e-5) in practice, so this
    // vector stays in the range the tolerance claim is actually about.
    r.partial = {
        0.0f, 1.0f, -1.0f, 0.1f, -0.1f, 3.14159265f, -3.14159265f, 1000.125f,
        -1000.125f, 0.0009765625f /* exact in f16 */, 12345.6789f, -1.5f,
        65504.0f /* f16 max normal */, -65504.0f, 2.0f, -7.5f,
    };
    CHECK(r.partial.size() == (size_t) r.n_tokens * n_embd);

    // *** f16 PRODUCTION WAS REMOVED 2026-08-19. ***
    // The encoder now REFUSES dtype=F16 outright, so this test can no longer
    // build its input through it. What still matters -- and what this test now
    // guards -- is the DECODE half: a worker built from an older commit may
    // still be sending f16 partials during a rolling restart, and the spine
    // must keep widening them correctly. So hand-build the wire bytes and
    // assert (a) encode refuses, (b) decode is unchanged.
    {
        bool refused = false;
        try {
            (void) pipe_encode_expert_partial(r);
        } catch (const pipe_protocol_error &) {
            refused = true;
        }
        CHECK(refused);   // encoding an f16 partial must be impossible now
    }

    // The exact bytes an older worker would have put on the wire:
    //   i32 layer | u32 n_tokens | i32 dtype | u16[] half-precision payload
    std::vector<uint8_t> enc(12 + r.partial.size() * 2);
    {
        uint8_t * w = enc.data();
        const auto put32 = [&w](uint32_t v) {
            w[0] = (uint8_t) (v & 0xff);         w[1] = (uint8_t) ((v >> 8)  & 0xff);
            w[2] = (uint8_t) ((v >> 16) & 0xff); w[3] = (uint8_t) ((v >> 24) & 0xff);
            w += 4;
        };
        put32((uint32_t) r.layer);
        put32(r.n_tokens);
        put32((uint32_t) PIPE_HIDDEN_F16);
        for (float v : r.partial) {
            const uint16_t h = ggml_fp32_to_fp16(v);
            w[0] = (uint8_t) (h & 0xff);
            w[1] = (uint8_t) ((h >> 8) & 0xff);
            w += 2;
        }
    }
    // half the bytes/value versus f32.
    CHECK(enc.size() == 12 + r.partial.size() * 2);

    pipe_expert_partial d = pipe_decode_expert_partial(enc.data(), enc.size(), n_embd);
    CHECK(d.dtype    == PIPE_HIDDEN_F16);
    CHECK(d.layer    == r.layer);
    CHECK(d.n_tokens == r.n_tokens);
    CHECK(d.partial.size() == r.partial.size());

    for (size_t i = 0; i < r.partial.size(); ++i) {
        // The decode MUST use the real ggml fp16<->fp32 conversion, not a
        // hand-rolled approximation: the per-element reference computed
        // directly from ggml_fp32_to_fp16/ggml_fp16_to_fp32 must match the
        // bulk-row path bit-for-bit.
        const float reference = ggml_fp16_to_fp32(ggml_fp32_to_fp16(r.partial[i]));
        if (reference != d.partial[i]) {
            std::fprintf(stderr,
                "FAIL %s:%d: element %zu: bulk row path (%.9g) != scalar ggml "
                "reference (%.9g) for input %.9g\n",
                __FILE__, __LINE__, i, (double) d.partial[i], (double) reference,
                (double) r.partial[i]);
            ++g_failed;
        }
        // Documented tolerance: ~1e-3 relative (f16 has an 11-bit mantissa, so
        // worst case is ~2^-11 =~ 4.9e-4 relative -- 1e-3 gives headroom).
        const double a   = (double) r.partial[i];
        const double b   = (double) d.partial[i];
        const double den = std::max(std::fabs(a), 1e-12);
        const double rel = std::fabs(a - b) / den;
        if (rel > 1e-3) {
            std::fprintf(stderr,
                "FAIL %s:%d: element %zu relative error %.6g exceeds 1e-3 "
                "(orig=%.9g decoded=%.9g)\n",
                __FILE__, __LINE__, i, rel, a, b);
            ++g_failed;
        }
    }

    // SPINE-SIDE SUM CHECK: two workers each cover half a layer's experts.
    // Worker A sends its subtotal as f16 (opted in via WP_EXPERT_PARTIAL_DTYPE);
    // worker B stays on the f32 default. The spine's scatter_add just adds
    // whatever pipe_decode_expert_partial() handed back -- see the note in
    // pipe-expert-dispatcher.cpp's receive_partial() -- so this reproduces that
    // exact shape without spinning up sockets or workers.
    pipe_expert_partial worker_b;
    worker_b.dtype    = PIPE_HIDDEN_F32;
    worker_b.layer    = r.layer;
    worker_b.n_tokens = r.n_tokens;
    worker_b.partial.assign(r.partial.size(), 0.0f);
    for (size_t i = 0; i < worker_b.partial.size(); ++i) {
        worker_b.partial[i] = (float) i * 0.5f - 3.0f;
    }
    std::vector<uint8_t> enc_b = pipe_encode_expert_partial(worker_b);
    pipe_expert_partial  dec_b = pipe_decode_expert_partial(enc_b.data(), enc_b.size(), n_embd);
    CHECK(dec_b.dtype == PIPE_HIDDEN_F32);

    for (size_t i = 0; i < r.partial.size(); ++i) {
        const double wire_sum = (double) d.partial[i] + (double) dec_b.partial[i];
        const double true_sum = (double) r.partial[i] + (double) worker_b.partial[i];
        const double den      = std::max(std::fabs(true_sum), 1e-12);
        const double rel      = std::fabs(wire_sum - true_sum) / den;
        if (rel > 1e-3) {
            std::fprintf(stderr,
                "FAIL %s:%d: scatter_add-equivalent sum element %zu relative "
                "error %.6g exceeds 1e-3 (wire=%.9g true=%.9g)\n",
                __FILE__, __LINE__, i, rel, wire_sum, true_sum);
            ++g_failed;
        }
    }
}

static void test_expert_partial_dtype_rejects() {
    const int32_t n_embd = 4;

    // encode: unknown dtype is rejected before any bytes are written.
    {
        pipe_expert_partial r;
        r.layer    = 0;
        r.n_tokens = 1;
        r.dtype    = 99; // not PIPE_HIDDEN_F32 or PIPE_HIDDEN_F16
        r.partial.assign((size_t) n_embd, 1.0f);
        CHECK_THROWS_PROTO(pipe_encode_expert_partial(r), PIPE_ERR_BAD_FRAME);
    }

    // decode: a hand-built frame with a garbage dtype word is rejected, not
    // silently misread as f32 or f16. This is the "mismatch cannot corrupt a
    // sum" property in its most direct form -- an invalid tag is refused
    // rather than guessed at.
    {
        std::vector<uint8_t> buf;
        put_i32(buf, 0); // layer
        put_u32(buf, 1); // n_tokens
        put_i32(buf, 99); // dtype: garbage
        for (int i = 0; i < n_embd; ++i) put_u32(buf, 0);
        CHECK_THROWS_PROTO(pipe_decode_expert_partial(buf.data(), buf.size(), n_embd),
                           PIPE_ERR_BAD_FRAME);
    }
}

// Hand-packs `n_values` floats into ml8_4 wire bytes -- same algorithm as
// expert_wire_pack_ml8_4() (pipe-protocol.cpp, CPU fallback), duplicated here
// so these tests need no WP_EXPERT_WIRE env / subprocess machinery to get
// packed bytes to decode.
static std::vector<uint8_t> pack_ml8_4_for_test(const std::vector<float> & v) {
    static const float centroids[16] = {
        -0.93750000f, -0.75000000f, -0.56250000f, -0.43750000f, -0.31250000f, -0.21875000f, -0.12500000f, -0.03906250f,
        +0.04296875f, +0.12500000f, +0.21875000f, +0.31250000f, +0.43750000f, +0.56250000f, +0.75000000f, +0.93750000f,
    };
    auto nearest = [&](float x) {
        int best = 0; float bd = std::fabs(x - centroids[0]);
        for (int i = 1; i < 16; ++i) {
            const float dd = std::fabs(x - centroids[i]);
            if (dd < bd) { bd = dd; best = i; }
        }
        return best;
    };
    const size_t n_blocks = v.size() / 32ull;
    std::vector<uint8_t> packed(n_blocks * 18ull);
    for (size_t b = 0; b < n_blocks; ++b) {
        const float * blk_v = v.data() + b * 32ull;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(blk_v[j]));
        }
        ggml_fp16_t h = ggml_fp32_to_fp16(amax);
        if (std::isfinite(amax) && (h & 0x7fffu) == 0x7c00u) { // fp16 overflow -> sign-bit escape
            uint32_t u;
            std::memcpy(&u, &amax, sizeof(u));
            h = (ggml_fp16_t) (0x8000u | ((u >> 16) + ((u & 0xffffu) != 0u)));
        }
        float d;
        if (h & 0x8000u) {
            const uint32_t u = (uint32_t) (h & 0x7fffu) << 16;
            std::memcpy(&d, &u, sizeof(d));
        } else {
            d = ggml_fp16_to_fp32(h);
        }
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t * blk = packed.data() + b * 18ull;
        std::memcpy(blk, &h, sizeof(h));
        for (int j = 0; j < 32; j += 2) {
            const int i0 = nearest(blk_v[j + 0] * inv);
            const int i1 = nearest(blk_v[j + 1] * inv);
            blk[2 + j / 2] = (uint8_t) (i0 | (i1 << 4));
        }
    }
    return packed;
}

// ml8_4 wire scale escape for amax > 65504: (a) amax 3.0 keeps the plain fp16 scale
// bytes (escape bit clear), (b) a block with 1.5e5 and -2e6 decodes all-finite with
// <15% relative error on the max element, (c) the escape bit is set for (b).
static void test_expert_wire_ml8_4_scale_escape() {
    static const float cent[16] = {
        -0.93750000f, -0.75000000f, -0.56250000f, -0.43750000f, -0.31250000f, -0.21875000f, -0.12500000f, -0.03906250f,
        +0.04296875f, +0.12500000f, +0.21875000f, +0.31250000f, +0.43750000f, +0.56250000f, +0.75000000f, +0.93750000f,
    };
    // (a) amax 3.0: scale bytes identical to the plain fp16 encoding, escape bit clear.
    {
        std::vector<float> v(32);
        for (int j = 0; j < 32; ++j) v[j] = (j % 3 == 0 ? -1.0f : 0.5f) * (j == 5 ? 3.0f : 1.0f);
        v[5] = 3.0f;
        const std::vector<uint8_t> packed = pack_ml8_4_for_test(v);
        const ggml_fp16_t want = ggml_fp32_to_fp16(3.0f);
        CHECK(packed[0] == (uint8_t) (want & 0xff) && packed[1] == (uint8_t) (want >> 8));
        CHECK((packed[1] & 0x80) == 0);
        std::vector<float> out(32);
        pipe_expert_wire_unpack_ml8_4(out.data(), packed.data(), 32);
        bool same = true;
        for (int j = 0; j < 32; ++j) {
            const uint8_t p = packed[2 + j / 2];
            const uint8_t idx = (j & 1) ? (uint8_t) (p >> 4) : (uint8_t) (p & 0xF);
            same = same && out[j] == cent[idx] * 3.0f;
        }
        CHECK(same);
    }
    // (b)/(c) amax 2e6 (> 65504): escape bit set, decoded values finite, max element close.
    {
        std::vector<float> v(32, 0.0f);
        v[0] = 1.5e5f;
        v[1] = -2e6f;
        const std::vector<uint8_t> packed = pack_ml8_4_for_test(v);
        CHECK((packed[1] & 0x80) != 0);                              // (c)
        std::vector<float> out(32);
        pipe_expert_wire_unpack_ml8_4(out.data(), packed.data(), 32);
        bool finite = true;
        for (float x : out) finite = finite && std::isfinite(x);
        CHECK(finite);                                               // (b)
        const float rel = std::fabs(out[1] - v[1]) / std::fabs(v[1]);
        CHECK(rel < 0.15f);                                          // (b)
        if (!finite || !(rel < 0.15f)) {
            std::fprintf(stderr, "ml8_4 escape: finite=%d rel=%g out[1]=%g\n", (int) finite, (double) rel, (double) out[1]);
        }
    }
}

// WP_DISPATCH_STREAM's chunk path: pipe_decode_expert_partial_chunk() needs
// its OWN keep_ml8_4_packed wiring -- it used to hard-reject anything but
// PIPE_HIDDEN_F32 (see pipe-protocol.cpp), so passing keep_ml8_4_packed=true
// there without also relaxing that check would just throw. Live trace showed
// WP_EXPERT_WIRE_GPU_UNPACK never engaging under WP_DISPATCH_STREAM=4
// precisely because this decoder never got the flag at all before this test
// existed. Same three checks as the plain-partial version above, through the
// chunk wrapper instead.
static void test_expert_partial_chunk_ml8_4_keep_packed_roundtrip() {
    std::mt19937 rng(20260925u ^ 0x63686e6bu); // "chnk"
    std::uniform_real_distribution<float> act_dist(-8.0f, 8.0f);
    const int32_t  n_embd  = 64; // multiple of 32
    const uint32_t n_tokens = 5;
    std::vector<float> v((size_t) n_tokens * (size_t) n_embd);
    for (float & f : v) {
        f = act_dist(rng);
    }
    const std::vector<uint8_t> packed = pack_ml8_4_for_test(v);

    auto build_chunk_frame = [&](int32_t dtype, const std::vector<uint8_t> & payload) {
        std::vector<uint8_t> frame;
        put_u32(frame, 2); // chunk_index
        put_u32(frame, 3); // chunk_count
        put_u32(frame, 9); // total_tokens
        put_u32(frame, 4); // token_start
        put_u32(frame, 4 + n_tokens); // token_end
        put_i32(frame, 8); // layer
        put_u32(frame, n_tokens);
        put_i32(frame, dtype);
        frame.insert(frame.end(), payload.begin(), payload.end());
        return frame;
    };

    const std::vector<uint8_t> ml8_frame = build_chunk_frame(PIPE_HIDDEN_ML8_4, packed);
    const pipe_expert_partial_chunk kept = pipe_decode_expert_partial_chunk(
        ml8_frame.data(), ml8_frame.size(), n_embd, /*keep_ml8_4_packed=*/true);
    CHECK(kept.chunk_index == 2 && kept.token_start == 4 && kept.token_end == 4 + n_tokens);
    CHECK(kept.partial.dtype == PIPE_HIDDEN_ML8_4);
    CHECK(kept.partial.partial.empty());
    CHECK(kept.partial.wire_bytes.size() == packed.size());
    CHECK(std::memcmp(kept.partial.wire_bytes.data(), packed.data(), packed.size()) == 0);

    std::vector<float> from_kept(v.size());
    pipe_expert_wire_unpack_ml8_4(from_kept.data(), kept.partial.wire_bytes.data(), v.size());

    const pipe_expert_partial_chunk plain = pipe_decode_expert_partial_chunk(
        ml8_frame.data(), ml8_frame.size(), n_embd, /*keep_ml8_4_packed=*/false);
    CHECK(plain.partial.dtype == PIPE_HIDDEN_F32);
    CHECK(plain.partial.partial.size() == v.size());
    CHECK(std::memcmp(from_kept.data(), plain.partial.partial.data(), v.size() * sizeof(float)) == 0);

    // no-op on a non-ML8_4 chunk
    std::vector<uint8_t> f32_payload;
    for (float f : v) {
        uint32_t bits;
        std::memcpy(&bits, &f, 4);
        put_u32(f32_payload, bits);
    }
    const std::vector<uint8_t> f32_frame = build_chunk_frame(PIPE_HIDDEN_F32, f32_payload);
    const pipe_expert_partial_chunk f32_kept = pipe_decode_expert_partial_chunk(
        f32_frame.data(), f32_frame.size(), n_embd, /*keep_ml8_4_packed=*/true);
    CHECK(f32_kept.partial.dtype == PIPE_HIDDEN_F32);
    CHECK(f32_kept.partial.wire_bytes.empty());
    CHECK(std::memcmp(f32_kept.partial.partial.data(), v.data(), v.size() * sizeof(float)) == 0);
}

// WP_EXPERT_WIRE_GPU_UNPACK's decode-side knob: keep_ml8_4_packed=true. Hand-
// builds an ML8_4 frame (no WP_EXPERT_WIRE env dependency -- decode reads the
// dtype off the frame, not the global cache) and checks:
//  (a) with the flag, decode leaves dtype==PIPE_HIDDEN_ML8_4, `partial` empty,
//      and `wire_bytes` an exact copy of the payload bytes (not re-quantized,
//      not touched at all);
//  (b) dequantizing those wire_bytes with pipe_expert_wire_unpack_ml8_4() --
//      the same function the GPU-unavailable fallback in
//      pipe-expert-dispatcher.cpp calls, and mathematically the same table
//      the new GPU kernel uses (allreduce-ml8.cuh's ML8_4_CENTROIDS, copied
//      into k_ml8_4_centroids per the comment above that table) -- is
//      bit-for-bit equal to decoding the SAME frame without the flag, i.e.
//      the ordinary CPU path pipe_decode_expert_partial always used before
//      this task;
//  (c) the flag is a no-op for any other dtype (only ML8_4 frames change
//      shape).
static void test_expert_partial_ml8_4_keep_packed_roundtrip() {
    std::mt19937 rng(20260925u ^ 0x6d6c3834u); // "ml84"
    std::uniform_real_distribution<float> act_dist(-8.0f, 8.0f);
    const int32_t n_embd = 64; // multiple of 32
    for (uint32_t n_tokens : { 1u, 3u, 17u }) {
        const size_t n_values = (size_t) n_tokens * (size_t) n_embd;
        std::vector<float> v(n_values);
        for (float & f : v) {
            f = act_dist(rng);
        }
        const std::vector<uint8_t> packed = pack_ml8_4_for_test(v);
        std::vector<uint8_t> frame;
        put_i32(frame, 5);              // layer
        put_u32(frame, n_tokens);       // n_tokens
        put_i32(frame, PIPE_HIDDEN_ML8_4);
        frame.insert(frame.end(), packed.begin(), packed.end());

        const pipe_expert_partial kept =
            pipe_decode_expert_partial(frame.data(), frame.size(), n_embd, /*keep_ml8_4_packed=*/true);
        CHECK(kept.dtype == PIPE_HIDDEN_ML8_4);
        CHECK(kept.partial.empty());
        CHECK(kept.wire_bytes.size() == packed.size());
        CHECK(std::memcmp(kept.wire_bytes.data(), packed.data(), packed.size()) == 0);

        std::vector<float> from_kept(n_values);
        pipe_expert_wire_unpack_ml8_4(from_kept.data(), kept.wire_bytes.data(), n_values);

        const pipe_expert_partial plain =
            pipe_decode_expert_partial(frame.data(), frame.size(), n_embd, /*keep_ml8_4_packed=*/false);
        CHECK(plain.dtype == PIPE_HIDDEN_F32);
        CHECK(plain.partial.size() == n_values);
        CHECK(std::memcmp(from_kept.data(), plain.partial.data(), n_values * sizeof(float)) == 0);

        // (c) no-op on a non-ML8_4 frame.
        std::vector<uint8_t> f32_frame;
        put_i32(f32_frame, 5);
        put_u32(f32_frame, n_tokens);
        put_i32(f32_frame, PIPE_HIDDEN_F32);
        std::vector<float> f32_vals(n_values);
        for (size_t i = 0; i < n_values; ++i) {
            f32_vals[i] = act_dist(rng);
        }
        for (float f : f32_vals) {
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            put_u32(f32_frame, bits);
        }
        const pipe_expert_partial f32_kept =
            pipe_decode_expert_partial(f32_frame.data(), f32_frame.size(), n_embd, /*keep_ml8_4_packed=*/true);
        CHECK(f32_kept.dtype == PIPE_HIDDEN_F32);
        CHECK(f32_kept.wire_bytes.empty());
        CHECK(f32_kept.partial.size() == n_values);
        CHECK(std::memcmp(f32_kept.partial.data(), f32_vals.data(), n_values * sizeof(float)) == 0);
    }
}

#ifndef _WIN32
// WP_EXPERT_WIRE_UNPACK_THREADS=N: threading only changes which thread does
// which block/row range, never the arithmetic (see the comments on
// expert_wire_unpack_ml8_4_blocks() and scatter_add()'s identity branch in
// pipe-expert-dispatcher.cpp), so N=1 and N=8 must decode to bit-identical
// output. pipe_expert_wire_unpack_threads() caches WP_EXPERT_WIRE_UNPACK_THREADS
// in a function-local static on first read (same pattern as expert_wire_mode()
// for WP_EXPERT_WIRE above), so comparing two thread counts needs two fresh
// processes, not two in-process calls.
static void run_unpack_threads_subtest(const char * outfile) {
    setenv("HIP_VISIBLE_DEVICES", "", 1);
    setenv("CUDA_VISIBLE_DEVICES", "", 1);
    setenv("ROCR_VISIBLE_DEVICES", "", 1);
    setenv("WP_EXPERT_WIRE", "ml8_4", 1);
    std::mt19937 rng(20260925u ^ 0x74687264u); // "thrd" -- fixed seed, both
                                                // children build the identical
                                                // input so only decode threading differs
    std::uniform_real_distribution<float> act_dist(-8.0f, 8.0f);
    const int32_t  n_embd    = 256;
    const uint32_t n_tokens  = 600;              // 600*256/32 = 4800 blocks: over
                                                  // the 4096-block threading floor
    pipe_expert_partial r;
    r.dtype    = PIPE_HIDDEN_F32;
    r.layer    = 3;
    r.n_tokens = n_tokens;
    r.partial.resize((size_t) n_tokens * (size_t) n_embd);
    for (float & v : r.partial) {
        v = act_dist(rng);
    }
    const std::vector<uint8_t> enc = pipe_encode_expert_partial(r); // packs via WP_EXPERT_WIRE=ml8_4, CPU (no GPU visible)
    const pipe_expert_partial  dec = pipe_decode_expert_partial(enc.data(), enc.size(), n_embd);
    CHECK(dec.dtype == PIPE_HIDDEN_F32);
    FILE * f = std::fopen(outfile, "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "FAIL: could not open %s for the unpack-threads subtest\n", outfile);
        ++g_failed;
        return;
    }
    std::fwrite(dec.partial.data(), sizeof(float), dec.partial.size(), f);
    std::fclose(f);
}

static void test_expert_wire_unpack_threads_bit_identical() {
    const char * out1 = "/tmp/pipe_unpack_threads_1.bin";
    const char * out8 = "/tmp/pipe_unpack_threads_8.bin";
    std::remove(out1);
    std::remove(out8);

    for (const auto & spec : { std::make_pair(out1, (const char *) nullptr),
                               std::make_pair(out8, "8") }) {
        const pid_t pid = fork();
        if (pid < 0) {
            std::fprintf(stderr, "FAIL: fork() failed for unpack-threads subtest\n");
            ++g_failed;
            continue;
        }
        if (pid == 0) {
            if (spec.second != nullptr) {
                setenv("WP_EXPERT_WIRE_UNPACK_THREADS", spec.second, 1);
            } else {
                unsetenv("WP_EXPERT_WIRE_UNPACK_THREADS");
            }
            execl("/proc/self/exe", "test-pipe-protocol", "--unpack-threads-subtest", spec.first, (char *) nullptr);
            _exit(127);
        }
        int status = 0;
        if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            std::fprintf(stderr, "FAIL: unpack-threads subtest process failed (status=%d)\n", status);
            ++g_failed;
        }
    }

    FILE * f1 = std::fopen(out1, "rb");
    FILE * f8 = std::fopen(out8, "rb");
    CHECK(f1 != nullptr && f8 != nullptr);
    if (f1 != nullptr && f8 != nullptr) {
        std::vector<uint8_t> b1, b8;
        uint8_t buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f1)) > 0) b1.insert(b1.end(), buf, buf + n);
        while ((n = std::fread(buf, 1, sizeof(buf), f8)) > 0) b8.insert(b8.end(), buf, buf + n);
        CHECK(!b1.empty());
        CHECK(b1.size() == b8.size());
        CHECK(b1 == b8); // N=1 vs N=8: bit-for-bit
    }
    if (f1 != nullptr) std::fclose(f1);
    if (f8 != nullptr) std::fclose(f8);
    std::remove(out1);
    std::remove(out8);
}
#endif // _WIN32

static void test_expert_dispatch_chunk_roundtrip() {
    constexpr int32_t n_embd = 3;
    constexpr uint32_t total_tokens = 7;
    constexpr uint32_t chunk_count = 3;
    pipe_expert_dispatch_req full;
    full.layer = 4;
    full.n_tokens = total_tokens;
    full.swiglu_clamp = 7.5f;
    full.assignments = {
        { 1, { 0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f } },
        { 3, { -0.1f, -0.2f, -0.3f, -0.4f, -0.5f, -0.6f, -0.7f } },
    };
    full.activations = {
        1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f,
        10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 17.0f, 18.0f,
        19.0f, 20.0f, 21.0f,
    };
    std::vector<float> rebuilt_activations(full.activations.size());
    std::vector<std::vector<float>> rebuilt_weights(full.assignments.size(),
                                                     std::vector<float>(total_tokens));
    for (uint32_t i = 0; i < chunk_count; ++i) {
        const uint32_t base = total_tokens / chunk_count;
        const uint32_t start = i * base;
        const uint32_t end = i + 1 == chunk_count ? total_tokens : start + base;
        pipe_expert_dispatch_chunk chunk;
        chunk.chunk_index = i;
        chunk.chunk_count = chunk_count;
        chunk.total_tokens = total_tokens;
        chunk.token_start = start;
        chunk.token_end = end;
        chunk.request.layer = full.layer;
        chunk.request.n_tokens = end - start;
        chunk.request.swiglu_clamp = full.swiglu_clamp;
        for (const pipe_expert_assignment & assignment : full.assignments) {
            chunk.request.assignments.push_back({
                assignment.expert_id,
                std::vector<float>(assignment.weights.begin() + start,
                                   assignment.weights.begin() + end),
            });
        }
        chunk.request.activations.assign(
            full.activations.begin() + (size_t) start * n_embd,
            full.activations.begin() + (size_t) end * n_embd);
        const std::vector<uint8_t> encoded = pipe_encode_expert_dispatch_chunk(chunk);
        const pipe_expert_dispatch_chunk decoded =
            pipe_decode_expert_dispatch_chunk(encoded.data(), encoded.size(), n_embd);
        CHECK(decoded.chunk_index == i && decoded.chunk_count == chunk_count);
        CHECK(decoded.total_tokens == total_tokens && decoded.token_start == start &&
              decoded.token_end == end);
        CHECK(decoded.request.layer == full.layer && decoded.request.n_tokens == end - start);
        std::memcpy(rebuilt_activations.data() + (size_t) start * n_embd,
                    decoded.request.activations.data(),
                    decoded.request.activations.size() * sizeof(float));
        for (size_t a = 0; a < decoded.request.assignments.size(); ++a) {
            std::memcpy(rebuilt_weights[a].data() + start,
                        decoded.request.assignments[a].weights.data(),
                        decoded.request.assignments[a].weights.size() * sizeof(float));
        }

        pipe_expert_partial_chunk partial;
        partial.chunk_index = i;
        partial.chunk_count = chunk_count;
        partial.total_tokens = total_tokens;
        partial.token_start = start;
        partial.token_end = end;
        partial.partial.layer = full.layer;
        partial.partial.n_tokens = end - start;
        partial.partial.partial.resize((size_t) (end - start) * n_embd);
        for (size_t j = 0; j < partial.partial.partial.size(); ++j) {
            partial.partial.partial[j] = (float) (100 + start * n_embd + j);
        }
        const std::vector<uint8_t> partial_encoded = pipe_encode_expert_partial_chunk(partial);
        const pipe_expert_partial_chunk partial_decoded = pipe_decode_expert_partial_chunk(
            partial_encoded.data(), partial_encoded.size(), n_embd);
        CHECK(partial_decoded.chunk_index == i && partial_decoded.token_start == start &&
              partial_decoded.token_end == end);
        CHECK(partial_decoded.partial.partial == partial.partial.partial);
    }
    CHECK(std::memcmp(rebuilt_activations.data(), full.activations.data(),
                      full.activations.size() * sizeof(float)) == 0);
    for (size_t i = 0; i < full.assignments.size(); ++i) {
        CHECK(std::memcmp(rebuilt_weights[i].data(), full.assignments[i].weights.data(),
                          total_tokens * sizeof(float)) == 0);
    }
}

static void test_expert_dispatch_non_finite_rejected() {
    pipe_expert_dispatch_req request;
    request.layer = 1;
    request.n_tokens = 1;
    request.assignments = { { 2, { std::numeric_limits<float>::quiet_NaN() } } };
    request.activations = { 1.0f, 2.0f };
    const std::vector<uint8_t> request_encoded = pipe_encode_expert_dispatch_req(request);
    CHECK_THROWS_PROTO(
        pipe_decode_expert_dispatch_req(request_encoded.data(), request_encoded.size(), 2),
        PIPE_ERR_BAD_FRAME);

    pipe_expert_dispatch_begin begin;
    begin.layer = request.layer;
    begin.n_tokens = request.n_tokens;
    begin.assignments = request.assignments;
    const std::vector<uint8_t> begin_encoded = pipe_encode_expert_dispatch_begin(begin);
    CHECK_THROWS_PROTO(
        pipe_decode_expert_dispatch_begin(begin_encoded.data(), begin_encoded.size()),
        PIPE_ERR_BAD_FRAME);

    pipe_expert_dispatch_acts acts;
    acts.activations = { std::numeric_limits<float>::quiet_NaN(), 1.0f };
    const std::vector<uint8_t> encoded = pipe_encode_expert_dispatch_acts(acts);
    CHECK_THROWS_PROTO(
        pipe_decode_expert_dispatch_acts(encoded.data(), encoded.size(), 1, 2),
        PIPE_ERR_BAD_FRAME);
    pipe_expert_dispatch_acts_publish publish;
    publish.n_subscribers = 1;
    publish.activations = acts.activations;
    const std::vector<uint8_t> publish_encoded =
        pipe_encode_expert_dispatch_acts_publish(publish);
    CHECK_THROWS_PROTO(
        pipe_decode_expert_dispatch_acts_publish(
            publish_encoded.data(), publish_encoded.size(), 1, 2),
        PIPE_ERR_BAD_FRAME);
}

// ---------------------------------------------------------------------------
// prepacked expert-dispatch parity (plan_requests() pack-once path)
//
// pipe_encode_expert_dispatch_req/chunk/acts_prepacked() must produce frames
// byte-identical to the original f32-in encoders for the SAME logical
// request, since plan_requests() now packs a layer's activations once and
// slices/gathers the packed bytes instead of re-packing per worker/chunk.
//
// DTYPE SEAM: expert_wire_mode() in pipe-protocol.cpp caches WP_EXPERT_WIRE
// in a function-local `static const`, resolved once on the first call and
// never reset for the life of the process. This function itself is dtype-
// agnostic -- it just calls pipe_expert_wire_dtype()/row_bytes()/pack_matrix()
// and compares old vs. new encoder output for whatever dtype THIS PROCESS
// resolved to. main() runs it directly once (covers the default, f32) and
// then re-execs this binary with WP_EXPERT_WIRE=bf16/q8_0/ml8_4 and
// --prepacked-subtest, one fresh process per dtype, so each actually
// exercises a different wire format instead of re-checking the cached one.
static void test_expert_dispatch_prepacked_parity() {
    std::mt19937 rng(20260925u);
    std::uniform_real_distribution<float> weight_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> act_dist(-8.0f, 8.0f);

    // Multiple of 32: valid row width for every WP_EXPERT_WIRE dtype,
    // including the block ones (q8_0, ml8_4), which is what makes whole-
    // matrix packing + row slicing agree with per-row packing at all.
    const int32_t n_embd = 64;
    const uint32_t token_counts[] = { 1, 7, 64, 300 };

    for (uint32_t n_tokens : token_counts) {
        std::vector<float> activations((size_t) n_tokens * (size_t) n_embd);
        for (size_t i = 0; i < activations.size(); ++i) {
            const unsigned roll = rng() % 8;
            if (roll == 0) {
                activations[i] = 0.0f;               // exact zero
            } else if (roll == 1) {
                activations[i] = act_dist(rng) * 1e4f; // large magnitude
            } else {
                activations[i] = act_dist(rng);
            }
        }

        const int n_assignments = 1 + (int) (rng() % 5); // 1-5 assignments
        std::vector<pipe_expert_assignment> assignments((size_t) n_assignments);
        for (int a = 0; a < n_assignments; ++a) {
            assignments[(size_t) a].expert_id = a;
            assignments[(size_t) a].weights.resize(n_tokens);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                assignments[(size_t) a].weights[t] = weight_dist(rng);
            }
        }
        const float   swiglu_clamp = 3.5f;
        const int32_t layer        = 11;

        const uint64_t row_bytes = pipe_expert_wire_row_bytes(n_embd);
        std::vector<uint8_t> packed_all((size_t) n_tokens * (size_t) row_bytes);
        pipe_expert_wire_pack_matrix(packed_all.data(), activations.data(), n_tokens, n_embd);

        // (a) whole-matrix prepacked request == old f32-in request.
        {
            pipe_expert_dispatch_req full;
            full.layer        = layer;
            full.n_tokens      = n_tokens;
            full.assignments   = assignments;
            full.swiglu_clamp  = swiglu_clamp;
            full.activations   = activations;
            const std::vector<uint8_t> old_bytes = pipe_encode_expert_dispatch_req(full);
            const std::vector<uint8_t> new_bytes = pipe_encode_expert_dispatch_req_prepacked(
                layer, n_tokens, n_embd, assignments, swiglu_clamp,
                packed_all.data(), packed_all.size());
            CHECK(old_bytes == new_bytes);
        }

        // (b) a chunk built from a row slice of the whole-matrix pack == the
        // old chunk encoder run on the copied rows, for several chunk widths.
        for (uint32_t chunk_count : { 1u, 2u, 3u, 4u }) {
            if (chunk_count > n_tokens) {
                continue;
            }
            const uint32_t chunk_rows = n_tokens / chunk_count;
            for (uint32_t ci = 0; ci < chunk_count; ++ci) {
                const uint32_t start = ci * chunk_rows;
                const uint32_t end   = ci + 1 == chunk_count ? n_tokens : start + chunk_rows;

                std::vector<pipe_expert_assignment> sliced;
                sliced.reserve(assignments.size());
                for (const pipe_expert_assignment & a : assignments) {
                    pipe_expert_assignment s;
                    s.expert_id = a.expert_id;
                    s.weights.assign(a.weights.begin() + start, a.weights.begin() + end);
                    sliced.push_back(s);
                }

                pipe_expert_dispatch_chunk old_chunk;
                old_chunk.chunk_index         = ci;
                old_chunk.chunk_count         = chunk_count;
                old_chunk.total_tokens        = n_tokens;
                old_chunk.token_start         = start;
                old_chunk.token_end           = end;
                old_chunk.request.layer       = layer;
                old_chunk.request.n_tokens    = end - start;
                old_chunk.request.swiglu_clamp = swiglu_clamp;
                old_chunk.request.assignments = sliced;
                old_chunk.request.activations.assign(
                    activations.begin() + (size_t) start * n_embd,
                    activations.begin() + (size_t) end * n_embd);
                const std::vector<uint8_t> old_bytes = pipe_encode_expert_dispatch_chunk(old_chunk);

                std::vector<uint8_t> new_bytes;
                pipe_encode_expert_dispatch_chunk_prepacked(
                    new_bytes, ci, chunk_count, n_tokens, start, end, layer, n_embd,
                    sliced, swiglu_clamp,
                    packed_all.data() + (size_t) start * row_bytes,
                    (size_t) (end - start) * row_bytes);

                CHECK(old_bytes == new_bytes);

                // decode also agrees, i.e. the new frame is not just the same
                // length by coincidence.
                const pipe_expert_dispatch_chunk decoded =
                    pipe_decode_expert_dispatch_chunk(new_bytes.data(), new_bytes.size(), n_embd);
                CHECK(decoded.token_start == start && decoded.token_end == end);
                CHECK(decoded.request.activations.size() == (size_t) (end - start) * n_embd);
            }
        }

        // (c) a gathered-rows frame == the old path run on gathered f32 rows.
        if (n_tokens >= 3) {
            std::vector<uint32_t> needed;
            for (uint32_t t = 0; t < n_tokens; t += 2) { // deterministic subset
                needed.push_back(t);
            }
            const size_t rows = needed.size();

            std::vector<pipe_expert_assignment> compact;
            compact.reserve(assignments.size());
            for (const pipe_expert_assignment & a : assignments) {
                pipe_expert_assignment c;
                c.expert_id = a.expert_id;
                c.weights.resize(rows);
                for (size_t r = 0; r < rows; ++r) {
                    c.weights[r] = a.weights[needed[r]];
                }
                compact.push_back(c);
            }

            pipe_expert_dispatch_req gathered_old;
            gathered_old.layer        = layer;
            gathered_old.n_tokens      = (uint32_t) rows;
            gathered_old.swiglu_clamp  = swiglu_clamp;
            gathered_old.assignments   = compact;
            gathered_old.activations.resize(rows * (size_t) n_embd);
            for (size_t r = 0; r < rows; ++r) {
                std::copy(activations.begin() + (size_t) needed[r] * n_embd,
                          activations.begin() + (size_t) (needed[r] + 1) * n_embd,
                          gathered_old.activations.begin() + (ptrdiff_t) (r * (size_t) n_embd));
            }
            const std::vector<uint8_t> old_bytes = pipe_encode_expert_dispatch_req(gathered_old);

            std::vector<uint8_t> gathered_packed(rows * (size_t) row_bytes);
            for (size_t r = 0; r < rows; ++r) {
                std::memcpy(gathered_packed.data() + r * row_bytes,
                            packed_all.data() + (size_t) needed[r] * row_bytes,
                            (size_t) row_bytes);
            }
            const std::vector<uint8_t> new_bytes = pipe_encode_expert_dispatch_req_prepacked(
                layer, (uint32_t) rows, n_embd, compact, swiglu_clamp,
                gathered_packed.data(), gathered_packed.size());
            CHECK(old_bytes == new_bytes);
        }

        // (d) ACTS-prepacked (split_wire path) parity.
        {
            pipe_expert_dispatch_acts acts_old;
            acts_old.activations = activations;
            const std::vector<uint8_t> old_bytes = pipe_encode_expert_dispatch_acts(acts_old);
            const std::vector<uint8_t> new_bytes = pipe_encode_expert_dispatch_acts_prepacked(
                n_tokens, n_embd, packed_all.data(), packed_all.size());
            CHECK(old_bytes == new_bytes);
        }

        // A packed-length mismatch is rejected exactly like the other
        // encoders reject a malformed size, not silently truncated/padded.
        CHECK_THROWS_PROTO(
            pipe_encode_expert_dispatch_req_prepacked(
                layer, n_tokens, n_embd, assignments, swiglu_clamp,
                packed_all.data(), packed_all.size() - 1),
            PIPE_ERR_BAD_FRAME);
    }
}

#ifndef _WIN32
// Runs test_expert_dispatch_prepacked_parity() in a FRESH process with
// WP_EXPERT_WIRE=<dtype>. fork() alone is not enough -- it copies whatever
// pipe-protocol.cpp's cached expert_wire_mode() static already resolved to
// in the parent, so only a re-exec (a genuinely new process image, static
// storage reinitialised) makes the child actually pick up a different dtype.
static void run_prepacked_parity_subprocess(const char * dtype) {
    const pid_t pid = fork();
    if (pid < 0) {
        std::fprintf(stderr, "FAIL: fork() failed for WP_EXPERT_WIRE=%s prepacked subtest\n", dtype);
        ++g_failed;
        return;
    }
    if (pid == 0) {
        setenv("WP_EXPERT_WIRE", dtype, 1);
        // HARD NO-GPU CONSTRAINT for this test binary: ml8_4 packing prefers
        // ggml_cuda_expert_wire_pack_ml8_4() (allreduce.cu) when a HIP/CUDA
        // device is visible, and this binary links ggml, which pulls the HIP
        // backend in on a HIP build. Hiding every device makes
        // cudaGetDevice() fail up front (allreduce.cu:1156), so the weak
        // symbol's real implementation returns false before touching any
        // device -- no context, no allocation, no kernel -- and
        // expert_wire_pack_ml8_4() falls back to the CPU path in
        // pipe-protocol.cpp, which is what this test is required to exercise
        // and compare byte-for-byte anyway.
        setenv("HIP_VISIBLE_DEVICES", "", 1);
        setenv("CUDA_VISIBLE_DEVICES", "", 1);
        setenv("ROCR_VISIBLE_DEVICES", "", 1);
        execl("/proc/self/exe", "test-pipe-protocol", "--prepacked-subtest", (char *) nullptr);
        _exit(127); // exec failed
    }
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr,
            "FAIL: prepacked parity subtest failed for WP_EXPERT_WIRE=%s (waitpid status=%d)\n",
            dtype, status);
        ++g_failed;
    }
}
#endif

static void test_token_roundtrip() {
    // empty
    {
        pipe_token r; // n_tokens = 0
        std::vector<uint8_t> enc = pipe_encode_token(r);
        pipe_token d = pipe_decode_token(enc.data(), enc.size());
        CHECK(d.token_ids.empty());
    }
    // normal
    {
        pipe_token r;
        r.token_ids = {1, 2999, -5, 128000};
        std::vector<uint8_t> enc = pipe_encode_token(r);
        pipe_token d = pipe_decode_token(enc.data(), enc.size());
        CHECK(d.token_ids == r.token_ids);

        std::vector<uint8_t> trunc(enc.begin(), enc.end() - 1);
        CHECK_THROWS_PROTO(pipe_decode_token(trunc.data(), trunc.size()), PIPE_ERR_BAD_FRAME);
    }
}

static void test_error_roundtrip() {
    pipe_error r;
    r.code = PIPE_ERR_HELLO;
    r.msg  = "stage-set inconsistent: gap at layer 10";
    std::vector<uint8_t> enc = pipe_encode_error(r);
    pipe_error d = pipe_decode_error(enc.data(), enc.size());
    CHECK(d.code == r.code);
    CHECK(d.msg  == r.msg);

    // empty msg
    pipe_error e2; e2.code = PIPE_ERR_GENERIC;
    std::vector<uint8_t> enc2 = pipe_encode_error(e2);
    pipe_error d2 = pipe_decode_error(enc2.data(), enc2.size());
    CHECK(d2.msg.empty());
}

// ---------------------------------------------------------------------------
// endianness: decode a hand-built little-endian HELLO byte string

static void test_endianness_explicit() {
    // role=2 (tail), first=57, last=77, n_layer=78, n_embd=6144, F32, hash=0x01020304
    std::vector<uint8_t> buf;
    put_u32(buf, 2);
    put_i32(buf, 57);
    put_i32(buf, 77);
    put_i32(buf, 78);
    put_i32(buf, 6144);
    put_i32(buf, 0);
    put_u32(buf, 0x01020304u);
    CHECK(buf.size() == pipe_hello::WIRE_SIZE);

    pipe_hello h = pipe_decode_hello(buf.data(), buf.size());
    CHECK(h.role        == PIPE_ROLE_TAIL);
    CHECK(h.layer_first == 57);
    CHECK(h.layer_last  == 77);
    CHECK(h.n_layer     == 78);
    CHECK(h.n_embd      == 6144);
    CHECK(h.hidden_type == PIPE_HIDDEN_F32);
    CHECK(h.model_hash  == 0x01020304u);
}

// ---------------------------------------------------------------------------
// HELLO mismatch matrix: each inconsistent case must be rejected at connect

static pipe_hello good_peer() {
    pipe_hello p;
    p.role        = PIPE_ROLE_TAIL;
    p.layer_first = 57;
    p.layer_last  = 77;
    p.n_layer     = 78;
    p.n_embd      = 6144;
    p.hidden_type = PIPE_HIDDEN_F32;
    p.model_hash  = 0x1234;
    return p;
}

static void test_hello_mismatch_matrix() {
    const int32_t n_layer = 78;
    const int32_t n_embd  = 6144;
    const int32_t ht      = PIPE_HIDDEN_F32;

    // baseline consistent 2-stage set: head [0,56] + tail [57,77] -> accepted
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 77}};
        pipe_hello p = good_peer();
        bool ok = true;
        try {
            pipe_validate_hello(p, n_layer, n_embd, ht, stages);
        } catch (const pipe_protocol_error &) { ok = false; }
        CHECK(ok);
    }

    // gap between bands: head [0,55], tail [57,77] -> layer 56 unowned
    {
        std::vector<llama_pipeline_stage> stages = {{0, 55}, {57, 77}};
        CHECK_THROWS_PROTO(pipe_validate_hello(good_peer(), n_layer, n_embd, ht, stages),
                           PIPE_ERR_HELLO);
    }

    // overlapping bands: head [0,57], tail [57,77] -> layer 57 owned twice
    {
        std::vector<llama_pipeline_stage> stages = {{0, 57}, {57, 77}};
        CHECK_THROWS_PROTO(pipe_validate_hello(good_peer(), n_layer, n_embd, ht, stages),
                           PIPE_ERR_HELLO);
    }

    // peer band not in the agreed set (e.g. a third unexpected stage)
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 77}};
        pipe_hello p = good_peer();
        p.layer_first = 10; p.layer_last = 20; // not in stages
        CHECK_THROWS_PROTO(pipe_validate_hello(p, n_layer, n_embd, ht, stages), PIPE_ERR_HELLO);
    }

    // n_embd mismatch
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 77}};
        CHECK_THROWS_PROTO(pipe_validate_hello(good_peer(), n_layer, /*our_n_embd=*/4096, ht, stages),
                           PIPE_ERR_HELLO);
    }

    // n_layer mismatch
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 77}};
        CHECK_THROWS_PROTO(pipe_validate_hello(good_peer(), /*our_n_layer=*/80, n_embd, ht, stages),
                           PIPE_ERR_HELLO);
    }

    // hidden_type mismatch
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 77}};
        CHECK_THROWS_PROTO(pipe_validate_hello(good_peer(), n_layer, n_embd, PIPE_HIDDEN_F16, stages),
                           PIPE_ERR_HELLO);
    }

    // tail missing: stages do not reach n_layer-1
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 70}};
        pipe_hello p = good_peer();
        p.layer_last = 70;
        CHECK_THROWS_PROTO(pipe_validate_hello(p, n_layer, n_embd, ht, stages), PIPE_ERR_HELLO);
    }

    // unknown hidden_type in the peer HELLO -> rejected before any sizing
    {
        std::vector<llama_pipeline_stage> stages = {{0, 56}, {57, 77}};
        pipe_hello p = good_peer();
        p.hidden_type = 99;
        CHECK_THROWS_PROTO(pipe_validate_hello(p, n_layer, n_embd, 99, stages), PIPE_ERR_HELLO);
    }
}

// ---------------------------------------------------------------------------
// expert prefetch hint (PIPE_VERSION 5)

static void test_expert_prefetch_hint_roundtrip() {
    pipe_expert_prefetch_hint h;
    h.layer      = 2;
    h.expert_ids = { 0, 7, 8, 84, 255 };

    const std::vector<uint8_t> enc = pipe_encode_expert_prefetch_hint(h);
    CHECK(enc.size() == 12 + 5 * 4);

    const pipe_expert_prefetch_hint d =
        pipe_decode_expert_prefetch_hint(enc.data(), enc.size());
    CHECK(d.layer == h.layer);
    CHECK(d.provenance == h.provenance);
    CHECK(d.expert_ids == h.expert_ids);

    // Layer 0 is a real hash layer, not a sentinel -- it must encode.
    pipe_expert_prefetch_hint zero;
    zero.layer      = 0;
    zero.expert_ids = { 3 };
    const std::vector<uint8_t> zenc = pipe_encode_expert_prefetch_hint(zero);
    CHECK(pipe_decode_expert_prefetch_hint(zenc.data(), zenc.size()).layer == 0);
}

static void test_expert_score_summary_roundtrip() {
    pipe_expert_score_summary s;
    s.layer        = 5;
    s.expert_first = 256;
    s.scores       = { 0, 1, 128, 255 };

    const std::vector<uint8_t> enc = pipe_encode_expert_score_summary(s);
    CHECK(enc.size() == 12 + 4);
    const pipe_expert_score_summary d =
        pipe_decode_expert_score_summary(enc.data(), enc.size());
    CHECK(d.layer == s.layer);
    CHECK(d.expert_first == s.expert_first);
    CHECK(d.scores == s.scores);

    // A count that does not match the payload must be rejected.
    std::vector<uint8_t> bad = enc;
    bad.pop_back();
    bool threw = false;
    try {
        (void) pipe_decode_expert_score_summary(bad.data(), bad.size());
    } catch (const pipe_protocol_error &) {
        threw = true;
    }
    CHECK(threw);
}

static void test_expert_prefetch_hint_rejects() {
    // Encode side: the caller must not manufacture a frame the worker will
    // reject, because a hint has no response and the failure would be silent.
    {
        pipe_expert_prefetch_hint h;
        h.layer      = -1;
        h.expert_ids = { 1 };
        CHECK_THROWS_PROTO(pipe_encode_expert_prefetch_hint(h), PIPE_ERR_BAD_FRAME);
    }
    {
        pipe_expert_prefetch_hint h;   // empty set is "do not send", not a valid frame
        h.layer = 0;
        CHECK_THROWS_PROTO(pipe_encode_expert_prefetch_hint(h), PIPE_ERR_BAD_FRAME);
    }
    {
        pipe_expert_prefetch_hint h;
        h.layer      = 0;
        h.expert_ids = { 5, 5 };       // duplicate: would double-count a page-in
        CHECK_THROWS_PROTO(pipe_encode_expert_prefetch_hint(h), PIPE_ERR_BAD_FRAME);
    }
    {
        pipe_expert_prefetch_hint h;
        h.layer      = 0;
        h.expert_ids = { 9, 2 };       // descending: loses the sequential read order
        CHECK_THROWS_PROTO(pipe_encode_expert_prefetch_hint(h), PIPE_ERR_BAD_FRAME);
    }
    {
        pipe_expert_prefetch_hint h;
        h.layer      = 0;
        h.expert_ids = { -1 };
        CHECK_THROWS_PROTO(pipe_encode_expert_prefetch_hint(h), PIPE_ERR_BAD_FRAME);
    }

    // Decode side: hand-built little-endian payloads, since a hostile or stale
    // peer does not go through our encoder.
    {
        std::vector<uint8_t> v;
        put_i32(v, 0);
        put_u32(v, 0);                 // n_experts = 0
        CHECK_THROWS_PROTO(pipe_decode_expert_prefetch_hint(v.data(), v.size()),
                           PIPE_ERR_BAD_FRAME);
    }
    {
        std::vector<uint8_t> v;
        put_i32(v, 0);
        put_u32(v, 3);                 // claims 3, carries 2
        put_i32(v, 1);
        put_i32(v, 2);
        CHECK_THROWS_PROTO(pipe_decode_expert_prefetch_hint(v.data(), v.size()),
                           PIPE_ERR_BAD_FRAME);
    }
    {
        std::vector<uint8_t> v;
        put_i32(v, 1);
        put_u32(v, 2);
        put_i32(v, 4);
        put_i32(v, 4);                 // duplicate on the wire
        CHECK_THROWS_PROTO(pipe_decode_expert_prefetch_hint(v.data(), v.size()),
                           PIPE_ERR_BAD_FRAME);
    }
    {
        std::vector<uint8_t> v;
        put_i32(v, 1);
        put_u32(v, 2);
        put_i32(v, 4);
        put_i32(v, 1);                 // descending on the wire
        CHECK_THROWS_PROTO(pipe_decode_expert_prefetch_hint(v.data(), v.size()),
                           PIPE_ERR_BAD_FRAME);
    }
    {
        std::vector<uint8_t> v;
        put_i32(v, 0);
        put_u32(v, 1);
        put_i32(v, -3);                // negative id
        CHECK_THROWS_PROTO(pipe_decode_expert_prefetch_hint(v.data(), v.size()),
                           PIPE_ERR_BAD_FRAME);
    }
    {
        std::vector<uint8_t> v;
        put_i32(v, 0);                 // header only, no count
        CHECK_THROWS_PROTO(pipe_decode_expert_prefetch_hint(v.data(), v.size()),
                           PIPE_ERR_BAD_FRAME);
    }
}

// ---------------------------------------------------------------------------

static void test_segment_roundtrip() {
    pipe_segment_hello hello;
    hello.segment_id = 2;
    hello.layer_first = 24;
    hello.layer_last = 35;
    hello.model_identity_sha256 = "sha256:dense-segment-model";
    hello.n_embd = 8;
    hello.n_vocab = 32;
    hello.capabilities = PIPE_SEGMENT_CAP_FWD | PIPE_SEGMENT_CAP_KV_TRIM |
                         PIPE_SEGMENT_CAP_RECURRENT;
    hello.cache_epoch = 17;
    hello.terminal_kind = PIPE_SEGMENT_TERMINAL_HIDDEN;

    const std::vector<uint8_t> hello_enc = pipe_encode_segment_hello(hello);
    const pipe_segment_hello hello_dec =
        pipe_decode_segment_hello(hello_enc.data(), hello_enc.size());
    CHECK(hello_dec.segment_id == hello.segment_id);
    CHECK(hello_dec.layer_first == hello.layer_first);
    CHECK(hello_dec.layer_last == hello.layer_last);
    CHECK(hello_dec.model_identity_sha256 == hello.model_identity_sha256);
    CHECK(hello_dec.n_embd == hello.n_embd);
    CHECK(hello_dec.n_vocab == hello.n_vocab);
    CHECK(hello_dec.capabilities == hello.capabilities);
    CHECK(hello_dec.cache_epoch == hello.cache_epoch);
    CHECK(hello_dec.terminal_kind == hello.terminal_kind);

    // logits-on-head: an unknown terminal kind must be rejected, not defaulted
    {
        pipe_segment_hello bad = hello;
        bad.terminal_kind = 99;
        CHECK_THROWS_PROTO(pipe_encode_segment_hello(bad), PIPE_ERR_HELLO);
    }

    // interior taps: a request carrying taps must round-trip exactly
    {
        pipe_segment_hello taps = hello;
        taps.tap_layers = { 26, 31 };
        const std::vector<uint8_t> enc = pipe_encode_segment_hello(taps);
        const pipe_segment_hello dec = pipe_decode_segment_hello(enc.data(), enc.size());
        CHECK(dec.tap_layers == taps.tap_layers);
        // the rest of the payload must survive the new variable-length tail
        CHECK(dec.model_identity_sha256 == taps.model_identity_sha256);
        CHECK(dec.terminal_kind == taps.terminal_kind);
        CHECK(dec.cache_epoch == taps.cache_epoch);
    }

    // interior taps: outside the declared band is unserveable, so reject it
    {
        pipe_segment_hello bad = hello;
        bad.tap_layers = { 99 };
        CHECK_THROWS_PROTO(pipe_encode_segment_hello(bad), PIPE_ERR_HELLO);
    }

    // interior taps: the ascending/unique order is the wire contract -- the response
    // carries no per-block layer id, so both peers derive the mapping from this list
    {
        pipe_segment_hello bad = hello;
        bad.tap_layers = { 31, 26 };
        CHECK_THROWS_PROTO(pipe_encode_segment_hello(bad), PIPE_ERR_HELLO);

        bad.tap_layers = { 26, 26 };
        CHECK_THROWS_PROTO(pipe_encode_segment_hello(bad), PIPE_ERR_HELLO);
    }

    // nextn sideband: the need flag must survive the tap list, which sits between it and
    // the fixed header, and it must round-trip in BOTH states -- "not needed" is the
    // production default and is the whole point of the field
    {
        pipe_segment_hello need = hello;
        need.nextn_need = 1;
        need.tap_layers = { 26, 31 };
        const std::vector<uint8_t> enc = pipe_encode_segment_hello(need);
        const pipe_segment_hello dec = pipe_decode_segment_hello(enc.data(), enc.size());
        CHECK(dec.nextn_need == 1);
        CHECK(dec.tap_layers == need.tap_layers);
        CHECK(dec.model_identity_sha256 == need.model_identity_sha256);

        CHECK(pipe_decode_segment_hello(hello_enc.data(), hello_enc.size()).nextn_need == 0);

        // a boolean on the wire, not an enum: anything but 0/1 is a peer we do not
        // understand, and guessing "truthy" would ship a duplicate run per token
        pipe_segment_hello bad = hello;
        bad.nextn_need = 2;
        CHECK_THROWS_PROTO(pipe_encode_segment_hello(bad), PIPE_ERR_HELLO);
    }

    const pipe_segment_hello_ack hello_ack{ PIPE_SEGMENT_HELLO_VERSION, true, 32, 16,
                                            PIPE_SEGMENT_TERMINAL_HIDDEN, 8, "" };
    const std::vector<uint8_t> hello_ack_enc = pipe_encode_segment_hello_ack(hello_ack);
    const pipe_segment_hello_ack hello_ack_dec =
        pipe_decode_segment_hello_ack(hello_ack_enc.data(), hello_ack_enc.size());
    CHECK(hello_ack_dec.accepted);
    CHECK(hello_ack_dec.terminal_kind == PIPE_SEGMENT_TERMINAL_HIDDEN);
    CHECK(hello_ack_dec.terminal_width == 8);

    const pipe_segment_hello_ack logits_ack{ PIPE_SEGMENT_HELLO_VERSION, true, 32, 16,
                                             PIPE_SEGMENT_TERMINAL_LOGITS, 32, "" };
    const std::vector<uint8_t> logits_ack_enc = pipe_encode_segment_hello_ack(logits_ack);
    const pipe_segment_hello_ack logits_ack_dec =
        pipe_decode_segment_hello_ack(logits_ack_enc.data(), logits_ack_enc.size());
    CHECK(logits_ack_dec.terminal_kind == PIPE_SEGMENT_TERMINAL_LOGITS);
    CHECK(logits_ack_dec.terminal_width == 32);

    // interior taps: the ACK echo and its width must round-trip alongside `reason`,
    // which is the other variable-length tail in this payload
    {
        pipe_segment_hello_ack tap_ack = hello_ack;
        tap_ack.tap_layers = { 26, 31 };
        tap_ack.tap_width  = 8;
        const std::vector<uint8_t> enc = pipe_encode_segment_hello_ack(tap_ack);
        const pipe_segment_hello_ack dec =
            pipe_decode_segment_hello_ack(enc.data(), enc.size());
        CHECK(dec.tap_layers == tap_ack.tap_layers);
        CHECK(dec.tap_width == 8);
        CHECK(dec.terminal_width == 8);
        CHECK(dec.reason.empty());

        // a tap list with no width cannot be sliced, so it must not encode
        pipe_segment_hello_ack bad = tap_ack;
        bad.tap_width = 0;
        CHECK_THROWS_PROTO(pipe_encode_segment_hello_ack(bad), PIPE_ERR_HELLO);
    }

    // nextn sideband: the ACK's answer must round-trip past BOTH variable-length tails
    // (taps, then reason). The default ACK above answers 0, which is the arm where the
    // sideband costs nothing.
    {
        CHECK(hello_ack_dec.nextn_width == 0);

        pipe_segment_hello_ack nextn_ack = hello_ack;
        nextn_ack.nextn_width = 8;
        nextn_ack.tap_layers  = { 26, 31 };
        nextn_ack.tap_width   = 8;
        const std::vector<uint8_t> enc = pipe_encode_segment_hello_ack(nextn_ack);
        const pipe_segment_hello_ack dec =
            pipe_decode_segment_hello_ack(enc.data(), enc.size());
        CHECK(dec.nextn_width == 8);
        CHECK(dec.tap_width == 8);
        CHECK(dec.tap_layers == nextn_ack.tap_layers);
        CHECK(dec.terminal_width == 8);
        CHECK(dec.reason.empty());
    }

    pipe_segment_fwd_req request;
    request.session_id = 9;
    request.seq_id = 42;
    request.n_tokens = 2;
    request.n_pos_per_token = 2;
    request.n_seqs = 1;
    request.positions = { 4, 0, 5, 0 };
    request.seq_token_counts = { 2 };
    request.activations = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
        8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    };
    const std::vector<uint8_t> request_enc = pipe_encode_segment_fwd_req(request, 8);
    const pipe_segment_fwd_req request_dec =
        pipe_decode_segment_fwd_req(request_enc.data(), request_enc.size(), 8);
    CHECK(request_dec.session_id == request.session_id);
    CHECK(request_dec.seq_id == request.seq_id);
    CHECK(request_dec.positions == request.positions);
    CHECK(request_dec.seq_token_counts == request.seq_token_counts);
    CHECK(request_dec.activations == request.activations);

    pipe_segment_fwd_resp response;
    response.session_id = request.session_id;
    response.seq_id = request.seq_id;
    response.n_tokens = request.n_tokens;
    response.output_width = 8;
    response.nextn_width = 0;
    response.activations = request.activations;
    const std::vector<uint8_t> response_enc = pipe_encode_segment_fwd_resp(response);
    const pipe_segment_fwd_resp response_dec =
        pipe_decode_segment_fwd_resp(response_enc.data(), response_enc.size(), 8, 0, 0, 0);
    CHECK(response_dec.session_id == response.session_id);
    CHECK(response_dec.seq_id == response.seq_id);
    CHECK(response_dec.activations == response.activations);

    // interior taps ride the forward response as N concatenated [n_tokens, tap_width]
    // blocks, after `nextn`. n_tokens = 2 and tap_width = 8 here, two taps.
    {
        pipe_segment_fwd_resp taps = response;
        taps.tap_width = 8;
        taps.n_taps    = 2;
        taps.taps.assign((size_t) taps.n_tokens * taps.tap_width * taps.n_taps, 0.0f);
        for (size_t i = 0; i < taps.taps.size(); ++i) {
            taps.taps[i] = (float) (100 + i);
        }
        const std::vector<uint8_t> enc = pipe_encode_segment_fwd_resp(taps);
        const pipe_segment_fwd_resp dec =
            pipe_decode_segment_fwd_resp(enc.data(), enc.size(), 8, 0, 8, 2);
        CHECK(dec.tap_width == 8);
        CHECK(dec.n_taps == 2);
        CHECK(dec.taps == taps.taps);
        CHECK(dec.activations == taps.activations);

        // A peer that quietly stopped extracting is the failure this feature must never
        // allow: it changes no verified token, so only the decoder can catch it.
        CHECK_THROWS_PROTO(
            pipe_decode_segment_fwd_resp(enc.data(), enc.size(), 8, 0, 8, 1),
            PIPE_ERR_BAD_FRAME);
        CHECK_THROWS_PROTO(
            pipe_decode_segment_fwd_resp(enc.data(), enc.size(), 8, 0, 0, 0),
            PIPE_ERR_BAD_FRAME);
    }

    // NEXTN WIRE DEDUP. This block is the whole point of PIPE v12, so it asserts BYTES,
    // not just field values: the saving is invisible in a field-by-field round-trip.
    {
        // (a) the un-deduped shape, for the byte baseline: nextn is a second full run
        pipe_segment_fwd_resp both = response;
        both.nextn_width = 8;
        both.nextn.assign((size_t) both.n_tokens * 8, 7.0f);
        const std::vector<uint8_t> both_enc = pipe_encode_segment_fwd_resp(both);
        const pipe_segment_fwd_resp both_dec =
            pipe_decode_segment_fwd_resp(both_enc.data(), both_enc.size(), 8, 8, 0, 0);
        CHECK(both_dec.nextn_aliased == 0);
        CHECK(both_dec.nextn == both.nextn);

        // (b) aliased: same negotiated width, but the run is OFF THE WIRE. The frame
        // must shrink by exactly one [n_tokens, nextn_width] f32 block.
        pipe_segment_fwd_resp aliased = response;
        aliased.nextn_width   = 8;
        aliased.nextn_aliased = 1;
        aliased.nextn.clear();
        const std::vector<uint8_t> aliased_enc = pipe_encode_segment_fwd_resp(aliased);
        CHECK(both_enc.size() - aliased_enc.size() ==
              (size_t) response.n_tokens * 8 * sizeof(float));

        // the decoder reports the flag and leaves `nextn` empty -- reconstruction is the
        // client's job, so encode/decode stays a pure byte transform
        const pipe_segment_fwd_resp aliased_dec =
            pipe_decode_segment_fwd_resp(aliased_enc.data(), aliased_enc.size(), 8, 8, 0, 0);
        CHECK(aliased_dec.nextn_aliased == 1);
        CHECK(aliased_dec.nextn.empty());
        CHECK(aliased_dec.nextn_width == 8);
        CHECK(aliased_dec.activations == response.activations);

        // (c) no need negotiated => zero nextn bytes, which is the dspark/no-spec arm.
        // Compare against the baseline to prove the run really is absent.
        CHECK(both_enc.size() - response_enc.size() ==
              (size_t) response.n_tokens * 8 * sizeof(float));

        // (d) a tail that ignored a nextn_width=0 negotiation and appended the run
        // anyway must fail the decode, not silently feed the head 8 floats of taps
        CHECK_THROWS_PROTO(
            pipe_decode_segment_fwd_resp(both_enc.data(), both_enc.size(), 8, 0, 0, 0),
            PIPE_ERR_BAD_FRAME);

        // (e) aliasing is only representable when the two runs have the same shape and a
        // sideband was actually negotiated -- otherwise the head would rebuild a buffer
        // of the wrong width, or one nobody asked for
        pipe_segment_fwd_resp bad = aliased;
        bad.nextn_width = 4;   // != output_width 8
        CHECK_THROWS_PROTO(pipe_encode_segment_fwd_resp(bad), PIPE_ERR_BAD_FRAME);

        bad = aliased;
        bad.nextn_width = 0;   // aliased with no negotiated sideband
        CHECK_THROWS_PROTO(pipe_encode_segment_fwd_resp(bad), PIPE_ERR_BAD_FRAME);

        // and the flag must not be set while the run is still attached: that would
        // encode a length the decoder cannot reproduce
        bad = aliased;
        bad.nextn.assign((size_t) bad.n_tokens * 8, 7.0f);
        CHECK_THROWS_PROTO(pipe_encode_segment_fwd_resp(bad), PIPE_ERR_BAD_FRAME);
    }

    const pipe_segment_ctrl trim = {
        PIPE_SEGMENT_CTRL_VERSION, PIPE_SEGMENT_CTRL_KV_TRIM, 9, 17, 11, "",
    };
    const std::vector<uint8_t> trim_enc = pipe_encode_segment_ctrl(trim);
    const pipe_segment_ctrl trim_dec = pipe_decode_segment_ctrl(trim_enc.data(), trim_enc.size());
    CHECK(trim_dec.control == PIPE_SEGMENT_CTRL_KV_TRIM);
    CHECK(trim_dec.session_id == trim.session_id);
    CHECK(trim_dec.cache_epoch == trim.cache_epoch);
    CHECK(trim_dec.n_past == trim.n_past);

    const pipe_segment_ctrl reuse = {
        PIPE_SEGMENT_CTRL_VERSION, PIPE_SEGMENT_CTRL_PROMPT_REUSE, 9, 17, 11,
        "sha256:prompt-prefix",
    };
    const std::vector<uint8_t> reuse_enc = pipe_encode_segment_ctrl(reuse);
    CHECK(pipe_decode_segment_ctrl(reuse_enc.data(), reuse_enc.size()).prompt_identity_sha256 ==
          reuse.prompt_identity_sha256);

    const pipe_segment_ctrl_ack ack = {
        PIPE_SEGMENT_CTRL_ACK_VERSION, PIPE_SEGMENT_CTRL_KV_TRIM, 9, 17,
        PIPE_SEGMENT_CTRL_APPLIED, 11,
    };
    const std::vector<uint8_t> ack_enc = pipe_encode_segment_ctrl_ack(ack);
    const pipe_segment_ctrl_ack ack_dec = pipe_decode_segment_ctrl_ack(ack_enc.data(), ack_enc.size());
    CHECK(ack_dec.control == ack.control);
    CHECK(ack_dec.session_id == ack.session_id);
    CHECK(ack_dec.cache_epoch == ack.cache_epoch);
    CHECK(ack_dec.status == ack.status);

    // Old-version rejection at the PAYLOAD level, not just the frame header. The segment
    // payloads carry their own versions precisely so a mixed-version pair fails on the
    // first frame that matters rather than mis-slicing it.
    {
        pipe_segment_hello old_hello = hello;
        old_hello.version = PIPE_SEGMENT_HELLO_VERSION - 1;
        CHECK_THROWS_PROTO(pipe_encode_segment_hello(old_hello), PIPE_ERR_HELLO);

        pipe_segment_hello_ack old_ack = hello_ack;
        old_ack.version = PIPE_SEGMENT_HELLO_VERSION - 1;
        CHECK_THROWS_PROTO(pipe_encode_segment_hello_ack(old_ack), PIPE_ERR_HELLO);

        pipe_segment_fwd_resp old_resp = response;
        old_resp.version = PIPE_SEGMENT_FWD_VERSION - 1;
        CHECK_THROWS_PROTO(pipe_encode_segment_fwd_resp(old_resp), PIPE_ERR_BAD_FRAME);
    }

    pipe_segment_fwd_req bad_request = request;
    bad_request.seq_token_counts = { 1 };
    CHECK_THROWS_PROTO(pipe_encode_segment_fwd_req(bad_request, 8), PIPE_ERR_BAD_FRAME);
    const pipe_segment_ctrl bad_reset = {
        PIPE_SEGMENT_CTRL_VERSION, PIPE_SEGMENT_CTRL_RESET, 9, 17, 1, "",
    };
    CHECK_THROWS_PROTO(pipe_encode_segment_ctrl(bad_reset), PIPE_ERR_BAD_FRAME);
}

// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
#ifndef _WIN32
    // Re-exec entry point: see run_prepacked_parity_subprocess() above for
    // why this needs to be a fresh process rather than a second in-process
    // call.
    if (argc > 1 && std::strcmp(argv[1], "--prepacked-subtest") == 0) {
        test_expert_dispatch_prepacked_parity();
        return g_failed == 0 ? 0 : 1;
    }
    if (argc > 2 && std::strcmp(argv[1], "--unpack-threads-subtest") == 0) {
        run_unpack_threads_subtest(argv[2]);
        return g_failed == 0 ? 0 : 1;
    }
#else
    (void) argc;
    (void) argv;
#endif
    test_header_roundtrip();
    test_header_rejects();
    test_wire_compression_roundtrips();
    test_hello_roundtrip();
    test_expert_hello_roundtrip();
#ifndef _WIN32
    test_closed_peer_is_transport_error();
    test_channel_fifo_and_harvest();
#endif
    test_fwd_req_roundtrip();
    test_fwd_req_empty_and_max();
    test_fwd_resp_roundtrip();
    test_expert_partial_f32_default_bit_identical();
    test_expert_partial_f16_roundtrip_tolerance();
    test_expert_partial_dtype_rejects();
    test_expert_partial_ml8_4_keep_packed_roundtrip();
    test_expert_partial_chunk_ml8_4_keep_packed_roundtrip();
    test_expert_wire_ml8_4_scale_escape();
#ifndef _WIN32
    test_expert_wire_unpack_threads_bit_identical();
#endif
    test_expert_dispatch_chunk_roundtrip();
    test_expert_dispatch_non_finite_rejected();
    test_expert_dispatch_prepacked_parity(); // covers the default dtype, f32
#ifndef _WIN32
    run_prepacked_parity_subprocess("bf16");
    run_prepacked_parity_subprocess("q8_0");
    run_prepacked_parity_subprocess("ml8_4");
#endif
    test_token_roundtrip();
    test_error_roundtrip();
    test_endianness_explicit();
    test_hello_mismatch_matrix();
    test_expert_prefetch_hint_roundtrip();
    test_expert_score_summary_roundtrip();
    test_expert_prefetch_hint_rejects();
    test_segment_roundtrip();

    if (g_failed == 0) {
        std::printf("test-pipe-protocol: all tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "test-pipe-protocol: %d check(s) failed\n", g_failed);
    return 1;
}
