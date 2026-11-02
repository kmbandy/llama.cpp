// GGML_OP_TP_ALLREDUCE: two-process tensor-parallel allreduce.
//
// Rank 0 and rank 1 are separate processes, each on its own GPU (no P2P between
// the two cards). Each process holds one partial sum of a row-parallel
// projection; the op returns out = partial_rank0 + partial_rank1 on both ranks.
//
// Exchange region: one POSIX shm object mapped by both processes, registered
// with the local HIP runtime (mapped + portable) so the kernels on each GPU can
// load/store it directly. Layout:
//   [0, 4096)                       header (magic, version, ready, slot_bytes,
//                                   max_blocks, err)
//   [4096, +4*slot_bytes)           data slots, data[rank][slot]  (bf16 wire)
//   [.., +4*MAX_BLOCKS*8)           flags[rank][slot][block]      (uint64)
//
// Protocol (per call; both ranks issue the same sequence of calls):
//   - seq is a device-memory counter, advanced by the last block to finish, so
//     the op is replay-safe in a HIP graph. slot = seq % 8 (TP_AR_SPIN_SLOTS).
//   - Block b publishes its bf16 chunk into data[rank][slot], fences to system
//     scope, then release-stores flags[rank][slot][b] = seq + 1.
//   - Block b spins (thread 0, system-scope acquire) on the peer's flag for the
//     same block, then reads the peer's chunk and writes the sum.
//   - Both ranks compute the sum from the same two bf16 values in the same
//     operand order, so the results are bit-identical.
//   - A spin that exceeds GGML_TP_TIMEOUT_MS sets header.err; the host checks it
//     on every eager dispatch and aborts.
//
// Environment (read once, on first use):
//   GGML_TP_RANK        0 or 1 (required)
//   GGML_TP_SHM         POSIX shm name, e.g. /llama_tp2_<runid> (required)
//   GGML_TP_WIRE        bf16 (default, bit-exact bf16 partials) | q8 (int8 + fp32 scale per
//                       32 elements); must match on both ranks (checked via the header)
//   GGML_TP_SLOT_BYTES  max wire payload per call, multiple of 4096 (default 64 MiB)
//   GGML_TP_TIMEOUT_MS  peer wait timeout (default 30000)

#include "tp-allreduce.cuh"

#if defined(GGML_USE_HIP)

// No FMA contraction in this file: a fused q*s + t would round differently on the two ranks
// (the fused operand depends on the order each rank sums in), and the ranks must be bit-identical.
#pragma clang fp contract(off)

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <string>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr int      TP_AR_THREADS      = 256;
constexpr int      TP_AR_MAX_BLOCKS   = 256;
constexpr int TP_AR_DMA_PAR = 8;       // copy-engine parities (shm slots, staging, events): up to 7 ARs in flight
constexpr int TP_AR_SPIN_SLOTS = 8;    // spin-path shm slots: slot = seq % 8 (spin calls are totally ordered)
constexpr int TP_AR_MAX_SLOTS = 4;     // deferred pending queues (set_deferred / finish slot range)
constexpr int      TP_AR_MIN_BLOCKS   = 4;
constexpr int      TP_AR_MAX_GRID     = 128;
constexpr int      TP_AR_ELEMS_PER_BLOCK = 8192; // grid = clamp(ceil(n / 8192), 4, 128); a function of n only
constexpr int      TP_AR_Q8_GRP       = 32;       // q8 wire: 32 int8 values + one fp32 scale per group
constexpr uint32_t TP_AR_WIRE_BF16    = 0;
constexpr uint32_t TP_AR_WIRE_Q8      = 1;
constexpr uint32_t TP_AR_WIRE_Q6      = 2;   // 6-bit symmetric, fp32 scale per 32 (112 B / 128 elements)
constexpr uint32_t TP_AR_WIRE_Q4R     = 3;   // 4-bit after a 128-point Walsh-Hadamard rotation (80 B / 128)
constexpr uint32_t TP_AR_WIRE_Q5R     = 5;   // 5-bit after the 128-pt WHT, per-32 scale (96 B / 128)
constexpr uint32_t TP_AR_WIRE_Q6R     = 6;   // 6-bit after the 128-pt WHT, per-32 scale (112 B / 128)
constexpr uint32_t TP_AR_WIRE_F32     = 4;   // exact fp32 partials (4 B / element); copy-engine path only (test)
constexpr uint64_t TP_AR_MAGIC        = 0x3252415054504d54ull; // "TMPTPAR2" tag, arbitrary but fixed
constexpr uint32_t TP_AR_VERSION      = 4;
constexpr size_t   TP_AR_HDR_BYTES    = 4096;
constexpr size_t   TP_AR_FLAG_BYTES   = 2ull * TP_AR_SPIN_SLOTS * TP_AR_MAX_BLOCKS * sizeof(uint64_t);
constexpr size_t   TP_AR_DEFAULT_SLOT = 64ull << 20;
constexpr long long TP_AR_DEFAULT_TIMEOUT_MS = 30000;
constexpr long long TP_AR_INIT_TIMEOUT_S     = 600;
// Copy-engine (DMA) transport. Payloads with wire bytes >= dma_min use it; smaller ones keep the spin kernel.
constexpr unsigned long long TP_AR_DEFAULT_DMA_MIN   = 256ull << 10;
constexpr unsigned long long TP_AR_DEFAULT_DMA_CHUNK = 4ull << 20;
constexpr int TP_AR_DMA_MAX_CHUNKS = 127;
constexpr int TP_AR_DMA_ACK = 255;     // flag index of the per-(writer, parity) consumption ack  // flag indices 0..126 per (rank, parity); spin uses 0..127

struct tp_ar_header {
    uint64_t magic;
    uint32_t version;
    uint32_t ready;       // written LAST by rank 0 (release); rank 1 polls it (acquire)
    uint64_t slot_bytes;
    uint32_t max_blocks;
    uint32_t err;         // set by the kernel (system-scope atomic) on peer timeout
    uint32_t wire;        // TP_AR_WIRE_*: rank 0 writes it, rank 1 must match (GGML_TP_WIRE)
    uint32_t wire_small;  // TP_AR_WIRE_* of the spin (small/decode) path: GGML_TP_WIRE_SMALL
    uint64_t dma_min;     // GGML_TP_DMA_MIN_BYTES: path choice must match on both ranks
    uint64_t dma_chunk;   // GGML_TP_DMA_CHUNK_BYTES: flag indexing must match on both ranks
};
static_assert(sizeof(tp_ar_header) <= TP_AR_HDR_BYTES, "tp_ar_header must fit in the header page");

// Layout after the header:
//   spin data  [4 x slot]        data[rank][slot]            (spin path, device seq parity)
//   spin flags [4 x MAX_BLOCKS]  flags[rank][slot][block]
//   dma data   [4 x slot]        data[rank][parity]          (copy-engine path, host call parity)
//   dma flags  [4 x MAX_BLOCKS]  flags[rank][parity][chunk]  (value = host call index + 1)
size_t tp_ar_dma_data_bytes(size_t slot_bytes) { return 2 * TP_AR_DMA_PAR * slot_bytes; }
size_t tp_ar_dma_flag_bytes() { return 2 * TP_AR_DMA_PAR * TP_AR_MAX_BLOCKS * sizeof(uint64_t); }
size_t tp_ar_spin_data_bytes(size_t slot_bytes) { return 2 * TP_AR_SPIN_SLOTS * slot_bytes; }
size_t tp_ar_total_bytes(size_t slot_bytes) {
    return TP_AR_HDR_BYTES + tp_ar_spin_data_bytes(slot_bytes) + TP_AR_FLAG_BYTES + tp_ar_dma_data_bytes(slot_bytes) + tp_ar_dma_flag_bytes();
}
size_t tp_ar_dma_data_off(size_t slot_bytes) { return TP_AR_HDR_BYTES + tp_ar_spin_data_bytes(slot_bytes) + TP_AR_FLAG_BYTES; }
size_t tp_ar_dma_flag_off(size_t slot_bytes) { return tp_ar_dma_data_off(slot_bytes) + tp_ar_dma_data_bytes(slot_bytes); }

// Pending deferred AR (one entry per op launched while the thread is in deferred mode).
struct tp_ar_pending {
    uint64_t     c      = 0;        // DMA: call index (host comm mode waits on its completion)
    int          parity = 0;        // DMA: buffer parity; spin: unused
    bool         spin   = false;    // spin path ran on the spin stream; finish only waits ev
    bool         done   = false;    // unpacked (by finish or by a forced drain)
    cudaEvent_t  ev     = nullptr;  // spin: completion event (from the pool)
    void *       out    = nullptr;
    int64_t      n      = 0;
    ggml_type    type   = GGML_TYPE_F32;
};

struct tp_ar_state {
    bool           ready     = false;
    int            rank      = -1;
    int            device    = -1;
    size_t         slot_bytes = 0;
    size_t         total     = 0;
    tp_ar_header * hdr       = nullptr;   // host view (this process's mapping)
    unsigned char * xchg     = nullptr;   // device view of the same region
    uint64_t *     seq       = nullptr;   // device counter (spin path only)
    unsigned *     done      = nullptr;   // device counter
    unsigned long long timeout_ticks = 0;
    uint32_t       wire      = TP_AR_WIRE_BF16;      // copy-engine (DMA, large) path: GGML_TP_WIRE
    uint32_t       wire_small = TP_AR_WIRE_BF16;     // spin (small, decode) path: GGML_TP_WIRE_SMALL (bf16|q8)
    bool           comm_single = false;              // GGML_TP_COMM_STREAMS=1: tx and rx share one stream
    bool           comm_host   = false;              // GGML_TP_COMM=host: host comm threads, no device-side waits
    long long      timeout_ms  = 30000;
    unsigned long long dma_min   = TP_AR_DEFAULT_DMA_MIN;
    unsigned long long dma_chunk = TP_AR_DEFAULT_DMA_CHUNK;

    // Copy-engine path resources (created in tp_ar_init, all on `device`).
    cudaStream_t   tx = nullptr;        // D2H + publish flags
    cudaStream_t   rx = nullptr;        // peer wait + H2D
    cudaStream_t   spin = nullptr;      // deferred spin kernels (== rx unless comm_host: own stream)
    cudaEvent_t    ev_packed[TP_AR_DMA_PAR]   = {};  // compute: send staging[p] written
    cudaEvent_t    ev_txdone[TP_AR_DMA_PAR]   = {};  // tx: send staging[p] free to overwrite
    cudaEvent_t    ev_rxdone[TP_AR_DMA_PAR]   = {};  // rx: recv staging[p] written, ack published
    cudaEvent_t    ev_unpack[TP_AR_DMA_PAR]   = {};  // compute: recv staging[p] free to overwrite
    cudaEvent_t    ev_spin_last   = nullptr; // last spin kernel (seq owner); recorded on its stream
    bool           have_spin_last = false;
    cudaEvent_t    ev_src         = nullptr; // deferred spin: src produced
    std::vector<cudaEvent_t> ev_pool;   // events for deferred spin entries
    unsigned char * send_stage[TP_AR_DMA_PAR] = {}; // device wire staging (per parity)
    unsigned char * recv_stage[TP_AR_DMA_PAR] = {};
    uint64_t       dcall     = 0;       // host index of DMA calls (both ranks in lockstep)
    tp_ar_pending * live[TP_AR_DMA_PAR] = {};      // DMA entry currently owning staging parity p (not yet unpacked)
};
tp_ar_state g_tp_ar;

// Deferred mode: per-thread slot (-1 = immediate). Queues are per slot, process-wide.
thread_local int g_tp_ar_defer_slot = -1;
void tp_host_comm_start();  // GGML_TP_COMM=host (defined with the host comm machinery below)
std::deque<tp_ar_pending> g_tp_ar_queue[TP_AR_MAX_SLOTS];  // std::deque: push_back keeps live[] pointers valid

uint32_t tp_ar_env_wire_small() {
    const char * e = std::getenv("GGML_TP_WIRE_SMALL");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "bf16") == 0) {
        return TP_AR_WIRE_BF16;
    }
    if (std::strcmp(e, "q8") == 0) {
        return TP_AR_WIRE_Q8;
    }
    if (std::strcmp(e, "f32") == 0) {
        return TP_AR_WIRE_F32;  // only with GGML_TP_WIRE=f32 (all calls take the copy-engine path)
    }
    GGML_ABORT("TP_ALLREDUCE: GGML_TP_WIRE_SMALL='%s' is not one of bf16 | q8 (spin path has no q6/q4r)", e);
}

uint32_t tp_ar_env_wire() {
    const char * e = std::getenv("GGML_TP_WIRE");
    if (e == nullptr || *e == '\0' || std::strcmp(e, "bf16") == 0) {
        return TP_AR_WIRE_BF16;
    }
    if (std::strcmp(e, "q8") == 0) {
        return TP_AR_WIRE_Q8;
    }
    if (std::strcmp(e, "q6") == 0) {
        return TP_AR_WIRE_Q6;
    }
    if (std::strcmp(e, "q4r") == 0) {
        return TP_AR_WIRE_Q4R;
    }
    if (std::strcmp(e, "q5r") == 0) {
        return TP_AR_WIRE_Q5R;
    }
    if (std::strcmp(e, "q6r") == 0) {
        return TP_AR_WIRE_Q6R;
    }
    if (std::strcmp(e, "f32") == 0) {
        return TP_AR_WIRE_F32;
    }
    GGML_ABORT("TP_ALLREDUCE: GGML_TP_WIRE='%s' is not one of bf16 | q8 | q6 | q4r | q5r | q6r | f32", e);
}

long long tp_ar_env_ll(const char * name, long long def) {
    const char * e = std::getenv(name);
    if (e == nullptr || *e == '\0') {
        return def;
    }
    char * end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (end == e || *end != '\0') {
        GGML_ABORT("TP_ALLREDUCE: %s='%s' is not an integer", name, e);
    }
    return v;
}

[[noreturn]] void tp_ar_fail_shm(const char * what, const char * name) {
    GGML_ABORT("TP_ALLREDUCE: %s failed for '%s': %s", what, name, std::strerror(errno));
}

long long tp_ar_khz(int device) {
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) {
        (void) hipGetLastError();
        khz = 100000; // 100 MHz constant wall clock
    }
    return khz; // ticks per millisecond
}

// One-time setup. Must run eagerly (not while a stream is capturing).
// GGML_TP_AR_TSTAMP=1 (default off): per-AR timestamps for the spin path. Ring index = device seq % TP_AR_TS_N;
// record = [seq, entry (block 0), publish max, peer-seen max, exit max, 0, 0, 0] in wall_clock64 ticks.
#define TP_AR_TS_N 4096
__device__ int                g_tp_ar_ts_on = 0;
__device__ unsigned long long g_tp_ar_ts[TP_AR_TS_N * 8];
__device__ unsigned long long g_tp_ar_probe;
__global__ void tp_ar_ts_probe_kernel() { g_tp_ar_probe = wall_clock64(); }

// ---- GGML_TP_AR_TSTAMP=1 (default off): spin-path timestamps for the arrival/exchange analysis ----
// Setup (once per rank, after the exchange exists): turn on the device records and calibrate this rank's
// wall clock against the host CLOCK_MONOTONIC (best of 5 probe kernels). Every 1024 spin launches the whole
// ring is dumped to GGML_TP_AR_TSTAMP_FILE (default ~/ds4-runs/tpnew/ar-ts-r<rank>.bin). Each dump is a
// header of 8 u64 {magic, rank, ticks_per_ms, host_ns_ref, wall_ref, n_launches, 0, 0} followed by
// TP_AR_TS_N x 8 u64 records (see g_tp_ar_ts). A record is final once its exit field is nonzero;
// later dumps repeat earlier records, so readers take the last complete copy of each seq.
static bool            g_tp_ar_ts_host_on = false;
static unsigned long long g_tp_ar_ts_host_n = 0;
static FILE *          g_tp_ar_ts_fp = nullptr;
static unsigned long long g_tp_ar_ts_ticks_per_ms = 0;
static unsigned long long g_tp_ar_ts_host_ref = 0;
static unsigned long long g_tp_ar_ts_wall_ref = 0;

static unsigned long long tp_ar_ts_host_ns() {
    return (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void tp_ar_ts_setup(ggml_backend_cuda_context & ctx) {
    const char * e = std::getenv("GGML_TP_AR_TSTAMP");
    if (e == nullptr || e[0] != '1') {
        return;
    }
    const int one = 1;
    if (cudaMemcpyToSymbol(HIP_SYMBOL(g_tp_ar_ts_on), &one, sizeof(int)) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("TP_ALLREDUCE: GGML_TP_AR_TSTAMP: cannot enable device records\n");
        return;
    }
    g_tp_ar_ts_ticks_per_ms = (unsigned long long) tp_ar_khz(ctx.device);
    unsigned long long best_width = ~0ull;
    for (int i = 0; i < 5; ++i) {
        const unsigned long long m0 = tp_ar_ts_host_ns();
        tp_ar_ts_probe_kernel<<<1, 1, 0, ctx.stream()>>>();
        cudaStreamSynchronize(ctx.stream());
        const unsigned long long m1 = tp_ar_ts_host_ns();
        unsigned long long w = 0;
        cudaMemcpyFromSymbol(&w, HIP_SYMBOL(g_tp_ar_probe), sizeof(w));
        if (m1 - m0 < best_width) {
            best_width = m1 - m0;
            g_tp_ar_ts_host_ref = (m0 + m1) / 2;
            g_tp_ar_ts_wall_ref = w;
        }
    }
    const char * path = std::getenv("GGML_TP_AR_TSTAMP_FILE");
    std::string file = path ? path : std::string(std::getenv("HOME") ? std::getenv("HOME") : ".")
                              + "/ds4-runs/tpnew/ar-ts-r" + std::to_string(g_tp_ar.rank) + ".bin";
    g_tp_ar_ts_fp = std::fopen(file.c_str(), "wb");
    g_tp_ar_ts_host_on = g_tp_ar_ts_fp != nullptr;
    GGML_LOG_WARN("TP_ALLREDUCE rank %d: GGML_TP_AR_TSTAMP on: calibration window %llu ns, ticks/ms %llu, dump %s\n",
                  g_tp_ar.rank, best_width, g_tp_ar_ts_ticks_per_ms, file.c_str());
}

static void tp_ar_ts_dump() {
    std::vector<unsigned long long> ring((size_t) TP_AR_TS_N * 8);
    if (cudaMemcpyFromSymbol(ring.data(), HIP_SYMBOL(g_tp_ar_ts), ring.size() * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const unsigned long long hdr[8] = { 0x54503341525453ull, (unsigned long long) g_tp_ar.rank,
        g_tp_ar_ts_ticks_per_ms, g_tp_ar_ts_host_ref, g_tp_ar_ts_wall_ref, g_tp_ar_ts_host_n, 0, 0 };
    std::fwrite(hdr, sizeof(hdr), 1, g_tp_ar_ts_fp);
    std::fwrite(ring.data(), sizeof(unsigned long long), ring.size(), g_tp_ar_ts_fp);
    std::fflush(g_tp_ar_ts_fp);
}

void tp_ar_init(ggml_backend_cuda_context & ctx) {
    if (g_tp_ar.ready) {
        if (ctx.device != g_tp_ar.device) {
            GGML_ABORT("TP_ALLREDUCE: exchange was set up on device %d, op runs on device %d "
                       "(one device per process is required)", g_tp_ar.device, ctx.device);
        }
        return;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        GGML_ABORT("TP_ALLREDUCE: first use while the stream is capturing a graph; "
                   "run one eager compute before graph capture");
    }

    const char * rank_env = std::getenv("GGML_TP_RANK");
    if (rank_env == nullptr) {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_RANK is not set (expected 0 or 1)");
    }
    const int rank = (int) tp_ar_env_ll("GGML_TP_RANK", -1);
    if (rank != 0 && rank != 1) {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_RANK must be 0 or 1, got '%s'", rank_env);
    }

    const char * name = std::getenv("GGML_TP_SHM");
    if (name == nullptr || name[0] != '/') {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_SHM must be set to a POSIX shm name starting with '/'");
    }

    const long long slot_ll = tp_ar_env_ll("GGML_TP_SLOT_BYTES", (long long) TP_AR_DEFAULT_SLOT);
    if (slot_ll <= 0 || slot_ll % 4096 != 0) {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_SLOT_BYTES=%lld must be a positive multiple of 4096", slot_ll);
    }
    const size_t slot_bytes = (size_t) slot_ll;
    const size_t total      = tp_ar_total_bytes(slot_bytes);

    const long long timeout_ms = tp_ar_env_ll("GGML_TP_TIMEOUT_MS", TP_AR_DEFAULT_TIMEOUT_MS);
    if (timeout_ms <= 0) {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_TIMEOUT_MS=%lld must be positive", timeout_ms);
    }

    const uint32_t wire = tp_ar_env_wire();
    const uint32_t wire_small = tp_ar_env_wire_small();
    if ((wire == TP_AR_WIRE_F32) != (wire_small == TP_AR_WIRE_F32)) {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_WIRE=f32 and GGML_TP_WIRE_SMALL=f32 must be set together");
    }
    const bool comm_single = [] {
        const char * e = std::getenv("GGML_TP_COMM_STREAMS");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    g_tp_ar.comm_single = comm_single;
    const char * comm_env = std::getenv("GGML_TP_COMM");
    g_tp_ar.comm_host = comm_env != nullptr && std::strcmp(comm_env, "host") == 0;

    const long long dma_min_ll   = tp_ar_env_ll("GGML_TP_DMA_MIN_BYTES", (long long) TP_AR_DEFAULT_DMA_MIN);
    const long long dma_chunk_ll = tp_ar_env_ll("GGML_TP_DMA_CHUNK_BYTES", (long long) TP_AR_DEFAULT_DMA_CHUNK);
    if (dma_min_ll < 0 || dma_chunk_ll <= 0) {
        GGML_ABORT("TP_ALLREDUCE: GGML_TP_DMA_MIN_BYTES must be >= 0 and GGML_TP_DMA_CHUNK_BYTES > 0");
    }
    // Chunk size: at least slot/TP_AR_DMA_MAX_CHUNKS (flag index budget), multiple of 4 KiB.
    unsigned long long dma_chunk = (unsigned long long) dma_chunk_ll;
    const unsigned long long min_chunk = (slot_bytes + TP_AR_DMA_MAX_CHUNKS - 1) / TP_AR_DMA_MAX_CHUNKS;
    if (dma_chunk < min_chunk) {
        dma_chunk = min_chunk;
    }
    dma_chunk = (dma_chunk + 4095) / 4096 * 4096;

    unsigned char * base = nullptr;
    if (rank == 0) {
        // Fresh region every run: drop any leftover object, then create exclusively.
        shm_unlink(name);
        const int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) {
            tp_ar_fail_shm("shm_open(O_CREAT|O_EXCL)", name);
        }
        if (ftruncate(fd, (off_t) total) != 0) {
            close(fd);
            tp_ar_fail_shm("ftruncate", name);
        }
        void * p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            tp_ar_fail_shm("mmap", name);
        }
        base = static_cast<unsigned char *>(p);
        std::memset(base, 0, total);
        tp_ar_header * h = reinterpret_cast<tp_ar_header *>(base);
        h->magic      = TP_AR_MAGIC;
        h->version    = TP_AR_VERSION;
        h->slot_bytes = slot_bytes;
        h->max_blocks = TP_AR_MAX_BLOCKS;
        h->err        = 0;
        h->wire       = wire;
        h->wire_small = wire_small;
        h->dma_min    = (uint64_t) dma_min_ll;
        h->dma_chunk  = dma_chunk;
        __atomic_store_n(&h->ready, 1u, __ATOMIC_RELEASE); // last
        // The creator removes the name at exit (both ranks keep their mappings until they exit).
        static char created_name[256];
        std::snprintf(created_name, sizeof(created_name), "%s", name);
        std::atexit([] { shm_unlink(created_name); });
        std::fprintf(stderr, "TP_ALLREDUCE rank 0: created %s (%zu MiB, slot %zu MiB)\n",
                     name, total >> 20, slot_bytes >> 20);
    } else {
        // Wait for rank 0 to create, size and initialise the region.
        const auto t_start = std::chrono::steady_clock::now();
        auto       t_log   = t_start;
        int        fd      = -1;
        for (;;) {
            fd = shm_open(name, O_RDWR, 0);
            if (fd >= 0) {
                struct stat st;
                if (fstat(fd, &st) == 0 && (size_t) st.st_size >= total) {
                    break;
                }
                close(fd);
                fd = -1;
            }
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - t_start).count() > TP_AR_INIT_TIMEOUT_S) {
                GGML_ABORT("TP_ALLREDUCE rank 1: timed out waiting for rank 0 to create '%s'", name);
            }
            if (std::chrono::duration_cast<std::chrono::seconds>(now - t_log).count() >= 10) {
                std::fprintf(stderr, "TP_ALLREDUCE rank 1: waiting for rank 0 (%s)...\n", name);
                t_log = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        void * p = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            tp_ar_fail_shm("mmap", name);
        }
        base = static_cast<unsigned char *>(p);
        tp_ar_header * h = reinterpret_cast<tp_ar_header *>(base);
        for (;;) {
            if (__atomic_load_n(&h->ready, __ATOMIC_ACQUIRE) == 1u) {
                break;
            }
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::seconds>(now - t_start).count() > TP_AR_INIT_TIMEOUT_S) {
                GGML_ABORT("TP_ALLREDUCE rank 1: timed out waiting for rank 0 to initialise '%s'", name);
            }
            if (std::chrono::duration_cast<std::chrono::seconds>(now - t_log).count() >= 10) {
                std::fprintf(stderr, "TP_ALLREDUCE rank 1: waiting for rank 0 header (%s)...\n", name);
                t_log = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (h->magic != TP_AR_MAGIC || h->version != TP_AR_VERSION) {
            GGML_ABORT("TP_ALLREDUCE rank 1: '%s' has bad magic/version (not a TP allreduce region)", name);
        }
        if (h->slot_bytes != slot_bytes || h->max_blocks != TP_AR_MAX_BLOCKS) {
            GGML_ABORT("TP_ALLREDUCE rank 1: region layout mismatch (rank 0 slot_bytes=%llu, "
                       "this process GGML_TP_SLOT_BYTES=%zu)",
                       (unsigned long long) h->slot_bytes, slot_bytes);
        }
        if (h->wire_small != wire_small) {
            GGML_ABORT("TP_ALLREDUCE rank 1: GGML_TP_WIRE_SMALL mismatch (rank 0 id %u, this process id %u); "
                       "set GGML_TP_WIRE_SMALL identically on both ranks", h->wire_small, wire_small);
        }
        if (h->wire != wire) {
            GGML_ABORT("TP_ALLREDUCE rank 1: wire mismatch (rank 0 GGML_TP_WIRE id %u, this process id %u); "
                       "set GGML_TP_WIRE identically on both ranks", h->wire, wire);
        }
        if (h->dma_min != (uint64_t) dma_min_ll || h->dma_chunk != dma_chunk) {
            GGML_ABORT("TP_ALLREDUCE rank 1: DMA settings mismatch (rank 0 min %llu chunk %llu, this process "
                       "min %lld chunk %llu); set GGML_TP_DMA_MIN_BYTES / GGML_TP_DMA_CHUNK_BYTES identically",
                       (unsigned long long) h->dma_min, (unsigned long long) h->dma_chunk, dma_min_ll, dma_chunk);
        }
    }

    // Register the mapping with this process's GPU and get the device view.
    CUDA_CHECK(cudaSetDevice(ctx.device));
    CUDA_CHECK(hipHostRegister(base, total, hipHostRegisterMapped | hipHostRegisterPortable));
    unsigned char * xchg = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void **>(&xchg), base, 0));

    uint64_t * seq  = nullptr;
    unsigned * done = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&seq), sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&done), sizeof(unsigned)));
    CUDA_CHECK(cudaMemset(seq, 0, sizeof(uint64_t)));
    CUDA_CHECK(cudaMemset(done, 0, sizeof(unsigned)));

    // Copy-engine resources: two non-blocking streams (tx = D2H, rx = H2D + peer waits), events, staging.
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_tp_ar.tx, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&g_tp_ar.rx, cudaStreamNonBlocking));
    if (g_tp_ar.comm_host) {
        // host comm: rx carries the host thread's H2D, so spin kernels get their own stream (ev_spin_last orders them)
        CUDA_CHECK(cudaStreamCreateWithFlags(&g_tp_ar.spin, cudaStreamNonBlocking));
    } else {
        g_tp_ar.spin = g_tp_ar.rx;
    }
    for (int p = 0; p < TP_AR_DMA_PAR; ++p) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ar.ev_packed[p], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ar.ev_txdone[p], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ar.ev_rxdone[p], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ar.ev_unpack[p], cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&g_tp_ar.send_stage[p]), slot_bytes));
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&g_tp_ar.recv_stage[p]), slot_bytes));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ar.ev_spin_last, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ar.ev_src, cudaEventDisableTiming));

    g_tp_ar.rank           = rank;
    g_tp_ar.device         = ctx.device;
    g_tp_ar.slot_bytes     = slot_bytes;
    g_tp_ar.total          = total;
    g_tp_ar.hdr            = reinterpret_cast<tp_ar_header *>(base);
    g_tp_ar.xchg           = xchg;
    g_tp_ar.seq            = seq;
    g_tp_ar.done           = done;
    g_tp_ar.timeout_ticks  = (unsigned long long) ((double) timeout_ms * tp_ar_khz(ctx.device));
    g_tp_ar.wire           = wire;
    g_tp_ar.wire_small     = wire_small;
    g_tp_ar.dma_min        = (unsigned long long) dma_min_ll;
    g_tp_ar.dma_chunk      = dma_chunk;
    g_tp_ar.timeout_ms     = timeout_ms;
    if (g_tp_ar.comm_host) {
        tp_host_comm_start();
    }
    g_tp_ar.ready          = true;
    tp_ar_ts_setup(ctx);

    GGML_LOG_INFO("TP_ALLREDUCE rank %d: shm %s mapped, slot %zu MiB, timeout %lld ms, wire %s, "
                  "dma min %lld B chunk %llu KiB\n",
                  rank, name, slot_bytes >> 20, timeout_ms, wire == TP_AR_WIRE_Q8 ? "q8" : "bf16",
                  dma_min_ll, dma_chunk >> 10);
}

// ---------------------------------------------------------------------------
// bf16 wire helpers. Round-to-nearest-even; NaN kept as quiet NaN.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t tp_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0u;
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

__device__ __forceinline__ uint4 tp_pack_wire(const float * f) {
    return make_uint4(tp_f2bf(f[0]) | (tp_f2bf(f[1]) << 16), tp_f2bf(f[2]) | (tp_f2bf(f[3]) << 16),
                      tp_f2bf(f[4]) | (tp_f2bf(f[5]) << 16), tp_f2bf(f[6]) | (tp_f2bf(f[7]) << 16));
}

__device__ __forceinline__ void tp_unpack_wire(const uint4 & p, float * f) {
    f[0] = __uint_as_float(p.x << 16);  f[1] = __uint_as_float(p.x & 0xffff0000u);
    f[2] = __uint_as_float(p.y << 16);  f[3] = __uint_as_float(p.y & 0xffff0000u);
    f[4] = __uint_as_float(p.z << 16);  f[5] = __uint_as_float(p.z & 0xffff0000u);
    f[6] = __uint_as_float(p.w << 16);  f[7] = __uint_as_float(p.w & 0xffff0000u);
}

// Local-tensor element access, 8 elements (16 bytes of bf16/f16, 32 bytes of f32) at a time.
template <typename T> struct tp_io;

template <> struct tp_io<float> {
    static __device__ __forceinline__ void load8(const float * p, float * f) {
        const float4 a = reinterpret_cast<const float4 *>(p)[0];
        const float4 b = reinterpret_cast<const float4 *>(p)[1];
        f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w;
        f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
    }
    static __device__ __forceinline__ void store8(float * p, const float * o) {
        reinterpret_cast<float4 *>(p)[0] = make_float4(o[0], o[1], o[2], o[3]);
        reinterpret_cast<float4 *>(p)[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
};

template <> struct tp_io<ggml_bf16_t> {
    static __device__ __forceinline__ void load8(const ggml_bf16_t * p, float * f) {
        const uint4 w = reinterpret_cast<const uint4 *>(p)[0];
        tp_unpack_wire(w, f); // identical bit layout: bf16 -> f32 is a shift
    }
    static __device__ __forceinline__ void store8(ggml_bf16_t * p, const float * o) {
        reinterpret_cast<uint4 *>(p)[0] = tp_pack_wire(o);
    }
};

template <> struct tp_io<ggml_fp16_t> {
    static __device__ __forceinline__ float to_f(uint16_t bits) {
        return __half2float(__builtin_bit_cast(__half, bits));
    }
    static __device__ __forceinline__ uint16_t from_f(float v) {
        return __builtin_bit_cast(uint16_t, __float2half(v));
    }
    static __device__ __forceinline__ void load8(const ggml_fp16_t * p, float * f) {
        const uint4 w = reinterpret_cast<const uint4 *>(p)[0];
        const uint32_t words[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f[2 * k]     = to_f((uint16_t) (words[k] & 0xffffu));
            f[2 * k + 1] = to_f((uint16_t) (words[k] >> 16));
        }
    }
    static __device__ __forceinline__ void store8(ggml_fp16_t * p, const float * o) {
        uint32_t words[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            words[k] = (uint32_t) from_f(o[2 * k]) | ((uint32_t) from_f(o[2 * k + 1]) << 16);
        }
        reinterpret_cast<uint4 *>(p)[0] = make_uint4(words[0], words[1], words[2], words[3]);
    }
};

__device__ __forceinline__ uint4 * tp_slot_ptr(unsigned char * xchg, size_t slot_bytes, int r, int s) {
    return reinterpret_cast<uint4 *>(xchg + TP_AR_HDR_BYTES + (size_t) (r * TP_AR_SPIN_SLOTS + s) * slot_bytes);
}
__device__ __forceinline__ uint64_t * tp_flag_ptr(unsigned char * xchg, size_t slot_bytes, int r, int s, int b) {
    return reinterpret_cast<uint64_t *>(xchg + TP_AR_HDR_BYTES + 2 * TP_AR_SPIN_SLOTS * slot_bytes) +
           (r * TP_AR_SPIN_SLOTS + s) * TP_AR_MAX_BLOCKS + b;
}

template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_ar_kernel(const T * __restrict__ x, T * __restrict__ out, unsigned char * xchg, size_t slot_bytes,
             uint64_t * seq_dev, unsigned * done_dev, unsigned * err_dev,
             int rank, int V, unsigned long long timeout_ticks) {
    __shared__ int s_timeout;

    const int tid  = threadIdx.x;
    const int b    = blockIdx.x;
    const uint64_t seq = *seq_dev;             // plain load: stable for this launch
    const int slot = (int) (seq % TP_AR_SPIN_SLOTS);
    const int peer = 1 - rank;
    unsigned long long * ts = g_tp_ar_ts + (size_t) (seq % TP_AR_TS_N) * 8;
    const bool ts_on = g_tp_ar_ts_on != 0;
    if (ts_on && b == 0 && tid == 0) {
        ts[0] = seq;
        ts[1] = wall_clock64();
    }

    // Block b owns a contiguous range of 8-element vectors.
    const int vpb  = (V + (int) gridDim.x - 1) / (int) gridDim.x;
    const int vbeg = min(V, b * vpb);
    const int vend = min(V, vbeg + vpb);

    // ---- Phase 1: publish my bf16 chunk, then my flag. ----
    uint4 * my_slot = tp_slot_ptr(xchg, slot_bytes, rank, slot);
    for (int v = vbeg + tid; v < vend; v += TP_AR_THREADS) {
        float xv[8];
        tp_io<T>::load8(x + 8 * (size_t) v, xv);
        my_slot[v] = tp_pack_wire(xv);
    }
    // Every thread's stores must be system-visible before the flag goes out.
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(tp_flag_ptr(xchg, slot_bytes, rank, slot, b), seq + 1,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (ts_on) atomicMax(&ts[2], (unsigned long long) wall_clock64());
    }

    // ---- Phase 2: wait for the peer's block b, then read its chunk. ----
    if (tid == 0) {
        s_timeout = 0;
        const uint64_t * pf = tp_flag_ptr(xchg, slot_bytes, peer, slot, b);
        const uint64_t t0 = wall_clock64();
        while (__hip_atomic_load(const_cast<uint64_t *>(pf), __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < seq + 1) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > timeout_ticks) {
                s_timeout = 1;
                break;
            }
        }
    }
    if (ts_on && tid == 0) atomicMax(&ts[3], (unsigned long long) wall_clock64());
    __syncthreads();

    if (s_timeout) {
        // Peer never arrived: flag it, skip the reads (output undefined), and fall
        // through to the bookkeeping so the GPU never hangs.
        if (tid == 0) {
            __hip_atomic_fetch_or(err_dev, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        __builtin_trap();  // graph replays never reach the host err check: fail the queue here
    } else {
        // Acquire for every thread (the barrier alone is not a system-scope acquire).
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // "" = system scope on AMDGPU
        const uint4 * peer_slot = tp_slot_ptr(xchg, slot_bytes, peer, slot);
        for (int v = vbeg + tid; v < vend; v += TP_AR_THREADS) {
            float pv[8], mv[8], xv[8], o[8];
            tp_unpack_wire(peer_slot[v], pv);
            tp_io<T>::load8(x + 8 * (size_t) v, xv);
            tp_unpack_wire(tp_pack_wire(xv), mv);  // my own values, bf16-rounded like the peer's
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float r0 = (rank == 0) ? mv[k] : pv[k];  // rank0 partial first
                const float r1 = (rank == 0) ? pv[k] : mv[k];
                o[k] = r0 + r1;
            }
            tp_io<T>::store8(out + 8 * (size_t) v, o);
        }
    }

    // ---- End: last block to finish advances seq for the next launch. ----
    __syncthreads();  // all reads of seq_dev and peer data precede the accounting
    if (ts_on && tid == 0) atomicMax(&ts[4], (unsigned long long) wall_clock64());
    if (tid == 0) {
        if (atomicAdd(done_dev, 1u) == gridDim.x - 1) {
            *done_dev = 0;
            *seq_dev  = seq + 1;
        }
    }
}

// ---------------------------------------------------------------------------
// q8 wire (GGML_TP_WIRE=q8): per 32-element group, 32 int8 values packed in 8 u32
// words plus one fp32 scale (amax/127) as a 9th word. Group g of rank r lives at
// u32 index g*9 of that rank's slot. Both ranks dequantize BOTH partials (own
// included) with the same arithmetic in rank order, so results are bit-identical.
// Port of tp_ar2_q8_kernel<false> from ~/ds4-runs/tpnew/arbench2/arbench2.hip.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void tp_q8_quant_group(const float * v, uint32_t * w) {
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < TP_AR_Q8_GRP; ++k) {
        amax = fmaxf(amax, fabsf(v[k]));
    }
    const float scale = amax > 0.f ? amax / 127.f : 0.f;
    const float inv   = amax > 0.f ? 127.f / amax : 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = (int) __builtin_rintf(v[4 * k + j] * inv);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            word |= ((uint32_t) (q & 0xff)) << (8 * j);
        }
        w[k] = word;
    }
    w[8] = __float_as_uint(scale);
}

// Separate, individually rounded multiply and add (__fmul_rn / __fadd_rn). A plain `q * s + t`
// may be contracted into an FMA, and which product gets fused depends on the operand order, which
// differs between the two ranks; the sum would then differ by an ulp across ranks.
// The product is forced into a register by an empty asm, so the compiler cannot fuse it into the
// sum that uses it (an FMA would keep the product unrounded, and which product is fused depends on
// the operand order, which differs between the ranks). The pragma above does not stop this on HIP.
__device__ __forceinline__ float tp_q8_dq(uint32_t word, int j, float scale) {
    const int q = (int) (int8_t) ((word >> (8 * j)) & 0xffu);
    float p = __fmul_rn((float) q, scale);
    asm volatile("" : "+v"(p));
    return p;
}

template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_ar_q8_kernel(const T * __restrict__ x, T * __restrict__ out, unsigned char * xchg, size_t slot_bytes,
                uint64_t * seq_dev, unsigned * done_dev, unsigned * err_dev,
                int rank, int G, unsigned long long timeout_ticks) {
    __shared__ int s_timeout;

    const int tid  = threadIdx.x;
    const int b    = blockIdx.x;
    const uint64_t seq = *seq_dev;
    const int slot = (int) (seq % TP_AR_SPIN_SLOTS);
    const int peer = 1 - rank;

    // Block b owns a contiguous range of 32-element groups.
    const int gpb  = (G + (int) gridDim.x - 1) / (int) gridDim.x;
    const int gbeg = min(G, b * gpb);
    const int gend = min(G, gbeg + gpb);

    // ---- Phase 1: quantize my groups, publish them, then my flag. ----
    uint32_t * my_w = reinterpret_cast<uint32_t *>(xchg + TP_AR_HDR_BYTES + (size_t) (rank * TP_AR_SPIN_SLOTS + slot) * slot_bytes);
    for (int g = gbeg + tid; g < gend; g += TP_AR_THREADS) {
        float v[TP_AR_Q8_GRP];
#pragma unroll
        for (int k = 0; k < TP_AR_Q8_GRP / 8; ++k) {
            tp_io<T>::load8(x + (size_t) g * TP_AR_Q8_GRP + 8 * k, v + 8 * k);
        }
        uint32_t w[9];
        tp_q8_quant_group(v, w);
        uint32_t * dst = my_w + (size_t) g * 9;
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            dst[k] = w[k];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(tp_flag_ptr(xchg, slot_bytes, rank, slot, b), seq + 1,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // ---- Phase 2: wait for the peer's block b, then dequantize and sum. ----
    if (tid == 0) {
        s_timeout = 0;
        const uint64_t * pf = tp_flag_ptr(xchg, slot_bytes, peer, slot, b);
        const uint64_t t0 = wall_clock64();
        while (__hip_atomic_load(const_cast<uint64_t *>(pf), __ATOMIC_ACQUIRE,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < seq + 1) {
            __builtin_amdgcn_s_sleep(1);
            if (wall_clock64() - t0 > timeout_ticks) {
                s_timeout = 1;
                break;
            }
        }
    }
    __syncthreads();

    if (s_timeout) {
        if (tid == 0) {
            __hip_atomic_fetch_or(err_dev, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        __syncthreads();
        __builtin_trap();  // graph replays never reach the host err check: fail the queue here
    } else {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");  // system-scope acquire for every thread
        const uint32_t * peer_w = reinterpret_cast<const uint32_t *>(
            xchg + TP_AR_HDR_BYTES + (size_t) (peer * TP_AR_SPIN_SLOTS + slot) * slot_bytes);
        for (int g = gbeg + tid; g < gend; g += TP_AR_THREADS) {
            uint32_t pw[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                pw[k] = peer_w[(size_t) g * 9 + k];
            }
            // My own partial: read back the words this thread published in phase 1 (same thread,
            // same group index), not a second quantization. Re-quantizing could land on a different
            // scale bit pattern than the one the peer receives, and the ranks would then disagree.
            uint32_t mw[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                mw[k] = my_w[(size_t) g * 9 + k];
            }
            const float sp = __uint_as_float(pw[8]);
            const float sm = __uint_as_float(mw[8]);
            float o[TP_AR_Q8_GRP];
#pragma unroll
            for (int k = 0; k < TP_AR_Q8_GRP; ++k) {
                const float pvk = tp_q8_dq(pw[k >> 2], k & 3, sp);
                const float mvk = tp_q8_dq(mw[k >> 2], k & 3, sm);
                const float r0 = (rank == 0) ? mvk : pvk;  // rank0 partial first
                const float r1 = (rank == 0) ? pvk : mvk;
                o[k] = __fadd_rn(r0, r1);
            }
#pragma unroll
            for (int k = 0; k < TP_AR_Q8_GRP / 8; ++k) {
                tp_io<T>::store8(out + (size_t) g * TP_AR_Q8_GRP + 8 * k, o + 8 * k);
            }
        }
    }

    // ---- End: last block to finish advances seq for the next launch. ----
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(done_dev, 1u) == gridDim.x - 1) {
            *done_dev = 0;
            *seq_dev  = seq + 1;
        }
    }
}

// Grid size: a function of n only, so both ranks always pick the same B.
// B = clamp(ceil(n / 8192), 4, 128).
int tp_ar_grid(int64_t n) {
    int64_t b = (n + TP_AR_ELEMS_PER_BLOCK - 1) / TP_AR_ELEMS_PER_BLOCK;
    if (b < TP_AR_MIN_BLOCKS) b = TP_AR_MIN_BLOCKS;
    if (b > TP_AR_MAX_GRID)   b = TP_AR_MAX_GRID;
    if (b > TP_AR_MAX_BLOCKS) b = TP_AR_MAX_BLOCKS;
    return (int) b;
}

template <typename T>
void tp_ar_launch(const ggml_tensor * src, ggml_tensor * dst, cudaStream_t stream) {
    const int64_t n = ggml_nelements(dst);
    const int     B = tp_ar_grid(n);
    unsigned *    err = reinterpret_cast<unsigned *>(g_tp_ar.xchg + offsetof(tp_ar_header, err));
    if (g_tp_ar.wire_small == TP_AR_WIRE_Q8) {
        tp_ar_q8_kernel<T><<<B, TP_AR_THREADS, 0, stream>>>(
            static_cast<const T *>(src->data), static_cast<T *>(dst->data), g_tp_ar.xchg, g_tp_ar.slot_bytes,
            g_tp_ar.seq, g_tp_ar.done, err, g_tp_ar.rank, (int) (n / TP_AR_Q8_GRP), g_tp_ar.timeout_ticks);
    } else {
        const int V = (int) (n / 8);
        if (g_tp_ar_ts_host_on && (++g_tp_ar_ts_host_n % 1024) == 0) {
            tp_ar_ts_dump();
        }
        tp_ar_kernel<T><<<B, TP_AR_THREADS, 0, stream>>>(
            static_cast<const T *>(src->data), static_cast<T *>(dst->data), g_tp_ar.xchg, g_tp_ar.slot_bytes,
            g_tp_ar.seq, g_tp_ar.done, err, g_tp_ar.rank, V, g_tp_ar.timeout_ticks);
    }
}

// ---------------------------------------------------------------------------
// Copy-engine transport (payload wire bytes >= GGML_TP_DMA_MIN_BYTES).
//
// Per call (both ranks issue the same sequence; the path choice depends only on n and env):
//   compute : pack x -> send_stage[p] (wire format), record ev_packed[p]
//   tx      : wait ev_packed[p] and rx(call-1) done; per chunk k: D2H send_stage -> my shm
//             dma data[p] (SDMA), then publish flag[k] = call+1 (fenced, system scope)
//   rx      : per chunk k: spin on peer flag[k] (1 thread), then H2D peer shm dma data -> recv_stage[p]
//             record ev_rxdone[p]
//   compute : (at finish, or immediately in immediate mode) wait ev_rxdone[p]; out = dequant(own)+dequant(peer)
//             in rank order from the two wire-format staging buffers; record ev_unpack[p]
// tx of chunk k+1 overlaps rx of chunk k (opposite DMA directions, separate streams).
// Hazards: tx(c) waits rx(c-1) (peer data parity reuse, and the peer's rx(c-2) is implied by the
// peer's tx(c-1) ordering); rx(c) waits ev_unpack[p] of call c-2 (recv staging reuse); pack(c) waits
// ev_txdone[p] of call c-2 (send staging reuse). A pending deferred call still owning parity p is
// unpacked by the next launch on p (drain), so at most one pending DMA call per parity exists.
// The DMA region and its flags are separate from the spin region, so the two paths never share
// slots or flags; the spin path keeps its device seq counter.
// ---------------------------------------------------------------------------

bool tp_ar_capturing(cudaStream_t s) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(s, &cap));
    return cap != cudaStreamCaptureStatusNone;
}

int tp_ar_cdiv(int64_t a, int64_t b) { return (int) ((a + b - 1) / b); }

// Spin (small) path payload bytes.
size_t tp_ar_small_bytes(int64_t n) {
    return g_tp_ar.wire_small == TP_AR_WIRE_Q8 ? (size_t) (n / TP_AR_Q8_GRP) * 9 * sizeof(uint32_t)
                                               : (size_t) n * sizeof(ggml_bf16_t);
}

size_t tp_ar_wire_bytes(int64_t n) {
    switch (g_tp_ar.wire) {
        case TP_AR_WIRE_Q8:  return (size_t) (n / TP_AR_Q8_GRP) * 9 * sizeof(uint32_t);
        case TP_AR_WIRE_Q6:  return (size_t) (n / 128) * 28 * sizeof(uint32_t);  // 4 groups x 7 words
        case TP_AR_WIRE_Q4R: return (size_t) (n / 128) * 20 * sizeof(uint32_t);  // 4 groups x 5 words
        case TP_AR_WIRE_Q5R: return (size_t) (n / 128) * 24 * sizeof(uint32_t);  // 4 groups x 6 words
        case TP_AR_WIRE_Q6R: return (size_t) (n / 128) * 28 * sizeof(uint32_t);  // 4 groups x 7 words
        case TP_AR_WIRE_F32: return (size_t) n * sizeof(float);
        default:             return (size_t) n * sizeof(ggml_bf16_t);
    }
}

unsigned char * tp_dma_data_h(int r, int p) {
    return reinterpret_cast<unsigned char *>(g_tp_ar.hdr) + tp_ar_dma_data_off(g_tp_ar.slot_bytes) +
           (size_t) (r * TP_AR_DMA_PAR + p) * g_tp_ar.slot_bytes;
}
unsigned char * tp_dma_data_d(int r, int p) {
    return g_tp_ar.xchg + tp_ar_dma_data_off(g_tp_ar.slot_bytes) + (size_t) (r * TP_AR_DMA_PAR + p) * g_tp_ar.slot_bytes;
}
uint64_t * tp_dma_flag_d(int r, int p, int k) {
    return reinterpret_cast<uint64_t *>(g_tp_ar.xchg + tp_ar_dma_flag_off(g_tp_ar.slot_bytes)) +
           (r * TP_AR_DMA_PAR + p) * TP_AR_MAX_BLOCKS + k;
}

cudaEvent_t tp_ar_pool_get() {
    if (!g_tp_ar.ev_pool.empty()) {
        cudaEvent_t e = g_tp_ar.ev_pool.back();
        g_tp_ar.ev_pool.pop_back();
        return e;
    }
    cudaEvent_t e = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    return e;
}

void tp_ar_pool_put(cudaEvent_t e) { g_tp_ar.ev_pool.push_back(e); }

void tp_ar_check_err() {
    if (*(volatile uint32_t *) &g_tp_ar.hdr->err != 0) {
        GGML_ABORT("TP allreduce peer timeout / desync: the other rank stopped or issued a different "
                   "sequence of TP_ALLREDUCE calls");
    }
}

// Copy-engine kernels. The flag and wait kernels run on one thread (they only poll and store).
__global__ void tp_dma_publish_kernel(uint64_t * flag, uint64_t val) {
    __threadfence_system();
    __hip_atomic_store(flag, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void tp_dma_wait_kernel(const uint64_t * flag, uint64_t val, unsigned long long timeout_ticks,
                                   unsigned * err_dev) {
    const uint64_t t0 = wall_clock64();
    while (__hip_atomic_load(const_cast<uint64_t *>(flag), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < val) {
        __builtin_amdgcn_s_sleep(1);
        if (wall_clock64() - t0 > timeout_ticks) {
            __hip_atomic_fetch_or(err_dev, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __builtin_trap();  // a desynced peer is fatal: fail the queue, not replay 30 s stalls forever
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
}

template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_dma_pack_bf16_kernel(const T * __restrict__ x, uint4 * __restrict__ stage, int V) {
    for (int v = blockIdx.x * TP_AR_THREADS + threadIdx.x; v < V; v += gridDim.x * TP_AR_THREADS) {
        float xv[8];
        tp_io<T>::load8(x + 8 * (size_t) v, xv);
        stage[v] = tp_pack_wire(xv);
    }
}

template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_dma_pack_q8_kernel(const T * __restrict__ x, uint32_t * __restrict__ stage, int G) {
    for (int g = blockIdx.x * TP_AR_THREADS + threadIdx.x; g < G; g += gridDim.x * TP_AR_THREADS) {
        float v[TP_AR_Q8_GRP];
#pragma unroll
        for (int k = 0; k < TP_AR_Q8_GRP / 8; ++k) {
            tp_io<T>::load8(x + (size_t) g * TP_AR_Q8_GRP + 8 * k, v + 8 * k);
        }
        uint32_t w[9];
        tp_q8_quant_group(v, w);
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            stage[(size_t) g * 9 + k] = w[k];
        }
    }
}

// out = dequant(rank0 partial) + dequant(rank1 partial), both from wire-format staging; own partial is
// read back from my send staging, so both ranks compute the same operands in the same order.
template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_dma_unpack_bf16_kernel(const uint4 * __restrict__ own, const uint4 * __restrict__ peer, T * __restrict__ out,
                          int V, int rank) {
    for (int v = blockIdx.x * TP_AR_THREADS + threadIdx.x; v < V; v += gridDim.x * TP_AR_THREADS) {
        float pv[8], mv[8], o[8];
        tp_unpack_wire(peer[v], pv);
        tp_unpack_wire(own[v], mv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float r0 = (rank == 0) ? mv[k] : pv[k];
            const float r1 = (rank == 0) ? pv[k] : mv[k];
            o[k] = r0 + r1;
        }
        tp_io<T>::store8(out + 8 * (size_t) v, o);
    }
}

template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_dma_unpack_q8_kernel(const uint32_t * __restrict__ own, const uint32_t * __restrict__ peer, T * __restrict__ out,
                        int G, int rank) {
    for (int g = blockIdx.x * TP_AR_THREADS + threadIdx.x; g < G; g += gridDim.x * TP_AR_THREADS) {
        uint32_t pw[9], mw[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) {
            pw[k] = peer[(size_t) g * 9 + k];
            mw[k] = own[(size_t) g * 9 + k];
        }
        const float sp = __uint_as_float(pw[8]);
        const float sm = __uint_as_float(mw[8]);
        float o[TP_AR_Q8_GRP];
#pragma unroll
        for (int k = 0; k < TP_AR_Q8_GRP; ++k) {
            const float pvk = tp_q8_dq(pw[k >> 2], k & 3, sp);
            const float mvk = tp_q8_dq(mw[k >> 2], k & 3, sm);
            const float r0 = (rank == 0) ? mvk : pvk;
            const float r1 = (rank == 0) ? pvk : mvk;
            o[k] = __fadd_rn(r0, r1);
        }
#pragma unroll
        for (int k = 0; k < TP_AR_Q8_GRP / 8; ++k) {
            tp_io<T>::store8(out + (size_t) g * TP_AR_Q8_GRP + 8 * k, o + 8 * k);
        }
    }
}

// ---------------------------------------------------------------------------
// q6 / q4r wires (copy-engine path only). One block = 128 elements = 4 groups of 32 (one wave each).
//   q6 : per group, q = clamp(rint(v * 31/amax), -31, 31) stored as 6-bit (q+32); 32 x 6 bits = 6 words,
//        then one fp32 scale (amax/31) word. 7 words per group: 112 B per 128 elements.
//   q4r: the 128 elements are first rotated by a normalized Walsh-Hadamard transform (orthogonal, self-inverse),
//        then per group of 32 rotated values q = clamp(rint(v * 7/amax), -7, 7) as 4-bit (q+8); 8 nibbles per
//        word -> 4 words + scale word. 5 words per group: 80 B per 128 elements.
// Both ranks decode their own partial from its wire bytes and sum in rank order; for q4r the sum is done in
// the rotated domain and inverse-rotated once (identical on both ranks).
// ---------------------------------------------------------------------------
#define TP_LB_INV_SQRT128 0.08838834764831845f

__device__ __forceinline__ float tp_lb_ld(const float * p, int i) { return p[i]; }
__device__ __forceinline__ float tp_lb_ld(const ggml_bf16_t * p, int i) {
    return __uint_as_float((uint32_t) reinterpret_cast<const uint16_t *>(p)[i] << 16);
}
__device__ __forceinline__ float tp_lb_ld(const ggml_fp16_t * p, int i) {
    return __half2float(__builtin_bit_cast(__half, reinterpret_cast<const uint16_t *>(p)[i]));
}
__device__ __forceinline__ void tp_lb_st(float * p, int i, float v) { p[i] = v; }
__device__ __forceinline__ void tp_lb_st(ggml_bf16_t * p, int i, float v) {
    reinterpret_cast<uint16_t *>(p)[i] = (uint16_t) tp_f2bf(v);
}
__device__ __forceinline__ void tp_lb_st(ggml_fp16_t * p, int i, float v) {
    reinterpret_cast<uint16_t *>(p)[i] = __builtin_bit_cast(uint16_t, __float2half(v));
}

// Unnormalized in-place Walsh-Hadamard transform of 128 values, one value per thread (128 threads).
__device__ __forceinline__ void tp_lb_wht128(float * s) {
    const int t = threadIdx.x;
    for (int h = 1; h < 128; h <<= 1) {
        const float a = s[t];
        const float b = s[t ^ h];
        __syncthreads();
        s[t] = (t & h) ? __fadd_rn(b, -a) : __fadd_rn(a, b);
        __syncthreads();
    }
}

// Dequant product forced into a register (see tp_q8_dq): __fmul_rn alone is still contracted into the
// following add on HIP, and which operand is fused depends on rank order, so the ranks would differ.
__device__ __forceinline__ float tp_lb_dq(int q, float scale) {
    float p = __fmul_rn((float) q, scale);
    asm volatile("" : "+v"(p));
    return p;
}

__device__ __forceinline__ float tp_lb_wave_amax(float a) {
    for (int off = 16; off > 0; off >>= 1) {
        a = fmaxf(a, __shfl_xor(a, off, 32));
    }
    return a;
}

template <typename T>
static __global__ void __launch_bounds__(128)
tp_lb_pack_q6(const T * __restrict__ x, uint32_t * __restrict__ stage, int nb) {
    __shared__ uint32_t sq[128];
    const int t = threadIdx.x, g = t >> 5, lane = t & 31;
    for (int blk = blockIdx.x; blk < nb; blk += gridDim.x) {
        const float r = tp_lb_ld(x, blk * 128 + t);
        const float amax = tp_lb_wave_amax(fabsf(r));
        const float scale = amax > 0.f ? amax / 31.f : 0.f;
        const float inv   = amax > 0.f ? 31.f / amax : 0.f;
        int q = (int) __builtin_rintf(r * inv);
        q = q < -31 ? -31 : (q > 31 ? 31 : q);
        sq[t] = (uint32_t) (q + 32);
        __syncthreads();
        uint32_t * out = stage + blk * 28;
        if (t < 24) {  // thread -> (group gg, word w) of the 6-word bit stream
            const int gg = t / 6, w = t % 6;
            uint32_t word = 0;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const int b = 6 * k;
                if (b < 32 * w + 32 && b + 6 > 32 * w) {
                    const uint32_t v = sq[32 * gg + k];
                    word |= (b >= 32 * w) ? (v << (b - 32 * w)) : (v >> (32 * w - b));
                }
            }
            out[gg * 7 + w] = word;
        }
        if (lane == 0) {
            out[g * 7 + 6] = __float_as_uint(scale);
        }
        __syncthreads();
    }
}

template <typename T>
static __global__ void __launch_bounds__(128)
tp_lb_unpack_q6(const uint32_t * __restrict__ own, const uint32_t * __restrict__ peer, T * __restrict__ out,
                int nb, int rank) {
    const int t = threadIdx.x, g = t >> 5, k = t & 31;
    const int b = 6 * k, w0 = b >> 5, sh = b & 31;
    for (int blk = blockIdx.x; blk < nb; blk += gridDim.x) {
        const uint32_t * po = peer + blk * 28 + g * 7;
        const uint32_t * mo = own  + blk * 28 + g * 7;
        uint32_t pu = po[w0] >> sh;
        uint32_t mu = mo[w0] >> sh;
        if (sh + 6 > 32) {
            pu |= po[w0 + 1] << (32 - sh);
            mu |= mo[w0 + 1] << (32 - sh);
        }
        const int pq = (int) (pu & 63u) - 32;
        const int mq = (int) (mu & 63u) - 32;
        const float pd = tp_lb_dq(pq, __uint_as_float(po[6]));
        const float md = tp_lb_dq(mq, __uint_as_float(mo[6]));
        const float r0 = (rank == 0) ? md : pd;
        const float r1 = (rank == 0) ? pd : md;
        tp_lb_st(out, blk * 128 + t, __fadd_rn(r0, r1));
    }
}

template <typename T>
static __global__ void __launch_bounds__(128)
tp_lb_pack_q4r(const T * __restrict__ x, uint32_t * __restrict__ stage, int nb) {
    __shared__ float sv[128];
    __shared__ uint32_t sq[128];
    const int t = threadIdx.x, g = t >> 5, lane = t & 31;
    for (int blk = blockIdx.x; blk < nb; blk += gridDim.x) {
        sv[t] = tp_lb_ld(x, blk * 128 + t);
        __syncthreads();
        tp_lb_wht128(sv);
        const float r = __fmul_rn(sv[t], TP_LB_INV_SQRT128);
        const float amax = tp_lb_wave_amax(fabsf(r));
        const float scale = amax > 0.f ? amax / 7.f : 0.f;
        const float inv   = amax > 0.f ? 7.f / amax : 0.f;
        int q = (int) __builtin_rintf(r * inv);
        q = q < -7 ? -7 : (q > 7 ? 7 : q);
        sq[t] = (uint32_t) (q + 8);
        __syncthreads();
        uint32_t * out = stage + blk * 20;
        if (t < 16) {  // thread -> (group gg, nibble word w)
            const int gg = t >> 2, w = t & 3;
            uint32_t word = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                word |= sq[32 * gg + 8 * w + j] << (4 * j);
            }
            out[gg * 5 + w] = word;
        }
        if (lane == 0) {
            out[g * 5 + 4] = __float_as_uint(scale);
        }
        __syncthreads();
    }
}

template <typename T>
static __global__ void __launch_bounds__(128)
tp_lb_unpack_q4r(const uint32_t * __restrict__ own, const uint32_t * __restrict__ peer, T * __restrict__ out,
                 int nb, int rank) {
    __shared__ float sv[128];
    const int t = threadIdx.x, g = t >> 5, j = t & 31;
    for (int blk = blockIdx.x; blk < nb; blk += gridDim.x) {
        const uint32_t * po = peer + blk * 20 + g * 5;
        const uint32_t * mo = own  + blk * 20 + g * 5;
        const int pq = (int) ((po[j >> 3] >> (4 * (j & 7))) & 0xFu) - 8;
        const int mq = (int) ((mo[j >> 3] >> (4 * (j & 7))) & 0xFu) - 8;
        const float pd = tp_lb_dq(pq, __uint_as_float(po[4]));
        const float md = tp_lb_dq(mq, __uint_as_float(mo[4]));
        const float r0 = (rank == 0) ? md : pd;
        const float r1 = (rank == 0) ? pd : md;
        sv[t] = __fadd_rn(r0, r1);  // rank-order sum in the rotated domain
        __syncthreads();
        tp_lb_wht128(sv);           // inverse rotation (the normalized WHT is self-inverse)
        tp_lb_st(out, blk * 128 + t, __fmul_rn(sv[t], TP_LB_INV_SQRT128));
        __syncthreads();
    }
}


// Rotated b-bit codecs (q5r, q6r): 128-pt normalized WHT per block, then per-32 symmetric quantization of
// the rotated values, qm = 2^(BITS-1)-1, u = q+qm+1 stored in BITS bits. Words per group = BITS data + 1 scale.
template <int BITS> struct tp_rot_cfg {
    static constexpr int QM = (1 << (BITS - 1)) - 1;
    static constexpr int NW = BITS;          // data words per group of 32
    static constexpr int GW = BITS + 1;      // words per group incl. scale
};

template <typename T, int BITS>
static __global__ void __launch_bounds__(128)
tp_rot_pack(const T * __restrict__ x, uint32_t * __restrict__ stage, int nb) {
    typedef tp_rot_cfg<BITS> C;
    __shared__ float sv[128];
    __shared__ uint32_t sq[128];
    const int t = threadIdx.x, g = t >> 5, lane = t & 31;
    for (int blk = blockIdx.x; blk < nb; blk += gridDim.x) {
        sv[t] = tp_lb_ld(x, blk * 128 + t);
        __syncthreads();
        tp_lb_wht128(sv);
        const float r = __fmul_rn(sv[t], TP_LB_INV_SQRT128);
        const float amax = tp_lb_wave_amax(fabsf(r));
        const float scale = amax > 0.f ? amax / (float) C::QM : 0.f;
        const float inv   = amax > 0.f ? (float) C::QM / amax : 0.f;
        int q = (int) __builtin_rintf(r * inv);
        q = q < -C::QM ? -C::QM : (q > C::QM ? C::QM : q);
        sq[t] = (uint32_t) (q + C::QM + 1);
        __syncthreads();
        uint32_t * out = stage + blk * (4 * C::GW);
        if (t < 4 * C::NW) {  // thread -> (group gg, data word w)
            const int gg = t / C::NW, w = t % C::NW;
            uint32_t word = 0;
#pragma unroll
            for (int k = 0; k < 32; ++k) {
                const int b = BITS * k;
                if (b < 32 * w + 32 && b + BITS > 32 * w) {
                    const uint32_t v = sq[32 * gg + k];
                    word |= (b >= 32 * w) ? (v << (b - 32 * w)) : (v >> (32 * w - b));
                }
            }
            out[gg * C::GW + w] = word;
        }
        if (lane == 0) {
            out[g * C::GW + C::NW] = __float_as_uint(scale);
        }
        __syncthreads();
    }
}

template <typename T, int BITS>
static __global__ void __launch_bounds__(128)
tp_rot_unpack(const uint32_t * __restrict__ own, const uint32_t * __restrict__ peer, T * __restrict__ out, int nb,
              int rank) {
    typedef tp_rot_cfg<BITS> C;
    __shared__ float sv[128];
    const int t = threadIdx.x, g = t >> 5, k = t & 31;
    const int b = BITS * k, w0 = b >> 5, sh = b & 31;
    const uint32_t mask = (1u << BITS) - 1u;
    for (int blk = blockIdx.x; blk < nb; blk += gridDim.x) {
        const uint32_t * po = peer + blk * (4 * C::GW) + g * C::GW;
        const uint32_t * mo = own  + blk * (4 * C::GW) + g * C::GW;
        uint32_t pu = po[w0] >> sh;
        uint32_t mu = mo[w0] >> sh;
        if (sh + BITS > 32) {
            pu |= po[w0 + 1] << (32 - sh);
            mu |= mo[w0 + 1] << (32 - sh);
        }
        const int pq = (int) (pu & mask) - (C::QM + 1);
        const int mq = (int) (mu & mask) - (C::QM + 1);
        const float pd = tp_lb_dq(pq, __uint_as_float(po[C::NW]));
        const float md = tp_lb_dq(mq, __uint_as_float(mo[C::NW]));
        const float r0 = (rank == 0) ? md : pd;
        const float r1 = (rank == 0) ? pd : md;
        sv[t] = __fadd_rn(r0, r1);  // rank-order sum in the rotated domain
        __syncthreads();
        tp_lb_wht128(sv);
        tp_lb_st(out, blk * 128 + t, __fmul_rn(sv[t], TP_LB_INV_SQRT128));
        __syncthreads();
    }
}

// f32 wire (test): exact fp32 copy of each partial; both ranks sum own+peer in rank order.
template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_f32_pack_kernel(const T * __restrict__ x, float * __restrict__ stage, int n) {
    for (int i = blockIdx.x * TP_AR_THREADS + threadIdx.x; i < n; i += gridDim.x * TP_AR_THREADS) {
        stage[i] = tp_lb_ld(x, i);
    }
}

template <typename T>
static __global__ void __launch_bounds__(TP_AR_THREADS)
tp_f32_unpack_kernel(const float * __restrict__ own, const float * __restrict__ peer, T * __restrict__ out, int n,
                     int rank) {
    for (int i = blockIdx.x * TP_AR_THREADS + threadIdx.x; i < n; i += gridDim.x * TP_AR_THREADS) {
        const float r0 = (rank == 0) ? own[i] : peer[i];
        const float r1 = (rank == 0) ? peer[i] : own[i];
        tp_lb_st(out, i, __fadd_rn(r0, r1));
    }
}

template <typename T>
void tp_ar_dma_pack(cudaStream_t s, const ggml_tensor * src, unsigned char * stage, int64_t n) {
    if (g_tp_ar.wire == TP_AR_WIRE_F32) {
        tp_f32_pack_kernel<T><<<std::min(tp_ar_cdiv(n, TP_AR_THREADS), 4096), TP_AR_THREADS, 0, s>>>(
            static_cast<const T *>(src->data), reinterpret_cast<float *>(stage), (int) n);
        return;
    }
    if (g_tp_ar.wire == TP_AR_WIRE_Q5R || g_tp_ar.wire == TP_AR_WIRE_Q6R) {
        const int nb = (int) (n / 128);
        const int grid = std::min(nb, 2048);
        if (g_tp_ar.wire == TP_AR_WIRE_Q5R) {
            tp_rot_pack<T, 5><<<grid, 128, 0, s>>>(static_cast<const T *>(src->data), reinterpret_cast<uint32_t *>(stage), nb);
        } else {
            tp_rot_pack<T, 6><<<grid, 128, 0, s>>>(static_cast<const T *>(src->data), reinterpret_cast<uint32_t *>(stage), nb);
        }
        return;
    }
    if (g_tp_ar.wire == TP_AR_WIRE_Q6 || g_tp_ar.wire == TP_AR_WIRE_Q4R) {
        const int nb = (int) (n / 128);
        const int grid = std::min(nb, 2048);
        if (g_tp_ar.wire == TP_AR_WIRE_Q6) {
            tp_lb_pack_q6<T><<<grid, 128, 0, s>>>(static_cast<const T *>(src->data), reinterpret_cast<uint32_t *>(stage), nb);
        } else {
            tp_lb_pack_q4r<T><<<grid, 128, 0, s>>>(static_cast<const T *>(src->data), reinterpret_cast<uint32_t *>(stage), nb);
        }
        return;
    }
    const T * x = static_cast<const T *>(src->data);
    if (g_tp_ar.wire == TP_AR_WIRE_Q8) {
        const int G = (int) (n / TP_AR_Q8_GRP);
        tp_dma_pack_q8_kernel<T><<<std::min(tp_ar_cdiv(G, TP_AR_THREADS), 2048), TP_AR_THREADS, 0, s>>>(
            x, reinterpret_cast<uint32_t *>(stage), G);
    } else {
        const int V = (int) (n / 8);
        tp_dma_pack_bf16_kernel<T><<<std::min(tp_ar_cdiv(V, TP_AR_THREADS), 2048), TP_AR_THREADS, 0, s>>>(
            x, reinterpret_cast<uint4 *>(stage), V);
    }
}

template <typename T>
void tp_ar_dma_unpack(cudaStream_t s, unsigned char * own, unsigned char * peer, void * out, int64_t n) {
    T * o = static_cast<T *>(out);
    if (g_tp_ar.wire == TP_AR_WIRE_F32) {
        tp_f32_unpack_kernel<T><<<std::min(tp_ar_cdiv(n, TP_AR_THREADS), 4096), TP_AR_THREADS, 0, s>>>(
            reinterpret_cast<const float *>(own), reinterpret_cast<const float *>(peer), o, (int) n, g_tp_ar.rank);
        return;
    }
    if (g_tp_ar.wire == TP_AR_WIRE_Q5R || g_tp_ar.wire == TP_AR_WIRE_Q6R) {
        const int nb = (int) (n / 128);
        const int grid = std::min(nb, 2048);
        if (g_tp_ar.wire == TP_AR_WIRE_Q5R) {
            tp_rot_unpack<T, 5><<<grid, 128, 0, s>>>(reinterpret_cast<const uint32_t *>(own),
                                                     reinterpret_cast<const uint32_t *>(peer), o, nb, g_tp_ar.rank);
        } else {
            tp_rot_unpack<T, 6><<<grid, 128, 0, s>>>(reinterpret_cast<const uint32_t *>(own),
                                                     reinterpret_cast<const uint32_t *>(peer), o, nb, g_tp_ar.rank);
        }
        return;
    }
    if (g_tp_ar.wire == TP_AR_WIRE_Q6 || g_tp_ar.wire == TP_AR_WIRE_Q4R) {
        const int nb = (int) (n / 128);
        const int grid = std::min(nb, 2048);
        if (g_tp_ar.wire == TP_AR_WIRE_Q6) {
            tp_lb_unpack_q6<T><<<grid, 128, 0, s>>>(reinterpret_cast<const uint32_t *>(own),
                                                    reinterpret_cast<const uint32_t *>(peer), o, nb, g_tp_ar.rank);
        } else {
            tp_lb_unpack_q4r<T><<<grid, 128, 0, s>>>(reinterpret_cast<const uint32_t *>(own),
                                                     reinterpret_cast<const uint32_t *>(peer), o, nb, g_tp_ar.rank);
        }
        return;
    }
    if (g_tp_ar.wire == TP_AR_WIRE_Q8) {
        const int G = (int) (n / TP_AR_Q8_GRP);
        tp_dma_unpack_q8_kernel<T><<<std::min(tp_ar_cdiv(G, TP_AR_THREADS), 2048), TP_AR_THREADS, 0, s>>>(
            reinterpret_cast<const uint32_t *>(own), reinterpret_cast<const uint32_t *>(peer), o, G, g_tp_ar.rank);
    } else {
        const int V = (int) (n / 8);
        tp_dma_unpack_bf16_kernel<T><<<std::min(tp_ar_cdiv(V, TP_AR_THREADS), 2048), TP_AR_THREADS, 0, s>>>(
            reinterpret_cast<const uint4 *>(own), reinterpret_cast<const uint4 *>(peer), o, V, g_tp_ar.rank);
    }
}

// Spin path launch (immediate or deferred), dispatched on the source type.
void tp_ar_launch_any(const ggml_tensor * src, ggml_tensor * dst, cudaStream_t s) {
    switch (src->type) {
        case GGML_TYPE_F32:  tp_ar_launch<float>(src, dst, s);       break;
        case GGML_TYPE_BF16: tp_ar_launch<ggml_bf16_t>(src, dst, s); break;
        case GGML_TYPE_F16:  tp_ar_launch<ggml_fp16_t>(src, dst, s); break;
        default: GGML_ABORT("TP_ALLREDUCE: unsupported type %s", ggml_type_name(src->type));
    }
}

// Type dispatch for pack/unpack/spin. src type == dst type (checked by the supported() predicate).
void tp_ar_pack_any(cudaStream_t s, const ggml_tensor * src, unsigned char * stage, int64_t n) {
    switch (src->type) {
        case GGML_TYPE_F32:  tp_ar_dma_pack<float>(s, src, stage, n);       break;
        case GGML_TYPE_BF16: tp_ar_dma_pack<ggml_bf16_t>(s, src, stage, n); break;
        case GGML_TYPE_F16:  tp_ar_dma_pack<ggml_fp16_t>(s, src, stage, n); break;
        default: GGML_ABORT("TP_ALLREDUCE: unsupported type %s", ggml_type_name(src->type));
    }
}

void tp_ar_unpack_any(cudaStream_t s, ggml_type type, unsigned char * own, unsigned char * peer, void * out,
                      int64_t n) {
    switch (type) {
        case GGML_TYPE_F32:  tp_ar_dma_unpack<float>(s, own, peer, out, n);       break;
        case GGML_TYPE_BF16: tp_ar_dma_unpack<ggml_bf16_t>(s, own, peer, out, n); break;
        case GGML_TYPE_F16:  tp_ar_dma_unpack<ggml_fp16_t>(s, own, peer, out, n); break;
        default: GGML_ABORT("TP_ALLREDUCE: unsupported type %s", ggml_type_name(type));
    }
}

// Compute stream: unpack a DMA entry (its rx must be complete) and release its staging parity.
// ---------------------------------------------------------------------------
// Host comm mode (GGML_TP_COMM=host). The copy streams carry only copies and event records; every wait
// for the peer (flags) or for another stream (events) is done by a host thread, so no spinning kernel
// ever sits in a HW queue that compute may share. Compute waits only on plain events.
// Host threads: tx (D2H chunks, publish flag per chunk after its D2H event) and rx (per chunk: peer flag
// wait, H2D; then ack publish after the last H2D event). Calls are processed in order on each thread.
// ---------------------------------------------------------------------------
struct tp_host_job { uint64_t c; int p; size_t W; int nch; };
struct tp_host_chan {
    std::mutex m;
    std::condition_variable cv;
    std::deque<tp_host_job> q;
    void push(const tp_host_job & j) { { std::lock_guard<std::mutex> l(m); q.push_back(j); } cv.notify_one(); }
    tp_host_job pop() {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [this] { return !q.empty(); });
        tp_host_job j = q.front();
        q.pop_front();
        return j;
    }
};
// Heap-allocated and never destroyed: the detached host threads outlive main() and must not touch
// destroyed static objects during process teardown.
tp_host_chan & g_tp_txch = *new tp_host_chan;
tp_host_chan & g_tp_rxch = *new tp_host_chan;
std::atomic<uint64_t> g_tp_tx_done[TP_AR_DMA_PAR] = {};  // last call index + 1 whose D2H + txdone event are complete
std::atomic<uint64_t> g_tp_rx_done[TP_AR_DMA_PAR] = {};  // last call index + 1 whose H2D + rxdone event are complete
cudaEvent_t g_tp_ev_chunk_tx[TP_AR_DMA_MAX_CHUNKS] = {};
cudaEvent_t g_tp_ev_chunk_rx[TP_AR_DMA_MAX_CHUNKS] = {};

// Host spin until *p >= target (acquire). On timeout: set the err word (checked at the next dispatch) and return.
bool tp_host_wait_u64(const uint64_t * p, uint64_t target) {
    const auto t0 = std::chrono::steady_clock::now();
    while (__atomic_load_n(p, __ATOMIC_ACQUIRE) < target) {
        if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >
            g_tp_ar.timeout_ms) {
            __atomic_fetch_or(&g_tp_ar.hdr->err, 1u, __ATOMIC_RELAXED);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(2));
    }
    return true;
}
bool tp_host_wait_atomic(const std::atomic<uint64_t> & a, uint64_t target) {
    const auto t0 = std::chrono::steady_clock::now();
    while (a.load(std::memory_order_acquire) < target) {
        if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() >
            g_tp_ar.timeout_ms) {
            __atomic_fetch_or(&g_tp_ar.hdr->err, 1u, __ATOMIC_RELAXED);
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(2));
    }
    return true;
}

uint64_t * tp_host_flag(int r, int p, int k) {
    return reinterpret_cast<uint64_t *>(reinterpret_cast<unsigned char *>(g_tp_ar.hdr) +
                                        tp_ar_dma_flag_off(g_tp_ar.slot_bytes)) + (r * TP_AR_DMA_PAR + p) * TP_AR_MAX_BLOCKS + k;
}

void tp_host_tx_loop() {
    for (;;) {
        const tp_host_job j = g_tp_txch.pop();
        const int p = j.p, my = g_tp_ar.rank, peer = 1 - my;
        const uint64_t val = j.c + 1;
        CUDA_CHECK(cudaEventSynchronize(g_tp_ar.ev_packed[p]));
        if (j.c >= (uint64_t) TP_AR_DMA_PAR) {
            tp_host_wait_u64(tp_host_flag(peer, p, TP_AR_DMA_ACK), val - TP_AR_DMA_PAR);
        }
        const size_t chunk = (size_t) g_tp_ar.dma_chunk;
        for (int k = 0; k < j.nch; ++k) {
            const size_t off = (size_t) k * chunk;
            const size_t len = std::min(chunk, j.W - off);
            CUDA_CHECK(cudaMemcpyAsync(tp_dma_data_h(my, p) + off, g_tp_ar.send_stage[p] + off, len,
                                       cudaMemcpyDeviceToHost, g_tp_ar.tx));
            CUDA_CHECK(cudaEventRecord(g_tp_ev_chunk_tx[k], g_tp_ar.tx));
        }
        for (int k = 0; k < j.nch; ++k) {
            CUDA_CHECK(cudaEventSynchronize(g_tp_ev_chunk_tx[k]));
            __atomic_store_n(tp_host_flag(my, p, k), val, __ATOMIC_RELEASE);
        }
        CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_txdone[p], g_tp_ar.tx));
        g_tp_tx_done[p].store(val, std::memory_order_release);
    }
}

void tp_host_rx_loop() {
    for (;;) {
        const tp_host_job j = g_tp_rxch.pop();
        const int p = j.p, my = g_tp_ar.rank, peer = 1 - my;
        const uint64_t val = j.c + 1;
        if (j.c >= (uint64_t) TP_AR_DMA_PAR) {
            // recv staging parity p free: the unpack of call c-PAR was recorded before this job was queued
            CUDA_CHECK(cudaEventSynchronize(g_tp_ar.ev_unpack[p]));
        }
        const size_t chunk = (size_t) g_tp_ar.dma_chunk;
        for (int k = 0; k < j.nch; ++k) {
            const size_t off = (size_t) k * chunk;
            const size_t len = std::min(chunk, j.W - off);
            tp_host_wait_u64(tp_host_flag(peer, p, k), val);
            CUDA_CHECK(cudaMemcpyAsync(g_tp_ar.recv_stage[p] + off, tp_dma_data_h(peer, p) + off, len,
                                       cudaMemcpyHostToDevice, g_tp_ar.rx));
            CUDA_CHECK(cudaEventRecord(g_tp_ev_chunk_rx[k], g_tp_ar.rx));
        }
        if (j.nch > 0) {
            CUDA_CHECK(cudaEventSynchronize(g_tp_ev_chunk_rx[j.nch - 1]));  // all H2D of this call complete
        }
        __atomic_store_n(tp_host_flag(my, p, TP_AR_DMA_ACK), val, __ATOMIC_RELEASE);
        CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_rxdone[p], g_tp_ar.rx));
        g_tp_rx_done[p].store(val, std::memory_order_release);
    }
}

void tp_host_comm_start() {
    for (int k = 0; k < TP_AR_DMA_MAX_CHUNKS; ++k) {
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ev_chunk_tx[k], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&g_tp_ev_chunk_rx[k], cudaEventDisableTiming));
    }
    std::thread(tp_host_tx_loop).detach();
    std::thread(tp_host_rx_loop).detach();
}

void tp_ar_unpack_entry(cudaStream_t cs, tp_ar_pending & e) {
    GGML_ASSERT(!e.spin && !e.done);
    const int p = e.parity;
    if (g_tp_ar.comm_host) {
        // the rx thread has recorded ev_rxdone[p] for this call once its ack is published
        tp_host_wait_atomic(g_tp_rx_done[p], e.c + 1);
    }
    CUDA_CHECK(cudaStreamWaitEvent(cs, g_tp_ar.ev_rxdone[p], 0));
    tp_ar_unpack_any(cs, e.type, g_tp_ar.send_stage[p], g_tp_ar.recv_stage[p], e.out, e.n);
    CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_unpack[p], cs));
    e.done = true;
    if (g_tp_ar.live[p] == &e) {
        g_tp_ar.live[p] = nullptr;
    }
}

// Host comm mode enqueue: compute packs and records; the host threads do the rest.
void tp_ar_dma_enqueue_host(cudaStream_t cs, const ggml_tensor * src, ggml_tensor * dst, int64_t n, tp_ar_pending & e) {
    const uint64_t c = g_tp_ar.dcall++;
    const int      p = (int) (c % TP_AR_DMA_PAR);
    const size_t   W = tp_ar_wire_bytes(n);
    const size_t   chunk = (size_t) g_tp_ar.dma_chunk;
    const int      nch = (int) ((W + chunk - 1) / chunk);
    if (g_tp_ar.live[p] != nullptr) {
        tp_ar_unpack_entry(cs, *g_tp_ar.live[p]);
    }
    if (c >= (uint64_t) TP_AR_DMA_PAR) {
        // send staging parity p: the D2H of call c-PAR must be complete (its txdone event recorded)
        tp_host_wait_atomic(g_tp_tx_done[p], c - TP_AR_DMA_PAR + 1);
        CUDA_CHECK(cudaStreamWaitEvent(cs, g_tp_ar.ev_txdone[p], 0));
    }
    tp_ar_pack_any(cs, src, g_tp_ar.send_stage[p], n);
    CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_packed[p], cs));
    g_tp_txch.push(tp_host_job{c, p, W, nch});
    g_tp_rxch.push(tp_host_job{c, p, W, nch});
    e = tp_ar_pending{};
    e.c      = c;
    e.parity = p;
    e.out    = dst->data;
    e.n      = n;
    e.type   = src->type;
}

// Enqueue a DMA AR on tx/rx. Returns the entry (not yet unpacked).
// Sender (tx) of call c may overwrite shm parity p only after the peer acked call c-PAR (its rx finished
// the H2D of that data); the ack is the peer's flag [PAR-indexed TP_AR_DMA_ACK] = (c-PAR)+1.
// tx(c) no longer waits for rx(c-1): consecutive ARs overlap on the link up to PAR-1 deep.
void tp_ar_dma_enqueue(cudaStream_t cs, const ggml_tensor * src, ggml_tensor * dst, int64_t n, tp_ar_pending & e) {
    if (g_tp_ar.comm_host) {
        tp_ar_dma_enqueue_host(cs, src, dst, n, e);
        return;
    }
    const uint64_t c   = g_tp_ar.dcall++;
    const int      p   = (int) (c % TP_AR_DMA_PAR);
    const uint64_t val = c + 1;
    const int      my  = g_tp_ar.rank;
    const int      peer = 1 - my;
    const size_t   W   = tp_ar_wire_bytes(n);
    const size_t   chunk = (size_t) g_tp_ar.dma_chunk;
    const int      nch = (int) ((W + chunk - 1) / chunk);
    cudaStream_t   tx = g_tp_ar.tx, rx = g_tp_ar.comm_single ? g_tp_ar.tx : g_tp_ar.rx;
    unsigned *     err = reinterpret_cast<unsigned *>(g_tp_ar.xchg + offsetof(tp_ar_header, err));

    // Staging parity p still owned by an unfinished deferred call: unpack it now.
    if (g_tp_ar.live[p] != nullptr) {
        tp_ar_unpack_entry(cs, *g_tp_ar.live[p]);
    }

    // compute: pack into send staging parity p (after the call c-PAR D2H of that staging buffer).
    if (c >= (uint64_t) TP_AR_DMA_PAR) {
        CUDA_CHECK(cudaStreamWaitEvent(cs, g_tp_ar.ev_txdone[p], 0));
    }
    tp_ar_pack_any(cs, src, g_tp_ar.send_stage[p], n);
    CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_packed[p], cs));

    // tx: wait for the peer's ack of call c-PAR (its consumption of my shm parity p), then D2H chunks,
    // publishing a flag after each.
    CUDA_CHECK(cudaStreamWaitEvent(tx, g_tp_ar.ev_packed[p], 0));
    if (c >= (uint64_t) TP_AR_DMA_PAR) {
        tp_dma_wait_kernel<<<1, 1, 0, tx>>>(tp_dma_flag_d(peer, p, TP_AR_DMA_ACK), val - TP_AR_DMA_PAR,
                                            g_tp_ar.timeout_ticks, err);
    }
    if (g_tp_ar.comm_single) {
        // One comm stream, chunk-interleaved: D2H k, publish k, wait peer k, H2D k.
        if (c >= (uint64_t) TP_AR_DMA_PAR) {
            CUDA_CHECK(cudaStreamWaitEvent(rx, g_tp_ar.ev_unpack[p], 0));
        }
        for (int k = 0; k < nch; ++k) {
            const size_t off = (size_t) k * chunk;
            const size_t len = std::min(chunk, W - off);
            CUDA_CHECK(cudaMemcpyAsync(tp_dma_data_h(my, p) + off, g_tp_ar.send_stage[p] + off, len,
                                       cudaMemcpyDeviceToHost, tx));
            tp_dma_publish_kernel<<<1, 1, 0, tx>>>(tp_dma_flag_d(my, p, k), val);
            tp_dma_wait_kernel<<<1, 1, 0, tx>>>(tp_dma_flag_d(peer, p, k), val, g_tp_ar.timeout_ticks, err);
            CUDA_CHECK(cudaMemcpyAsync(g_tp_ar.recv_stage[p] + off, tp_dma_data_h(peer, p) + off, len,
                                       cudaMemcpyHostToDevice, tx));
        }
        CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_txdone[p], tx));
        tp_dma_publish_kernel<<<1, 1, 0, tx>>>(tp_dma_flag_d(my, p, TP_AR_DMA_ACK), val);
        CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_rxdone[p], tx));
        e = tp_ar_pending{};
        e.parity = p;
        e.out    = dst->data;
        e.n      = n;
        e.type   = src->type;
        return;
    }
    for (int k = 0; k < nch; ++k) {
        const size_t off = (size_t) k * chunk;
        const size_t len = std::min(chunk, W - off);
        CUDA_CHECK(cudaMemcpyAsync(tp_dma_data_h(my, p) + off, g_tp_ar.send_stage[p] + off, len,
                                   cudaMemcpyDeviceToHost, tx));
        tp_dma_publish_kernel<<<1, 1, 0, tx>>>(tp_dma_flag_d(my, p, k), val);
    }
    CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_txdone[p], tx));

    // rx: wait for each peer chunk flag, then H2D it into recv staging parity p; then ack.
    if (c >= (uint64_t) TP_AR_DMA_PAR) {
        CUDA_CHECK(cudaStreamWaitEvent(rx, g_tp_ar.ev_unpack[p], 0));
    }
    for (int k = 0; k < nch; ++k) {
        const size_t off = (size_t) k * chunk;
        const size_t len = std::min(chunk, W - off);
        tp_dma_wait_kernel<<<1, 1, 0, rx>>>(tp_dma_flag_d(peer, p, k), val, g_tp_ar.timeout_ticks, err);
        CUDA_CHECK(cudaMemcpyAsync(g_tp_ar.recv_stage[p] + off, tp_dma_data_h(peer, p) + off, len,
                                   cudaMemcpyHostToDevice, rx));
    }
    tp_dma_publish_kernel<<<1, 1, 0, rx>>>(tp_dma_flag_d(my, p, TP_AR_DMA_ACK), val);
    CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_rxdone[p], rx));

    e = tp_ar_pending{};
    e.c      = c;
    e.parity = p;
    e.out    = dst->data;
    e.n      = n;
    e.type   = src->type;
}

// Spin path ordering: every spin kernel advances the device seq, so spin kernels on the compute and
// rx streams must be totally ordered. last_spin_stream records where the last one ran.
cudaStream_t g_tp_ar_last_spin_stream = nullptr;

void tp_ar_spin_wait_prev(cudaStream_t s) {
    if (g_tp_ar_last_spin_stream != nullptr && g_tp_ar_last_spin_stream != s) {
        CUDA_CHECK(cudaStreamWaitEvent(s, g_tp_ar.ev_spin_last, 0));
    }
}

void tp_ar_spin_mark(cudaStream_t s) {
    CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_spin_last, s));
    g_tp_ar_last_spin_stream = s;
}

} // namespace

// Compute stream of the last dispatched op (finish() unpacks on it).
namespace {
cudaStream_t g_tp_ar_compute = nullptr;
} // namespace

// Path choice, evaluated before the exchange is set up, from the same env as tp_ar_init. The copy-engine
// path is used iff n*2 (bf16-equivalent bytes) >= GGML_TP_DMA_MIN_BYTES. Also true in deferred mode on
// this thread (the graph builder then keeps the graph eager).
bool ggml_cuda_tp_allreduce_is_eager_only(const ggml_tensor * op) {
    static const unsigned long long dma_min = [] {
        const char * e = std::getenv("GGML_TP_DMA_MIN_BYTES");
        return (e != nullptr && *e != '\0') ? (unsigned long long) std::strtoull(e, nullptr, 10)
                                             : (unsigned long long) TP_AR_DEFAULT_DMA_MIN;
    }();
    const int64_t n = ggml_nelements(op);
    static const bool f32 = [] {
        const char * e = std::getenv("GGML_TP_WIRE");
        return e != nullptr && std::strcmp(e, "f32") == 0;
    }();
    return (unsigned long long) n * 2 >= dma_min || f32 || g_tp_ar_defer_slot >= 0;
}

bool ggml_cuda_tp_allreduce_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_TP_ALLREDUCE || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src = op->src[0];
    if (src->type != op->type) {
        return false;
    }
    if (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_BF16 && src->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(op)) {
        return false;
    }
    return ggml_nelements(op) % 8 == 0;
}

void ggml_cuda_op_tp_allreduce(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    // MAD-LAB diagnostic GGML_TP_AR_FAKE=1 (both ranks): no exchange, no shm, no sequence bump;
    // dst = 2*src via a temporary SCALE node on the compute stream. Output is garbage, timing is real.
    {
        static const bool fake_ar = [] { const char * e = std::getenv("GGML_TP_AR_FAKE"); return e != nullptr && e[0] == '1'; }();
        if (fake_ar) {
            void ggml_cuda_op_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
            ggml_tensor tmp = *dst;
            tmp.op     = GGML_OP_SCALE;
            tmp.src[0] = const_cast<ggml_tensor *>(src);
            tmp.src[1] = nullptr;
            const float p[2] = { 2.0f, 0.0f };
            memcpy(tmp.op_params, p, sizeof(p));
            ggml_cuda_op_scale(ctx, &tmp);
            return;
        }
    }
    GGML_ASSERT(ggml_cuda_tp_allreduce_supported(dst));

    tp_ar_init(ctx);

    const int64_t n = ggml_nelements(dst);
    // Path choice depends only on n (bf16-equivalent bytes vs GGML_TP_DMA_MIN_BYTES), so both ranks agree.
    // f32 (test wire) has no spin kernel: every call takes the copy-engine path.
    const bool use_dma = (size_t) n * sizeof(ggml_bf16_t) >= g_tp_ar.dma_min || g_tp_ar.wire == TP_AR_WIRE_F32;
    if (!use_dma && g_tp_ar.wire_small == TP_AR_WIRE_Q8 && n % TP_AR_Q8_GRP != 0) {
        GGML_ABORT("TP_ALLREDUCE q8: element count %lld is not a multiple of %d", (long long) n, TP_AR_Q8_GRP);
    }
    const size_t wire_bytes = use_dma ? tp_ar_wire_bytes(n) : tp_ar_small_bytes(n);
    if (wire_bytes > g_tp_ar.slot_bytes) {
        GGML_ABORT("TP_ALLREDUCE: call needs %zu bytes of payload but GGML_TP_SLOT_BYTES is %zu; "
                   "raise GGML_TP_SLOT_BYTES on both ranks", wire_bytes, g_tp_ar.slot_bytes);
    }
    tp_ar_check_err();

    cudaStream_t cs = ctx.stream();
    g_tp_ar_compute = cs;
    const bool capturing = tp_ar_capturing(cs);
    const bool deferred  = g_tp_ar_defer_slot >= 0;

    const bool lowbit = g_tp_ar.wire == TP_AR_WIRE_Q6 || g_tp_ar.wire == TP_AR_WIRE_Q4R ||
                        g_tp_ar.wire == TP_AR_WIRE_Q5R || g_tp_ar.wire == TP_AR_WIRE_Q6R;
    if (use_dma && g_tp_ar.wire == TP_AR_WIRE_Q8 && n % TP_AR_Q8_GRP != 0) {
        GGML_ABORT("TP_ALLREDUCE q8: element count %lld is not a multiple of %d", (long long) n, TP_AR_Q8_GRP);
    }
    if (use_dma && lowbit && n % 128 != 0) {
        GGML_ABORT("TP_ALLREDUCE %s: element count %lld is not a multiple of 128",
                   g_tp_ar.wire == TP_AR_WIRE_Q6 ? "q6" : "q4r", (long long) n);
    }
    if (use_dma) {
        // Debug dump (GGML_TP_DUMP_CALL=k, GGML_TP_DUMP_DIR=dir): this rank's AR input at call index k as f32.
        static const long long dump_call = [] {
            const char * e = std::getenv("GGML_TP_DUMP_CALL");
            return e != nullptr ? std::atoll(e) : -1LL;
        }();
        if (dump_call >= 0 && (long long) g_tp_ar.dcall == dump_call && !capturing) {
            const char * dir = std::getenv("GGML_TP_DUMP_DIR");
            CUDA_CHECK(cudaStreamSynchronize(cs));
            std::vector<float> host((size_t) n);
            if (src->type == GGML_TYPE_F32) {
                CUDA_CHECK(cudaMemcpy(host.data(), src->data, (size_t) n * 4, cudaMemcpyDeviceToHost));
            } else {
                std::vector<uint16_t> raw((size_t) n);
                CUDA_CHECK(cudaMemcpy(raw.data(), src->data, (size_t) n * 2, cudaMemcpyDeviceToHost));
                for (int64_t i = 0; i < n; ++i) {
                    if (src->type == GGML_TYPE_BF16) {
                        const uint32_t u = (uint32_t) raw[i] << 16;
                        std::memcpy(&host[i], &u, 4);
                    } else {
                        host[i] = __builtin_bit_cast(float, 0.f);  // f16 source not used by the dump
                    }
                }
            }
            const std::string fn = std::string(dir ? dir : ".") + "/rank" + std::to_string(g_tp_ar.rank) +
                                   "_call" + std::to_string(dump_call) + ".f32";
            if (FILE * f = std::fopen(fn.c_str(), "wb")) {
                std::fwrite(host.data(), sizeof(float), (size_t) n, f);
                std::fclose(f);
            }
            GGML_LOG_INFO("TP_ALLREDUCE: dumped call %lld (%lld elems) to %s\n", dump_call, (long long) n, fn.c_str());
        }
        if (capturing) {
            GGML_ABORT("TP_ALLREDUCE: copy-engine path (GGML_TP_DMA_MIN_BYTES=%llu, payload %zu B) is eager-only "
                       "and cannot be graph-captured", g_tp_ar.dma_min, wire_bytes);
        }
        if (deferred) {
            auto & q = g_tp_ar_queue[g_tp_ar_defer_slot];
            q.emplace_back();
            tp_ar_dma_enqueue(cs, src, dst, n, q.back());
            g_tp_ar.live[q.back().parity] = &q.back();
        } else {
            tp_ar_pending e;
            tp_ar_dma_enqueue(cs, src, dst, n, e);
            g_tp_ar.live[e.parity] = &e;
            tp_ar_unpack_entry(cs, e);
        }
        return;
    }

    if (deferred) {
        // Small payload, deferred: spin kernel on the spin stream after the producer; finish waits its event.
        if (capturing) {
            GGML_ABORT("TP_ALLREDUCE: deferred spin launch while the stream is capturing");
        }
        cudaStream_t spin_s = g_tp_ar.spin;
        CUDA_CHECK(cudaEventRecord(g_tp_ar.ev_src, cs));
        CUDA_CHECK(cudaStreamWaitEvent(spin_s, g_tp_ar.ev_src, 0));
        tp_ar_spin_wait_prev(spin_s);
        tp_ar_launch_any(src, dst, spin_s);
        tp_ar_spin_mark(spin_s);
        tp_ar_pending e;
        e.spin = true;
        e.ev   = tp_ar_pool_get();
        CUDA_CHECK(cudaEventRecord(e.ev, spin_s));
        e.out  = dst->data;
        e.n    = n;
        e.type = src->type;
        g_tp_ar_queue[g_tp_ar_defer_slot].push_back(e);
        return;
    }

    // Immediate spin path (unchanged kernel; the seq ordering event is only used outside capture).
    if (!capturing) {
        tp_ar_spin_wait_prev(cs);
    }
    tp_ar_launch_any(src, dst, cs);
    if (!capturing) {
        tp_ar_spin_mark(cs);
    }
}

// Public: deferred mode for ARs launched from this host thread (see header for the ordering contract).
void ggml_backend_cuda_tp_ar_set_deferred(int slot) {
    GGML_ASSERT(slot >= -1 && slot < TP_AR_MAX_SLOTS);
    g_tp_ar_defer_slot = slot;
}

void ggml_backend_cuda_tp_ar_finish(int slot) {
    GGML_ASSERT(slot >= 0 && slot < TP_AR_MAX_SLOTS);
    auto & q = g_tp_ar_queue[slot];
    if (!q.empty()) {
        GGML_ASSERT(g_tp_ar.ready && g_tp_ar_compute != nullptr);
        for (auto & e : q) {
            if (e.done) {
                continue;
            }
            if (e.spin) {
                CUDA_CHECK(cudaStreamWaitEvent(g_tp_ar_compute, e.ev, 0));
                tp_ar_pool_put(e.ev);
                e.ev = nullptr;
                e.done = true;
            } else {
                tp_ar_unpack_entry(g_tp_ar_compute, e);
            }
        }
        q.clear();
    }
    if (g_tp_ar.ready) {
        tp_ar_check_err();
    }
}

#else  // !GGML_USE_HIP

bool ggml_cuda_tp_allreduce_supported(const ggml_tensor *) {
    return false;
}

void ggml_cuda_op_tp_allreduce(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_OP_TP_ALLREDUCE is HIP-only");
}

bool ggml_cuda_tp_allreduce_is_eager_only(const ggml_tensor *) {
    return false;
}

void ggml_backend_cuda_tp_ar_set_deferred(int slot) {
    GGML_ASSERT(slot == -1);  // only immediate mode exists without HIP
}

void ggml_backend_cuda_tp_ar_finish(int) {}

#endif // GGML_USE_HIP
