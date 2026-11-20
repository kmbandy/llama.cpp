// GGML_HIP_P2P_INITIATOR=1 (default off): GPU-driven cross-device tensor copies for split inputs on rigs where
// peer access exists in ONE direction only (mad-lab-main: the TB3 RX 9070 XT can read and write the R9700's VRAM,
// the R9700 cannot reach the 9070 XT, whose BAR is 256 MB). Replaces the host-staged path (producer stream sync,
// synchronous D2H, synchronous H2D) with one copy kernel on whichever device can reach the other:
//   push: the source device can access the destination -> kernel on the SOURCE stream writes dst over the link;
//   pull: the destination device can access the source -> the destination stream waits on an event recorded on
//         the source stream, then a kernel on the DESTINATION stream reads src over the link.
// Bytes are copied verbatim (exact). No host synchronisation.

#include "xdev-p2p.cuh"

#if defined(GGML_USE_HIP)

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

static __global__ void k_xdev_copy(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst, const size_t n) {
    const size_t tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
    size_t done = 0;
    if (aligned) {
        const size_t n16 = n / 16;
        const uint4 * s = reinterpret_cast<const uint4 *>(src);
        uint4 *       d = reinterpret_cast<uint4 *>(dst);
        for (size_t i = tid; i < n16; i += stride) {
            d[i] = s[i];
        }
        done = n16 * 16;
    }
    for (size_t i = done + tid; i < n; i += stride) {
        dst[i] = src[i];
    }
    // Peer writes travel over the link as posted writes; make them visible system-wide before the kernel's
    // completion signal fires (the consumer orders on that signal through an event).
    __threadfence_system();
}

bool ggml_hip_p2p_initiator_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HIP_P2P_INITIATOR");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

// can[a][b] = device a can access device b's memory, with peer access enabled from a to b.
// -1 unknown, 0 no, 1 yes. Queried and enabled once per ordered pair.
static int g_xdev_can[GGML_HIP_XDEV_MAX_DEVICES][GGML_HIP_XDEV_MAX_DEVICES];
static std::once_flag g_xdev_once;
static std::mutex g_xdev_mtx;

static bool xdev_can_access(int a, int b) {
    if (a < 0 || b < 0 || a >= GGML_HIP_XDEV_MAX_DEVICES || b >= GGML_HIP_XDEV_MAX_DEVICES || a == b) {
        return false;
    }
    std::call_once(g_xdev_once, [] {
        for (int i = 0; i < GGML_HIP_XDEV_MAX_DEVICES; ++i) {
            for (int j = 0; j < GGML_HIP_XDEV_MAX_DEVICES; ++j) {
                g_xdev_can[i][j] = -1;
            }
        }
    });
    std::lock_guard<std::mutex> lk(g_xdev_mtx);
    int & c = g_xdev_can[a][b];
    if (c >= 0) {
        return c == 1;
    }
    int can = 0;
    if (hipDeviceCanAccessPeer(&can, a, b) != hipSuccess) {
        (void) hipGetLastError();
        can = 0;
    }
    if (can) {
        int prev = 0;
        (void) hipGetDevice(&prev);
        (void) hipSetDevice(a);
        const hipError_t err = hipDeviceEnablePeerAccess(b, 0);
        if (err != hipSuccess && err != hipErrorPeerAccessAlreadyEnabled) {
            can = 0;
        }
        (void) hipGetLastError();
        (void) hipSetDevice(prev);
    }
    c = can ? 1 : 0;
    fprintf(stderr, "ggml_hip_p2p_initiator: device %d -> device %d memory: %s\n", a, b, c ? "peer access enabled" : "no peer access");
    return c == 1;
}

ggml_hip_xdev_dir ggml_hip_p2p_initiator_dir(int src_dev, int dst_dev) {
    if (!ggml_hip_p2p_initiator_enabled()) {
        return GGML_HIP_XDEV_NONE;
    }
    if (xdev_can_access(src_dev, dst_dev)) {
        return GGML_HIP_XDEV_PUSH;
    }
    if (xdev_can_access(dst_dev, src_dev)) {
        return GGML_HIP_XDEV_PULL;
    }
    return GGML_HIP_XDEV_NONE;
}

static std::atomic<uint64_t> g_xdev_n_push{0};
static std::atomic<uint64_t> g_xdev_n_pull{0};
static std::atomic<uint64_t> g_xdev_bytes{0};

void ggml_hip_p2p_copy_launch(int exec_dev, hipStream_t stream, const void * src, void * dst, size_t nbytes, bool push) {
    if (nbytes == 0) {
        return;
    }
    int prev = 0;
    (void) hipGetDevice(&prev);
    if (prev != exec_dev) {
        (void) hipSetDevice(exec_dev);
    }
    const int    block = 256;
    const size_t units = (nbytes + 15) / 16;
    const int    grid  = (int) std::min<size_t>((units + block - 1) / block, 64);
    k_xdev_copy<<<grid, block, 0, stream>>>((const uint8_t *) src, (uint8_t *) dst, nbytes);
    if (prev != exec_dev) {
        (void) hipSetDevice(prev);
    }
    (push ? g_xdev_n_push : g_xdev_n_pull).fetch_add(1, std::memory_order_relaxed);
    const uint64_t b = g_xdev_bytes.fetch_add(nbytes, std::memory_order_relaxed) + nbytes;
    const uint64_t n = g_xdev_n_push.load(std::memory_order_relaxed) + g_xdev_n_pull.load(std::memory_order_relaxed);
    if ((n & ((1u << 16) - 1)) == 0) {
        fprintf(stderr, "ggml_hip_p2p_initiator: copies push=%llu pull=%llu bytes=%llu\n",
                (unsigned long long) g_xdev_n_push.load(), (unsigned long long) g_xdev_n_pull.load(), (unsigned long long) b);
    }
}

// ---- GGML_HIP_P2P_BATCH=1: queue the copies of one (src_dev, dst_dev, direction) group and flush them as ONE
// multi-segment kernel with one event pair, instead of one kernel + event pair per tensor. Flushed by
// ggml_hip_p2p_batch_flush(), which hip_xdev_batch_flush() calls before every graph compute and synchronize, i.e.
// right after the scheduler has queued a split's inputs and before anything else is enqueued.

static constexpr int kP2PMaxSeg = 16;
struct p2p_seg_args {
    const uint8_t * src[kP2PMaxSeg];
    uint8_t *       dst[kP2PMaxSeg];
    size_t          n[kP2PMaxSeg];
    int             nseg;
};

static __global__ void k_xdev_copy_multi(const p2p_seg_args a) {
    const int s = blockIdx.y;
    if (s >= a.nseg) {
        return;
    }
    const uint8_t * __restrict__ src = a.src[s];
    uint8_t * __restrict__       dst = a.dst[s];
    const size_t n      = a.n[s];
    const size_t tid    = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
    size_t done = 0;
    if (aligned) {
        const size_t n16 = n / 16;
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src);
        uint4 *       d4 = reinterpret_cast<uint4 *>(dst);
        for (size_t i = tid; i < n16; i += stride) {
            d4[i] = s4[i];
        }
        done = n16 * 16;
    }
    for (size_t i = done + tid; i < n; i += stride) {
        dst[i] = src[i];
    }
    __threadfence_system();
}

bool ggml_hip_p2p_batch_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HIP_P2P_BATCH");
        return ggml_hip_p2p_initiator_enabled() && e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

struct p2p_pending {
    int          src_dev = -1, dst_dev = -1;
    hipStream_t  src_stream = nullptr, dst_stream = nullptr;
    bool         push = false;
    p2p_seg_args a{};
    size_t       max_n = 0;
};
static thread_local p2p_pending g_p2p_pend;
static thread_local hipEvent_t  g_p2p_ev_src[GGML_HIP_XDEV_MAX_DEVICES];
static thread_local hipEvent_t  g_p2p_ev_dst[GGML_HIP_XDEV_MAX_DEVICES];

static hipEvent_t p2p_event(hipEvent_t * tab, int dev) {
    if (tab[dev] == nullptr) {
        int prev = 0;
        (void) hipGetDevice(&prev);
        (void) hipSetDevice(dev);
        (void) hipEventCreateWithFlags(&tab[dev], hipEventDisableTiming);
        (void) hipSetDevice(prev);
    }
    return tab[dev];
}

void ggml_hip_p2p_batch_flush() {
    p2p_pending & p = g_p2p_pend;
    if (p.a.nseg == 0) {
        return;
    }
    int prev = 0;
    (void) hipGetDevice(&prev);
    const int    block = 256;
    const size_t units = (p.max_n + 15) / 16;
    const int    gx    = (int) std::max<size_t>(1, std::min<size_t>((units + block - 1) / block, 32));
    const dim3   grid(gx, p.a.nseg, 1);
    if (p.push) {
        // the destination must be done with the previous contents of its input buffers
        hipEvent_t ed = p2p_event(g_p2p_ev_dst, p.dst_dev);
        (void) hipSetDevice(p.dst_dev);
        (void) hipEventRecord(ed, p.dst_stream);
        (void) hipSetDevice(p.src_dev);
        (void) hipStreamWaitEvent(p.src_stream, ed, 0);
        k_xdev_copy_multi<<<grid, block, 0, p.src_stream>>>(p.a);
        hipEvent_t es = p2p_event(g_p2p_ev_src, p.src_dev);
        (void) hipEventRecord(es, p.src_stream);
        (void) hipSetDevice(p.dst_dev);
        (void) hipStreamWaitEvent(p.dst_stream, es, 0);
    } else {
        hipEvent_t es = p2p_event(g_p2p_ev_src, p.src_dev);
        (void) hipSetDevice(p.src_dev);
        (void) hipEventRecord(es, p.src_stream);
        (void) hipSetDevice(p.dst_dev);
        (void) hipStreamWaitEvent(p.dst_stream, es, 0);
        k_xdev_copy_multi<<<grid, block, 0, p.dst_stream>>>(p.a);
    }
    (void) hipSetDevice(prev);
    (p.push ? g_xdev_n_push : g_xdev_n_pull).fetch_add((uint64_t) p.a.nseg, std::memory_order_relaxed);
    p.a.nseg = 0;
    p.max_n  = 0;
}

void ggml_hip_p2p_batch_queue(int src_dev, int dst_dev, hipStream_t src_stream, hipStream_t dst_stream,
                              const void * src, void * dst, size_t nbytes, bool push) {
    p2p_pending & p = g_p2p_pend;
    if (p.a.nseg > 0 && (p.src_dev != src_dev || p.dst_dev != dst_dev || p.src_stream != src_stream ||
                         p.dst_stream != dst_stream || p.push != push || p.a.nseg == kP2PMaxSeg)) {
        ggml_hip_p2p_batch_flush();
    }
    p.src_dev = src_dev; p.dst_dev = dst_dev; p.src_stream = src_stream; p.dst_stream = dst_stream; p.push = push;
    p.a.src[p.a.nseg] = (const uint8_t *) src;
    p.a.dst[p.a.nseg] = (uint8_t *) dst;
    p.a.n[p.a.nseg]   = nbytes;
    p.a.nseg++;
    p.max_n = std::max(p.max_n, nbytes);
}

#endif // GGML_USE_HIP
