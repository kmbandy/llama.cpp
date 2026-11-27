// ik-xdma.cu -- IKF_TP2_PP copy-engine (SDMA) transfers for the TP2 prefill exchange.
// HIP's cross-device copies are not usable on this pair (one-way peer access: only device 1, the RX 9070 XT, may initiate
// peer traffic; hipMemcpyAsync between the two segfaults), so the copies go through ROCr on device 1's agent: both
// directions (device 1 -> device 0 memory and device 0 -> device 1 memory) are executed by device 1's SDMA engines. Device 0
// never initiates peer traffic: it only writes its own memory and host-memory signals.
// Ordering without host waits: a copy depends on a ROCr signal (initial value 1) that a one-thread kernel on the producing
// card's stream stores to 0 after the encode (ikf_dma_release, system-scope release). The SDMA engine waits on the signal
// itself, so the copy can be enqueued before the producer's work exists. Signals are reset by the host between chunks
// (ikf_dma_reset; both cards drained). Receivers poll the 8-bit seq of each unit in their own memory (no completion wait).
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
struct dma_state {
    bool ok = false;
    hsa_agent_t a1 {};                 // device 1's GPU agent (executes every copy)
    uint32_t engines = 0;              // SDMA engine mask available for a1 -> a1 (peer) copies
    hsa_amd_sdma_engine_id_t eng[2] = { HSA_AMD_SDMA_ENGINE_0, HSA_AMD_SDMA_ENGINE_0 };
    std::vector<hsa_signal_t> sig;     // pool
    std::vector<long *> val;           // value pointers of the pool (device-visible, system memory)
};
dma_state g_dma;

struct agent_find { int want_bus; hsa_agent_t found; bool have; };
hsa_status_t find_agent_cb(hsa_agent_t a, void * d) {
    hsa_device_type_t t;
    if (hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS || t != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    uint32_t bdf = 0;
    if (hsa_agent_get_info(a, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_BDFID, &bdf) != HSA_STATUS_SUCCESS) return HSA_STATUS_SUCCESS;
    agent_find * f = (agent_find *) d;
    if ((int) ((bdf >> 8) & 0xff) == f->want_bus) { f->found = a; f->have = true; }
    return HSA_STATUS_SUCCESS;
}

__global__ void ikf_dma_release_kernel(long * v) {
    __threadfence_system();
    __hip_atomic_store(v, 0l, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
// IKF_DMA_REL_AGENT=1 (measurement): agent-scope release (the encoded units are in fine-grained memory; a system-scope release
// may write back the whole L2, G63: ~150-180 us between the encode and the next kernel)
__global__ void ikf_dma_release_agent_kernel(long * v) {
    __hip_atomic_store(v, 0l, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace

extern "C" {

// once: device 1's agent (matched by PCI bus with HIP device 1) and its SDMA engines. Returns 0 on success.
int ikf_dma_init(void) {
    if (g_dma.ok) return 0;
    hipDeviceProp_t p {};
    if (hipGetDeviceProperties(&p, 1) != hipSuccess) return -1;
    if (hsa_init() != HSA_STATUS_SUCCESS) return -2;
    agent_find f { p.pciBusID, {}, false };
    if (hsa_iterate_agents(find_agent_cb, &f) != HSA_STATUS_SUCCESS || !f.have) return -3;
    g_dma.a1 = f.found;
    // G115: the engines that EXIST (agent info), not hsa_amd_memory_copy_engine_status's currently-idle mask: an init while the
    // runtime had one engine busy put push and pull on the same engine (they serialized: -6.5% prefill)
    uint32_t m = 0, ns = 0;
    if (hsa_agent_get_info(g_dma.a1, (hsa_agent_info_t) HSA_AMD_AGENT_INFO_NUM_SDMA_ENG, &ns) == HSA_STATUS_SUCCESS && ns >= 2) {
        m = 0x3u;   // engines 0 and 1
    } else if (hsa_amd_memory_copy_engine_status(g_dma.a1, g_dma.a1, &m) != HSA_STATUS_SUCCESS || m == 0) {
        return -4;
    }
    g_dma.engines = m;
    int n = 0;
    for (int b = 0; b < 16 && n < 2; ++b) {
        if (m & (1u << b)) g_dma.eng[n++] = (hsa_amd_sdma_engine_id_t) (1u << b);
    }
    if (n == 1) g_dma.eng[1] = g_dma.eng[0];
    fprintf(stderr, "ikf_dma_init: device-1 SDMA engines %u (mask 0x%x): push 0x%x, pull 0x%x\n", ns, m, (unsigned) g_dma.eng[0], (unsigned) g_dma.eng[1]);
    g_dma.ok = true;
    return 0;
}
unsigned ikf_dma_engines(void) { return g_dma.engines; }

// a pool of n signals (value 1). Returns the pool size, or -1.
int ikf_dma_pool(int n) {
    if (!g_dma.ok || n <= 0) return -1;
    if ((int) g_dma.sig.size() >= n) return (int) g_dma.sig.size();
    while ((int) g_dma.sig.size() < n) {
        hsa_signal_t s;
        // GPU-only attribute: required for hsa_amd_signal_value_pointer (the release kernels store through it); the host
        // still resets / polls the value (no interrupt wait)
        if (hsa_amd_signal_create(1, 0, nullptr, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &s) != HSA_STATUS_SUCCESS) return -1;
        volatile hsa_signal_value_t * vp = nullptr;
        if (hsa_amd_signal_value_pointer(s, &vp) != HSA_STATUS_SUCCESS || !vp) return -1;
        g_dma.sig.push_back(s);
        g_dma.val.push_back((long *) vp);
    }
    return (int) g_dma.sig.size();
}
// every pool signal back to 1 (host; no copy or release may be in flight)
void ikf_dma_reset(void) {
    for (auto & s : g_dma.sig) hsa_signal_store_relaxed(s, 1);
}
// on stream st (any device): after the work before it, signal i := 0
// value pointer of pool signal i (the fused encode release stores 0 through it), null if out of range
long * ikf_dma_valptr(int i) {
    if (i < 0 || i >= (int) g_dma.val.size()) return nullptr;
    return g_dma.val[(size_t) i];
}
int ikf_dma_release(int i, hipStream_t st) {
    if (i < 0 || i >= (int) g_dma.val.size()) return -1;
    static const bool agent = [] { const char * e = getenv("IKF_DMA_REL_AGENT"); return e && atoi(e) == 1; }();
    if (agent) hipLaunchKernelGGL(ikf_dma_release_agent_kernel, dim3(1), dim3(1), 0, st, g_dma.val[(size_t) i]);
    else hipLaunchKernelGGL(ikf_dma_release_kernel, dim3(1), dim3(1), 0, st, g_dma.val[(size_t) i]);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
// device 1's SDMA engine e (0 / 1): dst <- src (bytes) once signal dep reaches 0; completion: signal done (decremented)
int ikf_dma_copy(void * dst, const void * src, size_t bytes, int dep, int done, int e) {
    if (!g_dma.ok || dep < 0 || done < 0 || dep >= (int) g_dma.sig.size() || done >= (int) g_dma.sig.size() || bytes == 0) return -1;
    const hsa_signal_t d = g_dma.sig[(size_t) dep];
    const hsa_status_t r = hsa_amd_memory_async_copy_on_engine(dst, g_dma.a1, src, g_dma.a1, bytes, 1, &d, g_dma.sig[(size_t) done],
                                                               g_dma.eng[e & 1], true);
    return r == HSA_STATUS_SUCCESS ? 0 : -(int) r;
}
// host wait (tests): signal i below 1, up to ms milliseconds. 0: reached.
int ikf_dma_wait(int i, int ms) {
    if (i < 0 || i >= (int) g_dma.sig.size()) return -1;
    const auto t0 = std::chrono::steady_clock::now();
    while (hsa_signal_load_scacquire(g_dma.sig[(size_t) i]) >= 1) {   // GPU-only signal: host polls
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() > ms) return 1;
    }
    return 0;
}
// copy timestamps (measurement, IKF_TP2_PP_STAMP): enable ROCr async-copy profiling; time of the copy that decremented signal i
// (HSA system timestamp ticks; freq: ticks per second)
int ikf_dma_prof(int on, unsigned long long * freq) {
    if (freq) { uint64_t f = 0; hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &f); *freq = f; }
    return hsa_amd_profiling_async_copy_enable(on != 0) == HSA_STATUS_SUCCESS ? 0 : -1;
}
int ikf_dma_copy_time(int i, unsigned long long * start, unsigned long long * end) {
    if (i < 0 || i >= (int) g_dma.sig.size()) return -1;
    hsa_amd_profiling_async_copy_time_t t {};
    if (hsa_amd_profiling_get_async_copy_time(g_dma.sig[(size_t) i], &t) != HSA_STATUS_SUCCESS) return -1;
    *start = t.start; *end = t.end;
    return 0;
}
// fine-grained device memory on device dv (seq-polled receive / SDMA source buffers), zeroed
void * ikf_dma_alloc_fine(int dv, size_t bytes) {
    int prev = 0;
    if (bytes == 0 || hipGetDevice(&prev) != hipSuccess || hipSetDevice(dv) != hipSuccess) return nullptr;
    void * p = nullptr;
    if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess) p = nullptr;
    else if (hipMemset(p, 0, bytes) != hipSuccess) { (void) hipFree(p); p = nullptr; }
    (void) hipSetDevice(prev);
    return p;
}

}  // extern "C"
