// test-xdev-mailbox-bench.cpp -- two-GPU handoff transport microbench (P1 of spec 1208454d).
// Not a ctest test. Needs both GPUs; run it by hand.
//
// Topology (measured): device 0 = R9700 (PCIe), device 1 = RX 9070 XT (Thunderbolt 3). Only kernels running on
// device 1 can read or write device 0 memory (peer access enabled on device 1). Device 0 cannot reach device 1.
// No hipMemcpyPeer, no memcpy into device 1.
//
// Mailbox layout (flag-in-data): a mailbox is an array of 16-byte units. Each unit is 3 data words (x, y, z) and
// one seq word (w). A payload of B data bytes uses ceil(B / 12) units. The sender writes a whole unit with one
// 16-byte store (w = iteration + 1). The receiver accepts a unit only when w == expected seq. There is no separate
// doorbell and no fence between data and flag.
//
// Modes:
//   A  device-0 persistent. Request and response mailboxes in device-0 VRAM (fine-grained).
//   B  request mailbox in host pinned memory (coherent, mapped), written by device 0 and read by device 1.
//      Response stays in device-0 VRAM.
//   C  device 0 not persistent: per handoff a post kernel (writes req), a busy kernel (--gap-us, stands in for the
//      R9700's own work) and a wait kernel (polls resp). hipEvents on device 0 give the wall time from post launch to
//      wait completion. The wait kernel's own duration gives the exposed wait.
//   D  bandwidth sanity: one-shot 1 MiB pull (device 1 reads device-0 VRAM) and push (device 1 writes device-0 VRAM).
//
// Device 1 is persistent in modes A, B and C. Per iteration it polls the req mailbox (bounded), pulls the units into
// device-1 local staging, arrives on a device-1-local counter (agent-scope atomic) and waits until all --dev1-wgs
// workgroups have arrived (bounded), then writes the resp mailbox from staging with the response transform
// (data ^ 0x5a5a5a5a). All workgroups must be co-resident (--dev1-wgs <= CU count).
//
// Timeout scheme: every poll is bounded by SPIN_LIMIT rounds. On expiry the polling side stores err[0] = code and
// err[1] = iteration in device-0 memory and exits. Every poll loop also reads err[0] each round and exits when it is
// set, so a timeout on one side ends the other side too. The host reads err after both streams synchronize and
// prints which side and iteration timed out.
//
// Measurement: round trip = t1 - t0 on device 0 (wall_clock64, 100 MHz), t0 taken after the req units are written
// and fenced, t1 after every resp unit carries the seq. The first --warmup iterations (default 50) are discarded.
// Response data is checked for the last iteration only.
//
// Usage: test-xdev-mailbox-bench [--iters N] [--wg-threads T] [--dev1-wgs N] [--asym RESP_KB] [--gap-us US]
//                                [--modes ABCD] [--sizes-kb 4,16,32,46,64]
//   --asym RESP_KB  response size fixed at RESP_KB (default: response size = request size). Resp unit u carries
//                   staging unit (u % req_units), so resp data is derived from the pulled request.
//
// Output: CSV. Header per mode group:
//   mode,size_kb,median_us,p10,p90,p99,min_us,n,resp_kb,exposed_median_us,exposed_p90_us,check
// then one summary line per mode. Gate: median round trip <= 45 us for request sizes 4..60 KB (mode C uses the wall
// time from post launch to wait completion). Mode D prints its own header.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

typedef unsigned int v4u __attribute__((ext_vector_type(4)));

#define MAXU 16                  // max units a thread polls per round (static array size)
#define SPIN_LIMIT (1u << 26)    // poll rounds before a timeout (~tens of seconds worst case over the link)
#define KX 0x5a5a5a5au           // response transform
#define ERR_D1_REQ 1u
#define ERR_D1_BAR 2u
#define ERR_D0_RESP 3u

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

static int D0 = 0;  // R9700
static int D1 = 1;  // RX 9070 XT (runs the persistent worker)

__host__ __device__ static inline unsigned pat(unsigned i, unsigned u, unsigned j) {
    return i * 2654435761u + u * 40503u + j * 0x9E3779B9u + 1u;
}

__device__ __forceinline__ void set_err(unsigned * err, unsigned code, unsigned iter) {
    volatile unsigned * e = err;
    if (e[0] == 0u) {
        e[1] = iter;
        e[0] = code;
    }
}

// Poll units first, first + stride, ... < n until each carries w == seq. Results go to out[k] (unit first + k*stride).
// Returns false on timeout or when err[0] is set by either side. Loads are 16-byte volatile vector loads.
template <unsigned NMAX>
__device__ __forceinline__ bool poll_units(const v4u * base, unsigned first, unsigned stride, unsigned n, unsigned seq,
                                           unsigned * err, unsigned code, unsigned iter, v4u (&out)[NMAX]) {
    const unsigned nk = first < n ? (n - first + stride - 1) / stride : 0u;
    bool done[NMAX];
#pragma unroll
    for (unsigned k = 0; k < NMAX; ++k) {
        done[k] = k >= nk;
    }
    for (unsigned spin = 0;; ++spin) {
        bool all = true;
#pragma unroll
        for (unsigned k = 0; k < NMAX; ++k) {
            if (!done[k]) {
                out[k] = *(const volatile v4u *) (base + first + k * stride);
            }
        }
#pragma unroll
        for (unsigned k = 0; k < NMAX; ++k) {
            if (!done[k]) {
                if (out[k].w == seq) {
                    done[k] = true;
                } else {
                    all = false;
                }
            }
        }
        if (all) {
            return true;
        }
        if (*(const volatile unsigned *) err != 0u) {
            return false;
        }
        if (spin + 1 >= SPIN_LIMIT) {
            set_err(err, code, iter);
            return false;
        }
    }
}

// Device-1 persistent worker. Grid of G workgroups x T threads.
__global__ void __launch_bounds__(1024) d1_persistent(const v4u * req, v4u * resp, v4u * stage, unsigned * bar,
                                                      unsigned * err, unsigned req_units, unsigned resp_units, int iters) {
    __shared__ int stop;
    const unsigned G = gridDim.x;
    const unsigned gt = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = G * blockDim.x;
    for (int i = 0; i < iters; ++i) {
        const unsigned seq = (unsigned) i + 1u;
        v4u v[MAXU];
        // remote poll + pull of this thread's req units
        const bool ok = poll_units<MAXU>(req, gt, stride, req_units, seq, err, ERR_D1_REQ, seq, v);
        if (__syncthreads_and(ok ? 1 : 0) == 0) {
            return;
        }
        for (unsigned k = 0; k < MAXU; ++k) {
            const unsigned u = gt + k * stride;
            if (u < req_units) {
                stage[u] = v[k];
            }
        }
        // grid barrier on a device-1-local counter: every workgroup has pulled before any resp is pushed
        __syncthreads();
        if (threadIdx.x == 0) {
            stop = 0;
            __threadfence();
            __hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            const unsigned target = G * seq;
            for (unsigned spin = 0; __hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target; ++spin) {
                if (*(volatile unsigned *) err != 0u) {
                    stop = 1;
                    break;
                }
                if (spin + 1 >= SPIN_LIMIT) {
                    set_err(err, ERR_D1_BAR, seq);
                    stop = 1;
                    break;
                }
            }
        }
        __syncthreads();
        if (stop) {
            return;
        }
        // push resp units (16-byte stores into device-0 memory), seq in w
        for (unsigned u = gt; u < resp_units; u += stride) {
            const v4u s = stage[u % req_units];
            resp[u] = (v4u){s.x ^ KX, s.y ^ KX, s.z ^ KX, seq};
        }
        __threadfence_system();
    }
}

// Device-0 persistent producer/consumer (modes A and B). One block of 1024 threads.
__global__ void __launch_bounds__(1024) d0_persistent(v4u * req, const v4u * resp, unsigned req_units, unsigned resp_units,
                                                      int iters, unsigned long long * ts, unsigned * err) {
    for (int i = 0; i < iters; ++i) {
        const unsigned seq = (unsigned) i + 1u;
        for (unsigned u = threadIdx.x; u < req_units; u += blockDim.x) {
            req[u] = (v4u){pat((unsigned) i, u, 0), pat((unsigned) i, u, 1), pat((unsigned) i, u, 2), seq};
        }
        __threadfence_system();
        __syncthreads();
        unsigned long long t0 = 0;
        if (threadIdx.x == 0) {
            t0 = wall_clock64();
        }
        v4u v[MAXU];
        const bool ok = poll_units<MAXU>(resp, threadIdx.x, blockDim.x, resp_units, seq, err, ERR_D0_RESP, seq, v);
        if (__syncthreads_and(ok ? 1 : 0) == 0) {
            return;
        }
        if (threadIdx.x == 0) {
            ts[i] = wall_clock64() - t0;
        }
    }
}

// Mode C: device-0 post kernel (req units, fence) and the wait kernel (resp poll, duration in wd).
__global__ void __launch_bounds__(1024) post_kernel(v4u * req, unsigned n, unsigned i) {
    const unsigned u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < n) {
        req[u] = (v4u){pat(i, u, 0), pat(i, u, 1), pat(i, u, 2), i + 1u};
    }
    __threadfence_system();
}

__global__ void __launch_bounds__(1024) wait_kernel(const v4u * resp, unsigned n, unsigned seq, unsigned * err,
                                                    unsigned long long * wd) {
    unsigned long long t0 = 0;
    if (threadIdx.x == 0) {
        t0 = wall_clock64();
    }
    v4u v[MAXU];
    const bool ok = poll_units<MAXU>(resp, threadIdx.x, blockDim.x, n, seq, err, ERR_D0_RESP, seq, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        *wd = wall_clock64() - t0;
    }
}

// Mode C: engine stand-in, one thread spins for `ticks` of the 100 MHz wall clock.
__global__ void busy_kernel(unsigned long long ticks) {
    const unsigned long long t0 = wall_clock64();
    while (wall_clock64() - t0 < ticks) {
    }
}

// Mode D bandwidth.
__global__ void __launch_bounds__(1024) bw_pull(const v4u * src, unsigned n, v4u * sink) {
    const unsigned stride = gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (unsigned u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += stride) {
        const v4u v = src[u];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffffu) {
        sink[0] = (v4u){acc, acc, acc, acc};
    }
}

__global__ void __launch_bounds__(1024) bw_push(v4u * dst, unsigned n) {
    const unsigned stride = gridDim.x * blockDim.x;
    for (unsigned u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += stride) {
        dst[u] = (v4u){u, u ^ 1u, u ^ 2u, u ^ 3u};
    }
}

struct Opts {
    int iters = 2000;
    int warmup = 50;
    int wg_threads = 1024;
    int dev1_wgs = 1;
    int asym_kb = 0;
    int gap_us = 50;
    std::string modes = "ABCD";
    std::vector<int> sizes_kb = { 4, 16, 32, 46, 64 };
};

struct Sample {
    std::vector<double> rt;   // us
    std::vector<double> ex;   // us, mode C exposed wait
    size_t bad = 0;
};

static const char * err_name(unsigned c) {
    switch (c) {
        case ERR_D1_REQ: return "device-1 req poll (remote, device-0 req mailbox)";
        case ERR_D1_BAR: return "device-1 workgroup barrier (local counter)";
        case ERR_D0_RESP: return "device-0 resp poll";
        default: return "unknown";
    }
}

static void summarize(std::vector<double> v, double & med, double & p10, double & p90, double & p99, double & mn) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) {
        size_t k = (size_t) (q * (double) (v.size() - 1) + 0.5);
        return v[std::min(k, v.size() - 1)];
    };
    med = at(0.50);
    p10 = at(0.10);
    p90 = at(0.90);
    p99 = at(0.99);
    mn = v.front();
}

static size_t check_resp(const std::vector<v4u> & h, unsigned req_units, unsigned iters) {
    size_t bad = 0;
    const unsigned i = iters - 1;
    for (unsigned u = 0; u < h.size(); ++u) {
        const unsigned ru = u % req_units;
        const unsigned ex0 = pat(i, ru, 0) ^ KX, ex1 = pat(i, ru, 1) ^ KX, ex2 = pat(i, ru, 2) ^ KX;
        if (h[u].x != ex0 || h[u].y != ex1 || h[u].z != ex2 || h[u].w != iters) {
            ++bad;
        }
    }
    return bad;
}

// One (mode, req_kb, resp_kb) handoff measurement. Returns 0 on success, nonzero on timeout or error.
static int run_handoff(char mode, const Opts & o, int req_kb, int resp_kb, Sample & out) {
    const unsigned req_units = (unsigned) ((req_kb * 1024 + 11) / 12);
    const unsigned resp_units = (unsigned) ((resp_kb * 1024 + 11) / 12);
    const unsigned G = (unsigned) o.dev1_wgs;
    const unsigned T = (unsigned) o.wg_threads;
    const unsigned iters = (unsigned) o.iters;
    if ((req_units + G * T - 1) / (G * T) > MAXU || (resp_units + 1023u) / 1024u > MAXU) {
        fprintf(stderr, "size %d/%d KB too large for MAXU=%d units per thread per round\n", req_kb, resp_kb, MAXU);
        return 1;
    }
    const size_t req_bytes = req_units * sizeof(v4u);
    const size_t resp_bytes = resp_units * sizeof(v4u);

    // device-0 allocations
    CHECK(hipSetDevice(D0));
    v4u * req = nullptr;
    v4u * resp = nullptr;
    unsigned * err = nullptr;
    unsigned long long * ts = nullptr;
    unsigned long long * wd = nullptr;
    void * hreq = nullptr;
    if (mode == 'B') {
        CHECK(hipHostMalloc(&hreq, req_bytes, hipHostMallocCoherent | hipHostMallocMapped));
        memset(hreq, 0, req_bytes);
        CHECK(hipHostGetDevicePointer((void **) &req, hreq, 0));
    } else {
        CHECK(hipExtMallocWithFlags((void **) &req, req_bytes, hipDeviceMallocFinegrained));
        CHECK(hipMemset(req, 0, req_bytes));
    }
    CHECK(hipExtMallocWithFlags((void **) &resp, resp_bytes, hipDeviceMallocFinegrained));
    CHECK(hipMemset(resp, 0, resp_bytes));
    CHECK(hipExtMallocWithFlags((void **) &err, 256, hipDeviceMallocFinegrained));
    CHECK(hipMemset(err, 0, 256));
    CHECK(hipMalloc(&ts, iters * sizeof(unsigned long long)));
    CHECK(hipMalloc(&wd, iters * sizeof(unsigned long long)));
    CHECK(hipMemset(ts, 0, iters * sizeof(unsigned long long)));
    CHECK(hipMemset(wd, 0, iters * sizeof(unsigned long long)));

    // device-1 allocations and persistent worker
    CHECK(hipSetDevice(D1));
    v4u * stage = nullptr;
    unsigned * bar = nullptr;
    CHECK(hipMalloc(&stage, req_bytes));
    CHECK(hipMalloc(&bar, 256));
    CHECK(hipMemset(bar, 0, 256));
    hipStream_t s1;
    CHECK(hipStreamCreate(&s1));
    hipLaunchKernelGGL(d1_persistent, dim3(G), dim3(T), 0, s1, (const v4u *) req, resp, stage, bar, err, req_units,
                       resp_units, (int) iters);
    CHECK(hipGetLastError());

    // device-0 side
    CHECK(hipSetDevice(D0));
    hipStream_t s0;
    CHECK(hipStreamCreate(&s0));
    std::vector<hipEvent_t> ea, eb;
    if (mode == 'C') {
        ea.resize(iters);
        eb.resize(iters);
        for (unsigned i = 0; i < iters; ++i) {
            CHECK(hipEventCreate(&ea[i]));
            CHECK(hipEventCreate(&eb[i]));
        }
        const unsigned long long gap_ticks = (unsigned long long) o.gap_us * 100ull;
        for (unsigned i = 0; i < iters; ++i) {
            CHECK(hipEventRecord(ea[i], s0));
            hipLaunchKernelGGL(post_kernel, dim3((req_units + 1023u) / 1024u), dim3(1024), 0, s0, req, req_units, i);
            hipLaunchKernelGGL(busy_kernel, dim3(1), dim3(1), 0, s0, gap_ticks);
            hipLaunchKernelGGL(wait_kernel, dim3(1), dim3(1024), 0, s0, (const v4u *) resp, resp_units, i + 1u, err,
                               wd + i);
            CHECK(hipEventRecord(eb[i], s0));
        }
    } else {
        hipLaunchKernelGGL(d0_persistent, dim3(1), dim3(1024), 0, s0, req, (const v4u *) resp, req_units, resp_units,
                           (int) iters, ts, err);
    }
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s0));
    CHECK(hipSetDevice(D1));
    CHECK(hipStreamSynchronize(s1));

    int rc = 0;
    CHECK(hipSetDevice(D0));
    unsigned herr[2] = { 0, 0 };
    CHECK(hipMemcpy(herr, err, sizeof(herr), hipMemcpyDeviceToHost));
    if (herr[0] != 0u) {
        fprintf(stderr, "TIMEOUT mode=%c req_kb=%d resp_kb=%d iter=%u: %s (code %u)\n", mode, req_kb, resp_kb, herr[1],
                err_name(herr[0]), herr[0]);
        rc = 2;
    } else {
        out = Sample();
        if (mode == 'C') {
            std::vector<unsigned long long> h_wd(iters);
            CHECK(hipMemcpy(h_wd.data(), wd, iters * sizeof(unsigned long long), hipMemcpyDeviceToHost));
            for (unsigned i = o.warmup; i < iters; ++i) {
                float ms = 0.f;
                CHECK(hipEventElapsedTime(&ms, ea[i], eb[i]));
                out.rt.push_back((double) ms * 1000.0);
                out.ex.push_back((double) h_wd[i] / 100.0);
            }
        } else {
            std::vector<unsigned long long> h_ts(iters);
            CHECK(hipMemcpy(h_ts.data(), ts, iters * sizeof(unsigned long long), hipMemcpyDeviceToHost));
            for (unsigned i = o.warmup; i < iters; ++i) {
                out.rt.push_back((double) h_ts[i] / 100.0);
            }
        }
        std::vector<v4u> h_resp(resp_units);
        CHECK(hipMemcpy(h_resp.data(), resp, resp_bytes, hipMemcpyDeviceToHost));
        out.bad = check_resp(h_resp, req_units, iters);
    }

    // cleanup
    if (mode == 'C') {
        for (unsigned i = 0; i < iters; ++i) {
            CHECK(hipEventDestroy(ea[i]));
            CHECK(hipEventDestroy(eb[i]));
        }
    }
    CHECK(hipStreamDestroy(s0));
    CHECK(hipFree(resp));
    CHECK(hipFree(err));
    CHECK(hipFree(ts));
    CHECK(hipFree(wd));
    if (mode == 'B') {
        CHECK(hipHostFree(hreq));
    } else {
        CHECK(hipFree(req));
    }
    CHECK(hipSetDevice(D1));
    CHECK(hipFree(stage));
    CHECK(hipFree(bar));
    CHECK(hipStreamDestroy(s1));
    return rc;
}

// Mode D: one-shot 1 MiB pull and push by device 1.
static int run_bandwidth() {
    const unsigned n = 1u << 16;  // 65536 x 16 B = 1 MiB
    CHECK(hipSetDevice(D0));
    v4u * buf0 = nullptr;
    CHECK(hipMalloc(&buf0, n * sizeof(v4u)));
    CHECK(hipMemset(buf0, 0x11, n * sizeof(v4u)));
    CHECK(hipSetDevice(D1));
    v4u * sink = nullptr;
    CHECK(hipMalloc(&sink, sizeof(v4u)));
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    hipEvent_t e0, e1;
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));
    printf("mode,dir,size_kb,median_us,min_us,gbps\n");
    for (int pass = 0; pass < 2; ++pass) {
        std::vector<double> us;
        for (int r = 0; r < 25; ++r) {
            CHECK(hipEventRecord(e0, s));
            if (pass == 0) {
                hipLaunchKernelGGL(bw_pull, dim3(64), dim3(1024), 0, s, (const v4u *) buf0, n, sink);
            } else {
                hipLaunchKernelGGL(bw_push, dim3(64), dim3(1024), 0, s, buf0, n);
            }
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(e1, s));
            CHECK(hipEventSynchronize(e1));
            float ms = 0.f;
            CHECK(hipEventElapsedTime(&ms, e0, e1));
            if (r >= 5) {
                us.push_back((double) ms * 1000.0);
            }
        }
        double med, p10, p90, p99, mn;
        summarize(us, med, p10, p90, p99, mn);
        const double gbps = (double) (n * sizeof(v4u)) / (med * 1e3);  // bytes / (us * 1e3) = GB/s
        printf("D,%s,1024,%.1f,%.1f,%.3f\n", pass == 0 ? "pull" : "push", med, mn, gbps);
    }
    CHECK(hipEventDestroy(e0));
    CHECK(hipEventDestroy(e1));
    CHECK(hipStreamDestroy(s));
    CHECK(hipFree(sink));
    CHECK(hipSetDevice(D0));
    CHECK(hipFree(buf0));
    return 0;
}

static bool parse_sizes(const char * s, std::vector<int> & out) {
    out.clear();
    const char * p = s;
    while (*p) {
        char * end = nullptr;
        const long v = strtol(p, &end, 10);
        if (end == p || v <= 0) {
            return false;
        }
        out.push_back((int) v);
        p = end;
        if (*p == ',') {
            ++p;
        } else if (*p != '\0') {
            return false;
        }
    }
    return !out.empty();
}

static void usage() {
    fprintf(stderr,
            "usage: test-xdev-mailbox-bench [--iters N] [--wg-threads T] [--dev1-wgs N] [--asym RESP_KB]\n"
            "                               [--gap-us US] [--modes ABCD] [--sizes-kb 4,16,32,46,64]\n");
}

int main(int argc, char ** argv) {
    Opts o;
    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        const bool has_next = a + 1 < argc;
        if (arg == "--iters" && has_next) {
            o.iters = atoi(argv[++a]);
        } else if (arg == "--wg-threads" && has_next) {
            o.wg_threads = atoi(argv[++a]);
        } else if (arg == "--dev1-wgs" && has_next) {
            o.dev1_wgs = atoi(argv[++a]);
        } else if (arg == "--asym" && has_next) {
            o.asym_kb = atoi(argv[++a]);
        } else if (arg == "--gap-us" && has_next) {
            o.gap_us = atoi(argv[++a]);
        } else if (arg == "--modes" && has_next) {
            o.modes = argv[++a];
        } else if (arg == "--sizes-kb" && has_next) {
            if (!parse_sizes(argv[++a], o.sizes_kb)) {
                usage();
                return 1;
            }
        } else {
            usage();
            return 1;
        }
    }
    if (o.iters <= o.warmup + 1) {
        fprintf(stderr, "--iters must be > %d\n", o.warmup + 1);
        return 1;
    }
    if (o.wg_threads < 64 || o.wg_threads > 1024 || o.wg_threads % 64 != 0) {
        fprintf(stderr, "--wg-threads must be a multiple of 64 in [64, 1024]\n");
        return 1;
    }
    if (o.dev1_wgs < 1 || o.dev1_wgs > 64) {
        fprintf(stderr, "--dev1-wgs must be in [1, 64]\n");
        return 1;
    }
    for (char m : o.modes) {
        if (m != 'A' && m != 'B' && m != 'C' && m != 'D') {
            fprintf(stderr, "--modes accepts only A, B, C, D\n");
            return 1;
        }
    }

    int n = 0;
    CHECK(hipGetDeviceCount(&n));
    int R = -1, W = -1;
    for (int d = 0; d < n; ++d) {
        hipDeviceProp_t p;
        CHECK(hipGetDeviceProperties(&p, d));
        printf("# dev %d: %s %.1f GB\n", d, p.name, p.totalGlobalMem / 1e9);
        if (strstr(p.name, "R9700")) {
            R = d;
        } else if (strstr(p.name, "9070")) {
            W = d;
        }
    }
    if (R < 0 || W < 0) {
        fprintf(stderr, "need an R9700 and a 9070 XT\n");
        return 1;
    }
    D0 = R;
    D1 = W;
    int can = 0;
    CHECK(hipDeviceCanAccessPeer(&can, D1, D0));
    printf("# canAccessPeer 9070(%d) -> R9700(%d): %d\n", D1, D0, can);
    if (!can) {
        return 1;
    }
    CHECK(hipSetDevice(D1));
    CHECK(hipDeviceEnablePeerAccess(D0, 0));
    printf("# iters=%d warmup=%d wg_threads=%d dev1_wgs=%d asym_resp_kb=%d gap_us=%d spin_limit=%u\n", o.iters,
           o.warmup, o.wg_threads, o.dev1_wgs, o.asym_kb, o.gap_us, (unsigned) SPIN_LIMIT);

    for (char mode : o.modes) {
        if (mode == 'D') {
            const int rc = run_bandwidth();
            if (rc) {
                return rc;
            }
            continue;
        }
        printf("mode,size_kb,median_us,p10,p90,p99,min_us,n,resp_kb,exposed_median_us,exposed_p90_us,check\n");
        double worst = -1.0;
        int worst_kb = -1;
        bool gate_any = false;
        for (int req_kb : o.sizes_kb) {
            const int resp_kb = o.asym_kb > 0 ? o.asym_kb : req_kb;
            Sample s;
            const int rc = run_handoff(mode, o, req_kb, resp_kb, s);
            if (rc) {
                return rc;
            }
            double med, p10, p90, p99, mn;
            summarize(s.rt, med, p10, p90, p99, mn);
            double emed = 0.0, ep90 = 0.0;
            if (mode == 'C') {
                double e1, e2, e3, e4, e5;
                summarize(s.ex, emed, e1, ep90, e2, e3);
                (void) e4;
                (void) e5;
            }
            printf("%c,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%zu,%d,%s,%s,%s\n", mode, req_kb, med, p10, p90, p99, mn,
                   s.rt.size(), resp_kb, mode == 'C' ? std::to_string(emed).c_str() : "na",
                   mode == 'C' ? std::to_string(ep90).c_str() : "na",
                   s.bad ? ("FAIL(" + std::to_string(s.bad) + ")").c_str() : "ok");
            if (req_kb >= 4 && req_kb <= 60) {
                gate_any = true;
                if (med > worst) {
                    worst = med;
                    worst_kb = req_kb;
                }
            }
        }
        if (gate_any) {
            printf("summary,mode=%c,gate_median_le_45us_4_60KB=%s,worst_median_us=%.1f,at_size_kb=%d\n", mode,
                   worst <= 45.0 ? "PASS" : "FAIL", worst, worst_kb);
        } else {
            printf("summary,mode=%c,gate_median_le_45us_4_60KB=na (no 4..60 KB sizes run)\n", mode);
        }
    }
    return 0;
}
