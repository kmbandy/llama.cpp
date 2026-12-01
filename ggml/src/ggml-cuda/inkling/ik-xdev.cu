// ik-xdev.cu -- two-card handoff over the f32 mailbox (the layer bench's send_handoff / recv_handoff, as a library).
//
// Wire: a row of D f32 values is D / 3 mailbox units. A unit is 3 floats (lossless) in words 0..2 and the seq in
// word 3 (ik_wire_unit, 16 B). A slot holds n_blocks blocks of rows x D values; the unit index of (block b, row r,
// unit u) is (b * rows + r) * (D / 3) + u. The seq is written into every unit.
//
// Protocol: dev0 (send) writes its blocks into the fine-grained slot with seq. dev1 (recv) polls the seq word of every
// unit (bounded), writes the floats into its own buffers, and on timeout sets err[0] = IKF_XDEV_ERR_TIMEOUT and
// err[1] = seq (first error wins) and stops. Only dev1 kernels read dev0 memory. dev1 can also push its data into
// dev0 memory (ikf_xdev_copy_peer).
//
// Device contract (the host must uphold it; nothing here calls hipSetDevice on the launch path):
//   ikf_xdev_send       current device = the device of s0 (dev0).
//   ikf_xdev_recv       current device = the device of s1 (dev1); dev1 has peer access to dev0.
//   ikf_xdev_copy_peer  current device = the device of s1 (dev1); dev1 has peer access to dst.
//   The slot and err word come from ikf_xdev_alloc_slot (fine-grained on dev0). Slot size from ikf_xdev_slot_bytes.
//   Host arrays blocks / out_blocks hold device pointers; they are passed to the kernel by value.
//   Seq must differ between handoffs that share a slot (the poll matches the exact value); err must be zeroed before
//   each recv. All entry points return 0 on success and -1 on bad arguments or launch failure; the recv timeout only
//   shows up in err (check it after the stream is synchronised).

#include <hip/hip_runtime.h>
#include "ik-kstamp.cuh"
#include <hip/hip_fp16.h>

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "ik-wire.cuh"
#include "../allreduce-ml8.cuh"

extern "C" bool rfp_moe_take_fold(const float * y, int D, const float ** dn, int * k);   // rdna4-fast/rfp-moe.cu

#define IKF_XDEV_MAX_BLOCKS 16
#define IKF_XDEV_ERR_TIMEOUT 1u

namespace {

constexpr int      kXdevThreads = 256;
constexpr unsigned kXdevSpinLimit = 1u << 16;   // polls of one unit before a timeout (safety net: the default path does not poll)

struct ikf_xdev_in {
    const float * p[IKF_XDEV_MAX_BLOCKS];
};

struct ikf_xdev_out {
    float * p[IKF_XDEV_MAX_BLOCKS];
};

bool ikf_xdev_args_ok(int n_blocks, int rows, int D) {
    return n_blocks >= 1 && n_blocks <= IKF_XDEV_MAX_BLOCKS && rows >= 1 && D >= 3 && D % 3 == 0;
}

__device__ __forceinline__ void ikf_xdev_set_err(unsigned * err, unsigned seq) {
    volatile unsigned * e = err;
    if (e[0] == 0u) {
        e[1] = seq;
        e[0] = IKF_XDEV_ERR_TIMEOUT;
    }
}

// grid (rows, n_blocks): one block per (row, block); threads stride over the row's D / 3 units.
__global__ void __launch_bounds__(kXdevThreads) ikf_xdev_send_kernel(ikf_xdev_in in, int rows, int D,
                                                                     ik_wire_unit * slot, unsigned seq) {
    const int b = blockIdx.y, r = blockIdx.x, U = D / 3;
    const float * src = in.p[b] + (size_t) r * D;
    ik_wire_unit * dst = slot + ((size_t) b * rows + r) * U;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        const float * p = src + 3 * u;
        const uint32_t w[3] = { __float_as_uint(p[0]), __float_as_uint(p[1]), __float_as_uint(p[2]) };
        ik_wire_store(dst + u, w, seq);
    }
    __threadfence_system();
}

// Same grid as the send. Each unit is polled until its seq word matches, then its 3 floats go to out.
__global__ void __launch_bounds__(kXdevThreads) ikf_xdev_recv_kernel(ikf_xdev_out out, int rows, int D,
                                                                     const ik_wire_unit * slot, unsigned seq,
                                                                     unsigned * err) {
    const int b = blockIdx.y, r = blockIdx.x, U = D / 3;
    const ik_wire_unit * src = slot + ((size_t) b * rows + r) * U;
    float * dst = out.p[b] + (size_t) r * D;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        ik_wire_v4u v = ik_wire_load(src + u);
        for (unsigned spin = 0; v[3] != seq; ++spin) {
            if (*(const volatile unsigned *) err != 0u) {
                return;
            }
            if (spin + 1 >= kXdevSpinLimit) {
                ikf_xdev_set_err(err, seq);
                return;
            }
            v = ik_wire_load(src + u);
        }
        dst[3 * u + 0] = __uint_as_float(v[0]);
        dst[3 * u + 1] = __uint_as_float(v[1]);
        dst[3 * u + 2] = __uint_as_float(v[2]);
    }
}

// Same grid as the send, no polling: the caller orders it after the send (an event recorded behind the send on dev0 and
// waited on dev1's stream). The send's system fence makes the units visible when that event completes.
__global__ void __launch_bounds__(kXdevThreads) ikf_xdev_pull_kernel(ikf_xdev_out out, int rows, int D,
                                                                     const ik_wire_unit * slot) {
    const int b = blockIdx.y, r = blockIdx.x, U = D / 3;
    const ik_wire_unit * src = slot + ((size_t) b * rows + r) * U;
    float * dst = out.p[b] + (size_t) r * D;
    for (int u = threadIdx.x; u < U; u += blockDim.x) {
        const ik_wire_v4u v = ik_wire_load(src + u);
        dst[3 * u + 0] = __uint_as_float(v[0]);
        dst[3 * u + 1] = __uint_as_float(v[1]);
        dst[3 * u + 2] = __uint_as_float(v[2]);
    }
}

// dev1 -> dev0 push: 16 B units, grid-stride, then a system fence so dev0 sees the data.
__global__ void __launch_bounds__(kXdevThreads) ikf_xdev_copy_kernel(ik_wire_v4u * dst, const ik_wire_v4u * src,
                                                                     size_t n) {
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
    __threadfence_system();
}

constexpr int kXsPairs = 256;   // pairs of a split visit (T * k)

// ---- IKF_EXPERT_SPLIT (P7a): one device-1 launch per split visit. It reads dev0 memory over peer access (pair ids, routing
// weights, activations) and writes device-1 buffers: activation and weight copies, and the pointer tables of the pairs
// device 1 owns (expert e >= lo1 at base + (e - lo1) * stride; the others null, so they join no group).
__global__ void __launch_bounds__(kXdevThreads) ikf_xsplit_dev1_kernel(const int32_t * __restrict__ rids0,
                                                                       const float * __restrict__ w0,
                                                                       const float * __restrict__ x0,
                                                                       float * __restrict__ x1, float * __restrict__ w1, int P,
                                                                       size_t TD, const uint8_t * gb1, const uint8_t * db1,
                                                                       size_t gstride, size_t dstride, int lo1,
                                                                       const uint8_t ** __restrict__ gp1,
                                                                       const uint8_t ** __restrict__ dp1) {
    const size_t n = TD > (size_t) P ? TD : (size_t) P;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        if (i < TD) {
            x1[i] = x0[i];
        }
        if (i < (size_t) P) {
            const int e = rids0[i];
            const bool mine = e >= lo1;
            w1[i] = w0[i];
            gp1[i] = mine ? gb1 + (size_t) (e - lo1) * gstride : nullptr;
            dp1[i] = mine ? db1 + (size_t) (e - lo1) * dstride : nullptr;
        }
    }
}

// ---- IKF_TP (P8a): MoE F-split. Device-side pieces; every wait is a hardware event, no kernel spins. ----

// Pair tables of one device's slice: gp[i] = gb + rids[i] * gstride (gate|up blob), dp[i] = db + rids[i] * dstride.
// w1 (optional) receives the route weights. Ids outside [0, ne) are clamped and their weight is set to 0.
__global__ void __launch_bounds__(kXdevThreads) ikf_tp_tables_kernel(const int32_t * __restrict__ rids,
                                                                     const float * __restrict__ w0, float * __restrict__ w1,
                                                                     const uint8_t * gb, const uint8_t * db, size_t gstride,
                                                                     size_t dstride, int ne, int P,
                                                                     const uint8_t ** __restrict__ gp,
                                                                     const uint8_t ** __restrict__ dp) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < P; i += gridDim.x * blockDim.x) {
        int e = rids[i];
        float w = w0[i];
        if (e < 0 || e >= ne) {
            e = 0;
            w = 0.0f;
        }
        if (w1) {
            w1[i] = w;
        }
        gp[i] = gb + (size_t) e * gstride;
        dp[i] = db + (size_t) e * dstride;
    }
}

// dev1: encode rows x D f32 (D % 32 == 0) into the dev0 slot as ml16_12 units (ik-wire.cuh), one block per row.
// Each thread writes its own units; the system fence makes them visible to dev0 when the event recorded behind it fires.
__global__ void __launch_bounds__(kXdevThreads) ikf_tp_encode_kernel(const float * __restrict__ src, ik_wire_unit * dst, int D,
                                                                      unsigned seq) {
    const int r = blockIdx.x;
    const int U = ik_wire_row_units(D);
    ik_wire_encode_row(src + (size_t) r * D, D, dst + (size_t) r * U, seq, threadIdx.x, blockDim.x);
    __threadfence_system();
}

// dev0: decode one ml16_12 row per block from the slot and add it onto mo (mo = mo + decoded, in that order).
__global__ void __launch_bounds__(kXdevThreads) ikf_tp_decode_add_kernel(const ik_wire_unit * __restrict__ src, float * __restrict__ mo,
                                                                         int D) {
    extern __shared__ float tp_buf[];
    const int r = blockIdx.x;
    const int U = ik_wire_row_units(D);
    ik_wire_decode_row(src + (size_t) r * U, D, tp_buf, threadIdx.x, blockDim.x);
    __syncthreads();
    float * dst = mo + (size_t) r * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] = dst[i] + tp_buf[i];
    }
}

}  // namespace

extern "C" size_t ikf_xdev_slot_bytes(int n_blocks, int rows, int D) {
    if (!ikf_xdev_args_ok(n_blocks, rows, D)) {
        return 0;
    }
    return (size_t) n_blocks * (size_t) rows * (size_t) (D / 3) * sizeof(ik_wire_unit);
}

// Fine-grained, zeroed allocation on dev0 (readable and writable from dev1). Returns nullptr on failure.
extern "C" void * ikf_xdev_alloc_slot(size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    int prev = 0;
    if (hipGetDevice(&prev) != hipSuccess || hipSetDevice(0) != hipSuccess) {
        return nullptr;
    }
    void * p = nullptr;
    if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess) {
        p = nullptr;
    } else if (hipMemset(p, 0, bytes) != hipSuccess) {
        hipFree(p);
        p = nullptr;
    }
    hipSetDevice(prev);
    return p;
}

// dev0: encode n_blocks blocks (rows x D f32 each) into the slot with seq.
extern "C" int ikf_xdev_send(const float * const * blocks, int n_blocks, int rows, int D, void * slot_dev0, unsigned seq,
                             hipStream_t s0) {
    if (!ikf_xdev_args_ok(n_blocks, rows, D) || !blocks || !slot_dev0 || ((uintptr_t) slot_dev0 & 15) != 0) {
        return -1;
    }
    ikf_xdev_in in{};
    for (int b = 0; b < n_blocks; ++b) {
        if (!blocks[b]) {
            return -1;
        }
        in.p[b] = blocks[b];
    }
    hipLaunchKernelGGL(ikf_xdev_send_kernel, dim3(rows, n_blocks), dim3(kXdevThreads), 0, s0, in, rows, D,
                       (ik_wire_unit *) slot_dev0, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// dev1: poll the slot for seq (bounded), decode into out_blocks. On timeout err_dev0 = { TIMEOUT, seq }, no output
// is guaranteed for the units not yet received.
extern "C" int ikf_xdev_recv(float * const * out_blocks, int n_blocks, int rows, int D, const void * slot_dev0,
                             unsigned seq, unsigned * err_dev0, hipStream_t s1) {
    if (!ikf_xdev_args_ok(n_blocks, rows, D) || !out_blocks || !slot_dev0 || !err_dev0 ||
        ((uintptr_t) slot_dev0 & 15) != 0) {
        return -1;
    }
    ikf_xdev_out out{};
    for (int b = 0; b < n_blocks; ++b) {
        if (!out_blocks[b]) {
            return -1;
        }
        out.p[b] = out_blocks[b];
    }
    hipLaunchKernelGGL(ikf_xdev_recv_kernel, dim3(rows, n_blocks), dim3(kXdevThreads), 0, s1, out, rows, D,
                       (const ik_wire_unit *) slot_dev0, seq, err_dev0);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// dev1, no poll: decode the slot into out_blocks. The caller must have ordered it after the send (see the pull kernel).
extern "C" int ikf_xdev_pull(float * const * out_blocks, int n_blocks, int rows, int D, const void * slot_dev0, hipStream_t s1) {
    if (!ikf_xdev_args_ok(n_blocks, rows, D) || !out_blocks || !slot_dev0 || ((uintptr_t) slot_dev0 & 15) != 0) {
        return -1;
    }
    ikf_xdev_out out{};
    for (int b = 0; b < n_blocks; ++b) {
        if (!out_blocks[b]) {
            return -1;
        }
        out.p[b] = out_blocks[b];
    }
    hipLaunchKernelGGL(ikf_xdev_pull_kernel, dim3(rows, n_blocks), dim3(kXdevThreads), 0, s1, out, rows, D,
                       (const ik_wire_unit *) slot_dev0);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// dev1 kernel: push bytes of dev1 memory (src_dev1) into dev0 memory (dst_dev0). Both 16 B aligned, bytes % 16 == 0.
extern "C" int ikf_xdev_copy_peer(void * dst_dev0, const void * src_dev1, size_t bytes, hipStream_t s1) {
    if (!dst_dev0 || !src_dev1 || bytes % 16 != 0 || (((uintptr_t) dst_dev0 | (uintptr_t) src_dev1) & 15) != 0) {
        return -1;
    }
    const size_t n = bytes / 16;
    if (n == 0) {
        return 0;
    }
    size_t blocks = (n + kXdevThreads - 1) / kXdevThreads;
    if (blocks > 1024) {
        blocks = 1024;
    }
    hipLaunchKernelGGL(ikf_xdev_copy_kernel, dim3((unsigned) blocks), dim3(kXdevThreads), 0, s1, (ik_wire_v4u *) dst_dev0,
                       (const ik_wire_v4u *) src_dev1, n);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// dev1 (IKF_EXPERT_SPLIT): the split visit's device-1 prologue (see ikf_xsplit_dev1_kernel). P <= 256, TD = T * D.
extern "C" int ikf_xsplit_dev1(const int32_t * rids0, const float * w0, const float * x0, float * x1, float * w1, int P,
                               size_t TD, const uint8_t * gb1, const uint8_t * db1, size_t gstride, size_t dstride, int lo1,
                               const uint8_t ** gp1, const uint8_t ** dp1, hipStream_t s1) {
    if (!rids0 || !w0 || !x0 || !x1 || !w1 || !gb1 || !db1 || !gp1 || !dp1 || P < 1 || P > kXsPairs || TD < 1 || lo1 < 0) {
        return -1;
    }
    const size_t n = TD > (size_t) P ? TD : (size_t) P;
    size_t blocks = (n + kXdevThreads - 1) / kXdevThreads;
    if (blocks > 64) {
        blocks = 64;
    }
    hipLaunchKernelGGL(ikf_xsplit_dev1_kernel, dim3((unsigned) blocks), dim3(kXdevThreads), 0, s1, rids0, w0, x0, x1, w1, P, TD,
                       gb1, db1, gstride, dstride, lo1, gp1, dp1);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// IKF_TP (P8a). ikf_tp_tables: any device (rids, w0 read through the device's own or peer memory); P <= 256.
extern "C" int ikf_tp_tables(const int32_t * rids, const float * w0, float * w1, const uint8_t * gb, const uint8_t * db,
                             size_t gstride, size_t dstride, int ne, int P, const uint8_t ** gp, const uint8_t ** dp,
                             hipStream_t s) {
    if (!rids || !w0 || !gb || !db || !gp || !dp || P < 1 || P > kXsPairs || ne < 1 || gstride == 0 || dstride == 0) {
        return -1;
    }
    hipLaunchKernelGGL(ikf_tp_tables_kernel, dim3(1), dim3(kXdevThreads), 0, s, rids, w0, w1, gb, db, gstride, dstride, ne, P,
                       gp, dp);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// dev1: encode rows x D f32 into the dev0 slot (ml16_12). D % 32 == 0, the slot 16 B aligned, rows <= 32.
extern "C" int ikf_tp_encode(const float * src_dev1, int rows, int D, void * slot_dev0, unsigned seq, hipStream_t s1) {
    if (!src_dev1 || !slot_dev0 || rows < 1 || rows > 32 || D < 32 || D % 32 != 0 || ((uintptr_t) slot_dev0 & 15) != 0 ||
        ((uintptr_t) src_dev1 & 15) != 0) {
        return -1;
    }
    hipLaunchKernelGGL(ikf_tp_encode_kernel, dim3((unsigned) rows), dim3(kXdevThreads), 0, s1, src_dev1,
                       (ik_wire_unit *) slot_dev0, D, seq);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// dev0: mo[r][0..D) += decode(slot row r). The slot must hold the partial of this visit (ordered by an event). D <= 8192.
extern "C" int ikf_tp_decode_add(const void * slot_dev0, float * mo, int rows, int D, hipStream_t s0) {
    if (!slot_dev0 || !mo || rows < 1 || rows > 32 || D < 32 || D % 32 != 0 || D > 8192 ||
        ((uintptr_t) slot_dev0 & 15) != 0) {
        return -1;
    }
    hipLaunchKernelGGL(ikf_tp_decode_add_kernel, dim3((unsigned) rows), dim3(kXdevThreads), (size_t) D * sizeof(float), s0,
                       (const ik_wire_unit *) slot_dev0, mo, D);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// ---- IKF_TP=2 (P8 G3): symmetric partial-sum exchange, one launch per card per exchange (the layer bench's fused xb8
// exchange as a library). A partial P [T][D] (D % 192 == 0) is cut into jobs of 192 values (6 ml16_12 blocks, 25 units);
// block b of the grid owns jobs [b J / G, (b + 1) J / G), J = T * D / 192, so no cross-block sync is needed.
//   role 0 (device 0): encode own jobs into s_own (device-0 fine-grained slot, device 1 reads it), poll own unit range of
//                      m_buf (device 1 pushes into it, device-0 memory), out = dec(s_own) + dec(m_buf).
//   role 1 (device 1): encode own jobs into s_own (device-1 local), push them into m_buf (device-0 memory), poll the
//                      peer's units in peer_s0 (device-0 memory), copy them to r0 (device-1 local), out = dec(r0) + dec(s_own).
// Both cards add the WIRE-ROUNDED partials in the same order (device 0's first), so out is bit-identical on both cards.
// seq = base[0] + e + 1 (base: a word in the launching device's memory, written by the host before the step). A wait
// longer than ~2 s (wall clock) sets err[0] = 1 | (role << 1), err[1] = seq, and the kernel returns; check err after the
// step's sync. nblk: grid blocks (1..64).
namespace {

constexpr unsigned kTpMaxU = 32;                         // units per thread per poll round
// IKF_TP_XPH: phase stamps of block 0 (wall clock) into xph[e * 8 + p] when xph != null
__device__ __forceinline__ void ikf_tp_stamp(unsigned long long * xph, unsigned e, int p) {
    if (xph && blockIdx.x == 0 && threadIdx.x == 0) xph[(size_t) e * 8 + p] = wall_clock64();
}
constexpr unsigned long long kTpWaitTicks = 200000000ull;   // ~2 s at the 100 MHz wall clock

// Timeout census of the polled range [0, n) (run by the one thread that wins the timeout CAS; cold path only). Words written:
//   err[2] first unit whose tag != seq (0xffffffff: none), err[3] tag it holds, err[4] not recorded here (0xffffffff),
//   err[5] n, err[6] units with tag == seq, err[7] units with the previous step's tag, err[8] units with any other tag,
//   err[9] = err[2], err[10] last unit with tag == seq, err[11] / err[12] not recorded here (0xffffffff).
// The previous step's tag is seq - 128 for SH 0 (base steps by 128 per step) and (seq - 1) & 0xff for SH 24 (seq8 = base >> 7).
template <unsigned SH>
__device__ void ikf_tp_census(const ik_wire_v4u * base, unsigned n, unsigned seq, unsigned * err) {
    const unsigned prev = SH ? ((seq - 1u) & 0xffu) : seq - 128u;
    unsigned n_cur = 0, n_prev = 0, n_oth = 0, first_miss = 0xffffffffu, miss_tag = 0xffffffffu, last_ok = 0xffffffffu;
    for (unsigned k = 0; k < n; ++k) {
        const unsigned q = __hip_atomic_load((const unsigned *) (base + k) + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >> SH;
        if (q == seq) {
            ++n_cur;
            last_ok = k;
        } else {
            if (first_miss == 0xffffffffu) { first_miss = k; miss_tag = q; }
            if (q == prev) ++n_prev; else ++n_oth;
        }
    }
    err[2] = first_miss; err[3] = miss_tag; err[4] = 0xffffffffu; err[5] = n;
    err[6] = n_cur; err[7] = n_prev; err[8] = n_oth; err[9] = first_miss; err[10] = last_ok;
    err[11] = 0xffffffffu; err[12] = 0xffffffffu;
}

// SH: the seq is word 3 >> SH (0: the whole word; 24: the packed wire's top byte)
template <unsigned NMAX, unsigned SH = 0>
__device__ __forceinline__ bool ikf_tp_poll(const ik_wire_v4u * base, unsigned first, unsigned stride, unsigned n, unsigned seq,
                                            unsigned * err, unsigned code, ik_wire_v4u (&out)[NMAX]) {
    const unsigned nk = first < n ? (n - first + stride - 1) / stride : 0u;
    bool done[NMAX];
#pragma unroll
    for (unsigned k = 0; k < NMAX; ++k) done[k] = k >= nk;
    const unsigned long long t0 = wall_clock64();
    for (;;) {
        bool all = true;
#pragma unroll
        for (unsigned k = 0; k < NMAX; ++k) {
            if (!done[k]) out[k] = *(const volatile ik_wire_v4u *) (base + first + k * stride);
        }
#pragma unroll
        for (unsigned k = 0; k < NMAX; ++k) {
            if (!done[k]) {
                if ((out[k][3] >> SH) == seq) done[k] = true;
                else all = false;
            }
        }
        if (all) return true;
        if (*(const volatile unsigned *) err != 0u) return false;
        if (wall_clock64() - t0 > kTpWaitTicks) {
            if (atomicCAS(err, 0u, code) == 0u) {
                err[1] = seq;
                ikf_tp_census<SH>(base, n, seq, err);   // diagnostics (see ikf_tp_census); only the CAS winner writes
            }
            return false;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}

__global__ void __launch_bounds__(256) ikf_tp_xchg0_kernel(const float * __restrict__ P, ik_wire_unit * S, const ik_wire_unit * M,
                                                           float * dA, float * dB, float * out, int T, int D,
                                                           const unsigned * base, unsigned e, unsigned * err,
                                                           unsigned long long * xph) {
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq = base[0] + e + 1u;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    const int v0 = 192 * j0, nv = 192 * (j1 - j0);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) ik_wire_encode_group(P + 192 * j, 6, S + 25 * j, seq);
    __threadfence_system();
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    ik_wire_v4u v[kTpMaxU];
    const bool ok = ikf_tp_poll<kTpMaxU>((const ik_wire_v4u *) (M + u0), threadIdx.x, blockDim.x, nu, seq, err, 1u, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) {
        ik_wire_decode_group(S + 25 * j, 6, dA + 192 * j);
        ik_wire_decode_group(M + 25 * j, 6, dB + 192 * j);
    }
    __syncthreads();
    for (int i = v0 + (int) threadIdx.x; i < v0 + nv; i += (int) blockDim.x) out[i] = dA[i] + dB[i];
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

__global__ void __launch_bounds__(256) ikf_tp_xchg1_kernel(const float * __restrict__ P, ik_wire_unit * S1, ik_wire_unit * M0,
                                                           const ik_wire_unit * S0, ik_wire_unit * R0, float * dA, float * dB,
                                                           float * out, int T, int D, const unsigned * base, unsigned e,
                                                           unsigned * err, unsigned long long * xph) {
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq = base[0] + e + 1u;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    const int v0 = 192 * j0, nv = 192 * (j1 - j0);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) ik_wire_encode_group(P + 192 * j, 6, S1 + 25 * j, seq);
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    for (unsigned u = u0 + threadIdx.x; u < u0 + nu; u += blockDim.x) ((ik_wire_v4u *) M0)[u] = ((const ik_wire_v4u *) S1)[u];
    __threadfence_system();
    __syncthreads();
    ikf_tp_stamp(xph, e, 2);
    ik_wire_v4u v[kTpMaxU];
    const bool ok = ikf_tp_poll<kTpMaxU>((const ik_wire_v4u *) (S0 + u0), threadIdx.x, blockDim.x, nu, seq, err, 3u, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
#pragma unroll
    for (unsigned k = 0; k < kTpMaxU; ++k) {
        const unsigned u = threadIdx.x + k * blockDim.x;
        if (u < nu) ((ik_wire_v4u *) R0)[u0 + u] = v[k];
    }
    __syncthreads();
    ikf_tp_stamp(xph, e, 4);
    for (int j = j0 + (int) threadIdx.x; j < j1; j += (int) blockDim.x) {
        ik_wire_decode_group(R0 + 25 * j, 6, dA + 192 * j);
        ik_wire_decode_group(S1 + 25 * j, 6, dB + 192 * j);
    }
    __syncthreads();
    for (int i = v0 + (int) threadIdx.x; i < v0 + nv; i += (int) blockDim.x) out[i] = dA[i] + dB[i];
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

// ---- v2 (default; IKF_TP_XV=1 selects the kernels above): all threads on the codec, push / poll overlapped ----
constexpr int kTpMaxJobs = 64;   // jobs (192-value groups) per block: the scale staging of one block

// jobs [j0, j1) of P -> units at S (seq in every unit). One thread per 32-value block; the six scales of a group meet in
// LDS and one thread writes the group's scale unit (one 16 B store, like every unit). Same math and bytes as
// ik_wire_encode_group.
// dn (optional): P is not written; the values are the MoE combine of the k slot outputs dn[(t k + s) D + col], summed as
// rw_combine_k does (0.f, then slots 0..k-1), so the encoded partial is bit-identical to the combined one
__device__ __forceinline__ void ikf_tp_encode_range(const float * __restrict__ P, ik_wire_unit * S, int j0, int j1, unsigned seq,
                                                    uint16_t * sc, const float * __restrict__ dn = nullptr, int k = 0, int D = 0) {
    const int nb = (j1 - j0) * 6;
    for (int b = (int) threadIdx.x; b < nb; b += (int) blockDim.x) {
        const int j = j0 + b / 6, jb = b % 6;
        uint32_t pay[4][3];
        if (dn) {
            const int t = (192 * j) / D, col = (192 * j) % D + 32 * jb;
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = 0.f;
            for (int s_ = 0; s_ < k; ++s_) {
                const float * r = dn + (size_t) (t * k + s_) * D + col;
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] += r[i];
            }
            sc[b] = ik_wire_quant32(v, pay);
        } else {
            sc[b] = ik_wire_quant32(P + 192 * j + 32 * jb, pay);
        }
        for (int q = 0; q < 4; ++q) ik_wire_store(S + 25 * j + 4 * jb + q, pay[q], seq);
    }
    __syncthreads();
    for (int jj = (int) threadIdx.x; jj < j1 - j0; jj += (int) blockDim.x) {
        const uint16_t * c = sc + 6 * jj;
        const uint32_t w[3] = { (uint32_t) c[0] | ((uint32_t) c[1] << 16), (uint32_t) c[2] | ((uint32_t) c[3] << 16),
                                (uint32_t) c[4] | ((uint32_t) c[5] << 16) };
        ik_wire_store(S + 25 * (j0 + jj) + 24, w, seq);
    }
}

// out[192 j + ...] = dec(A) + dec(B) for jobs [j0, j1). One thread per 8-value unit (24 per job); A is device 0's partial,
// B device 1's, on both cards (same order: bit-identical results).
__device__ __forceinline__ void ikf_tp_decode_sum(const ik_wire_unit * A, const ik_wire_unit * B, float * __restrict__ out, int j0,
                                                  int j1) {
    const int ni = (j1 - j0) * 24;
    for (int it = (int) threadIdx.x; it < ni; it += (int) blockDim.x) {
        const int j = j0 + it / 24, r = it % 24, jb = r >> 2, q = r & 3;
        const ik_wire_v4u sa = ik_wire_load(A + 25 * j + 24), sb = ik_wire_load(B + 25 * j + 24);
        const float da = ik_wire_scale_d((uint16_t) ((sa[jb >> 1] >> (16 * (jb & 1))) & 0xffffu));
        const float db = ik_wire_scale_d((uint16_t) ((sb[jb >> 1] >> (16 * (jb & 1))) & 0xffffu));
        const ik_wire_v4u ua = ik_wire_load(A + 25 * j + 4 * jb + q), ub = ik_wire_load(B + 25 * j + 4 * jb + q);
        const uint32_t wa[3] = { ua[0], ua[1], ua[2] }, wb[3] = { ub[0], ub[1], ub[2] };
        int qa[8], qb[8];
        ik_wire_unpack8(wa, qa);
        ik_wire_unpack8(wb, qb);
        float * o = out + 192 * j + 32 * jb + 8 * q;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = (float) qa[i] * da;
            const float y = (float) qb[i] * db;
            o[i] = __fadd_rn(x, y);
        }
    }
}

__global__ void __launch_bounds__(256) ikf_tp_xchg0_v2_kernel(const float * __restrict__ P, ik_wire_unit * S, const ik_wire_unit * M,
                                                              float * out, int T, int D, const unsigned * base, unsigned e,
                                                              unsigned * err, unsigned long long * xph, const float * dn, int k) {
    IKF_KST_GUARD(IKF_KST_XCHG0);
    __shared__ uint16_t sc[kTpMaxJobs * 6];
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq = base[0] + e + 1u;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    ikf_tp_encode_range(P, S, j0, j1, seq, sc, dn, k, D);
    __threadfence_system();   // device 0's units are read by device 1 over the link
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    ik_wire_v4u v[kTpMaxU];
    const bool ok = ikf_tp_poll<kTpMaxU>((const ik_wire_v4u *) (M + u0), threadIdx.x, blockDim.x, nu, seq, err, 1u, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    ikf_tp_decode_sum(S, M, out, j0, j1);
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

// device 1: encode (local), push the units (posted writes, no fence: every unit carries its seq) and poll the peer's units
// right away, so the two directions overlap on the link
__global__ void __launch_bounds__(256) ikf_tp_xchg1_v2_kernel(const float * __restrict__ P, ik_wire_unit * S1, ik_wire_unit * M0,
                                                              const ik_wire_unit * S0, ik_wire_unit * R0, float * out, int T, int D,
                                                              const unsigned * base, unsigned e, unsigned * err,
                                                              unsigned long long * xph, const float * dn, int k) {
    IKF_KST_GUARD(IKF_KST_XCHG1);
    __shared__ uint16_t sc[kTpMaxJobs * 6];
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq = base[0] + e + 1u;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    ikf_tp_encode_range(P, S1, j0, j1, seq, sc, dn, k, D);
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    // the two directions at once: threads [0, 128) push this block's units into device 0 and fence (the units must leave
    // device 1's caches), threads [128, 256) poll the peer's units and copy them to R0
    bool ok = true;
    const unsigned half = blockDim.x / 2, tid = threadIdx.x;
    if (tid < half) {
        for (unsigned u = u0 + tid; u < u0 + nu; u += half) ((ik_wire_v4u *) M0)[u] = ((const ik_wire_v4u *) S1)[u];
        __threadfence_system();
        if (tid == 0) ikf_tp_stamp(xph, e, 2);
    } else {
        ik_wire_v4u v[kTpMaxU];
        ok = ikf_tp_poll<kTpMaxU>((const ik_wire_v4u *) (S0 + u0), tid - half, half, nu, seq, err, 3u, v);
        if (ok) {
#pragma unroll
            for (unsigned k = 0; k < kTpMaxU; ++k) {
                const unsigned u = (tid - half) + k * half;
                if (u < nu) ((ik_wire_v4u *) R0)[u0 + u] = v[k];
            }
        }
    }
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    ikf_tp_stamp(xph, e, 4);
    ikf_tp_decode_sum(R0, S1, out, j0, j1);
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

// IKF_TP_STREAM=3 (device 0 streams its MoE units, chunk by chunk): device 1's exchange with its jobs in chunk-major order
// (q = c T + t, job j = t (D/192) + c), the order device 0's MoE emits them, so a block's jobs arrive together and the
// early blocks pull and decode while device 0 is still computing later chunks. Same encode, push and decode per job as
// ikf_tp_xchg1_v2_kernel (bit-identical results); only the job-to-block assignment differs.
__global__ void __launch_bounds__(256) ikf_tp_xchg1_cm_kernel(const float * __restrict__ P, ik_wire_unit * S1, ik_wire_unit * M0,
                                                              const ik_wire_unit * S0, ik_wire_unit * R0, float * out, int T, int D,
                                                              const unsigned * base, unsigned e, unsigned * err,
                                                              unsigned long long * xph, const float * dn, int k) {
    __shared__ uint16_t sc[kTpMaxJobs * 6];
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq = base[0] + e + 1u;
    const int Jc = D / 192, J = T * Jc;
    const int q0 = (int) blockIdx.x * J / (int) gridDim.x, q1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x, nj = q1 - q0;
    auto jm = [&](int q) { return (q % T) * Jc + q / T; };
    // encode this block's jobs (own partial) into S1
    for (int b = (int) threadIdx.x; b < nj * 6; b += (int) blockDim.x) {
        const int j = jm(q0 + b / 6), jb = b % 6;
        uint32_t pay[4][3];
        if (dn) {
            const int t = (192 * j) / D, col = (192 * j) % D + 32 * jb;
            float v[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = 0.f;
            for (int s_ = 0; s_ < k; ++s_) {
                const float * r = dn + (size_t) (t * k + s_) * D + col;
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] += r[i];
            }
            sc[b] = ik_wire_quant32(v, pay);
        } else {
            sc[b] = ik_wire_quant32(P + 192 * j + 32 * jb, pay);
        }
        for (int q = 0; q < 4; ++q) ik_wire_store(S1 + 25 * j + 4 * jb + q, pay[q], seq);
    }
    __syncthreads();
    for (int jj = (int) threadIdx.x; jj < nj; jj += (int) blockDim.x) {
        const uint16_t * c = sc + 6 * jj;
        const uint32_t w[3] = { (uint32_t) c[0] | ((uint32_t) c[1] << 16), (uint32_t) c[2] | ((uint32_t) c[3] << 16),
                                (uint32_t) c[4] | ((uint32_t) c[5] << 16) };
        ik_wire_store(S1 + 25 * jm(q0 + jj) + 24, w, seq);
    }
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    bool ok = true;
    const unsigned half = blockDim.x / 2, tid = threadIdx.x, nu = 25u * (unsigned) nj;
    if (tid < half) {   // push this block's own units into device 0, one fence
        for (unsigned i = tid; i < nu; i += half) {
            const unsigned u = 25u * (unsigned) jm(q0 + (int) (i / 25u)) + i % 25u;
            ((ik_wire_v4u *) M0)[u] = ((const ik_wire_v4u *) S1)[u];
        }
        __threadfence_system();
        if (tid == 0) ikf_tp_stamp(xph, e, 2);
    } else {            // poll device 0's units of these jobs (all loads of a round in flight), copy to R0
        const unsigned first = tid - half;
        const unsigned nk = first < nu ? (nu - first + half - 1) / half : 0u;
        ik_wire_v4u v[kTpMaxU];
        bool done[kTpMaxU];
#pragma unroll
        for (unsigned kk = 0; kk < kTpMaxU; ++kk) done[kk] = kk >= nk;
        const unsigned long long t0 = wall_clock64();
        for (;;) {
            bool all = true;
#pragma unroll
            for (unsigned kk = 0; kk < kTpMaxU; ++kk) {
                if (!done[kk]) {
                    const unsigned i = first + kk * half;
                    const unsigned u = 25u * (unsigned) jm(q0 + (int) (i / 25u)) + i % 25u;
                    v[kk] = *(const volatile ik_wire_v4u *) (S0 + u);
                }
            }
#pragma unroll
            for (unsigned kk = 0; kk < kTpMaxU; ++kk) {
                if (!done[kk]) {
                    if (v[kk][3] == seq) {
                        done[kk] = true;
                        const unsigned i = first + kk * half;
                        const unsigned u = 25u * (unsigned) jm(q0 + (int) (i / 25u)) + i % 25u;
                        ((ik_wire_v4u *) R0)[u] = v[kk];
                    } else {
                        all = false;
                    }
                }
            }
            if (all) break;
            if (*(const volatile unsigned *) err != 0u) { ok = false; break; }
            if (wall_clock64() - t0 > kTpWaitTicks) {
                if (atomicCAS(err, 0u, 3u) == 0u) err[1] = seq;
                ok = false;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    ikf_tp_stamp(xph, e, 4);
    // decode: out = dec(device 0's units, R0) + dec(own, S1), per job of this block
    for (int it = (int) threadIdx.x; it < nj * 24; it += (int) blockDim.x) {
        const int j = jm(q0 + it / 24), r = it % 24, jb = r >> 2, q = r & 3;
        const ik_wire_v4u sa = ik_wire_load(R0 + 25 * j + 24), sb = ik_wire_load(S1 + 25 * j + 24);
        const float da = ik_wire_scale_d((uint16_t) ((sa[jb >> 1] >> (16 * (jb & 1))) & 0xffffu));
        const float db = ik_wire_scale_d((uint16_t) ((sb[jb >> 1] >> (16 * (jb & 1))) & 0xffffu));
        const ik_wire_v4u ua = ik_wire_load(R0 + 25 * j + 4 * jb + q), ub = ik_wire_load(S1 + 25 * j + 4 * jb + q);
        const uint32_t wa[3] = { ua[0], ua[1], ua[2] }, wb[3] = { ub[0], ub[1], ub[2] };
        int qa[8], qb[8];
        ik_wire_unpack8(wa, qa);
        ik_wire_unpack8(wb, qb);
        float * o = out + 192 * j + 32 * jb + 8 * q;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x = (float) qa[i] * da;
            const float y = (float) qb[i] * db;
            o[i] = __fadd_rn(x, y);
        }
    }
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

// ---- IKF_TP_PK=1: packed exchange wire (same quantization as ml16_12, 20 units per 192-value job instead of 25) ----
// Job j (192 values = 6 blocks of 32, one 16-bit scale per block as ik_wire_quant32): 2400 bits = 20 units of 120 payload bits
// + an 8-bit seq in the top byte of word 3. Unit u < 19: values 10u .. 10u + 9 (12-bit two's complement, value i at bit 12 i);
// unit 19: values 190, 191 (bits 0..23) and the 6 scales (bits 24 + 16 b). seq8 = step counter mod 256 = (base >> 7) & 0xff
// (the slot of exchange e is its own memory); the host clears both exchange buffers every 64 steps to a byte no step of the
// next 127 uses, so a unit not written for 256 steps cannot alias. Decoded values are bit-identical to the 25-unit wire.
constexpr int kPkU = 20;
__device__ __forceinline__ void ikf_pk_put(uint32_t (&w)[4], int pos, int nb, uint32_t v) {
    v &= (nb == 32 ? 0xffffffffu : ((1u << nb) - 1u));
    const int wi = pos >> 5, off = pos & 31;
    w[wi] |= v << off;
    if (off + nb > 32) w[wi + 1] |= v >> (32 - off);
}
__device__ __forceinline__ uint32_t ikf_pk_get(const ik_wire_v4u & w, int pos, int nb) {
    const int wi = pos >> 5, off = pos & 31;
    uint32_t v = w[wi] >> off;
    if (off + nb > 32) v |= w[wi + 1] << (32 - off);
    return v & ((1u << nb) - 1u);
}
// LDS layout of the staged values: job jj, block b, value i at lv[jj * kPkLJ + 33 b + i] (stride 33: the 32 lanes of a
// pass-1 store hit 32 different banks; a 32-float stride put them all on one bank)
constexpr int kPkLJ = 6 * 33;
// pack 10 values (compile-time bit positions) / unpack
__device__ __forceinline__ void ikf_pk_pack10(const int (&q)[10], uint32_t (&w)[4]) {
    w[0] = ((uint32_t) q[0] & 0xfffu) | (((uint32_t) q[1] & 0xfffu) << 12) | (((uint32_t) q[2] & 0xffu) << 24);
    w[1] = (((uint32_t) q[2] & 0xfffu) >> 8) | (((uint32_t) q[3] & 0xfffu) << 4) | (((uint32_t) q[4] & 0xfffu) << 16) |
           (((uint32_t) q[5] & 0xfu) << 28);
    w[2] = (((uint32_t) q[5] & 0xfffu) >> 4) | (((uint32_t) q[6] & 0xfffu) << 8) | (((uint32_t) q[7] & 0xfffu) << 20);
    w[3] = ((uint32_t) q[8] & 0xfffu) | (((uint32_t) q[9] & 0xfffu) << 12);
}
__device__ __forceinline__ int ikf_pk_sx12(uint32_t x) { return ((int) (x & 0xfffu) ^ 0x800) - 0x800; }
__device__ __forceinline__ void ikf_pk_unpack10(const ik_wire_v4u & w, int (&q)[10]) {
    q[0] = ikf_pk_sx12(w[0]);
    q[1] = ikf_pk_sx12(w[0] >> 12);
    q[2] = ikf_pk_sx12((w[0] >> 24) | (w[1] << 8));
    q[3] = ikf_pk_sx12(w[1] >> 4);
    q[4] = ikf_pk_sx12(w[1] >> 16);
    q[5] = ikf_pk_sx12((w[1] >> 28) | (w[2] << 4));
    q[6] = ikf_pk_sx12(w[2] >> 8);
    q[7] = ikf_pk_sx12(w[2] >> 20);
    q[8] = ikf_pk_sx12(w[3]);
    q[9] = ikf_pk_sx12(w[3] >> 12);
}
// unit 19: values 190, 191 (bits 0..23), scales b = 0..5 at bits 24 + 16 b
__device__ __forceinline__ uint32_t ikf_pk_scale(const ik_wire_v4u & w, int b) {
    const int pos = 24 + 16 * b, wi = pos >> 5, off = pos & 31;   // pos 24, 40, 56, 72, 88, 104
    uint32_t v = w[wi] >> off;
    if (off > 16) v |= w[wi + 1] << (32 - off);
    return v & 0xffffu;
}
// encode this block's jobs [j0, j1) into S (packed). Pass 1, one thread per (job, 32-value block) as ikf_tp_encode_range:
// values in registers (P, or the MoE fold summed as rw_combine_k), scale bits into sc, 1/d into rid, values into lv; pass 2,
// one thread per (job, unit): 10 values from lv, quantized, packed with fixed bit positions.
__device__ __forceinline__ void ikf_pk_encode_range(const float * __restrict__ P, ik_wire_unit * S, int j0, int j1, unsigned seq8,
                                                    uint16_t * sc, float * rid, float * lv, const float * __restrict__ dn, int k,
                                                    int D) {
    const int nj = j1 - j0;
    for (int b = (int) threadIdx.x; b < nj * 6; b += (int) blockDim.x) {
        const int jj = b / 6, jb = b % 6, j = j0 + jj;
        float v[32];
        if (dn) {
            const int t = (192 * j) / D, col = (192 * j) % D + 32 * jb;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = 0.f;
            for (int s_ = 0; s_ < k; ++s_) {
                const float * r = dn + (size_t) (t * k + s_) * D + col;
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] += r[i];
            }
        } else {
            const float * r = P + 192 * j + 32 * jb;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = r[i];
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const uint16_t sb = ik_wire_scale_bits(amax);
        const float d = ik_wire_scale_d(sb);
        sc[b] = sb;
        rid[b] = d ? 1.0f / d : 0.0f;
        float * o = lv + kPkLJ * jj + 33 * jb;
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = v[i];
    }
    __syncthreads();
    for (int it = (int) threadIdx.x; it < nj * kPkU; it += (int) blockDim.x) {
        const int jj = it / kPkU, u = it % kPkU, j = j0 + jj;
        const float * v = lv + kPkLJ * jj;
        uint32_t w[4];
        if (u < 19) {
            int q[10];
#pragma unroll
            for (int i = 0; i < 10; ++i) {
                const int vi = 10 * u + i, blk = vi / 32;
                q[i] = (int) fminf(fmaxf(roundf(v[33 * blk + (vi & 31)] * rid[6 * jj + blk]), -2047.0f), 2047.0f);
            }
            ikf_pk_pack10(q, w);
        } else {   // values 190, 191 (block 5, i 30, 31) + the 6 scales
            const int q0 = (int) fminf(fmaxf(roundf(v[33 * 5 + 30] * rid[6 * jj + 5]), -2047.0f), 2047.0f);
            const int q1 = (int) fminf(fmaxf(roundf(v[33 * 5 + 31] * rid[6 * jj + 5]), -2047.0f), 2047.0f);
            const uint16_t * c = sc + 6 * jj;
            w[0] = ((uint32_t) q0 & 0xfffu) | (((uint32_t) q1 & 0xfffu) << 12) | ((uint32_t) c[0] << 24);
            w[1] = ((uint32_t) c[0] >> 8) | ((uint32_t) c[1] << 8) | ((uint32_t) c[2] << 24);
            w[2] = ((uint32_t) c[2] >> 8) | ((uint32_t) c[3] << 8) | ((uint32_t) c[4] << 24);
            w[3] = ((uint32_t) c[4] >> 8) | ((uint32_t) c[5] << 8);
        }
        w[3] |= (seq8 & 0xffu) << 24;
        *(ik_wire_v4u *) (S + kPkU * j + u) = (ik_wire_v4u) { w[0], w[1], w[2], w[3] };
    }
}
// out[192 j + ...] = dec(A) + dec(B) for jobs [j0, j1): the 12 scales of a job unpacked once into LDS (da, db), then one
// thread per (job, unit) with fixed bit positions
__device__ __forceinline__ void ikf_pk_decode_sum(const ik_wire_unit * A, const ik_wire_unit * B, float * __restrict__ out, int j0, int j1,
                                                  float * da, float * db) {
    const int nj = j1 - j0;
    for (int b = (int) threadIdx.x; b < nj * 6; b += (int) blockDim.x) {
        const int j = j0 + b / 6, blk = b % 6;
        da[b] = ik_wire_scale_d((uint16_t) ikf_pk_scale(ik_wire_load(A + kPkU * j + 19), blk));
        db[b] = ik_wire_scale_d((uint16_t) ikf_pk_scale(ik_wire_load(B + kPkU * j + 19), blk));
    }
    __syncthreads();
    for (int it = (int) threadIdx.x; it < nj * kPkU; it += (int) blockDim.x) {
        const int jj = it / kPkU, u = it % kPkU, j = j0 + jj;
        const ik_wire_v4u ua = ik_wire_load(A + kPkU * j + u), ub = ik_wire_load(B + kPkU * j + u);
        float * o = out + 192 * j;
        if (u < 19) {
            int qa[10], qb[10];
            ikf_pk_unpack10(ua, qa);
            ikf_pk_unpack10(ub, qb);
#pragma unroll
            for (int i = 0; i < 10; ++i) {
                const int vi = 10 * u + i, blk = vi / 32;
                o[vi] = __fadd_rn((float) qa[i] * da[6 * jj + blk], (float) qb[i] * db[6 * jj + blk]);
            }
        } else {
            o[190] = __fadd_rn((float) ikf_pk_sx12(ua[0]) * da[6 * jj + 5], (float) ikf_pk_sx12(ub[0]) * db[6 * jj + 5]);
            o[191] = __fadd_rn((float) ikf_pk_sx12(ua[0] >> 12) * da[6 * jj + 5], (float) ikf_pk_sx12(ub[0] >> 12) * db[6 * jj + 5]);
        }
    }
}
// ---- prefill wire (IKF_TP2_PF, chunks T > 32): ml8_4 (allreduce-ml8.cuh: 4-bit index into the baked E4M3 codebook +
// one fp16 absmax scale per 32 values, ml8_4_quantize / ml8_4_dequantize). Job j (192 values = 6 blocks of 32): payload bytes
// [0, 12) = the 6 scale words, [12, 108) = the 6 x 16 index bytes; 8 units of 15 payload bytes + the 8-bit seq in byte 15 (top
// byte of word 3, as the packed wire). Both cards decode dec(p0) + dec(p1) in the same order. Decode is untouched (T <= 32).
constexpr int kML4U = 8, kML4JB = kML4U * 15;
__device__ __forceinline__ void ikf_ml4_encode_range(const float * __restrict__ P, ik_wire_unit * S, int j0, int j1, unsigned seq8,
                                                     uint8_t * stage, const float * __restrict__ dn, int k, int D) {
    const int nj = j1 - j0;
    for (int b = (int) threadIdx.x; b < nj * 6; b += (int) blockDim.x) {
        const int jj = b / 6, jb = b % 6, j = j0 + jj;
        float v[32];
        if (dn) {
            const int t = (192 * j) / D, col = (192 * j) % D + 32 * jb;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = 0.f;
            for (int s_ = 0; s_ < k; ++s_) {
                const float * r = dn + (size_t) (t * k + s_) * D + col;
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] += r[i];
            }
        } else {
            const float * r = P + 192 * j + 32 * jb;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = r[i];
        }
        block_ml8_4_wire blk;
        ml8_4_quantize(v, &blk);
        const uint16_t hb = __half_as_ushort(blk.d);
        uint8_t * st = stage + kML4JB * jj;
        st[2 * jb] = (uint8_t) (hb & 0xffu);
        st[2 * jb + 1] = (uint8_t) (hb >> 8);
#pragma unroll
        for (int i = 0; i < 16; ++i) st[12 + 16 * jb + i] = blk.qs[i];
        if (jb == 0) for (int i = 108; i < kML4JB; ++i) st[i] = 0;
    }
    __syncthreads();
    for (int it = (int) threadIdx.x; it < nj * kML4U; it += (int) blockDim.x) {
        const int jj = it / kML4U, u = it % kML4U, j = j0 + jj;
        const uint8_t * st = stage + kML4JB * jj + 15 * u;
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t x = 0;
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int n = 4 * q + bb;
                if (n < 15) x |= (uint32_t) st[n] << (8 * bb);
            }
            w[q] = x;
        }
        w[3] |= (seq8 & 0xffu) << 24;
        *(ik_wire_v4u *) (S + kML4U * j + u) = (ik_wire_v4u) { w[0], w[1], w[2], w[3] };
    }
}
__device__ __forceinline__ uint32_t ikf_wbyte(const ik_wire_v4u & w, int bi) { return (w[bi >> 2] >> (8 * (bi & 3))) & 0xffu; }
// payload bytes [n0, n0 + cnt) of job j (cnt <= 16, within 2 units) into dst
__device__ __forceinline__ void ikf_ml4_bytes(const ik_wire_unit * U, int j, int n0, int cnt, uint8_t * dst) {
    const int ub = n0 / 15;
    const ik_wire_v4u w0 = ik_wire_load(U + kML4U * j + ub), w1 = ik_wire_load(U + kML4U * j + min(ub + 1, kML4U - 1));
    for (int i = 0; i < cnt; ++i) {
        const int n = n0 + i, ui = n / 15 - ub, bi = n % 15;
        dst[i] = (uint8_t) ikf_wbyte(ui == 0 ? w0 : w1, bi);
    }
}
// out[192 j + ...] = dec(A) + dec(B) for jobs [j0, j1): one thread per (job, 32-value block)
__device__ __forceinline__ void ikf_ml4_decode_sum(const ik_wire_unit * A, const ik_wire_unit * B, float * __restrict__ out, int j0, int j1) {
    for (int it = (int) threadIdx.x; it < (j1 - j0) * 6; it += (int) blockDim.x) {
        const int j = j0 + it / 6, b = it % 6;
        block_ml8_4_wire ba, bb_;
        uint8_t sa[2], sb[2];
        ikf_ml4_bytes(A, j, 2 * b, 2, sa);
        ikf_ml4_bytes(B, j, 2 * b, 2, sb);
        ba.d = __ushort_as_half((uint16_t) (sa[0] | (sa[1] << 8)));
        bb_.d = __ushort_as_half((uint16_t) (sb[0] | (sb[1] << 8)));
        ikf_ml4_bytes(A, j, 12 + 16 * b, 16, ba.qs);
        ikf_ml4_bytes(B, j, 12 + 16 * b, 16, bb_.qs);
        float va[32], vb[32];
        ml8_4_dequantize(&ba, va);
        ml8_4_dequantize(&bb_, vb);
        float * o = out + 192 * j + 32 * b;
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = __fadd_rn(va[i], vb[i]);
    }
}
// out = dec(A) + dec(B) for jobs [j0, j1) of one block (<= kTpMaxJobs), each job's 8 units of A and B loaded ONCE into LDS
// with 16-byte loads (ikf_ml4_decode_sum re-reads every unit 3-4 times, which costs on fine-grained receive buffers), then
// decoded from LDS. Same values and order as ikf_ml4_decode_sum.
__device__ __forceinline__ void ikf_ml4_decode_sum_lds(const ik_wire_unit * A, const ik_wire_unit * B, float * __restrict__ out,
                                                       int j0, int j1, ik_wire_v4u * la, ik_wire_v4u * lb) {
    const int nu = (j1 - j0) * kML4U;
    for (int i = (int) threadIdx.x; i < nu; i += (int) blockDim.x) {
        la[i] = ik_wire_load(A + kML4U * j0 + i);
        lb[i] = ik_wire_load(B + kML4U * j0 + i);
    }
    __syncthreads();
    auto byte_of = [](const ik_wire_v4u * U, int jj, int n) -> uint8_t {
        const ik_wire_v4u & w = U[kML4U * jj + n / 15];
        const int bi = n % 15;
        return (uint8_t) ((w[bi >> 2] >> (8 * (bi & 3))) & 0xffu);
    };
    for (int it = (int) threadIdx.x; it < (j1 - j0) * 6; it += (int) blockDim.x) {
        const int jj = it / 6, b = it % 6, j = j0 + jj;
        block_ml8_4_wire ba, bb_;
        ba.d = __ushort_as_half((uint16_t) (byte_of(la, jj, 2 * b) | (byte_of(la, jj, 2 * b + 1) << 8)));
        bb_.d = __ushort_as_half((uint16_t) (byte_of(lb, jj, 2 * b) | (byte_of(lb, jj, 2 * b + 1) << 8)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            ba.qs[i] = byte_of(la, jj, 12 + 16 * b + i);
            bb_.qs[i] = byte_of(lb, jj, 12 + 16 * b + i);
        }
        float va[32], vb[32];
        ml8_4_dequantize(&ba, va);
        ml8_4_dequantize(&bb_, vb);
        float * o = out + 192 * j + 32 * b;
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = __fadd_rn(va[i], vb[i]);
    }
}
// ---- IKF_TP_DECW=2: 8-bit wire (decode exchanges, T <= 32). Job j (192 values = 6 groups of 32): payload bytes [0, 12) = the 6
// fp16 scales (group b at bytes 2b, 2b+1; scale = absmax / 448, rounded to fp16), [12, 204) = the 6 x 32 e4m3 codes (group b at
// 12 + 32 b + i). 204 payload bytes in 14 units of 15 (bytes 204..209 zero) + the 8-bit seq in the top byte of word 3, as the
// other wires: 224 B per 192 values = 1.167 B per value. Decode: out = dec(A) + dec(B) (__fadd_rn, operand order as ml8_4).
constexpr int kF8U = 14, kF8JB = kF8U * 15;
// e4m3 (1-4-3, bias 7, no inf, max 448 = 0x7e): round-to-nearest-even, saturating; software, no builtin
__device__ __forceinline__ uint8_t ikf_e4m3_enc(float x) {
    const uint32_t sign = (__float_as_uint(x) >> 24) & 0x80u;
    const float a = fabsf(x);
    if (!(a > 0.0f)) return (uint8_t) sign;                  // +-0 and NaN
    if (a >= 448.0f) return (uint8_t) (sign | 0x7eu);        // saturate (also inf)
    const uint32_t ua = __float_as_uint(a);
    const int E = (int) (ua >> 23) - 120;                    // e4m3 exponent field (fp32 bias 127 -> e4m3 bias 7)
    if (E >= 1) {
        const uint32_t m = ua & 0x7fffffu, rem = m & 0xfffffu;
        uint32_t c = ((uint32_t) E << 3) | (m >> 20);
        if (rem > 0x80000u || (rem == 0x80000u && (c & 1u))) ++c;   // RNE; a mantissa carry rolls into the exponent
        return (uint8_t) (sign | (c > 0x7eu ? 0x7eu : c));
    }
    // subnormal: unit 2^-9; q = 0..8 (8 is the code of 2^-6, the smallest normal)
    return (uint8_t) (sign | (uint32_t) rintf(a * 512.0f));
}
__device__ __forceinline__ float ikf_e4m3_dec(uint32_t c) {
    const uint32_t E = (c >> 3) & 15u, m = c & 7u;
    const float v = E == 0 ? (float) m * (1.0f / 512.0f) : __uint_as_float(((E + 120u) << 23) | (m << 20));
    return (c & 0x80u) ? -v : v;
}
// stage (LDS, >= nj * kF8JB bytes, = lv) holds each job's 204-byte payload; then 14 units per job with the seq byte
__device__ __forceinline__ void ikf_f8_encode_range(const float * __restrict__ P, ik_wire_unit * S, int j0, int j1, unsigned seq8,
                                                    uint8_t * stage, const float * __restrict__ dn, int k, int D) {
    const int nj = j1 - j0;
    for (int b = (int) threadIdx.x; b < nj * 6; b += (int) blockDim.x) {
        const int jj = b / 6, jb = b % 6, j = j0 + jj;
        float v[32];
        if (dn) {
            const int t = (192 * j) / D, col = (192 * j) % D + 32 * jb;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = 0.f;
            for (int s_ = 0; s_ < k; ++s_) {
                const float * r = dn + (size_t) (t * k + s_) * D + col;
#pragma unroll
                for (int i = 0; i < 32; ++i) v[i] += r[i];
            }
        } else {
            const float * r = P + 192 * j + 32 * jb;
#pragma unroll
            for (int i = 0; i < 32; ++i) v[i] = r[i];
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        const __half hs = __float2half(fminf(amax * (1.0f / 448.0f), 65504.0f));
        const float d = __half2float(hs);
        const float rd = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t * st = stage + kF8JB * jj;
        const uint16_t hb = __half_as_ushort(hs);
        st[2 * jb] = (uint8_t) (hb & 0xffu);
        st[2 * jb + 1] = (uint8_t) (hb >> 8);
#pragma unroll
        for (int i = 0; i < 32; ++i) st[12 + 32 * jb + i] = ikf_e4m3_enc(v[i] * rd);
        if (jb == 0) for (int i = 204; i < kF8JB; ++i) st[i] = 0;
    }
    __syncthreads();
    for (int it = (int) threadIdx.x; it < nj * kF8U; it += (int) blockDim.x) {
        const int jj = it / kF8U, u = it % kF8U, j = j0 + jj;
        const uint8_t * st = stage + kF8JB * jj + 15 * u;
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t x = 0;
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int n = 4 * q + bb;
                if (n < 15) x |= (uint32_t) st[n] << (8 * bb);
            }
            w[q] = x;
        }
        w[3] |= (seq8 & 0xffu) << 24;
        *(ik_wire_v4u *) (S + kF8U * j + u) = (ik_wire_v4u) { w[0], w[1], w[2], w[3] };
    }
}
// 32 values of group b of job j: dec(code) * scale. Scale word = unit 0 (bytes 0..11); codes = payload bytes 12 + 32 b + i,
// which lie in units ub .. ub + 3 (ub = n0 / 15; the clamp only touches units that hold no code of this group).
__device__ __forceinline__ void ikf_f8_dec_group(const ik_wire_unit * U, int j, int b, float * v) {
    const ik_wire_v4u s = ik_wire_load(U + kF8U * j);
    const uint32_t hb = ikf_wbyte(s, 2 * b) | (ikf_wbyte(s, 2 * b + 1) << 8);
    const float d = __half2float(__ushort_as_half((uint16_t) hb));
    const int n0 = 12 + 32 * b, ub = n0 / 15;
    ik_wire_v4u w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) w[q] = ik_wire_load(U + kF8U * j + min(ub + q, kF8U - 1));
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int n = n0 + i, ui = n / 15 - ub, bi = n % 15;
        const uint32_t c = ikf_wbyte(ui == 0 ? w[0] : ui == 1 ? w[1] : ui == 2 ? w[2] : w[3], bi);
        v[i] = ikf_e4m3_dec(c) * d;
    }
}
// out[192 j + ...] = dec(A) + dec(B) for jobs [j0, j1): one thread per (job, 32-value group), as ikf_ml4_decode_sum
__device__ __forceinline__ void ikf_f8_decode_sum(const ik_wire_unit * A, const ik_wire_unit * B, float * __restrict__ out, int j0, int j1) {
    for (int it = (int) threadIdx.x; it < (j1 - j0) * 6; it += (int) blockDim.x) {
        const int j = j0 + it / 6, b = it % 6;
        float va[32], vb[32];
        ikf_f8_dec_group(A, j, b, va);
        ikf_f8_dec_group(B, j, b, vb);
        float * o = out + 192 * j + 32 * b;
#pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = __fadd_rn(va[i], vb[i]);
    }
}
// device 0 (packed): as ikf_tp_xchg0_v2_kernel
template <int CODEC, bool FB = false>
__global__ void __launch_bounds__(256) ikf_tp_xchg0_pk_kernel(float * P, ik_wire_unit * S, const ik_wire_unit * M, float * out, int T,
                                                              int D, const unsigned * base, unsigned e, unsigned * err,
                                                              unsigned long long * xph, const float * dn, int k) {
    IKF_KST_GUARD(IKF_KST_XCHG0);
    __shared__ uint16_t sc[kTpMaxJobs * 6];
    __shared__ float lv[kTpMaxJobs * kPkLJ];
    __shared__ float rid[kTpMaxJobs * 6];
    __shared__ float dsa[kTpMaxJobs * 6], dsb[kTpMaxJobs * 6];
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq8 = (base[0] >> 7) & 0xffu;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    constexpr unsigned UJ = CODEC == 1 ? (unsigned) kML4U : CODEC == 2 ? (unsigned) kF8U : (unsigned) kPkU;
    const unsigned u0 = UJ * (unsigned) j0, nu = UJ * (unsigned) (j1 - j0);
    if constexpr (CODEC == 1) ikf_ml4_encode_range(P, S, j0, j1, seq8, (uint8_t *) lv, dn, k, D);
    else if constexpr (CODEC == 2) ikf_f8_encode_range(P, S, j0, j1, seq8, (uint8_t *) lv, dn, k, D);
    else ikf_pk_encode_range(P, S, j0, j1, seq8, sc, rid, lv, dn, k, D);
    if constexpr (FB) {
        // prefill idiom (ikf_tp_pp_enc_kernel): every thread's stores to agent scope, barrier, one system release by thread 0
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) __threadfence_system();   // device 0's units are read by device 1 over the link
    } else {
        __threadfence_system();   // device 0's units are read by device 1 over the link
    }
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    ik_wire_v4u v[kTpMaxU];
    const bool ok = ikf_tp_poll<kTpMaxU, 24>((const ik_wire_v4u *) (M + u0), threadIdx.x, blockDim.x, nu, seq8, err, 1u, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    if constexpr (CODEC == 1) ikf_ml4_decode_sum(S, M, out, j0, j1);
    else if constexpr (CODEC == 2) ikf_f8_decode_sum(S, M, out, j0, j1);
    else ikf_pk_decode_sum(S, M, out, j0, j1, dsa, dsb);
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}
// device 1 (packed): as ikf_tp_xchg1_v2_kernel (encode, push half + poll half, decode)
template <int CODEC, bool FB = false>
__global__ void __launch_bounds__(256) ikf_tp_xchg1_pk_kernel(float * P, ik_wire_unit * S1, ik_wire_unit * M0, const ik_wire_unit * S0,
                                                              ik_wire_unit * R0, float * out, int T, int D, const unsigned * base,
                                                              unsigned e, unsigned * err, unsigned long long * xph, const float * dn,
                                                              int k, int xord) {
    IKF_KST_GUARD(IKF_KST_XCHG1);
    __shared__ uint16_t sc[kTpMaxJobs * 6];
    __shared__ float lv[kTpMaxJobs * kPkLJ];
    __shared__ float rid[kTpMaxJobs * 6];
    __shared__ float dsa[kTpMaxJobs * 6], dsb[kTpMaxJobs * 6];
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq8 = (base[0] >> 7) & 0xffu;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    constexpr unsigned UJ = CODEC == 1 ? (unsigned) kML4U : CODEC == 2 ? (unsigned) kF8U : (unsigned) kPkU;
    const unsigned u0 = UJ * (unsigned) j0, nu = UJ * (unsigned) (j1 - j0);
    if constexpr (CODEC == 1) ikf_ml4_encode_range(P, S1, j0, j1, seq8, (uint8_t *) lv, dn, k, D);
    else if constexpr (CODEC == 2) ikf_f8_encode_range(P, S1, j0, j1, seq8, (uint8_t *) lv, dn, k, D);
    else ikf_pk_encode_range(P, S1, j0, j1, seq8, sc, rid, lv, dn, k, D);
    __syncthreads();
    ikf_tp_stamp(xph, e, 1);
    bool ok = true;
    const unsigned half = blockDim.x / 2, tid = threadIdx.x;
    // ord: 0 = push and pull at once (half the threads each); the link carries both directions together, so the direction
    // the next segment waits for goes first: 1 = push, then pull (WO exchange: device 0 waits for the push); 2 = pull, then
    // push (MoE exchange: device 1 waits for the pull)
    // IKF_TP_XORD=1: push first at the WO exchange only (measured: pull first at the MoE exchange delays device 0's next
    // segment by ~44 us); =2: both exchanges ordered
    const int ord = xord == 1 ? ((e & 1u) ? 0 : 1) : xord == 2 ? ((e & 1u) ? 2 : 1) : 0;
    auto push = [&](unsigned first, unsigned stride) {
        for (unsigned u = u0 + first; u < u0 + nu; u += stride) ((ik_wire_v4u *) M0)[u] = ((const ik_wire_v4u *) S1)[u];
        if constexpr (FB) {
            // Each unit's seq tag validates it on the poll side, so ordering needs no system fence. Writing the stores out
            // to M0 is still needed (M0 memory type not verified): one system fence per wave, not per thread. No barrier here
            // (push runs in a divergent branch for ord 0).
            __threadfence();
            __builtin_amdgcn_wave_barrier();
            if ((threadIdx.x & (warpSize - 1)) == 0) __threadfence_system();
        } else {
            __threadfence_system();
        }
    };
    auto pull = [&](unsigned first, unsigned stride) -> bool {
        ik_wire_v4u v[kTpMaxU];
        const bool r = ikf_tp_poll<kTpMaxU, 24>((const ik_wire_v4u *) (S0 + u0), first, stride, nu, seq8, err, 3u, v);
        if (r) {
#pragma unroll
            for (unsigned kk = 0; kk < kTpMaxU; ++kk) {
                const unsigned u = first + kk * stride;
                if (u < nu) ((ik_wire_v4u *) R0)[u0 + u] = v[kk];
            }
        }
        return r;
    };
    if (ord == 0) {
        if (tid < half) { push(tid, half); if (tid == 0) ikf_tp_stamp(xph, e, 2); }
        else ok = pull(tid - half, half);
    } else if (ord == 1) {
        push(tid, blockDim.x);
        __syncthreads();
        if (tid == 0) ikf_tp_stamp(xph, e, 2);
        ok = pull(tid, blockDim.x);
    } else {
        ok = pull(tid, blockDim.x);
        if (__syncthreads_and(ok ? 1 : 0) == 0) return;
        push(tid, blockDim.x);
        if (tid == 0) ikf_tp_stamp(xph, e, 2);
    }
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    ikf_tp_stamp(xph, e, 4);
    if constexpr (CODEC == 1) ikf_ml4_decode_sum(R0, S1, out, j0, j1);
    else if constexpr (CODEC == 2) ikf_f8_decode_sum(R0, S1, out, j0, j1);
    else ikf_pk_decode_sum(R0, S1, out, j0, j1, dsa, dsb);
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

// ---- IKF_TP2_PP (prefill overlap): the ml8_4 exchange in three launches, so the link transfer of one sub-chunk runs while
// the other sub-chunk computes. enc (compute stream, both cards): own partial -> S (job j at units [8 j, 8 j + 8)). xfer
// (device 1, side stream, after its enc): push S1 -> M0 (device-0 memory), then pull device 0's units S0 -> R0 (seq polled
// per unit; a wave that misses waits on one lane so the wait does not load the link). dec (compute stream): device 0 polls
// M (device 1's push, local) and sums dec(S0) + dec(M); device 1 runs after the xfer (stream event) and sums dec(R0) +
// dec(S1). Same values, same order as the one-launch exchange.
// arrival counter of the fused-release encode (one encode runs at a time per device: stream order); the last block resets it
__device__ unsigned g_pp_enc_arrive = 0;
__global__ void __launch_bounds__(384) ikf_tp_pp_enc_kernel(const float * __restrict__ P, ik_wire_unit * S, int J, int D,
                                                            const unsigned * base, const float * dn, int k, int sys,
                                                            unsigned long long * xs, long * rel, unsigned salt) {
    __shared__ uint8_t stage[kTpMaxJobs * kML4JB];
    const bool st0 = xs && blockIdx.x == 0 && threadIdx.x == 0;
    if (st0) xs[0] = wall_clock64();
    const unsigned seq8 = ((base[0] >> 7) + salt) & 0xffu;   // G106: + exchange salt (slot ring)
    const int j0 = (int) blockIdx.x * kTpMaxJobs, j1 = min(J, j0 + kTpMaxJobs);
    if (j0 < J) ikf_ml4_encode_range(P, S, j0, j1, seq8, stage, dn, k, D);
    if (rel) {
        // G92 fused release: every block makes its stores agent-visible (L2) and arrives; the LAST block alone writes back L2
        // to the system scope (one writeback covers every block's lines: L2 is device-wide) and stores the copy signal 0
        // (replaces the per-block system fence and the ikf_dma_release launch)
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            const unsigned nb = gridDim.x;
            if (__hip_atomic_fetch_add(&g_pp_enc_arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nb - 1u) {
                __hip_atomic_store(&g_pp_enc_arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (sys) {
                    __threadfence_system();
                    __hip_atomic_store(rel, 0l, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                } else {
                    // sys = 0 (device 1: the units are in fine-grained memory, the stores bypass L2): agent fence only, then a
                    // relaxed system-scope store of the signal (no L2 writeback)
                    __threadfence();
                    __hip_atomic_store(rel, 0l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
        if (st0) xs[1] = wall_clock64();
        return;
    }
    if (j0 >= J) return;
    // one system-scope release per block (G65: a system fence per wave writes back L2 every time): each wave waits for its own
    // stores, the barrier joins the block, thread 0 issues the release (device 0: the units are read over the link / by SDMA)
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && sys) __threadfence_system();
    if (st0) xs[1] = wall_clock64();
}
// wave-per-block encode (IKF_TP2_PP_ENCW, default 1): wave w of the block = 32-value block (w % 6) of job (w / 6) of the block's
// kPpEncNJ jobs; lane = value. Each lane sums the fk slot rows of its value in slot order (0 + slot 0 + slot 1 + ..., as the
// combine) with coalesced 128-byte loads, the block absmax is a wave max, then ml8_4_quantize's arithmetic per lane (same fp16
// scale incl. the escape, same nearest-centroid search) and the index nibbles are paired across lanes. Payload staged in LDS
// and written in the 8-unit wire layout of ikf_ml4_encode_range. Bit-identical units.
constexpr int kPpEncNJ = 5;   // 30 waves (960 threads) per block: few blocks, one system fence each
__global__ void __launch_bounds__(192 * kPpEncNJ) ikf_tp_pp_encw_kernel(const float * __restrict__ P, ik_wire_unit * S, int J, int D,
                                                                     const unsigned * base, const float * __restrict__ dn, int k,
                                                                     int sys, unsigned long long * xs, long * rel, unsigned salt) {
    __shared__ uint8_t stage[kPpEncNJ * kML4JB];
    const bool st0 = xs && blockIdx.x == 0 && threadIdx.x == 0;
    if (st0) xs[0] = wall_clock64();
    const unsigned seq8 = ((base[0] >> 7) + salt) & 0xffu;   // G106: + exchange salt (slot ring)
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int jj = wv / 6, jb = wv % 6, j = (int) blockIdx.x * kPpEncNJ + jj;
    const int j0 = (int) blockIdx.x * kPpEncNJ;
    if (j < J) {
        float v;
        if (dn) {
            const int t = (192 * j) / D, col = (192 * j) % D + 32 * jb + lane;
            v = 0.0f;
            for (int s_ = 0; s_ < k; ++s_) v += dn[(size_t) (t * k + s_) * D + col];
        } else {
            v = P[192 * (size_t) j + 32 * jb + lane];
        }
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        uint16_t h = __half_as_ushort(__float2half(amax));
        if (isfinite(amax) && (h & 0x7fffu) == 0x7c00u) {
            const uint32_t u = __float_as_uint(amax);
            h = (uint16_t) (0x8000u | ((u >> 16) + ((u & 0xffffu) != 0u)));
        }
        const float d = ml8_4_scale_to_f32(h);
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;
        const int idx = ml8_nearest(v * inv, ML8_4_CENTROIDS, ML8_4_N_CENT);
        const int hi = __shfl_down(idx, 1, 32);
        uint8_t * st = stage + kML4JB * jj;
        if ((lane & 1) == 0) st[12 + 16 * jb + lane / 2] = (uint8_t) (idx | (hi << 4));
        if (lane == 0) { st[2 * jb] = (uint8_t) (h & 0xffu); st[2 * jb + 1] = (uint8_t) (h >> 8); }
        if (jb == 0 && lane < kML4JB - 108) st[108 + lane] = 0;
    }
    __syncthreads();
    const int nj = min(kPpEncNJ, J - j0);
    for (int it = (int) threadIdx.x; it < nj * kML4U; it += (int) blockDim.x) {
        const int q = it / kML4U, u = it % kML4U;
        const uint8_t * st = stage + kML4JB * q + 15 * u;
        uint32_t w[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            uint32_t xw = 0;
#pragma unroll
            for (int bb = 0; bb < 4; ++bb) {
                const int n = 4 * qq + bb;
                if (n < 15) xw |= (uint32_t) st[n] << (8 * bb);
            }
            w[qq] = xw;
        }
        w[3] |= (seq8 & 0xffu) << 24;
        *(ik_wire_v4u *) (S + kML4U * (j0 + q) + u) = (ik_wire_v4u) { w[0], w[1], w[2], w[3] };
    }
    // G65: a system fence in EVERY wave cost ~387 ms per 1024 rows (each one writes back L2). Each wave waits for its own
    // stores (agent scope), the barrier joins the block, then one thread issues the block's single system-scope release.
    // rel (G96): the last block alone fences (sys) and stores the copy signal (as ikf_tp_pp_enc_kernel).
    __threadfence();
    __syncthreads();
    if (rel) {
        if (threadIdx.x == 0 &&
            __hip_atomic_fetch_add(&g_pp_enc_arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
            __hip_atomic_store(&g_pp_enc_arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (sys) {
                __threadfence_system();
                __hip_atomic_store(rel, 0l, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                __threadfence();
                __hip_atomic_store(rel, 0l, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
    } else if (threadIdx.x == 0 && sys) {
        __threadfence_system();
    }
    if (st0) xs[1] = wall_clock64();
}
__global__ void __launch_bounds__(256) ikf_tp_pp_dec_kernel(const ik_wire_unit * A, const ik_wire_unit * B, float * __restrict__ out,
                                                            int J, const unsigned * base, unsigned * err, int poll,
                                                            unsigned long long * xs, unsigned salt) {
    const bool st0 = xs && blockIdx.x == 0 && threadIdx.x == 0;
    if (st0) xs[2] = wall_clock64();
    const unsigned seq8 = ((base[0] >> 7) + salt) & 0xffu;   // G106: + exchange salt (slot ring)
    const int j0 = (int) blockIdx.x * kTpMaxJobs, j1 = min(J, j0 + kTpMaxJobs);
    if (j0 >= J) return;
    if (poll) {
        ik_wire_v4u v[(kTpMaxJobs * kML4U + 255) / 256];
        const ik_wire_unit * Q = poll == 2 ? A : B;   // 1: wait for B's units, 2: for A's
        const bool ok = ikf_tp_poll<(kTpMaxJobs * kML4U + 255) / 256, 24>((const ik_wire_v4u *) (Q + kML4U * j0), threadIdx.x,
                                                                          blockDim.x, (unsigned) (kML4U * (j1 - j0)), seq8, err, 1u, v);
        if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    }
    if (st0) xs[3] = wall_clock64();
    __shared__ ik_wire_v4u la[kTpMaxJobs * kML4U], lb[kTpMaxJobs * kML4U];
    ikf_ml4_decode_sum_lds(A, B, out, j0, j1, la, lb);
    if (xs) { __syncthreads(); if (st0) xs[4] = wall_clock64(); }
}
__global__ void __launch_bounds__(256) ikf_tp_pp_xfer_kernel(const ik_wire_unit * S1, ik_wire_unit * M0, const ik_wire_unit * S0,
                                                             ik_wire_unit * R0, unsigned nu, const unsigned * base, unsigned * err,
                                                             unsigned long long * xs) {
    const bool st0 = xs && blockIdx.x == 0 && threadIdx.x == 0;
    if (st0) xs[5] = wall_clock64();
    const unsigned seq8 = (base[0] >> 7) & 0xffu;
    const unsigned gs = gridDim.x * blockDim.x;
    for (unsigned u = blockIdx.x * blockDim.x + threadIdx.x; u < nu; u += gs) {
        ((ik_wire_v4u *) M0)[u] = ik_wire_load(S1 + u);
    }
    __threadfence_system();
    if (xs) { __syncthreads(); if (st0) xs[6] = wall_clock64(); }
    const unsigned ws = warpSize, lane = threadIdx.x % ws;
    const unsigned long long t0 = wall_clock64();
    for (unsigned w0 = blockIdx.x * blockDim.x + (threadIdx.x - lane); w0 < nu; w0 += gs) {
        const unsigned u = w0 + lane;
        bool have = u >= nu;
        ik_wire_v4u v = {0u, 0u, 0u, 0u};
        for (;;) {
            if (!have) {
                v = *(const volatile ik_wire_v4u *) (S0 + u);
                have = (v[3] >> 24) == seq8;
            }
            const unsigned long long miss = __ballot(!have);
            if (miss == 0ull) break;
            if (lane == (unsigned) (__ffsll((long long) miss) - 1)) {
                while (((*(const volatile ik_wire_v4u *) (S0 + u))[3] >> 24) != seq8) {
                    if (*(const volatile unsigned *) err != 0u) break;
                    if (wall_clock64() - t0 > kTpWaitTicks) {
                        if (atomicCAS(err, 0u, 3u) == 0u) err[1] = seq8;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(127);
                }
            }
            if (*(const volatile unsigned *) err != 0u) return;
        }
        if (u < nu) ((ik_wire_v4u *) R0)[u] = v;
    }
    if (xs) { __syncthreads(); if (st0) xs[7] = wall_clock64(); }
}

// receive side of a streamed exchange (the producer wrote this card's units, device 1 also pushed them): role 0 polls
// device 1's units in M (device-0 memory) and decodes S (own) + M; role 1 polls device 0's units in S0 (over the link),
// copies them to R0 and decodes R0 + S1 (own). out = dec(p0) + dec(p1) on both cards.
__global__ void __launch_bounds__(256) ikf_tp_recv_kernel(int role, const ik_wire_unit * own, const ik_wire_unit * peer,
                                                          ik_wire_unit * R0, float * out, int T, int D, const unsigned * base,
                                                          unsigned e, unsigned * err, unsigned long long * xph) {
    ikf_tp_stamp(xph, e, 0);
    const unsigned seq = base[0] + e + 1u;
    const int J = T * (D / 192);
    const int j0 = (int) blockIdx.x * J / (int) gridDim.x, j1 = ((int) blockIdx.x + 1) * J / (int) gridDim.x;
    const unsigned u0 = 25u * (unsigned) j0, nu = 25u * (unsigned) (j1 - j0);
    ikf_tp_stamp(xph, e, 1);
    ik_wire_v4u v[kTpMaxU];
    const bool ok = ikf_tp_poll<kTpMaxU>((const ik_wire_v4u *) (peer + u0), threadIdx.x, blockDim.x, nu, seq, err, role ? 3u : 1u, v);
    if (__syncthreads_and(ok ? 1 : 0) == 0) return;
    ikf_tp_stamp(xph, e, 3);
    if (role == 1) {
#pragma unroll
        for (unsigned k = 0; k < kTpMaxU; ++k) {
            const unsigned u = threadIdx.x + k * blockDim.x;
            if (u < nu) ((ik_wire_v4u *) R0)[u0 + u] = v[k];
        }
        __syncthreads();
        ikf_tp_decode_sum(R0, own, out, j0, j1);
    } else {
        ikf_tp_decode_sum(own, peer, out, j0, j1);
    }
    __syncthreads();
    ikf_tp_stamp(xph, e, 5);
}

// IKF_TP_STREAM=2: device 1's push agent (side stream, concurrent with the MoE that writes src): every unit of src is
// copied to dst (device-0 mailbox) as soon as it carries this exchange's seq; one system fence at the end.
__global__ void __launch_bounds__(256) ikf_tp_push_agent_kernel(const ik_wire_unit * src, ik_wire_unit * dst, unsigned nu,
                                                                const unsigned * base, unsigned e, unsigned * err) {
    const unsigned seq = base[0] + e + 1u;
    const unsigned long long t0 = wall_clock64();
    for (unsigned u = blockIdx.x * blockDim.x + threadIdx.x; u < nu; u += gridDim.x * blockDim.x) {
        ik_wire_v4u v;
        // src is ordinary (coarse-grained) device memory written by the MoE on other CUs: a volatile load can be served
        // from this WGP's L0 forever (stale unit). Poll the seq word with an agent-scope atomic load (coherent at L2),
        // then an agent acquire (invalidates L0) before reading the whole unit.
        for (;;) {
            const unsigned sq = __hip_atomic_load((const unsigned *) (src + u) + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            if (sq == seq) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                v = *(const volatile ik_wire_v4u *) (src + u);
                if (v[3] == seq) break;
            }
            v[3] = sq;
            if (*(const volatile unsigned *) err != 0u) return;
            if (wall_clock64() - t0 > kTpWaitTicks) {
                if (atomicCAS(err, 0u, 5u) == 0u) {   // diagnostics: stuck unit, the seq it holds, the base, unit count
                    err[1] = seq; err[2] = u; err[3] = v[3]; err[4] = base[0]; err[5] = nu;
                    // units of this exchange already at seq / at the previous step's seq / other; first missing unit
                    unsigned n_cur = 0, n_prev = 0, n_oth = 0, first_miss = 0xffffffffu, last_ok = 0xffffffffu;
                    for (unsigned w = 0; w < nu; ++w) {
                        const unsigned q = __hip_atomic_load((const unsigned *) (src + w) + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        if (q == seq) { n_cur++; last_ok = w; }
                        else { if (first_miss == 0xffffffffu) first_miss = w; if (q == seq - 128u) n_prev++; else n_oth++; }
                    }
                    err[6] = n_cur; err[7] = n_prev; err[8] = n_oth; err[9] = first_miss; err[10] = last_ok;
                    // second census 0.5 s later: still arriving (the producer is late) or lost (it finished without them)
                    const unsigned long long t1 = wall_clock64();
                    while (wall_clock64() - t1 < kTpWaitTicks / 4) __builtin_amdgcn_s_sleep(127);
                    unsigned n_cur2 = 0, first2 = 0xffffffffu;
                    for (unsigned w = 0; w < nu; ++w) {
                        const unsigned q = __hip_atomic_load((const unsigned *) (src + w) + 3, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        if (q == seq) n_cur2++; else if (first2 == 0xffffffffu) first2 = w;
                    }
                    err[11] = n_cur2; err[12] = first2;
                }
                return;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        ((ik_wire_v4u *) dst)[u] = v;
    }
    __threadfence_system();
}

}  // namespace

// units of one exchange slot of rows x D (ml16_12): rows * D / 192 * 25
extern "C" size_t ikf_tp_xchg_units(int rows, int D) {
    return (rows < 1 || D < 192 || D % 192 != 0) ? 0 : (size_t) rows * (size_t) (D / 192) * 25u;
}

// wire of an exchange: 1 = ml8_4 for prefill chunks (T > 32) when IKF_TP2_PF=1 (IKF_TP_PFW=0: packed), else 0 = the packed
// 12-bit decode wire. Both cards call with the same T, so they always agree.
static int ikf_tp_pf_codec(int T) {
    static const bool on = [] {
        const char * a = getenv("IKF_TP2_PF"), * b = getenv("IKF_TP_PFW");
        return a && atoi(a) == 1 && !(b && atoi(b) == 0);
    }();
    // IKF_TP_DECW=1: ml8_4 wire for decode exchanges too (fewer link bytes; lossy, A/B only); =2: 8-bit e4m3 wire (codec 2) for
    // decode exchanges (T <= 32). Prefill (T > 32) ignores =2.
    static const int decw = [] { const char * v = getenv("IKF_TP_DECW"); return v ? atoi(v) : 0; }();
    if (T <= 32 && decw == 2) return 2;
    return (on && T > 32) || decw == 1 ? 1 : 0;
}
static int ikf_tp_xchg_impl(int role, const float * P, void * s_own, void * m_buf, const void * peer_s0, void * r0, float * dA,
                            float * dB, float * out, int T, int D, const unsigned * base, unsigned e, unsigned * err, int nblk,
                            unsigned long long * xph, hipStream_t st, const float * dn, int k, int codec = 0);
extern "C" int ikf_tp_xchg(int role, const float * P, void * s_own, void * m_buf, const void * peer_s0, void * r0, float * dA,
                           float * dB, float * out, int T, int D, const unsigned * base, unsigned e, unsigned * err, int nblk,
                           unsigned long long * xph, hipStream_t st) {
    return ikf_tp_xchg_impl(role, P, s_own, m_buf, peer_s0, r0, dA, dB, out, T, D, base, e, err, nblk, xph, st, nullptr, 0,
                            ikf_tp_pf_codec(T));
}
// the MoE exchange of a visit: when the MoE left its combine pending for P (rfp_moe_defer_next), the encode reads the slot
// outputs and sums them (no rw_combine_k launch); otherwise the plain exchange
extern "C" int ikf_tp_xchg_moe(int role, const float * P, void * s_own, void * m_buf, const void * peer_s0, void * r0, float * dA,
                               float * dB, float * out, int T, int D, const unsigned * base, unsigned e, unsigned * err, int nblk,
                               unsigned long long * xph, hipStream_t st) {
    static const bool xv1 = [] { const char * v = getenv("IKF_TP_XV"); return v && atoi(v) == 1; }();
    const float * dn = nullptr;
    int k = 0;
    const int codec = ikf_tp_pf_codec(T);
    if (!xv1 && P == out && rfp_moe_take_fold(P, D, &dn, &k)) {
        return ikf_tp_xchg_impl(role, P, s_own, m_buf, peer_s0, r0, dA, dB, out, T, D, base, e, err, nblk, xph, st, dn, k, codec);
    }
    return ikf_tp_xchg_impl(role, P, s_own, m_buf, peer_s0, r0, dA, dB, out, T, D, base, e, err, nblk, xph, st, nullptr, 0, codec);
}
// IKF_PAD_K=n0:n1 (test only): n empty kernels before every decode exchange of role 0 / role 1 (dispatch-cost probe)
__global__ void ikf_pad_empty_k(int x) { if (x == 12345 && threadIdx.x == 9999) asm volatile(""); }
static void ikf_pad_launch(int role, int T, hipStream_t st) {
    static const int np[2] = { [] { const char * v = getenv("IKF_PAD_K"); return v ? atoi(v) : 0; }(),
                               [] { const char * v = getenv("IKF_PAD_K"); const char * c = v ? strchr(v, ':') : nullptr; return c ? atoi(c + 1) : 0; }() };
    if (T > 32) return;
    for (int i = 0; i < np[role & 1]; ++i) hipLaunchKernelGGL(ikf_pad_empty_k, dim3(1), dim3(64), 0, st, i);
}
static int ikf_tp_xchg_impl(int role, const float * P, void * s_own, void * m_buf, const void * peer_s0, void * r0, float * dA,
                            float * dB, float * out, int T, int D, const unsigned * base, unsigned e, unsigned * err, int nblk,
                            unsigned long long * xph, hipStream_t st, const float * dn, int k, int codec) {
    ikf_pad_launch(role, T, st);
    if (!P || !s_own || !m_buf || !dA || !dB || !out || !base || !err || T < 1 || D < 192 || D % 192 != 0 || nblk < 1 ||
        nblk > 4096 || (role != 0 && role != 1) || (role == 1 && (!peer_s0 || !r0))) {
        return -1;
    }
    const int J = T * (D / 192);
    if ((25u * (unsigned) ((J + nblk - 1) / nblk)) > 256u * kTpMaxU) return -1;   // units per block within one poll round
    static const bool xv1 = [] { const char * e = getenv("IKF_TP_XV"); return e && atoi(e) == 1; }();
    static const bool pk = [] {   // packed wire: default on (IKF_TP_PK=0: the 25-unit v2 wire); streamed modes keep v2
        const char * a = getenv("IKF_TP_PK"), * b = getenv("IKF_TP_STREAM");
        return !(a && atoi(a) == 0) && !(b && atoi(b) != 0);
    }();
    if (pk && !xv1) {   // packed wire: 20 units per job
        if ((J + nblk - 1) / nblk > kTpMaxJobs) return -1;
        // IKF_TP_DFENCE=1: FB=true variants (one system fence per block / per pushing wave, see the kernels)
        static const bool dfence = [] { const char * v = getenv("IKF_TP_DFENCE"); return v && atoi(v) == 1; }();
        // kernel names are parenthesized: the template argument list has a comma (hipLaunchKernelGGL macro)
        if (role == 0) {
            if (codec == 2) {
                if (dfence)
                    hipLaunchKernelGGL((ikf_tp_xchg0_pk_kernel<2, true>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
                else
                    hipLaunchKernelGGL((ikf_tp_xchg0_pk_kernel<2, false>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
            } else if (codec == 1) {
                if (dfence)
                    hipLaunchKernelGGL((ikf_tp_xchg0_pk_kernel<1, true>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
                else
                    hipLaunchKernelGGL((ikf_tp_xchg0_pk_kernel<1, false>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
            } else {
                if (dfence)
                    hipLaunchKernelGGL((ikf_tp_xchg0_pk_kernel<0, true>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
                else
                    hipLaunchKernelGGL((ikf_tp_xchg0_pk_kernel<0, false>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
            }
        } else {
            static const int xord = [] { const char * v = getenv("IKF_TP_XORD"); const int x = v ? atoi(v) : 0; return x == 1 || x == 2 ? x : 0; }();
            if ((25u * (unsigned) ((J + nblk - 1) / nblk)) > 256u * kTpMaxU) return -1;
            if (codec == 2) {
                if (dfence)
                    hipLaunchKernelGGL((ikf_tp_xchg1_pk_kernel<2, true>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                       err, xph, dn, k, xord);
                else
                    hipLaunchKernelGGL((ikf_tp_xchg1_pk_kernel<2, false>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                       err, xph, dn, k, xord);
            } else if (codec == 1) {
                if (dfence)
                    hipLaunchKernelGGL((ikf_tp_xchg1_pk_kernel<1, true>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                       err, xph, dn, k, xord);
                else
                    hipLaunchKernelGGL((ikf_tp_xchg1_pk_kernel<1, false>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                       err, xph, dn, k, xord);
            } else {
                if (dfence)
                    hipLaunchKernelGGL((ikf_tp_xchg1_pk_kernel<0, true>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                       err, xph, dn, k, xord);
                else
                    hipLaunchKernelGGL((ikf_tp_xchg1_pk_kernel<0, false>), dim3((unsigned) nblk), dim3(256), 0, st, (float *) P, (ik_wire_unit *) s_own,
                                       (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                       err, xph, dn, k, xord);
            }
        }
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    if (!xv1) {
        if ((J + nblk - 1) / nblk > kTpMaxJobs) return -1;
        if (role == 0) {
            hipLaunchKernelGGL(ikf_tp_xchg0_v2_kernel, dim3((unsigned) nblk), dim3(256), 0, st, P, (ik_wire_unit *) s_own,
                               (const ik_wire_unit *) m_buf, out, T, D, base, e, err, xph, dn, k);
        } else {
            static const bool cm = [] { const char * v = getenv("IKF_TP_STREAM"); return v && atoi(v) == 3; }();
            if (cm) {
                if ((25u * (unsigned) ((J + nblk - 1) / nblk)) > 128u * kTpMaxU) return -1;   // poll half: 128 threads
                hipLaunchKernelGGL(ikf_tp_xchg1_cm_kernel, dim3((unsigned) nblk), dim3(256), 0, st, P, (ik_wire_unit *) s_own,
                                   (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                                   err, xph, dn, k);
            } else
            hipLaunchKernelGGL(ikf_tp_xchg1_v2_kernel, dim3((unsigned) nblk), dim3(256), 0, st, P, (ik_wire_unit *) s_own,
                               (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, out, T, D, base, e,
                               err, xph, dn, k);
        }
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    if (role == 0) {
        hipLaunchKernelGGL(ikf_tp_xchg0_kernel, dim3((unsigned) nblk), dim3(256), 0, st, P, (ik_wire_unit *) s_own,
                           (const ik_wire_unit *) m_buf, dA, dB, out, T, D, base, e, err, xph);
    } else {
        hipLaunchKernelGGL(ikf_tp_xchg1_kernel, dim3((unsigned) nblk), dim3(256), 0, st, P, (ik_wire_unit *) s_own,
                           (ik_wire_unit *) m_buf, (const ik_wire_unit *) peer_s0, (ik_wire_unit *) r0, dA, dB, out, T, D, base,
                           e, err, xph);
    }
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// IKF_TP=2: the step's exchange seq base, advanced on the device (graph-capturable): base[0] += inc. Both cards run it once
// per step, so their bases stay equal.
namespace {
__global__ void ikf_tp_seq_bump_kernel(unsigned * base, unsigned inc) {
    if (threadIdx.x == 0) base[0] += inc;
}
}  // namespace
// IKF_TP2_PP entry points (ml8_4 wire; T rows of one sub-chunk, units of job j at [8 j, 8 j + 8) of the slot pointers).
// enc: moe = 1 folds a pending MoE combine of P (as ikf_tp_xchg_moe); sys = 1 on device 0 (system-scope release).
// xs (optional, IKF_TP2_PP_STAMP): 8 wall-clock stamps of this sub-chunk exchange (block 0): 0/1 enc start / end, 2 dec start,
// 3 dec data present (after the poll), 4 dec end, 5 xfer start, 6 push done, 7 xfer end
// fdn / fk (optional): the MoE's per-slot outputs [T][fk][D] left uncombined (prefill fold): the encode sums the fk rows of
// each token itself (same order as ikf_moe_combine: 0 + slot 0 + slot 1 + ..., bit-identical), P is not read
extern "C" int ikf_tp_pp_enc(const float * P, void * S, int T, int D, const unsigned * base, const float * fdn, int fk, int moe,
                             int sys, unsigned long long * xs, unsigned salt, hipStream_t st) {
    if (!P || !S || !base || T < 1 || D < 192 || D % 192 != 0) return -1;
    const float * dn = fdn;
    int k = fdn ? fk : 0;
    if (!fdn && moe && !rfp_moe_take_fold(P, D, &dn, &k)) { dn = nullptr; k = 0; }
    const int J = T * (D / 192);
    static const bool encw = [] { const char * e = getenv("IKF_TP2_PP_ENCW"); return e && atoi(e) == 1; }();   // G66: slower (4620 vs 5090), off
    if (encw) {
        hipLaunchKernelGGL(ikf_tp_pp_encw_kernel, dim3((unsigned) ((J + kPpEncNJ - 1) / kPpEncNJ)), dim3(192 * kPpEncNJ), 0, st, P,
                           (ik_wire_unit *) S, J, D, base, dn, k, sys, xs, (long *) nullptr, salt);
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    // IKF_TP2_PP_ENCNT: threads per encode block (G95: 384 = one thread per (job, 32-value block) of the 64 jobs; was 256)
    static const int encnt = [] { const char * e = getenv("IKF_TP2_PP_ENCNT"); const int v = e ? atoi(e) : 384; return v == 256 ? 256 : 384; }();
    hipLaunchKernelGGL(ikf_tp_pp_enc_kernel, dim3((unsigned) ((J + kTpMaxJobs - 1) / kTpMaxJobs)), dim3(encnt), 0, st, P,
                       (ik_wire_unit *) S, J, D, base, dn, k, sys, xs, (long *) nullptr, salt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
extern "C" long * ikf_dma_valptr(int i);
// ikf_tp_pp_enc + the copy-signal release (ikf_dma_release) fused into the encode's last block (G92). rel_sig: pool index.
extern "C" int ikf_tp_pp_enc_rel(const float * P, void * S, int T, int D, const unsigned * base, const float * fdn, int fk, int moe,
                                 int sys, unsigned long long * xs, int rel_sig, unsigned salt, hipStream_t st) {
    if (!P || !S || !base || T < 1 || D < 192 || D % 192 != 0) return -1;
    long * rel = ikf_dma_valptr(rel_sig);
    if (!rel) return -1;
    const float * dn = fdn;
    int k = fdn ? fk : 0;
    if (!fdn && moe && !rfp_moe_take_fold(P, D, &dn, &k)) { dn = nullptr; k = 0; }
    const int J = T * (D / 192);
    static const bool encw = [] { const char * e = getenv("IKF_TP2_PP_ENCW"); return e && atoi(e) == 1; }();
    if (encw) {
        hipLaunchKernelGGL(ikf_tp_pp_encw_kernel, dim3((unsigned) ((J + kPpEncNJ - 1) / kPpEncNJ)), dim3(192 * kPpEncNJ), 0, st, P,
                           (ik_wire_unit *) S, J, D, base, dn, k, sys, xs, rel, salt);
        return hipGetLastError() == hipSuccess ? 0 : -1;
    }
    hipLaunchKernelGGL(ikf_tp_pp_enc_kernel, dim3((unsigned) ((J + kTpMaxJobs - 1) / kTpMaxJobs)), dim3(384), 0, st, P,
                       (ik_wire_unit *) S, J, D, base, dn, k, sys, xs, rel, salt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
extern "C" int ikf_tp_pp_xfer(const void * S1, void * M0, const void * S0, void * R0, int T, int D, const unsigned * base,
                              unsigned * err, int nblk, unsigned long long * xs, hipStream_t st) {
    if (!S1 || !M0 || !S0 || !R0 || !base || !err || T < 1 || D < 192 || D % 192 != 0 || nblk < 1 || nblk > 1024) return -1;
    const unsigned nu = (unsigned) (kML4U * T * (D / 192));
    hipLaunchKernelGGL(ikf_tp_pp_xfer_kernel, dim3((unsigned) nblk), dim3(256), 0, st, (const ik_wire_unit *) S1, (ik_wire_unit *) M0,
                       (const ik_wire_unit *) S0, (ik_wire_unit *) R0, nu, base, err, xs);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
// out = dec(A) + dec(B); poll = 1: wait for B's units (device 0: device 1's push), 2: for A's (device 1, copy-engine pull)
extern "C" int ikf_tp_pp_dec(const void * A, const void * B, float * out, int T, int D, const unsigned * base, unsigned * err, int poll,
                             unsigned long long * xs, unsigned salt, hipStream_t st) {
    if (!A || !B || !out || !base || !err || T < 1 || D < 192 || D % 192 != 0) return -1;
    const int J = T * (D / 192);
    hipLaunchKernelGGL(ikf_tp_pp_dec_kernel, dim3((unsigned) ((J + kTpMaxJobs - 1) / kTpMaxJobs)), dim3(256), 0, st,
                       (const ik_wire_unit *) A, (const ik_wire_unit *) B, out, J, base, err, poll, xs, salt);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int ikf_tp_seq_bump(unsigned * base, unsigned inc, hipStream_t st) {
    if (!base) return -1;
    hipLaunchKernelGGL(ikf_tp_seq_bump_kernel, dim3(1), dim3(32), 0, st, base, inc);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int ikf_tp_recv(int role, const void * own, const void * peer, void * r0, float * out, int T, int D, const unsigned * base,
                           unsigned e, unsigned * err, int nblk, unsigned long long * xph, hipStream_t st) {
    if (!own || !peer || !out || !base || !err || T < 1 || D < 192 || D % 192 != 0 || nblk < 1 || nblk > 4096 ||
        (role != 0 && role != 1) || (role == 1 && !r0)) {
        return -1;
    }
    const int J = T * (D / 192);
    if ((25u * (unsigned) ((J + nblk - 1) / nblk)) > 256u * kTpMaxU) return -1;
    hipLaunchKernelGGL(ikf_tp_recv_kernel, dim3((unsigned) nblk), dim3(256), 0, st, role, (const ik_wire_unit *) own,
                       (const ik_wire_unit *) peer, (ik_wire_unit *) r0, out, T, D, base, e, err, xph);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int ikf_tp_push_agent(const void * src, void * dst, unsigned nu, const unsigned * base, unsigned e, unsigned * err, int nblk,
                                 hipStream_t st) {
    if (!src || !dst || !base || !err || nu == 0 || nblk < 1 || nblk > 4096) return -1;
    hipLaunchKernelGGL(ikf_tp_push_agent_kernel, dim3((unsigned) nblk), dim3(256), 0, st, (const ik_wire_unit *) src, (ik_wire_unit *) dst,
                       nu, base, e, err);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// ---- IKF_TP_XPH clock alignment (diagnostics) ----
// device 0 (src): writes its wall clock into w[0] (fine-grained device-0 memory) until w[1] == gen (set by the probe) or
// ~5 ms. Device 1 (probe): after it has seen w[0] change, n samples of (t1 = own clock, v = w[0], t2 = own clock);
// out[0] = min (t2 - v) (dev1 - dev0 offset upper bound: v <= dev0 time at the read), out[1] = min (t2 - t1) (read round
// trip), out[2] = samples taken. Then w[1] = gen. Bounded waits on both sides.
namespace {
__global__ void ikf_tp_clk_src_kernel(unsigned long long * w, unsigned long long gen) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = wall_clock64();
    for (;;) {
        const unsigned long long t = wall_clock64();
        __hip_atomic_store(&w[0], t, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (__hip_atomic_load(&w[1], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == gen || t - t0 > 500000ull) break;
    }
}
__global__ void ikf_tp_clk_probe_kernel(unsigned long long * w, unsigned long long gen, int n, long long * out) {
    if (threadIdx.x != 0) return;
    const unsigned long long t0 = wall_clock64();
    unsigned long long v0 = __hip_atomic_load(&w[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    int changes = 0;
    while (changes < 2 && wall_clock64() - t0 < 500000ull) {
        const unsigned long long v = __hip_atomic_load(&w[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        if (v != v0) { changes++; v0 = v; }
    }
    long long best = 0x7fffffffffffffffll, rt = 0x7fffffffffffffffll;
    int got = 0;
    if (changes >= 2) {
        for (int i = 0; i < n; ++i) {
            const unsigned long long t1 = wall_clock64();
            const unsigned long long v = __hip_atomic_load(&w[0], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            __asm__ volatile("" :: "v"((unsigned) v), "v"((unsigned) (v >> 32)) : "memory");   // t2 after the load returns
            const unsigned long long t2 = wall_clock64();
            const long long e = (long long) (t2 - v), r = (long long) (t2 - t1);
            if (e < best) best = e;
            if (r < rt) rt = r;
            got++;
        }
    }
    out[0] = best; out[1] = rt; out[2] = got;
    __hip_atomic_store(&w[1], gen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
}  // namespace
extern "C" int ikf_tp_clk_src(void * w, unsigned long long gen, hipStream_t st) {
    hipLaunchKernelGGL(ikf_tp_clk_src_kernel, dim3(1), dim3(32), 0, st, (unsigned long long *) w, gen);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}
extern "C" int ikf_tp_clk_probe(void * w, unsigned long long gen, int n, long long * out, hipStream_t st) {
    hipLaunchKernelGGL(ikf_tp_clk_probe_kernel, dim3(1), dim3(32), 0, st, (unsigned long long *) w, gen, n, out);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

// KV spill handshake (one thread, plain launches: graph capturable). signal: *flag = *base + ofs after a system fence.
// wait: spin until (int) (*flag - (*base + ofs)) >= 0; spin limit -> *err = 1 (if err) and return; err set -> return.
__global__ void ikf_spill_signal_kernel(unsigned * flag, const unsigned * base, unsigned ofs) {
    __threadfence_system();
    *(volatile unsigned *) flag = *(const volatile unsigned *) base + ofs;
    __threadfence_system();
}

__global__ void ikf_spill_wait_kernel(const unsigned * flag, const unsigned * base, unsigned ofs, unsigned * err) {
    if (err && *(const volatile unsigned *) err != 0u) {
        return;
    }
    // wall-clock bound (100 MHz): 30 s. Deep-context attention on the other card can legitimately take seconds.
    const unsigned long long t0 = (unsigned long long) wall_clock64();
    while ((int) (*(const volatile unsigned *) flag - (*(const volatile unsigned *) base + ofs)) < 0) {
        if ((unsigned long long) wall_clock64() - t0 > 3000000000ull) {
            if (err) {
                *(volatile unsigned *) err = 1u;
            }
            return;
        }
        __builtin_amdgcn_s_sleep(1);
    }
    __threadfence_system();
}

extern "C" int ikf_spill_signal(unsigned * flag, const unsigned * base, unsigned ofs, hipStream_t st) {
    if (!flag || !base) {
        return -1;
    }
    hipLaunchKernelGGL(ikf_spill_signal_kernel, dim3(1), dim3(1), 0, st, flag, base, ofs);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

extern "C" int ikf_spill_wait(const unsigned * flag, const unsigned * base, unsigned ofs, unsigned * err, hipStream_t st) {
    if (!flag || !base) {
        return -1;
    }
    hipLaunchKernelGGL(ikf_spill_wait_kernel, dim3(1), dim3(1), 0, st, flag, base, ofs, err);
    return hipGetLastError() == hipSuccess ? 0 : -1;
}

IKF_KST_SETTER(ikf_kst_set_xdev)
