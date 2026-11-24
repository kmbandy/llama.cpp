// ik-prefetch.cu -- expert prefetch for the Inkling-2 fast path (env IKF_PREFETCH=N, see llama-inkling-fast.cpp).
//
// ikf_expert_prefetch reads every byte of the experts selected by the predicted routing of the next visit (gate/up
// blob, then down blob, of each distinct expert of the batch) with ordinary cached 16-byte loads, so the lines are
// pulled into L2 / the Infinity Cache while the current visit's MoE runs on another stream. The loads are summed
// into a register and stored to a dummy word under a condition the compiler cannot prove false, so they stay.
//
// Expert blobs: expert e of a tensor lives at base + e * stride, with stride = the tensor's nb[2] (the same stride the
// router uses for gu_ptr / dn_ptr), so one path serves the NVFP4 radiance blobs and the ML8 expert tensors.
//
// ikf_event_* wrap hipEvent_t and are used to fork / join the prefetch stream around the main stream (captured into
// the same graph when the step is graph-replayed). Per visit v: the main stream records a fork event after the MoE of
// v, the side stream waits on it and prefetches the predicted experts of v+1 and records a done event, and the main
// stream waits on the done event right before the MoE of v+1.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define IKP_NT      256      // threads per block
#define IKP_MAXE    256      // experts; router E <= 256
#define IKP_SINK    4096     // dummy store words (power of two)
#define IKP_NONE    0x7fffffff


// ids: [T][stride], the first N entries of each token in score order (best first). Every block recomputes the same
// ranking of the distinct experts (first occurrence by (rank j, then token t)) from the small id list, so there is no
// inter-block dependency. The first M = min(distinct, max_e) experts form one flat index space of 16-byte vectors:
// expert rank r owns vectors [r * per, (r+1) * per) = its gate/up blob (nv_gu vectors) then its down blob (nv_dn).
// The flat space is cut into IKP_CHUNK-vector chunks; block b takes chunks b, b + gridDim, ... Within a chunk each
// thread issues IKP_UNROLL independent 16-byte loads per step (several in flight), then folds them into a register.
#define IKP_CHUNK   4096     // 16-byte vectors per chunk (64 KB)
#define IKP_UNROLL  4        // loads in flight per thread

__device__ __forceinline__ uint4 ikp_vec(int gi, int per, int nv_gu, const int * list,
                                         const uint8_t * __restrict__ gu, int64_t gu_stride,
                                         const uint8_t * __restrict__ dn, int64_t dn_stride) {
    const int r = gi / per;
    const int o = gi - r * per;
    const int e = list[r];
    const uint8_t * p = o < nv_gu ? gu + (int64_t) e * gu_stride + (int64_t) o * 16
                                  : dn + (int64_t) e * dn_stride + (int64_t) (o - nv_gu) * 16;
    return *reinterpret_cast<const uint4 *>(p);
}

__global__ void __launch_bounds__(IKP_NT)
ikp_prefetch_k(const int32_t * __restrict__ ids, int T, int stride, int N, int n_expert, int max_e,
               const uint8_t * __restrict__ gu, int64_t gu_stride, int64_t gu_bytes,
               const uint8_t * __restrict__ dn, int64_t dn_stride, int64_t dn_bytes, unsigned * __restrict__ sink) {
    __shared__ int best[IKP_MAXE];   // min key (j * T + t) of each expert
    __shared__ int list[IKP_MAXE];   // experts by rank
    __shared__ int total;
    for (int e = threadIdx.x; e < IKP_MAXE; e += IKP_NT) best[e] = IKP_NONE;
    if (threadIdx.x == 0) total = 0;
    __syncthreads();

    const int n_ids = T * N;
    for (int i = threadIdx.x; i < n_ids; i += IKP_NT) {
        const int j = i % N, t = i / N;
        const int e = ids[t * stride + j];
        if (e >= 0 && e < n_expert) atomicMin(&best[e], j * T + t);
    }
    __syncthreads();

    // keys are unique per expert, so the rank is the number of experts with a smaller key
    for (int e = threadIdx.x; e < n_expert; e += IKP_NT) {
        const int be = best[e];
        if (be == IKP_NONE) continue;
        int r = 0;
        for (int e2 = 0; e2 < n_expert; ++e2) r += best[e2] < be;
        list[r] = e;
        atomicAdd(&total, 1);
    }
    __syncthreads();

    // block-uniform from here on
    const int M = min(total, max_e);
    const int nv_gu = (int) (gu_bytes / 16), nv_dn = (int) (dn_bytes / 16);
    const int per = nv_gu + nv_dn;
    const int total_vec = M * per;
    const int nchunks = (total_vec + IKP_CHUNK - 1) / IKP_CHUNK;

    unsigned acc = 0u;
    for (int c = blockIdx.x; c < nchunks; c += gridDim.x) {
        const int c0 = c * IKP_CHUNK;
        const int c1 = min(c0 + IKP_CHUNK, total_vec);
        for (int g = c0 + threadIdx.x; g < c1; g += IKP_NT * IKP_UNROLL) {
            uint4 v[IKP_UNROLL];
#pragma unroll
            for (int u = 0; u < IKP_UNROLL; ++u) {
                const int gi = g + u * IKP_NT;
                v[u] = make_uint4(0u, 0u, 0u, 0u);
                if (gi < c1) v[u] = ikp_vec(gi, per, nv_gu, list, gu, gu_stride, dn, dn_stride);
            }
#pragma unroll
            for (int u = 0; u < IKP_UNROLL; ++u) acc += v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
    }
    // never true for real data; keeps the loads above alive (the condition is data dependent, so not provably false)
    if (acc == 0x9E3779B9u) sink[(blockIdx.x * IKP_NT + threadIdx.x) & (IKP_SINK - 1)] = acc;
}

extern "C" bool ikf_expert_prefetch(const int32_t * ids, int T, int stride, int N, int n_expert, int max_e,
                                    const uint8_t * gu, int64_t gu_stride, int64_t gu_bytes,
                                    const uint8_t * dn, int64_t dn_stride, int64_t dn_bytes,
                                    unsigned * sink, int n_blocks, void * stream) {
    if (T <= 0 || N <= 0 || N > stride || n_expert <= 0 || n_expert > IKP_MAXE || max_e <= 0 || n_blocks <= 0 ||
        n_blocks > 256) {
        return false;
    }
    if (gu_bytes <= 0 || dn_bytes <= 0 || gu_bytes % 16 != 0 || dn_bytes % 16 != 0) return false;
    ikp_prefetch_k<<<n_blocks, IKP_NT, 0, (hipStream_t) stream>>>(ids, T, stride, N, n_expert, max_e, gu, gu_stride,
                                                                  gu_bytes, dn, dn_stride, dn_bytes, sink);
    return hipGetLastError() == hipSuccess;
}

extern "C" void * ikf_event_new(void) {
    hipEvent_t e = nullptr;
    return hipEventCreateWithFlags(&e, hipEventDisableTiming) == hipSuccess ? (void *) e : nullptr;
}

extern "C" void ikf_event_free(void * ev) {
    if (ev) (void) hipEventDestroy((hipEvent_t) ev);
}

// records ev at the current tail of stream (captured as a dependency when stream is being captured)
extern "C" bool ikf_event_record(void * ev, void * stream) {
    return hipEventRecord((hipEvent_t) ev, (hipStream_t) stream) == hipSuccess;
}

// stream waits for the work recorded in ev before its next operation (captured as a join edge)
extern "C" bool ikf_event_wait(void * ev, void * stream) {
    return hipStreamWaitEvent((hipStream_t) stream, (hipEvent_t) ev, 0) == hipSuccess;
}
