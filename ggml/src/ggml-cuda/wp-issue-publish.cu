#include "wp-wts.cuh"
#include "wp-issue-publish.cuh"

#if defined(GGML_USE_HIP)

// Copies nbytes from src to dst, this thread's share of a grid-stride loop. When both pointers are 16-byte aligned
// the bulk goes through uint4 loads/stores with a scalar tail; otherwise it falls back to a byte copy.
static __device__ __forceinline__ void wp_copy_bytes(const uint8_t * __restrict__ src, uint8_t * __restrict__ dst,
                                                     int64_t nbytes, int64_t tid, int64_t stride) {
    if ((((uintptr_t) src | (uintptr_t) dst) & 15) == 0) {
        const int64_t nvec = nbytes / 16;
        const uint4 * s4 = reinterpret_cast<const uint4 *>(src);
        uint4 *       d4 = reinterpret_cast<uint4 *>(dst);
        for (int64_t i = tid; i < nvec; i += stride) {
            d4[i] = s4[i];
        }
        for (int64_t i = nvec * 16 + tid; i < nbytes; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = tid; i < nbytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

// Copy phase: grid-stride over the packed bytes, ids and weights (vectorized where aligned). Writes to host-mapped
// memory are posted PCIe writes; the signal kernel fences them before it publishes the epoch.
static __global__ void k_wp_publish_copy(
        const uint8_t * __restrict__ packed, int64_t packed_bytes, uint8_t * __restrict__ ring_packed,
        const int32_t * __restrict__ ids, int64_t ids_count, int32_t * __restrict__ ring_ids,
        const float * __restrict__ wts, int64_t wts_count, float * __restrict__ ring_wts,
        float * __restrict__ dst, int64_t dst_n) {
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    wp_copy_bytes(packed, ring_packed, packed_bytes, tid, stride);
    wp_copy_bytes(reinterpret_cast<const uint8_t *>(ids), reinterpret_cast<uint8_t *>(ring_ids), ids_count * 4,
                  tid, stride);
    wp_copy_bytes(reinterpret_cast<const uint8_t *>(wts), reinterpret_cast<uint8_t *>(ring_wts), wts_count * 4,
                  tid, stride);
    // dst is zeroed at element 0 only, not the whole tensor: the only reader of this op's output is a one-element
    // view used as an ordering edge, so no other element is ever read.
    if (tid == 0 && dst_n > 0) {
        dst[0] = 0.0f;
    }
}

// Signal phase: one thread. If tag != 0 the header (tag, n_tokens) is release-stored first. The fence orders every
// copy above before the epoch is visible; ctrl->expect is published before ready so a consumer that sees
// ready == e also sees expect == e (and, when tagged, the header).
static __global__ void k_wp_publish_signal(uint64_t * dev_seq, uint64_t * ready, ggml_wait_ctrl * ctrl,
                                           uint64_t tag, uint64_t n_tokens,
                                           wp_wts_rec * wts_ring, uint32_t * wts_ctr, uint32_t wts_dev) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    if (tag != 0) {
        __hip_atomic_store(&ctrl->pad[3], tag,      __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&ctrl->pad[4], n_tokens, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __threadfence_system();
    const uint64_t epoch = *dev_seq + 1;
    *dev_seq = epoch;
    __hip_atomic_store(&ctrl->expect, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __threadfence_system();
    __hip_atomic_store(ready, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    if (wts_ring != nullptr) {   // WP_WAIT_TS_FILE: when the expert result was published (this device's clock)
        const uint64_t t = wall_clock64();
        wp_wts_stamp(wts_ring, wts_ctr, wts_dev | (WP_WTS_PUBLISH << 8), t, t);
    }
}

void wp_issue_publish_launch(cudaStream_t stream,
                             const uint8_t * packed, int64_t packed_bytes,
                             const int32_t * ids, int64_t ids_count,
                             const float * wts, int64_t wts_count,
                             uint8_t * ring_packed, int32_t * ring_ids, float * ring_wts,
                             float * dst, int64_t dst_n,
                             uint64_t * dev_seq, uint64_t * ready, ggml_wait_ctrl * ctrl,
                             uint64_t tag, int64_t n_tokens) {
    // Size the grid from the vectorized work: 16-byte units for the packed bytes, and 4 int32/float elements per
    // 16-byte unit for ids/wts. Capped at 1024 blocks; the grid-stride loops cover any remainder.
    const int64_t units_packed = (packed_bytes + 15) / 16;
    const int64_t units_ids    = (ids_count + 3) / 4;
    const int64_t units_wts    = (wts_count + 3) / 4;
    const int64_t n_units      = std::max(std::max(units_packed, units_ids), std::max(units_wts, (int64_t) 1));
    const int block = 256;
    const int grid  = (int) std::max<int64_t>(std::min<int64_t>((n_units + block - 1) / block, 1024), 1);
    k_wp_publish_copy<<<grid, block, 0, stream>>>(
        packed, packed_bytes, ring_packed, ids, ids_count, ring_ids, wts, wts_count, ring_wts, dst, dst_n);
    int wdev = 0; (void) hipGetDevice(&wdev);
    wp_wts_rec * wring = nullptr; uint32_t * wctr = nullptr; wp_wts_dev(wdev, &wring, &wctr);
    k_wp_publish_signal<<<1, 1, 0, stream>>>(dev_seq, ready, ctrl, tag, (uint64_t) n_tokens, wring, wctr, (uint32_t) wdev);
}

void ggml_cuda_op_wp_issue_publish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * packed = dst->src[0];
    const ggml_tensor * ids    = dst->src[1];
    const ggml_tensor * wts    = dst->src[2];
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && ids->type == GGML_TYPE_I32 && wts->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_is_contiguous(packed) && ggml_is_contiguous(ids) && ggml_is_contiguous(wts));

    static_assert(sizeof(uint64_t) <= sizeof(void *), "wp_issue_publish tag is stored in a pointer-sized slot");

    uint8_t *        ring_packed = nullptr;
    int32_t *        ring_ids    = nullptr;
    float *          ring_wts    = nullptr;
    uint64_t *       dev_seq     = nullptr;
    uint64_t *       ready       = nullptr;
    ggml_wait_ctrl * ctrl        = nullptr;
    uint64_t         tag         = 0;
    const char * p = (const char *) dst->op_params;
    memcpy(&ring_packed, p + 0 * sizeof(void *), sizeof(void *));
    memcpy(&ring_ids,    p + 1 * sizeof(void *), sizeof(void *));
    memcpy(&ring_wts,    p + 2 * sizeof(void *), sizeof(void *));
    memcpy(&dev_seq,     p + 3 * sizeof(void *), sizeof(void *));
    memcpy(&ready,       p + 4 * sizeof(void *), sizeof(void *));
    memcpy(&ctrl,        p + 5 * sizeof(void *), sizeof(void *));
    memcpy(&tag,         p + 6 * sizeof(void *), sizeof(uint64_t));
    GGML_ASSERT(ring_packed && ring_ids && ring_wts && dev_seq && ready && ctrl);

    wp_issue_publish_launch(ctx.stream(),
        (const uint8_t *) packed->data, ggml_nbytes(packed),
        (const int32_t *) ids->data, ggml_nelements(ids),
        (const float *) wts->data, ggml_nelements(wts),
        ring_packed, ring_ids, ring_wts,
        (float *) dst->data, ggml_nelements(dst),
        dev_seq, ready, ctrl,
        tag, packed->ne[1]);
}

#else  // !GGML_USE_HIP

void ggml_cuda_op_wp_issue_publish(ggml_backend_cuda_context &, ggml_tensor *) {
    GGML_ABORT("GGML_OP_WP_ISSUE_PUBLISH is HIP-only");
}

void wp_issue_publish_launch(cudaStream_t,
                             const uint8_t *, int64_t,
                             const int32_t *, int64_t,
                             const float *, int64_t,
                             uint8_t *, int32_t *, float *,
                             float *, int64_t,
                             uint64_t *, uint64_t *, ggml_wait_ctrl *,
                             uint64_t, int64_t) {
    GGML_ABORT("wp_issue_publish_launch is HIP-only");
}

#endif
