// FLASH_ATTN_EXT in per-query selection mode (ggml_flash_attn_ext_sel): qwen4exp QSA sparse attention on an
// ml8_4_kv (TURBO4_FP8_BS256) cache, served by the vendored R4D decode kernel at gqa 12, page 1
// (r4d/r4d_attn_paged_h256_gqa12_bs1.hip). Radiance's design (docs/QSA.md, "Per-query selection"): every
// query is one row of q_len 1 whose block table is its own selected cells.
//
// Everything here is glue around that kernel: f32 Q -> bf16 rows, the selection compacted into a block table
// plus a per-row length, and the bf16 output widened back to f32. No attention math lives in this file.
#include "fattn-r4d-sel.cuh"

#ifdef GGML_HIP_R4D
#include "r4d/ggml-r4d.h"

#include <cstdlib>

// q: f32 [D, n_batch, n_head, ne3] (any strides) -> bf16 [(s*n_batch + t), head, D] packed, which is also the
// flat element order of the f32 dst [D, n_head, n_batch, ne3].
static __global__ void r4d_sel_q_to_bf16(const char * __restrict__ q, nv_bfloat16 * __restrict__ out,
        const int D, const int n_head, const int n_batch,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    const int r = blockIdx.x;           // s*n_batch + t
    const int h = blockIdx.y;
    const int s = r / n_batch, t = r - s*n_batch;
    const float * src = (const float *) (q + t*nb1 + h*nb2 + s*nb3);
    nv_bfloat16 * dst = out + ((size_t) r*n_head + h)*D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = __float2bfloat16(src[d]);
    }
}

// One wave per row: the live cells of the row, in order, offset into the row's stream, and their count.
static __global__ void r4d_sel_compact(const int32_t * __restrict__ sel, int32_t * __restrict__ table,
        int32_t * __restrict__ seqused, const int n_sel, const int n_rows, const int rows_per_stream,
        const int n_kv, const int stream_cells) {
    const int lane = threadIdx.x % 32;
    const int row  = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= n_rows) {
        return;
    }
    const int32_t * in  = sel   + (size_t) row*n_sel;
    int32_t       * out = table + (size_t) row*n_sel;
    const int base = (row / rows_per_stream)*stream_cells;
    int cnt = 0;
    for (int j0 = 0; j0 < n_sel; j0 += 32) {
        const int  j    = j0 + lane;
        const int  c    = j < n_sel ? in[j] : -1;
        const bool live = c >= 0 && c < n_kv;
        const uint32_t m = (uint32_t) __ballot(live);
        if (live) {
            out[cnt + __popc(m & ((1u << lane) - 1u))] = base + c;
        }
        cnt += __popc(m);
    }
    if (lane == 0) {
        seqused[row] = cnt;
    }
}

static __global__ void r4d_sel_out_to_f32(const nv_bfloat16 * __restrict__ src, float * __restrict__ dst, const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __bfloat162float(src[i]);
    }
}

bool ggml_cuda_flash_attn_ext_sel_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * Q   = dst->src[0];
    const ggml_tensor * K   = dst->src[1];
    const ggml_tensor * V   = dst->src[2];
    const ggml_tensor * sel = dst->src[5];
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) || dst->src[3] != nullptr || dst->src[4] != nullptr || sel == nullptr) {
        return false;
    }
    float max_bias, softcap;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    return Q->type == GGML_TYPE_F32 && Q->nb[0] == sizeof(float) &&
        K->type == GGML_TYPE_TURBO4_FP8_BS256 && V->type == GGML_TYPE_TURBO4_FP8_BS256 &&
        Q->ne[0] == 256 && K->ne[0] == 256 && V->ne[0] == 256 && Q->ne[2] == 12*K->ne[2] &&
        K->nb[1] == V->nb[1] && K->nb[2] == V->nb[2] && K->nb[3] == V->nb[3] && K->nb[3] % K->nb[1] == 0 &&
        max_bias == 0.0f && softcap == 0.0f && ggml_is_contiguous(dst);
}

void ggml_cuda_flash_attn_ext_sel(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q   = dst->src[0];
    const ggml_tensor * K   = dst->src[1];
    const ggml_tensor * V   = dst->src[2];
    const ggml_tensor * sel = dst->src[5];
    GGML_ASSERT(ggml_cuda_flash_attn_ext_sel_supported(ctx.device, dst));

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    const int D       = (int) Q->ne[0];
    const int n_batch = (int) Q->ne[1];
    const int n_head  = (int) Q->ne[2];
    const int n_rows  = (int) (Q->ne[1]*Q->ne[3]);
    const int n_sel   = (int) sel->ne[0];
    GGML_ASSERT(sel->ne[1] == n_rows);

    float scale;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const uint8_t * lut_K = nullptr;
    const uint8_t * lut_V = nullptr;
    memcpy(&lut_K, (const char *) dst->op_params + 32, sizeof(lut_K));
    memcpy(&lut_V, (const char *) dst->op_params + 40, sizeof(lut_V));
    GGML_ASSERT(lut_K != nullptr && lut_V != nullptr && "ml8_4_kv: centroid LUT pointers missing in flash-attn op_params");

    const size_t n_elem = (size_t) n_rows*n_head*D;
    ggml_cuda_pool_alloc<nv_bfloat16> q_bf(pool, n_elem);
    ggml_cuda_pool_alloc<nv_bfloat16> o_bf(pool, n_elem);
    ggml_cuda_pool_alloc<int32_t>     table(pool, (size_t) n_rows*n_sel);
    ggml_cuda_pool_alloc<int32_t>     seqused(pool, (size_t) n_rows);

    r4d_sel_q_to_bf16<<<dim3((unsigned) n_rows, (unsigned) n_head), 256, 0, stream>>>(
        (const char *) Q->data, q_bf.get(), D, n_head, n_batch, Q->nb[1], Q->nb[2], Q->nb[3]);
    CUDA_CHECK(cudaGetLastError());

    constexpr int rows_per_block = 8;
    r4d_sel_compact<<<(n_rows + rows_per_block - 1)/rows_per_block, 32*rows_per_block, 0, stream>>>(
        (const int32_t *) sel->data, table.get(), seqused.get(), n_sel, n_rows, n_batch,
        (int) K->ne[1], (int) (K->nb[3]/K->nb[1]));
    CUDA_CHECK(cudaGetLastError());

    // split-KV segments per row; a prefill tile already fills the device with rows, so one segment by default
    static const int splits = [] {
        const char * e = getenv("LLAMA_QSA_R4D_SPLITS");
        const int v = e != nullptr && e[0] != '\0' ? atoi(e) : 1;
        return v > 0 ? v : 1;
    }();

    R4DArgs a{};
    a.q              = q_bf.get();
    a.kv             = K->data;
    a.v_cache        = V->data;
    a.k_lut          = lut_K;
    a.v_lut          = lut_V;
    a.block_table    = table.get();
    a.seqused_k      = seqused.get();
    a.out            = o_bf.get();
    a.num_seqs       = n_rows;
    a.q_len          = 1;
    a.q_heads        = n_head;
    a.kv_heads       = (int) K->ne[2];
    a.head_dim       = D;
    a.block_size     = 1;
    a.max_blocks     = n_sel;
    // page 1: a block is a cell, so the block and slot strides are both the cell stride (bytes, KVP 2)
    a.kv_block_stride = (long) K->nb[1];
    a.kv_slot_stride  = (long) K->nb[1];
    a.kv_head_stride  = (long) K->nb[2];
    a.scale          = scale;
    a.splits         = splits;
    a.max_ctx        = n_sel;

    const long scratch_bytes = r4d_attn_decode_h256_gqa12_bs1_scratch_bytes(&a);
    ggml_cuda_pool_alloc<uint8_t> scratch(pool, (size_t) scratch_bytes);
    a.scratch = scratch.get();

    const int rc = r4d_attn_decode_h256_gqa12_bs1_turbo4kv(&a, stream);
    if (rc != 0) {
        GGML_ABORT("r4d_attn_decode_h256_gqa12_bs1_turbo4kv rejected the launch (rc=%d, rows=%d, n_sel=%d)", rc, n_rows, n_sel);
    }

    r4d_sel_out_to_f32<<<(unsigned) ((n_elem + 255)/256), 256, 0, stream>>>(o_bf.get(), (float *) dst->data, (int64_t) n_elem);
    CUDA_CHECK(cudaGetLastError());
}

#else // GGML_HIP_R4D

bool ggml_cuda_flash_attn_ext_sel_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

void ggml_cuda_flash_attn_ext_sel(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("per-query selection flash attention needs the R4D kernels (GGML_HIP_R4D)");
}

#endif // GGML_HIP_R4D
