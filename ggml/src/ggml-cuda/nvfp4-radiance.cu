// nvfp4-radiance.cu -- NVFP4 MUL_MAT_ID on rdna4 radiance packed weights (gfx1201 only).
//
// The weight bytes are the radiance layout (nvfp4_radiance_layout.h, contract C1), not block_nvfp4, so this
// file is the only path that may read a flagged tensor. MUL_MAT is not supported (MUL_MAT_ID only).
// The host entry rdna4_gemm_nvfp4_radiance_moe runs align -> quant_a (hi/lo) -> decode on ctx.stream(), with no
// host sync. Its per-expert scale2 is folded into the blob (G region), so the graph must not multiply by it.

#include "nvfp4-radiance.cuh"
#include "ggml-cuda.h"
#include "ggml-backend-impl.h"
#include "mmq.cuh"

#include <climits>
#include <cstdint>
#include <cstdlib>

#include "aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_layout.h"

#if __has_include("aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance.h")
#include "aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance.h"
#define NVFP4_RADIANCE_AVAILABLE 1
#else
#define NVFP4_RADIANCE_AVAILABLE 0
static inline bool rdna4_nvfp4_radiance_repack(const void *, int, int, float, void *, cudaStream_t) { return false; }
static inline size_t rdna4_nvfp4_radiance_moe_ws_bytes(int, int, int, int, int, int) { return 0; }
static inline bool rdna4_gemm_nvfp4_radiance_moe(const float *, int64_t, int64_t, bool, const int *, int, int, int,
                                                 const void *, int64_t, const float *, float *, int, int, void *,
                                                 size_t, cudaStream_t) {
    return false;
}
#endif

// Mirrors pick_mt() in gemm_nvfp4_radiance_moe.hip (env RDNA4_NVFP4_RADIANCE_MT_MAX1, default 255).
// The entry takes the ws size for this MT, so the two must agree.
static int nvfp4_radiance_pick_mt(int64_t n_tok) {
    static const int mt_max1 = [] {
        const char * e = std::getenv("RDNA4_NVFP4_RADIANCE_MT_MAX1");
        const int v = e ? std::atoi(e) : 0;
        return v >= 1 ? v : 255;
    }();
    return n_tok <= mt_max1 ? 1 : 4;
}

// Activation pitch rule of rdna4_gemm_nvfp4_radiance_moe (act_ld in gemm_nvfp4_radiance_moe.hip).
// The entry has no gather buffer, so only uniform strides are accepted. Returns false for the rest.
static bool nvfp4_radiance_act_strides_ok(bool bcast, int64_t n_tok, int64_t n_used, int64_t K, int64_t nb1,
                                          int64_t nb2) {
    const int64_t M = bcast ? n_tok : n_tok * n_used;
    if (M == 1) {
        return true;
    }
    int64_t ld = 0;
    if (bcast || n_used == 1) {
        if (nb2 <= 0 || nb2 % (int64_t) sizeof(float) != 0) {
            return false;
        }
        ld = nb2 / (int64_t) sizeof(float);
    } else if (n_tok == 1) {
        if (nb1 <= 0 || nb1 % (int64_t) sizeof(float) != 0) {
            return false;
        }
        ld = nb1 / (int64_t) sizeof(float);
    } else {
        if (nb1 <= 0 || nb1 % (int64_t) sizeof(float) != 0 || nb2 != n_used * nb1) {
            return false;
        }
        ld = nb1 / (int64_t) sizeof(float);
    }
    return ld >= K;
}

bool ggml_cuda_nvfp4_radiance_available(int cc) {
#if NVFP4_RADIANCE_AVAILABLE
    return ggml_cuda_mxfp4_radiance_available(cc);
#else
    GGML_UNUSED(cc);
    return false;
#endif
}

bool ggml_cuda_nvfp4_radiance_supports_op(const ggml_tensor * op, int cc) {
    if (!ggml_cuda_nvfp4_radiance_available(cc) || op->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * a   = op->src[0];
    const ggml_tensor * b   = op->src[1];
    const ggml_tensor * ids = op->src[2];
    if (a->type != GGML_TYPE_NVFP4 || !(a->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE)) {
        return false;
    }
    if (b->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || a->ne[3] != 1) {
        return false;
    }

    const int64_t K     = a->ne[0];
    const int64_t N     = a->ne[1];
    const int64_t n_as  = a->ne[2];
    if (N > INT_MAX || K > INT_MAX || !nvfp4r_shape_ok((int) N, (int) K)) {
        return false;
    }
    // C3: expert e blob at data + e * nb[2]; the blob must fit the per-expert stride.
    if ((int64_t) a->nb[2] < (int64_t) nvfp4r_packed_bytes((int) N, (int) K, nvfp4r_gs_env()) || n_as < 1 || n_as > 1024) {
        return false;
    }

    if (b->nb[0] != sizeof(float) || b->ne[0] != K) {
        return false;
    }
    // ids rows may be strided (the graph's top-k is a view of the [n_expert, n_tok] argsort): the dispatch
    // compacts them into a contiguous [n_tok][n_used] table before the align kernel.
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        (int64_t) ids->nb[1] < ids->ne[0] * (int64_t) sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) != 0 ||
        ids->ne[2] != 1 || ids->ne[3] != 1) {
        return false;
    }
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    if (n_used < 1 || n_used >= (1 << 10) || n_tok < 1 || n_tok * n_used > INT_MAX / 2) {
        return false;
    }
    if (b->ne[2] != n_tok || (b->ne[1] != 1 && b->ne[1] != n_used) || b->ne[3] != 1) {
        return false;
    }
    const bool bcast = b->ne[1] == 1;
    if (!nvfp4_radiance_act_strides_ok(bcast, n_tok, n_used, K, b->nb[1], b->nb[2])) {
        return false;
    }

    // dst: [flat = tok * n_used + slot][N], contiguous
    if (op->ne[0] != N || op->ne[1] != n_used || op->ne[2] != n_tok) {
        return false;
    }
    if (op->nb[0] != sizeof(float) || (int64_t) op->nb[1] != N * (int64_t) sizeof(float) ||
        (int64_t) op->nb[2] != n_used * (int64_t) op->nb[1]) {
        return false;
    }

    // Workspace must exist for this MT (also rejects K % 128 != 0 and an empty align capacity).
    const int MT = nvfp4_radiance_pick_mt(n_tok);
    return rdna4_nvfp4_radiance_moe_ws_bytes((int) n_as, (int) n_used, (int) n_tok, (int) N, (int) K, MT) != 0;
}

void ggml_cuda_mul_mat_id_nvfp4_radiance(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_nvfp4_radiance_available(cc)) {
        GGML_ABORT("nvfp4 radiance: flagged MUL_MAT_ID weight %s on a device without radiance NVFP4 support", src0->name);
    }
    GGML_ASSERT(src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t));

    const int64_t K      = src0->ne[0];
    const int64_t N      = src0->ne[1];
    const int64_t n_as   = src0->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    GGML_ASSERT(nvfp4r_shape_ok((int) N, (int) K));
    GGML_ASSERT(src1->ne[0] == K && src1->nb[0] == sizeof(float) && src1->ne[2] == n_tok);
    GGML_ASSERT(dst->ne[0] == N && dst->ne[1] == n_used && dst->ne[2] == n_tok);
    GGML_ASSERT(dst->nb[0] == sizeof(float) && (int64_t) dst->nb[1] == N * (int64_t) sizeof(float));
    GGML_ASSERT((int64_t) ids->nb[1] >= n_used * (int64_t) sizeof(int32_t));  // rows may be strided, compacted below

    // No expert pointer table: the stride must address every expert (C3).
    GGML_ASSERT(ggml_cuda_resolve_mul_mat_id_expert_ptrs(dst) == nullptr);
    GGML_ASSERT(src0->nb[2] >= nvfp4r_packed_bytes((int) N, (int) K, nvfp4r_gs_env()));
    GGML_ASSERT(n_as <= INT_MAX && n_tok * n_used <= INT_MAX);

    const int MT          = nvfp4_radiance_pick_mt(n_tok);
    const size_t ws_bytes = rdna4_nvfp4_radiance_moe_ws_bytes((int) n_as, (int) n_used, (int) n_tok, (int) N, (int) K, MT);
    if (ws_bytes == 0) {
        GGML_ABORT("nvfp4 radiance: no grouped MUL_MAT_ID plan (n_as=%lld n_used=%lld n_tok=%lld N=%lld K=%lld)",
                   (long long) n_as, (long long) n_used, (long long) n_tok, (long long) N, (long long) K);
    }

    // The entry needs a 256 B aligned workspace: over-allocate and align by hand.
    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<uint8_t> ws(pool, ws_bytes + 256);
    const uintptr_t ws_addr = reinterpret_cast<uintptr_t>(ws.get());
    const size_t    ws_pad  = (256 - (ws_addr % 256)) % 256;

    // scale2 is folded into the blob's G region, so the output is final: no per-expert scale multiply here.
    const bool bcast = src1->ne[1] == 1;
    cudaStream_t st  = ctx.stream();

    // The align kernel reads ids as a contiguous [n_tok][n_used] table. The graph's ids are usually a view of the
    // argsort (row stride n_expert), so compact them with one device-to-device 2D copy (graph-capturable).
    const int32_t * ids_ptr = (const int32_t *) ids->data;
    ggml_cuda_pool_alloc<int32_t> ids_c(pool);
    const size_t ids_row = (size_t) n_used * sizeof(int32_t);
    if ((size_t) ids->nb[1] != ids_row) {
        ids_c.alloc((size_t) n_tok * (size_t) n_used);
        CUDA_CHECK(cudaMemcpy2DAsync(ids_c.get(), ids_row, ids->data, ids->nb[1], ids_row, (size_t) n_tok,
                                     cudaMemcpyDeviceToDevice, st));
        ids_ptr = ids_c.get();
    }

    if (!rdna4_gemm_nvfp4_radiance_moe((const float *) src1->data, (int64_t) src1->nb[1], (int64_t) src1->nb[2], bcast,
                                       ids_ptr, (int) n_as, (int) n_used, (int) n_tok, src0->data,
                                       (int64_t) src0->nb[2], nullptr, (float *) dst->data, (int) N, (int) K,
                                       ws.get() + ws_pad, ws_bytes + 256 - ws_pad, st)) {
        GGML_ABORT("nvfp4 radiance: grouped MUL_MAT_ID GEMM declined (n_as=%lld n_used=%lld n_tok=%lld N=%lld K=%lld)",
                   (long long) n_as, (long long) n_used, (long long) n_tok, (long long) N, (long long) K);
    }
}

// ---- exported helpers (contract C4) ----

bool ggml_backend_cuda_nvfp4_radiance_available(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) backend->context;
    return ggml_cuda_nvfp4_radiance_available(ggml_cuda_info().devices[cctx->device].cc);
}

bool ggml_backend_cuda_nvfp4_radiance_repack(ggml_backend_t backend, const void * src_blocks_dev, void * dst_packed_dev,
                                             int64_t N, int64_t K, float scale2) {
    if (!ggml_backend_cuda_nvfp4_radiance_available(backend) || src_blocks_dev == nullptr || dst_packed_dev == nullptr) {
        return false;
    }
    if (N <= 0 || K <= 0 || N > INT_MAX || K > INT_MAX || !nvfp4r_shape_ok((int) N, (int) K)) {
        return false;
    }
    ggml_backend_cuda_context * cctx = (ggml_backend_cuda_context *) backend->context;
    return rdna4_nvfp4_radiance_repack(src_blocks_dev, (int) N, (int) K, scale2, dst_packed_dev, cctx->stream());
}

size_t ggml_backend_cuda_nvfp4_radiance_packed_bytes(int64_t N, int64_t K) {
    if (N <= 0 || K <= 0 || N > INT_MAX || K > INT_MAX || !nvfp4r_shape_ok((int) N, (int) K)) {
        return 0;
    }
    return nvfp4r_packed_bytes((int) N, (int) K, nvfp4r_gs_env());
}
