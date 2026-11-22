// ggml-ml8.c
//
// MAD-223 Phase G.3: CPU compute for ml8-4 matmul nodes.
// See ggml-ml8.h for the API contract.
//
// Implementation: dispatched via `ggml_custom_4d` (GGML_OP_CUSTOM). The
// callback dequantizes `w` block-by-block via `dequantize_row_ml8_4_with_lut`
// into a thread-local fp32 buffer, then computes the standard matmul against
// `x` row-by-row. Multi-threaded via the (ith, nth) split parameters.
//
// Performance is "correctness reference" — see ML8_GGUF_INTEGRATION_DESIGN.md
// Phase G.8 for vectorized fallback. G.4 lands the HIP backend path.

#include "ggml-ml8.h"
#include "ggml-quants.h"
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ml8-moe-layout.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ─────────────────────────────────────────────────────────────────────────
// Per-op userdata. Stored on heap and freed via custom_op cleanup convention
// — except ggml_custom_4d's API has no cleanup hook, so we leak this for now
// (tiny, one per graph build). G.3b will move the LUT pointer-passing into
// op_params if leak proves problematic at scale.
// ─────────────────────────────────────────────────────────────────────────
struct ml8_custom_args {
    int64_t K;
    int64_t N;
    int64_t M;
    int64_t n_groups_k;
};

// Compute callback. Output dst has shape [N, M] fp32 row-major.
//   dst->src[0] = w (ML8_4)
//   dst->src[1] = centroids (F8_E4M3, [16, n_groups_k])
//   dst->src[2] = x (F32, [K, M])
static void ml8_mul_mat_compute(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const struct ml8_custom_args * a = (const struct ml8_custom_args *) userdata;
    const struct ggml_tensor * w   = dst->src[0];
    const struct ggml_tensor * lut = dst->src[1];
    const struct ggml_tensor * x   = dst->src[2];

    const int64_t K = a->K;
    const int64_t N = a->N;
    const int64_t M = a->M;
    const int64_t n_groups_k = a->n_groups_k;
    GGML_ASSERT(K % QK_ML8 == 0);
    GGML_ASSERT(n_groups_k == K / QK_ML8);

    const block_ml8_4 * w_blocks      = (const block_ml8_4 *) w->data;
    const uint8_t     * lut_fp8       = (const uint8_t     *) lut->data;
    const float       * x_data        = (const float       *) x->data;
    float             * dst_data      = (float             *) dst->data;

    // Per-row strides (in element counts). For contiguous tensors ggml_row_size
    // gives bytes; we use the canonical layout assumption (verified by caller).
    const int64_t w_stride_blocks_per_row = n_groups_k;  // one row of W is n_groups_k blocks
    (void) w_stride_blocks_per_row;

    // Partition N rows across threads.
    const int64_t n_per_thread = (N + nth - 1) / nth;
    const int64_t n_start      = (int64_t) ith * n_per_thread;
    const int64_t n_end        = (n_start + n_per_thread < N) ? (n_start + n_per_thread) : N;

    // Per-thread fp32 scratch for one row of dequantized W (K floats).
    float * w_row_fp32 = (float *) malloc((size_t) K * sizeof(float));
    if (!w_row_fp32) {
        // Out of memory in compute path — log and zero-fill to avoid undefined behavior.
        fprintf(stderr, "ml8_mul_mat_compute: malloc(%zu) failed\n", (size_t)K * sizeof(float));
        for (int64_t n = n_start; n < n_end; n++) {
            for (int64_t m = 0; m < M; m++) {
                dst_data[m * N + n] = 0.0f;
            }
        }
        return;
    }

    for (int64_t n = n_start; n < n_end; n++) {
        // Dequantize row n of W (n_groups_k blocks) → w_row_fp32 [K]
        const block_ml8_4 * w_row = &w_blocks[n * n_groups_k];
        dequantize_row_ml8_4_with_lut(w_row, lut_fp8, w_row_fp32, K);
        // Dot product with each column m of X to produce dst[m][n]
        for (int64_t m = 0; m < M; m++) {
            const float * x_col = &x_data[m * K];
            float sum = 0.0f;
            for (int64_t k = 0; k < K; k++) {
                sum += w_row_fp32[k] * x_col[k];
            }
            dst_data[m * N + n] = sum;
        }
    }

    free(w_row_fp32);
}

// ─── Kronecker rotation (MAD-223 inference-time activation rotation) ─────
//
// Per scripts/calibration/kronecker_rotation.py: H_b is the Sylvester
// Hadamard of size b_dim, deterministic & orthogonal. We construct it once
// per callback invocation into a thread-shared scratch buffer (b² fp32) and
// then per token compute Y = H_a^T @ X @ H_b where X is x reshaped to (a, b).
//
// Memory cost: O(b²) scratch for H_b + O(d) per-token scratch — both small at
// production b ≤ 1024 and shared activation dims.

struct ml8_rotation_args {
    int64_t a_dim;
    int64_t b_dim;
    int64_t d_dim;       // = a_dim * b_dim, must equal x->ne[0]
    int64_t n_tokens;
};

// Build the b×b Sylvester Hadamard, normalized so H @ H.T = I.
// H_1 = [[1]]; H_{2k} = [[H_k, H_k], [H_k, -H_k]] / sqrt(2).
static void ml8_build_sylvester(float * H, int64_t b) {
    H[0] = 1.0f;
    for (int64_t n = 1; n < b; n *= 2) {
        const float inv_sqrt2 = 0.70710678118654752440f;
        // expand n×n top-left block to 2n×2n, in-place, blocks written stride = 2n
        const int64_t stride_old = b;
        const int64_t stride_new = b;
        // copy current top-left n×n into the other three quadrants
        for (int64_t i = n - 1; i >= 0; i--) {
            for (int64_t j = n - 1; j >= 0; j--) {
                const float v = H[i * stride_old + j] * inv_sqrt2;
                H[(i    ) * stride_new + (j    )] =  v;
                H[(i    ) * stride_new + (j + n)] =  v;
                H[(i + n) * stride_new + (j    )] =  v;
                H[(i + n) * stride_new + (j + n)] = -v;
            }
        }
    }
}

static void ml8_apply_rotation_compute(struct ggml_tensor * dst, int ith, int nth, void * userdata) {
    const struct ml8_rotation_args * a = (const struct ml8_rotation_args *) userdata;
    const struct ggml_tensor * x    = dst->src[0];
    const struct ggml_tensor * h_a  = dst->src[1];

    const int64_t a_dim    = a->a_dim;
    const int64_t b_dim    = a->b_dim;
    const int64_t d_dim    = a->d_dim;
    const int64_t n_tokens = a->n_tokens;
    GGML_ASSERT(d_dim == a_dim * b_dim);
    GGML_ASSERT(x->ne[0] == d_dim);

    const float * x_data   = (const float *) x->data;
    const float * h_a_data = (const float *) h_a->data;
    float       * y_data   = (float *) dst->data;

    // Thread 0 fills the shared H_b scratch; all threads wait by partition
    // (no real barrier here — instead, each thread builds its own copy,
    // cheap at b ≤ 1024 and keeps the callback stateless).
    float * h_b = (float *) malloc((size_t) b_dim * b_dim * sizeof(float));
    if (!h_b) {
        fprintf(stderr, "ml8_apply_rotation_compute: malloc h_b failed\n");
        return;
    }
    ml8_build_sylvester(h_b, b_dim);

    // Per-token scratch: an (a, b) buffer for the intermediate X' = H_a^T @ X.
    float * xp = (float *) malloc((size_t) d_dim * sizeof(float));
    if (!xp) {
        fprintf(stderr, "ml8_apply_rotation_compute: malloc xp failed\n");
        free(h_b);
        return;
    }

    // Partition tokens across threads.
    const int64_t per_thread = (n_tokens + nth - 1) / nth;
    const int64_t t_start    = (int64_t) ith * per_thread;
    const int64_t t_end      = (t_start + per_thread < n_tokens) ? (t_start + per_thread) : n_tokens;

    for (int64_t t = t_start; t < t_end; t++) {
        const float * xt = x_data + t * d_dim;   // x[:, t] linearized [d_dim]
        float       * yt = y_data + t * d_dim;

        // Reshape xt as X[k, l] where k ∈ [0, a), l ∈ [0, b), index = k*b + l.
        // Step 1: xp[k, l] = sum_i H_a[i, k] * X[i, l]   (H_a^T @ X over the a axis)
        // Step 2: yt[k, l] = sum_j xp[k, j] * H_b[j, l]  (X' @ H_b over the b axis)
        // h_a is stored row-major in ggml ([a, a] with ne0=a, ne1=a means
        // h_a_data[row*a + col] = H_a[col, row] under PyTorch convention,
        // since ggml ne[0] is the contiguous dim). Verify with calibration:
        // when called from build_layer_ffn we pass the F32 tensor straight
        // from the GGUF, so the on-disk layout matches whatever
        // ml8_to_gguf.py wrote. ml8_to_gguf.py uses numpy default (C-order),
        // GGUF stores as ne[0]=ncols, so h_a_data[i*a+j] = H_a[i, j].
        // i.e. H_a[i, j] = h_a_data[i*a + j].

        // Step 1: xp[k, l] = sum_i H_a[i, k] * X[i, l]
        for (int64_t k = 0; k < a_dim; k++) {
            for (int64_t l = 0; l < b_dim; l++) {
                float s = 0.0f;
                for (int64_t i = 0; i < a_dim; i++) {
                    s += h_a_data[i * a_dim + k] * xt[i * b_dim + l];
                }
                xp[k * b_dim + l] = s;
            }
        }

        // Step 2: yt[k, l] = sum_j xp[k, j] * H_b[j, l]
        for (int64_t k = 0; k < a_dim; k++) {
            for (int64_t l = 0; l < b_dim; l++) {
                float s = 0.0f;
                for (int64_t j = 0; j < b_dim; j++) {
                    s += xp[k * b_dim + j] * h_b[j * b_dim + l];
                }
                yt[k * b_dim + l] = s;
            }
        }
    }

    free(xp);
    free(h_b);
}

struct ggml_tensor * ggml_ml8_apply_rotation(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * h_a,
        int64_t a_dim,
        int64_t b_dim) {
    GGML_ASSERT(x != NULL);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(a_dim > 0);
    GGML_ASSERT(b_dim > 0 && (b_dim & (b_dim - 1)) == 0 && "b_dim must be a positive power of 2");
    // h_a == NULL selects block_hadamard (Q = I_a ⊗ H_b, no H_a leg) — see
    // ggml-ml8.h. Callers never pass NULL wanting a pass-through; every
    // existing caller (llama-ml8-registry.cpp, qwen35.cpp, llama-graph.cpp)
    // guards the call on rotation being configured.
    if (h_a != NULL) {
        GGML_ASSERT(h_a->type == GGML_TYPE_F32);
        GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
    }

    const int64_t d_dim = a_dim * b_dim;
    GGML_ASSERT(x->ne[0] == d_dim);

    struct ggml_tensor * y = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
                                                 x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    y->op     = GGML_OP_ML8_APPLY_ROTATION;
    y->src[0] = x;
    y->src[1] = h_a;   // NULL => block_hadamard
    // Pack (a_dim, b_dim) into op_params as int32. Both fit easily — a_dim is
    // typically 5..9 for kronecker, up to a few hundred (in_features/b_dim)
    // for block_hadamard; b_dim is a power of 2 up to ~1024.
    int32_t * params = (int32_t *) y->op_params;
    params[0] = (int32_t) a_dim;
    params[1] = (int32_t) b_dim;
    return y;
}

// Phase-2 BF16-activation switch (LLAMA_ACT_BF16): shared implementation for
// ggml_ml8_mul_mat / ggml_ml8_mul_mat_bf16 so the default (F32-out) builder
// stays byte-identical and the bf16-out variant is just a different `y` type.
static struct ggml_tensor * ggml_ml8_mul_mat_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * centroids,
        struct ggml_tensor  * x,
        enum ggml_type        out_type) {
    GGML_ASSERT(w         != NULL);
    GGML_ASSERT(centroids != NULL);
    GGML_ASSERT(x         != NULL);
    GGML_ASSERT(w->type == GGML_TYPE_ML8_4 || w->type == GGML_TYPE_ML8_3);
    GGML_ASSERT(centroids->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_I8);
    GGML_ASSERT(out_type == GGML_TYPE_F32 || out_type == GGML_TYPE_BF16);

    // Shape: w [K, N], x [K, M] (legacy f32) or [K+4, M] (pre-quantized I8,
    // see ggml-ml8.h) → y [N, M]   (ggml row-major)
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    if (x->type == GGML_TYPE_F32) {
        GGML_ASSERT(x->ne[0] == K && "x and w must share leading K dim");
    } else {
        GGML_ASSERT(x->ne[0] == K + 4 &&
            "pre-quantized I8 x must be K+4 wide (fp8 row + fp32 per-row "
            "scale) — the ggml_fp8_quant_rot(..., G=0) per-row output");
    }
    GGML_ASSERT(K % QK_ML8 == 0 && "K must be a multiple of QK_ML8=64");

    const int64_t n_groups_k = K / QK_ML8;
    // ml8-4: 16-entry centroid LUT per K-group; ml8-3: 8-entry.
    GGML_ASSERT(centroids->ne[0] == (w->type == GGML_TYPE_ML8_3 ? 8 : 16));
    // Under tensor parallelism the centroid LUT is mirrored in full on every
    // device while w may hold only a K-slice, so centroids can carry more
    // groups than this node needs — see lut_group_off below.
    GGML_ASSERT(centroids->ne[1] >= n_groups_k);

    // MAD-223 G.4.c — proper GGML_OP_ML8_MUL_MAT op (replaces previous
    // ggml_custom_4d wiring). Backends (cpu / hip) implement this op directly.
    const int64_t ne[4] = { N, x->ne[1], x->ne[2], x->ne[3] };
    struct ggml_tensor * y = ggml_new_tensor(ctx, out_type, 4, ne);
    y->op     = GGML_OP_ML8_MUL_MAT;
    y->src[0] = w;
    y->src[1] = centroids;
    y->src[2] = x;
    // lut_group_off (op_params[0]): first centroid K-group this node reads.
    // Always 0 here; the meta backend rewrites it per device for a K-split
    // weight whose centroid LUT is mirrored in full (see ggml.h).
    ggml_set_op_params_i32(y, 0, 0);
    return y;
}

struct ggml_tensor * ggml_ml8_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * centroids,
        struct ggml_tensor  * x) {
    return ggml_ml8_mul_mat_impl(ctx, w, centroids, x, GGML_TYPE_F32);
}

// LLAMA_ACT_BF16 prefill path: same op, dst tensor is GGML_TYPE_BF16. The CUDA
// backend's ML8_4 RDNA4_TRFEED prefill path (M_pad > 32) writes bf16 straight
// from the trfeed GEMM's existing bf16 epilogue; the M_pad==32 decode split-K
// kernel has no bf16 output path, so this must only be used for prefill
// ubatches (see supports_op in ggml-cuda.cu and qwen35.cpp's use-site).
struct ggml_tensor * ggml_ml8_mul_mat_bf16(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * centroids,
        struct ggml_tensor  * x) {
    return ggml_ml8_mul_mat_impl(ctx, w, centroids, x, GGML_TYPE_BF16);
}

int32_t ggml_ml8_mul_mat_lut_group_off(const struct ggml_tensor * y) {
    GGML_ASSERT(y != NULL);
    GGML_ASSERT(y->op == GGML_OP_ML8_MUL_MAT);
    return ggml_get_op_params_i32(y, 0);
}

struct ggml_tensor * ggml_ml8_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * centroids,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids) {
    GGML_ASSERT(w         != NULL);
    GGML_ASSERT(centroids != NULL);
    GGML_ASSERT(x         != NULL);
    GGML_ASSERT(ids       != NULL);
    // ml8-3 is intentionally not supported on the MoE path (no per-expert ml8-3 kernels yet).
    GGML_ASSERT((w->type == GGML_TYPE_ML8_4 || w->type == GGML_TYPE_ML8_4_SOA) &&
                "ggml_ml8_mul_mat_id: ML8_3 weights are not supported (dense ML8_MUL_MAT / ML8_GET_ROWS only)");
    GGML_ASSERT(centroids->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(x->type         == GGML_TYPE_F32);
    GGML_ASSERT(ids->type       == GGML_TYPE_I32);

    // Shape contract mirrors ggml_mul_mat_id:
    //   w         [K, N, n_experts]
    //   centroids [16, n_groups_k, n_experts]
    //   x         [K, n_expert_used, n_tokens]
    //   ids       [n_expert_used, n_tokens]
    //   y         [N, n_expert_used, n_tokens]
    const int64_t K         = w->ne[0];
    const int64_t N         = w->ne[1];
    const int64_t n_experts = w->ne[2];
    GGML_ASSERT(K % QK_ML8 == 0 && "K must be a multiple of QK_ML8=64");

    const int64_t n_groups_k = K / QK_ML8;
    GGML_ASSERT(centroids->ne[0] == 16);
    GGML_ASSERT(centroids->ne[1] == n_groups_k);
    GGML_ASSERT(centroids->ne[2] == n_experts);

    GGML_ASSERT(x->ne[0] == K);
    GGML_ASSERT(ids->ne[0] == x->ne[1] && "ids and x must agree on n_expert_used");
    GGML_ASSERT(ids->ne[1] == x->ne[2] && "ids and x must agree on n_tokens");

    const int64_t ne[4] = { N, x->ne[1], x->ne[2], 1 };
    struct ggml_tensor * y = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    y->op     = GGML_OP_ML8_MUL_MAT_ID;
    y->src[0] = w;
    y->src[1] = centroids;
    y->src[2] = x;
    y->src[3] = ids;
    return y;
}

struct ggml_tensor * ggml_ml8_get_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * centroids,
        struct ggml_tensor  * ids) {
    GGML_ASSERT(w         != NULL);
    GGML_ASSERT(centroids != NULL);
    GGML_ASSERT(ids       != NULL);
    GGML_ASSERT(w->type == GGML_TYPE_ML8_4 || w->type == GGML_TYPE_ML8_3);
    GGML_ASSERT(centroids->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(ids->type       == GGML_TYPE_I32);

    // w [K, N] (N = vocab rows), gather row ids[i] → K fp32 (one embedding vector).
    const int64_t K = w->ne[0];
    GGML_ASSERT(K % QK_ML8 == 0 && "K must be a multiple of QK_ML8=64");

    const int64_t n_groups_k = K / QK_ML8;
    GGML_ASSERT(centroids->ne[0] == (w->type == GGML_TYPE_ML8_3 ? 8 : 16));
    GGML_ASSERT(centroids->ne[1] == n_groups_k);

    // Output mirrors ggml_get_rows: [K, ids->ne[0], ids->ne[1], ids->ne[2]].
    const int64_t ne[4] = { K, ids->ne[0], ids->ne[1], ids->ne[2] };
    struct ggml_tensor * y = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    y->op     = GGML_OP_ML8_GET_ROWS;
    y->src[0] = w;
    y->src[1] = centroids;
    y->src[2] = ids;
    return y;
}

// MoE FFN: see ggml-ml8.h and ggml.h (GGML_OP_ML8_MOE_FFN).
static bool ml8_is_pow2(int v) {
    return v > 0 && (v & (v - 1)) == 0;
}

struct ggml_tensor * ggml_ml8_moe_ffn_masked(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * route_w,
        struct ggml_tensor  * arena,
        struct ggml_tensor  * off_gate,
        struct ggml_tensor  * off_up,
        struct ggml_tensor  * off_down,
        struct ggml_tensor  * expert_mask,
        struct ggml_tensor  * h_a_gu,
        struct ggml_tensor  * h_a_dn,
        int                   n_embd,
        int                   n_ff,
        int                   n_as,
        int                   top_k,
        float                 swiglu_clamp,
        int                   rot_a_gu,
        int                   rot_b_gu,
        int                   rot_a_dn,
        int                   rot_b_dn) {
    GGML_ASSERT(x && ids && route_w && arena && off_gate && off_up && off_down);
    if (expert_mask != NULL) {
        GGML_ASSERT(expert_mask->type == GGML_TYPE_I32 && "ml8_moe_ffn: expert_mask must be I32");
        GGML_ASSERT(ggml_is_contiguous(expert_mask));
        GGML_ASSERT(expert_mask->ne[0] == n_as && expert_mask->ne[1] == 1 &&
                    expert_mask->ne[2] == 1 && expert_mask->ne[3] == 1);
    }
    // I8 x: fp8 link-codec carrier [n_embd + 4*(n_embd/128), T] from ggml_fp8_wire_pack (already rotated and quantised).
    const bool x_packed = x->type == GGML_TYPE_I8;
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16 || x_packed);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(route_w->type == GGML_TYPE_F32);
    // Expert blobs are addressed as arena->data + off[e]; the arena must be one contiguous
    // buffer so the offsets stay valid on any backend (no host/device addresses in tensors).
    GGML_ASSERT(ggml_is_contiguous(arena));
    GGML_ASSERT(off_gate->type == GGML_TYPE_I64);
    GGML_ASSERT(off_up->type   == GGML_TYPE_I64);
    GGML_ASSERT(off_down->type == GGML_TYPE_I64);

    GGML_ASSERT(n_embd > 0 && n_ff > 0 && n_as > 0 && top_k > 0);
    GGML_ASSERT(n_embd % 128 == 0 && "n_embd must be a multiple of 128");
    GGML_ASSERT(n_ff   % 128 == 0 && "n_ff must be a multiple of 128");

    const int64_t T = x->ne[1];
    if (x_packed) {
        GGML_ASSERT(ggml_is_contiguous(x));
        GGML_ASSERT(x->ne[0] == n_embd + 4 * (n_embd / 128) && x->ne[2] == 1 && x->ne[3] == 1);
    } else {
        GGML_ASSERT(x->ne[0] == n_embd && x->ne[2] == 1 && x->ne[3] == 1);
    }
    GGML_ASSERT(ids->ne[0] == top_k && ids->ne[1] == T && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(route_w->ne[0] == top_k && route_w->ne[1] == T && route_w->ne[2] == 1 && route_w->ne[3] == 1);
    GGML_ASSERT(off_gate->ne[0] == n_as && off_up->ne[0] == n_as && off_down->ne[0] == n_as);

    // h_a == NULL skips the rotation, so rot_* are only checked when h_a is set.
    if (h_a_gu != NULL) {
        GGML_ASSERT(h_a_gu->type == GGML_TYPE_F32);
        GGML_ASSERT(h_a_gu->ne[0] == rot_a_gu && h_a_gu->ne[1] == rot_a_gu);
        GGML_ASSERT(ml8_is_pow2(rot_b_gu) && (int64_t) rot_a_gu * rot_b_gu == n_embd);
    }
    if (h_a_dn != NULL) {
        GGML_ASSERT(h_a_dn->type == GGML_TYPE_F32);
        GGML_ASSERT(h_a_dn->ne[0] == rot_a_dn && h_a_dn->ne[1] == rot_a_dn);
        GGML_ASSERT(ml8_is_pow2(rot_b_dn) && (int64_t) rot_a_dn * rot_b_dn == n_ff);
    }

    struct ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n_embd, T);
    y->op     = GGML_OP_ML8_MOE_FFN;
    y->src[0] = x;
    y->src[1] = ids;
    y->src[2] = route_w;
    y->src[3] = arena;
    y->src[4] = off_gate;
    y->src[5] = off_up;
    y->src[6] = off_down;
    y->src[7] = h_a_gu;
    y->src[8] = h_a_dn;
    y->src[9] = expert_mask;

    ggml_set_op_params_i32(y, 0, ML8_MOE_V1_LAYOUT_VERSION);
    ggml_set_op_params_i32(y, 1, n_embd);
    ggml_set_op_params_i32(y, 2, n_ff);
    ggml_set_op_params_i32(y, 3, n_as);
    ggml_set_op_params_i32(y, 4, top_k);
    ggml_set_op_params_i32(y, 5, rot_a_gu);
    ggml_set_op_params_i32(y, 6, rot_b_gu);
    ggml_set_op_params_i32(y, 7, rot_a_dn);
    ggml_set_op_params_i32(y, 8, rot_b_dn);
    ggml_set_op_params_f32(y, 9, swiglu_clamp);
    // Rotation kind per role (0 none, 1 kron, 2 block-hadamard). Default: kron when h_a is set,
    // else none. Overwrite op_params[10] / [11] after construction to select block-hadamard.
    ggml_set_op_params_i32(y, 10, h_a_gu ? 1 : 0);
    ggml_set_op_params_i32(y, 11, h_a_dn ? 1 : 0);
    ggml_set_op_params_i32(y, 12, 0);   // act_mode: auto
    return y;
}

struct ggml_tensor * ggml_ml8_moe_ffn(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * route_w,
        struct ggml_tensor  * arena,
        struct ggml_tensor  * off_gate,
        struct ggml_tensor  * off_up,
        struct ggml_tensor  * off_down,
        struct ggml_tensor  * h_a_gu,
        struct ggml_tensor  * h_a_dn,
        int                   n_embd,
        int                   n_ff,
        int                   n_as,
        int                   top_k,
        float                 swiglu_clamp,
        int                   rot_a_gu,
        int                   rot_b_gu,
        int                   rot_a_dn,
        int                   rot_b_dn) {
    return ggml_ml8_moe_ffn_masked(ctx, x, ids, route_w, arena, off_gate, off_up, off_down,
                                   /*expert_mask=*/NULL, h_a_gu, h_a_dn, n_embd, n_ff, n_as, top_k,
                                   swiglu_clamp, rot_a_gu, rot_b_gu, rot_a_dn, rot_b_dn);
}

void ggml_ml8_moe_ffn_set_act_mode(struct ggml_tensor * t, int mode) {
    GGML_ASSERT(t && t->op == GGML_OP_ML8_MOE_FFN);
    GGML_ASSERT(mode >= 0 && mode <= 2 && "ml8_moe_ffn act_mode: 0 auto, 1 fp8, 2 bf16");
    ggml_set_op_params_i32(t, 12, mode);
}

struct ggml_tensor * ggml_fp8_quant_rot(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * h_a,
        int64_t a_dim,
        int64_t b_dim,
        int32_t kind,
        int32_t G) {
    GGML_ASSERT(x != NULL);
    // LLAMA_ACT_BF16 (2026-09-18 phase 2): a bf16 x is only actually dispatched
    // on the CUDA backend for the per-row (G=0) KRONECKER/BLOCK_HADAMARD V3/V4
    // kernel shapes -- see supports_op in ggml-cuda.cu; anything else falls
    // back to the CPU reference, which also now accepts bf16 (ggml-cpu/ops.cpp).
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);

    // G == 0 means per-row (one scale per whole row, the RDNA4 gfx1201 GEMM
    // kernel's contract); G == 32/128 means grouped. 0 no longer aliases 128
    // -- callers that want 128 must pass it explicitly (every existing
    // caller already does, via this function's 7-arg form or the 6-arg
    // back-compat overload below, which passes 128 literally).
    GGML_ASSERT((G == 0 || G == 32 || G == 128) && "G must be 0 (per-row), 32, or 128");

    const int64_t K = x->ne[0];
    int64_t n_groups;
    if (G == 0) {
        n_groups = 1; // per-row: exactly one scale per row
    } else {
        GGML_ASSERT(K % G == 0 && "K must be a multiple of G");
        n_groups = K / G;
    }

    switch (kind) {
        case GGML_FP8_QUANT_ROT_KIND_NONE:
            GGML_ASSERT(h_a == NULL && "kind NONE takes no h_a");
            break;
        case GGML_FP8_QUANT_ROT_KIND_KRONECKER:
            GGML_ASSERT(h_a != NULL && "kronecker requires h_a");
            GGML_ASSERT(h_a->type == GGML_TYPE_F32);
            GGML_ASSERT(a_dim > 0 && b_dim > 0);
            GGML_ASSERT(a_dim * b_dim == K && "a_dim * b_dim must equal K");
            GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
            break;
        case GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD:
            GGML_ASSERT(h_a == NULL && "block_hadamard takes no h_a");
            GGML_ASSERT(a_dim > 0 && b_dim > 0);
            GGML_ASSERT(a_dim * b_dim == K && "a_dim * b_dim must equal K");
            break;
        default:
            GGML_ABORT("ggml_fp8_quant_rot: unknown kind %d", kind);
    }

    const int64_t ne[4] = { K + n_groups * (int64_t) sizeof(float), x->ne[1], x->ne[2], x->ne[3] };
    struct ggml_tensor * y = ggml_new_tensor(ctx, GGML_TYPE_I8, 4, ne);
    y->op     = GGML_OP_FP8_QUANT_ROT;
    y->src[0] = x;
    y->src[1] = h_a;
    int32_t * params = (int32_t *) y->op_params;
    params[0] = (int32_t) a_dim;
    params[1] = (int32_t) b_dim;
    params[2] = kind;
    params[3] = G;
    return y;
}

struct ggml_tensor * ggml_fp8_quant_rot_gated(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * gate,
        int32_t gate_mode,
        struct ggml_tensor  * h_a,
        int64_t a_dim,
        int64_t b_dim,
        int32_t kind,
        int32_t G) {
    GGML_ASSERT(gate != NULL);
    GGML_ASSERT(gate_mode == GGML_FP8_QUANT_ROT_GATE_SIGMOID);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && "gate's innermost dim must be contiguous");
    GGML_ASSERT(gate->ne[0] * gate->ne[1] == x->ne[0] && "gate [head_dim, n_heads, ...] must cover x's row");
    GGML_ASSERT(gate->ne[2] * gate->ne[3] == x->ne[1] * x->ne[2] * x->ne[3] && "gate rows must match x rows");
    struct ggml_tensor * y = ggml_fp8_quant_rot(ctx, x, h_a, a_dim, b_dim, kind, G);
    y->src[2] = gate;
    int32_t * params = (int32_t *) y->op_params;
    params[5] = gate_mode;
    return y;
}

static struct ggml_tensor * ggml_fp8_mul_mat_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * a,
        enum ggml_type        out_type) {
    GGML_ASSERT(w != NULL);
    GGML_ASSERT(a != NULL);
    GGML_ASSERT(out_type == GGML_TYPE_F32 || out_type == GGML_TYPE_BF16);
    GGML_ASSERT(w->type == GGML_TYPE_FP8_B128 || w->type == GGML_TYPE_ML8_FP8);
    GGML_ASSERT(a->type == GGML_TYPE_I8);

    // G is implied by the weight type: FP8_B128 -> 128, ML8_FP8 -> 32.
    const int32_t G = (w->type == GGML_TYPE_ML8_FP8) ? 32 : 128;

    // If `a` is itself a GGML_OP_FP8_QUANT_ROT node, cross-check its G
    // (op_params[3]: 0 means per-row, else must match the weight's implied
    // G) rather than just trusting the shape. Otherwise (a built by hand,
    // e.g. a test harness) infer per-row purely from shape.
    bool a_per_row;
    if (a->op == GGML_OP_FP8_QUANT_ROT) {
        const int32_t * ap = (const int32_t *) a->op_params;
        const int32_t a_G = ap[3];
        a_per_row = (a_G == 0);
        if (!a_per_row) {
            GGML_ASSERT(a_G == G && "activation quant_rot G does not match weight type's implied G");
        }
    } else {
        a_per_row = (a->ne[0] == w->ne[0] + 4);
    }

    // Shape: w [K, N], a [K + 4*K/G, n1, n2, n3] (grouped) or [K + 4, ...]
    // (per-row) -> y [N, n1, n2, n3]
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    GGML_ASSERT(K % G == 0 && "K must be a multiple of G");
    if (a_per_row) {
        GGML_ASSERT(a->ne[0] == K + 4 && "per-row activation row width must be K + 4");
    } else {
        GGML_ASSERT(a->ne[0] == K + 4 * K / G && "a's packed row width must be K + 4*K/G");
    }

    const int64_t ne[4] = { N, a->ne[1], a->ne[2], a->ne[3] };
    struct ggml_tensor * y = ggml_new_tensor(ctx, out_type, 4, ne);
    y->op     = GGML_OP_FP8_MUL_MAT;
    y->src[0] = w;
    y->src[1] = a;
    return y;
}

struct ggml_tensor * ggml_fp8_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * a) {
    return ggml_fp8_mul_mat_impl(ctx, w, a, GGML_TYPE_F32);
}

// LLAMA_ACT_BF16: bf16-dst variant. Only cheap/wired where the CUDA backend's
// supports_op accepts it (see ggml-cuda.cu) -- callers should not assume every
// FP8_MUL_MAT shape/weight-type combination has a bf16 epilogue.
struct ggml_tensor * ggml_fp8_mul_mat_bf16(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * a) {
    return ggml_fp8_mul_mat_impl(ctx, w, a, GGML_TYPE_BF16);
}
