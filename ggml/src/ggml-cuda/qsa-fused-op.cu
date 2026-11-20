// qsa-fused-op.cu -- ggml glue for GGML_OP_QSA_POOL_QPREP / SCORE / SELECT_MASK / PROLOGUE / EPILOGUE (see ggml.h).
// Maps the op's srcs, dst and op params onto the launch wrappers of qsa-fused.cu. Layouts: ggml.h.
#include "common.cuh"
#include "qsa-fused.cuh"

#include <cmath>

static qsa_rope qsa_make_rope(float freq_base, int32_t n_rot, const int32_t * sec, float eps) {
    qsa_rope r;
    r.ts    = powf(freq_base, -2.0f / (float) n_rot);
    r.n_rot = n_rot;
    for (int i = 0; i < 4; ++i) {
        r.sec[i] = sec[i];
    }
    r.eps = eps;
    return r;
}

static bool qsa_f32_contig(const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }
static bool qsa_i32_contig(const ggml_tensor * t) { return t->type == GGML_TYPE_I32 && ggml_is_contiguous(t); }
static bool qsa_cache_ok(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F16 && t->nb[0] == sizeof(ggml_fp16_t) && t->ne[0] == QS_HD &&
           t->nb[1] % sizeof(ggml_fp16_t) == 0;
}

bool ggml_cuda_qsa_supported(const ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_QSA_POOL_QPREP: {
            const ggml_tensor * kproj = dst->src[0], * qproj = dst->src[1], * cache = dst->src[2];
            const ggml_tensor * k_idx = dst->src[3];
            return qsa_f32_contig(kproj) && qsa_f32_contig(qproj) && qsa_cache_ok(cache) &&
                   k_idx->type == GGML_TYPE_I64 && qsa_i32_contig(dst->src[4]) && qsa_i32_contig(dst->src[5]) &&
                   qsa_i32_contig(dst->src[6]) && qsa_i32_contig(dst->src[7]) &&
                   qsa_f32_contig(dst->src[8]) && qsa_f32_contig(dst->src[9]) && qsa_f32_contig(dst) &&
                   kproj->ne[0] == QS_HD && qproj->ne[0] == QS_HD && qproj->ne[1] == QS_NIH &&
                   ggml_get_op_params_i32(dst, 1) == 64;
        }
        case GGML_OP_QSA_SCORE: {
            const ggml_tensor * cache = dst->src[0], * cells = dst->src[1], * qout = dst->src[2], * vis = dst->src[3];
            return qsa_cache_ok(cache) && qsa_i32_contig(cells) && qsa_f32_contig(qout) && qsa_f32_contig(vis) &&
                   qsa_f32_contig(dst) && qout->ne[0] == QS_HD && qout->ne[1] == QS_NIH &&
                   cells->ne[0] == dst->ne[0] && vis->ne[0] == 2 * dst->ne[1];
        }
        case GGML_OP_QSA_SELECT_MASK: {
            const ggml_tensor * score = dst->src[0], * pidx = dst->src[1], * tail = dst->src[2];
            return qsa_f32_contig(score) && qsa_i32_contig(pidx) && qsa_i32_contig(tail) &&
                   dst->type == GGML_TYPE_F16 && ggml_is_contiguous(dst) && pidx->ne[0] == QS_KP &&
                   tail->ne[0] == QS_KP - 1 && dst->ne[1] == score->ne[1];
        }
        case GGML_OP_QSA_PROLOGUE: {
            const ggml_tensor * qfull = dst->src[0], * kfull = dst->src[1];
            return qsa_f32_contig(qfull) && qsa_f32_contig(kfull) && qsa_f32_contig(dst->src[2]) &&
                   qsa_f32_contig(dst->src[3]) && qsa_i32_contig(dst->src[4]) && qsa_f32_contig(dst) &&
                   qfull->ne[0] == QA_NH * 2 * QA_HD && kfull->ne[0] == QA_NKV * QA_HD &&
                   ggml_get_op_params_i32(dst, 0) == 64;
        }
        case GGML_OP_QSA_EPILOGUE: {
            const ggml_tensor * attn = dst->src[0], * gate = dst->src[1];
            return qsa_f32_contig(attn) && qsa_f32_contig(gate) && qsa_f32_contig(dst) &&
                   attn->ne[0] == QA_NH * QA_HD && gate->ne[0] == QA_NH * QA_HD;
        }
        default:
            return false;
    }
}

void ggml_cuda_op_qsa_pool_qprep(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qsa_supported(dst));
    const ggml_tensor * kproj = dst->src[0];
    const ggml_tensor * qproj = dst->src[1];
    const ggml_tensor * cache = dst->src[2];

    qsa_pool_qprep_args a{};
    a.kproj     = (const float *) kproj->data;
    a.qproj     = (const float *) qproj->data;
    a.cache     = (__half *) cache->data;
    a.cache_nb1 = cache->nb[1];
    a.k_idxs    = (const int64_t *) dst->src[3]->data;
    a.pos4      = (const int32_t *) dst->src[4]->data;
    const int32_t n_new = ggml_get_op_params_i32(dst, 0);
    a.mem_tok   = (const int32_t *) dst->src[5]->data;
    a.rep       = a.mem_tok + 4 * n_new;   // rep cells follow the member token indices in mem_tok
    a.mem_cell  = (const int32_t *) dst->src[6]->data;
    a.ppos4     = (const int32_t *) dst->src[7]->data;
    a.ppos_stride = ggml_get_op_params_i32(dst, 6);
    a.wk        = (const float *) dst->src[8]->data;
    a.wq        = (const float *) dst->src[9]->data;
    a.qout      = (float *) dst->data;
    a.n_new     = ggml_get_op_params_i32(dst, 0);
    a.T         = (int) kproj->ne[1];
    int32_t sec[4];
    for (int i = 0; i < 4; ++i) {
        sec[i] = ggml_get_op_params_i32(dst, 2 + i);
    }
    a.rope = qsa_make_rope(ggml_get_op_params_f32(dst, 7), ggml_get_op_params_i32(dst, 1), sec,
                           ggml_get_op_params_f32(dst, 8));
    qsa_pool_qprep(a, ctx.stream());
}

void ggml_cuda_op_qsa_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qsa_supported(dst));
    const ggml_tensor * cache = dst->src[0];
    const ggml_tensor * qout  = dst->src[2];
    const ggml_tensor * vis   = dst->src[3];
    const int T = (int) qout->ne[2];

    qsa_score_args a{};
    a.cache     = (const __half *) cache->data;
    a.cache_nb1 = cache->nb[1];
    a.pool_cells = (const int32_t *) dst->src[1]->data;
    a.qout      = (const float *) qout->data;
    a.vis_beg   = (const float *) vis->data;
    a.vis_end   = (const float *) vis->data + T;
    a.score     = (float *) dst->data;
    a.n_pool    = (int) dst->ne[0];
    a.T         = T;
    qsa_score(a, ctx.stream());
}

void ggml_cuda_op_qsa_select_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qsa_supported(dst));
    const ggml_tensor * score = dst->src[0];

    qsa_select_args a{};
    a.score        = (const float *) score->data;
    a.pool_members = (const int32_t *) dst->src[1]->data;
    a.tail         = (const int32_t *) dst->src[2]->data;
    a.mask         = (__half *) dst->data;
    a.n_pool       = (int) score->ne[0];
    a.T            = (int) score->ne[1];
    a.n_kv         = (int) dst->ne[0];
    qsa_select_mask(a, ctx.stream());
}

void ggml_cuda_op_qsa_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qsa_supported(dst));
    const int T = (int) dst->src[0]->ne[1];
    float * base = (float *) dst->data;   // packed: qrot | gate | krot, each contiguous over tokens

    qsa_prologue_args a{};
    a.qfull = (const float *) dst->src[0]->data;
    a.kfull = (const float *) dst->src[1]->data;
    a.wqn   = (const float *) dst->src[2]->data;
    a.wkn   = (const float *) dst->src[3]->data;
    a.pos4  = (const int32_t *) dst->src[4]->data;
    a.qrot  = base;
    a.gate  = base + (size_t) 6144 * T;
    a.krot  = base + (size_t) 12288 * T;
    a.T     = T;
    int32_t sec[4];
    for (int i = 0; i < 4; ++i) {
        sec[i] = ggml_get_op_params_i32(dst, 1 + i);
    }
    a.rope = qsa_make_rope(ggml_get_op_params_f32(dst, 5), ggml_get_op_params_i32(dst, 0), sec,
                           ggml_get_op_params_f32(dst, 6));
    qa_prologue(a, ctx.stream());
}

void ggml_cuda_op_qsa_epilogue(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_qsa_supported(dst));
    const int n = (int) (dst->ne[0] * dst->ne[1]);
    qa_epilogue((const float *) dst->src[0]->data, (const float *) dst->src[1]->data, (float *) dst->data, n,
                ctx.stream());
}
