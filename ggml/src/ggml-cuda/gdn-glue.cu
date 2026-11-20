// gdn-glue.cu: exact batching of consecutive F32 GGML_OP_CPY nodes of different shapes (qwen4exp GatedDeltaNet state
// write-back). Each element is copied with a plain 4-byte load and store, so the bytes written are identical to the
// per-node ggml_cpy launches; the batch only removes launches. Gated by WP_GDN_GLUE_FUSE=1.

#include "gdn-glue.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static __global__ void k_gdn_glue_cpy_group(const ggml_cuda_gdn_glue_cpy_group g) {
    for (int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; e < g.total;
            e += (int64_t) gridDim.x * blockDim.x) {
        int     s = 0;
        int64_t r = e;
        while (s < g.n_seg - 1 && r >= g.seg[s].n) {
            r -= g.seg[s].n;
            s++;
        }
        const ggml_cuda_gdn_glue_cpy_seg & q = g.seg[s];
        const int64_t c0  = r % q.ne[0];
        int64_t       row = r / q.ne[0];
        const int64_t i1  = row % q.ne[1];
        row /= q.ne[1];
        const int64_t i2  = row % q.ne[2];
        const int64_t i3  = row / q.ne[2];
        const float v = *(const float *) (q.src + c0 * q.snb[0] + i1 * q.snb[1] + i2 * q.snb[2] + i3 * q.snb[3]);
        *(float *) (q.dst + c0 * q.dnb[0] + i1 * q.dnb[1] + i2 * q.dnb[2] + i3 * q.dnb[3]) = v;
    }
}

// byte extent [data, data + extent) a strided tensor may touch
static int64_t gdn_glue_extent(const ggml_tensor * t) {
    int64_t hi = (int64_t) ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        hi += (t->ne[d] - 1) * (int64_t) t->nb[d];
    }
    return hi;
}

static bool gdn_glue_overlap(const char * a, int64_t na, const char * b, int64_t nb) {
    return a < b + nb && b < a + na;
}

// a copy the group can take: F32 -> F32, identical element shape, contiguous first dimension on both sides
static bool gdn_glue_cpy_ok(const ggml_tensor * n) {
    if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    const ggml_tensor * s = n->src[0];
    const ggml_tensor * d = n->src[1];
    if (s->type != GGML_TYPE_F32 || d->type != GGML_TYPE_F32 || s->nb[0] != 4 || d->nb[0] != 4) {
        return false;
    }
    if (memcmp(s->ne, d->ne, sizeof(s->ne)) != 0 || ggml_nelements(s) == 0) {
        return false;
    }
    return true;
}

// view-like nodes launch nothing and may sit between the copies of a group
static bool gdn_glue_is_no_kernel(const ggml_tensor * n) {
    // a copy of zero elements writes and reads nothing: no effect, so it does not end a group
    if (n->op == GGML_OP_CPY && ggml_nelements(n) == 0) {
        return true;
    }
    switch (n->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

int ggml_cuda_try_gdn_glue_cpy_group(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i,
                                     bool stream_busy) {
    static const bool on = [] {
        const char * e = getenv("WP_GDN_GLUE_FUSE");
        return e != nullptr && atoi(e) == 1;
    }();
    // WP_GDN_GLUE_DEBUG=1: trace every attempt (node, decision) and every node the gather visits
    static const bool dbg = [] {
        const char * e = getenv("WP_GDN_GLUE_DEBUG");
        return e != nullptr && atoi(e) == 1;
    }();
    // WP_GDN_GLUE_MAXSEG=n (1..4, default 4): cap on copies per group, for bisecting a divergence (n < 2: no groups)
    static const int max_seg = [] {
        const char * e = getenv("WP_GDN_GLUE_MAXSEG");
        const int v = e != nullptr ? atoi(e) : GGML_CUDA_GDN_GLUE_MAX_SEG;
        return v < 0 ? 0 : v > GGML_CUDA_GDN_GLUE_MAX_SEG ? GGML_CUDA_GDN_GLUE_MAX_SEG : v;
    }();
    if (dbg) {
        fprintf(stderr, "gdn-glue: try node %d op=%s name='%s' on=%d cpy_ok=%d stream_busy=%d\n", i,
                ggml_op_name(cgraph->nodes[i]->op), cgraph->nodes[i]->name, (int) on,
                (int) gdn_glue_cpy_ok(cgraph->nodes[i]), (int) stream_busy);
    }
    if (!on || max_seg < 2 || !gdn_glue_cpy_ok(cgraph->nodes[i])) {
        return 0;
    }
    // A batch skips the loop's per-node stream bookkeeping: the members would run on one stream, and a fork or join
    // node inside the skipped range would be missed (the loop only looks at nodes[i-1] after a skip). Concurrent
    // regions are recorded in stream_context().concurrent_events for the whole graph, so any region disables the batch.
    if (stream_busy) {
        return 0;
    }

    ggml_cuda_gdn_glue_cpy_group g;
    g.n_seg = 0;
    g.total = 0;
    int last = i;

    if (dbg) {
        fprintf(stderr, "gdn-glue: start at node %d\n", i);
        // the window the gather can see, with op and name, to show the real compute order
        for (int k = i; k < cgraph->n_nodes && k < i + 16; ++k) {
            const ggml_tensor * n = cgraph->nodes[k];
            fprintf(stderr, "gdn-glue:   window k=%d op=%s name='%s' flags=0x%x ne=[%lld,%lld,%lld,%lld]\n",
                    k, ggml_op_name(n->op), n->name, (unsigned) n->flags,
                    (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3]);
        }
    }
    for (int k = i; k < cgraph->n_nodes && g.n_seg < max_seg; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (gdn_glue_is_no_kernel(n)) {
            if (dbg) {
                fprintf(stderr, "gdn-glue:   k=%d %s '%s' skipped (no kernel)\n", k, ggml_op_name(n->op), n->name);
            }
            continue;
        }
        if (!gdn_glue_cpy_ok(n)) {
            if (dbg) {
                fprintf(stderr, "gdn-glue:   k=%d %s '%s' stop: not a batchable copy (flags=0x%x)\n",
                        k, ggml_op_name(n->op), n->name, (unsigned) n->flags);
            }
            break;
        }
        if (dbg) {
            fprintf(stderr, "gdn-glue:   k=%d CPY '%s' ne=[%lld,%lld,%lld,%lld] candidate\n", k, n->name,
                    (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3]);
        }
        const ggml_tensor * s = n->src[0];
        const ggml_tensor * d = n->src[1];

        // the new segment's destination and source must not overlap any segment already in the group
        const int64_t s_ext = gdn_glue_extent(s);
        const int64_t d_ext = gdn_glue_extent(d);
        bool clash = false;
        for (int j = 0; j < g.n_seg && !clash; ++j) {
            const ggml_cuda_gdn_glue_cpy_seg & q = g.seg[j];
            clash = gdn_glue_overlap((const char *) d->data, d_ext, q.src, q.src_ext) ||
                    gdn_glue_overlap((const char *) d->data, d_ext, q.dst, q.dst_ext) ||
                    gdn_glue_overlap((const char *) s->data, s_ext, q.dst, q.dst_ext) ||
                    gdn_glue_overlap((const char *) d->data, d_ext, (const char *) s->data, s_ext);
        }
        if (clash) {
            if (dbg) {
                fprintf(stderr, "gdn-glue:   k=%d '%s' stop: byte extents overlap a member of the group\n", k, n->name);
            }
            break;
        }

        ggml_cuda_gdn_glue_cpy_seg & q = g.seg[g.n_seg];
        q.src = (const char *) s->data;
        q.dst = (char *) d->data;
        q.src_ext = s_ext;
        q.dst_ext = d_ext;
        for (int a = 0; a < 4; ++a) {
            q.ne[a]  = s->ne[a];
            q.snb[a] = (int64_t) s->nb[a];
            q.dnb[a] = (int64_t) d->nb[a];
        }
        q.n = ggml_nelements(s);
        g.total += q.n;
        g.n_seg++;
        last = k;
    }

    if (g.n_seg < 2) {
        return 0;
    }

    {
        // one line per process, so a run shows whether the group path is taken
        static bool logged = false;
        if (!logged || dbg) {
            logged = true;
            GGML_LOG_INFO("%s: WP_GDN_GLUE_FUSE: batched %d F32 state copies into one launch (%lld elements)\n",
                    __func__, g.n_seg, (long long) g.total);
        }
    }

    const int block = 256;
    const int64_t gx = std::min<int64_t>((g.total + block - 1) / block, 4096);
    k_gdn_glue_cpy_group<<<dim3((unsigned) gx), block, 0, cuda_ctx->stream()>>>(g);
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}
