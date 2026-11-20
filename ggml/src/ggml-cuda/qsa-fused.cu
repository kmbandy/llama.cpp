// qsa-fused.cu -- fused QSA indexer (A, B, C), attention prologue (P) and epilogue (E). See qsa-fused.cuh.
// Arithmetic follows the ggml-cuda kernels these replace, in the same expression shapes:
//   rms + mul + rope : rms_norm_mul_rope_f32 (rope.cu): scale = rsqrtf(sum/ncols + eps), sum from block_reduce
//                      (warp butterfly, then warp sums butterflied by lane), x = (scale * x) * w, rope_multi IMROPE
//   rope             : rope_multi: theta = pos * powf(theta_scale, p), cosf/sinf, neox pairs (p, p + n_rot/2)
//   indexer vec/tile : lightning-indexer.cu (vec for n_batch < 8, tile for n_batch >= 8), same per-element order
//   top-k            : top-k.cu / argsort.cu on HIP (bitonic for n_pool <= 1024, radix + low-index ties above)
// Not using contraction-off pragmas: ggml's device code is compiled with clang's default -ffp-contract=fast, and
// the fused kernels are compiled the same way, so the same expressions form the same FMAs.
#include "qsa-fused.cuh"

#include <cmath>

// ============================================================ shared device helpers

// ggml's IMROPE component for rotated pair p (rope_multi, mrope_mode 2)
__device__ __forceinline__ int qsa_rope_comp(int p, const int * sec) {
    const int s0 = sec[0], s1 = sec[1], s2 = sec[2], s3 = sec[3];
    const int sect_dims = s0 + s1 + s2 + s3;
    const int sector = p % sect_dims;
    return (sector % 3 == 1 && sector < 3 * s1) ? 1 :
           (sector % 3 == 2 && sector < 3 * s2) ? 2 :
           (sector % 3 == 0 && sector < 3 * s0) ? 0 : 3;
}

// output element d of a D-element row x (LDS, already scaled and weighted). pz: the four positions of the token.
__device__ __forceinline__ float qsa_rope_elem(const float * x, int d, const qsa_rope & r, const int * pz) {
    const int half = r.n_rot / 2;
    if (d >= r.n_rot) return x[d];
    const int p = d < half ? d : d - half;
    const int k = qsa_rope_comp(p, r.sec);
    const float theta = (float) pz[k] * powf(r.ts, (float) p);
    const float c = cosf(theta);
    const float s = sinf(theta);
    const float x0 = x[p], x1 = x[p + half];
    return d < half ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
}

// ggml block_reduce<SUM> over blockDim.x threads (a multiple of 32, at most 1024): warp butterfly, then the
// warp totals in warp 0 with lanes past the warp count holding 0. Every thread gets the total. Block-uniform call.
__device__ __forceinline__ float qsa_block_sum(float v) {
    __shared__ float s_w[32];
    __shared__ float s_t;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(QSA_FULL_MASK, v, off, 32);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = lane < nw ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(QSA_FULL_MASK, x, off, 32);
        if (lane == 0) s_t = x;
    }
    __syncthreads();
    return s_t;
}

// ggml block_reduce<SUM, 256> as the chain's rms_norm_mul_rope_f32 runs it: every thread RETURNS its own lane's value.
// Stage 1: xor butterfly inside each warp (every lane ends with a lane-dependent rounding). Lane 0 of warp w stores
// the warp total in s_w[w]. Stage 2: every warp reads s_w[lane] for lane < 8 (0 for warps that do not exist, i.e.
// lanes >= blockDim/32, matching the 256-thread block with zero threads) and butterflies again; each thread keeps
// its own lane's result. So the scale is per thread, as in ggml, not a broadcast of lane 0.
__device__ __forceinline__ float qsa_block_sum_lane(float v) {
    __shared__ float s_w[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(QSA_FULL_MASK, v, off, 32);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float x = (lane < 8 && lane < nw) ? s_w[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(QSA_FULL_MASK, x, off, 32);
    return x;
}

// ggml's block_reduce<SUM, BS> for the rms_norm vector path: warp butterfly per warp, warp totals in lanes
// 0 .. BS/32 - 1 of warp 0 (other lanes 0), butterfly again. Every thread gets the total. Block-uniform call.
template <int BS>
__device__ __forceinline__ float qsa_ggml_block_sum(float v) {
    __shared__ float s_w[BS / 32];
    __shared__ float s_t;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(QSA_FULL_MASK, v, off, 32);
    if (lane == 0 && wid < BS / 32) s_w[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float x = lane < BS / 32 ? s_w[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(QSA_FULL_MASK, x, off, 32);
        if (lane == 0) s_t = x;
    }
    __syncthreads();
    return s_t;
}

// One row of N = 128 or 256 values, element d = threadIdx.x (block of N threads). Block-uniform call.
// Reduction and scale follow the ggml rms_norm_mul_f32 vector path that the chain dispatches for this N:
// n4 = N / 4 float4 vectors, block size 32 when n4 <= 32 else 128; thread t < n4 sums the squares of its four
// elements as tmp += x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w, then block_reduce; scale = rsqrtf(sum / N + eps);
// the output is (scale * x) * w. Returns the normalized, weighted and roped value of element d.
// y: LDS scratch of N floats.
template <int N>
__device__ __forceinline__ float qsa_norm_rope(float v, const float * w, float * y, const qsa_rope & r,
                                               const int * pz) {
    static_assert(N == 128 || N == 256, "qsa_norm_rope: N must be 128 or 256");
    // The chain's reference is ggml's fused rms_norm_mul_rope_f32 (rope.cu; ggml-cuda fuses rms_norm -> mul -> rope
    // when the intermediates are single-use): one element per thread, tmp += x*x, block_reduce<SUM, 256> (lanes past
    // N are 0, which the butterfly adds exactly), scale = rsqrtf(tmp / N + eps), x0 = (scale * x) * w.
    const int d = threadIdx.x;
    const float sum   = qsa_block_sum_lane(v * v);   // per thread, as block_reduce returns it
    const float scale = rsqrtf(sum / (float) N + r.eps);
    y[d] = scale * v * w[d];
    __syncthreads();
    const float out = qsa_rope_elem(y, d, r, pz);
    __syncthreads();   // y is reused by the next call
    return out;
}

// ============================================================ A: pool + store + qprep
__global__ __launch_bounds__(QS_HD) void k_qsa_pool_qprep(qsa_pool_qprep_args a) {
    __shared__ float y[QS_HD];
    const int d = threadIdx.x;
    const int b = blockIdx.x;
    const size_t row = a.cache_nb1 / sizeof(__half);
    int pz[4];

    if (b < a.n_new) {
        // a pad entry (rep < 0, block-uniform) pools nothing and writes nothing
        if (a.rep[b] < 0) return;
        // mean of the kpool members in ggml's order ((m0 + m1) + m2) + m3, then * (1/kpool)
        float g[QS_KP];
        for (int j = 0; j < QS_KP; ++j) {
            const int tk = a.mem_tok[b * QS_KP + j];
            g[j] = tk >= 0
                 ? __half2float(__float2half(a.kproj[(size_t) tk * QS_HD + d]))
                 : __half2float(a.cache[(size_t) a.mem_cell[b * QS_KP + j] * row + d]);
        }
        const float mean = (((g[0] + g[1]) + g[2]) + g[3]) * (1.0f / (float) QS_KP);
        for (int k = 0; k < 4; ++k) pz[k] = a.ppos4[k * a.ppos_stride + b];
        const float out = qsa_norm_rope<QS_HD>(mean, a.wk, y, a.rope, pz);
        a.cache[(size_t) a.rep[b] * row + d] = __float2half(out);
    } else if (b < a.n_new + QS_NIH * a.T) {
        const int j = b - a.n_new;                 // j = t * 4 + h
        const int t = j / QS_NIH;
        for (int k = 0; k < 4; ++k) pz[k] = a.pos4[k * a.T + t];
        const float out = qsa_norm_rope<QS_HD>(a.qproj[(size_t) j * QS_HD + d], a.wq, y, a.rope, pz);
        a.qout[(size_t) j * QS_HD + d] = out;
    } else {
        const int t = b - a.n_new - QS_NIH * a.T;
        const int c = (int) a.k_idxs[t];
        int is_rep = 0;
        for (int e = 0; e < a.n_new; ++e) is_rep |= (a.rep[e] == c);
        if (!is_rep) a.cache[(size_t) c * row + d] = __float2half(a.kproj[(size_t) t * QS_HD + d]);
    }
}

void qsa_pool_qprep(const qsa_pool_qprep_args & a, QSA_STREAM_T st) {
    const int grid = a.n_new + (QS_NIH + 1) * a.T;
    k_qsa_pool_qprep<<<grid, QS_HD, 0, st>>>(a);
}

// ============================================================ B: score
// one warp per pool, lane = 4 dims, butterfly per head, relu * w summed over heads in head order (vec order)
__global__ __launch_bounds__(256) void k_qsa_score_vec(qsa_score_args a, float w) {
    __shared__ float sq[QS_NIH * QS_HD];
    const size_t row = a.cache_nb1 / sizeof(__half);
    const int t = blockIdx.y;
    for (int i = threadIdx.x; i < QS_NIH * QS_HD; i += blockDim.x)
        sq[i] = a.qout[(size_t) t * QS_NIH * QS_HD + i];
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (p >= a.n_pool) return;
    if (!(p >= (int) a.vis_beg[t] && p < (int) a.vis_end[t])) {
        if (lane == 0) a.score[(size_t) t * a.n_pool + p] = -INFINITY;
        return;
    }
    const __half * kr = a.cache + (size_t) a.pool_cells[p] * row + 4 * lane;
    float kf[4];
    for (int k = 0; k < 4; ++k) kf[k] = __half2float(kr[k]);
    float s = 0.0f;
    for (int h = 0; h < QS_NIH; ++h) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) acc += sq[h * QS_HD + 4 * lane + k] * kf[k];
        acc += __shfl_xor_sync(QSA_FULL_MASK, acc, 16, 32);
        acc += __shfl_xor_sync(QSA_FULL_MASK, acc, 8, 32);
        acc += __shfl_xor_sync(QSA_FULL_MASK, acc, 4, 32);
        acc += __shfl_xor_sync(QSA_FULL_MASK, acc, 2, 32);
        acc += __shfl_xor_sync(QSA_FULL_MASK, acc, 1, 32);
        if (lane == 0) {
            const float sum = acc > 0.0f ? acc : 0.0f;
            s += sum * w;
        }
    }
    if (lane == 0) a.score[(size_t) t * a.n_pool + p] = s;
}

// token tile TT: block = 256 pools x TT tokens. Each key row is read once per block and dotted with every token
// of the tile. Per (token, pool, head) the fma chain runs over the 128 dims in ascending order, as the tile kernel.
template <int TT>
__global__ __launch_bounds__(256) void k_qsa_score_tile(qsa_score_args a, float w) {
    __shared__ float sq[TT * QS_NIH * QS_HD];
    const size_t row = a.cache_nb1 / sizeof(__half);
    const int t0 = blockIdx.y * TT;
    const int nt = min(TT, a.T - t0);
    for (int i = threadIdx.x; i < nt * QS_NIH * QS_HD; i += blockDim.x)
        sq[i] = a.qout[(size_t) t0 * QS_NIH * QS_HD + i];
    __syncthreads();
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= a.n_pool) return;

    const uint4 * kr4 = (const uint4 *) (a.cache + (size_t) a.pool_cells[p] * row);
    float qk[TT][QS_NIH];
#pragma unroll
    for (int ti = 0; ti < TT; ++ti)
#pragma unroll
        for (int h = 0; h < QS_NIH; ++h) qk[ti][h] = 0.0f;

    for (int v = 0; v < QS_HD / 8; ++v) {
        const uint4 raw = kr4[v];
        const __half2 * hp = (const __half2 *) &raw;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 kf = __half22float2(hp[i]);
            const int c = 4 * v + i;
#pragma unroll
            for (int ti = 0; ti < TT; ++ti) {
                if (ti < nt) {
#pragma unroll
                    for (int h = 0; h < QS_NIH; ++h) {
                        qk[ti][h] = fmaf(kf.x, sq[(ti * QS_NIH + h) * QS_HD + 2 * c], qk[ti][h]);
                        qk[ti][h] = fmaf(kf.y, sq[(ti * QS_NIH + h) * QS_HD + 2 * c + 1], qk[ti][h]);
                    }
                }
            }
        }
    }
    for (int ti = 0; ti < nt; ++ti) {
        const int t = t0 + ti;
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < QS_NIH; ++h) s += fmaxf(qk[ti][h], 0.0f) * w;
        const bool vis = p >= (int) a.vis_beg[t] && p < (int) a.vis_end[t];
        a.score[(size_t) t * a.n_pool + p] = vis ? s : -INFINITY;
    }
}

void qsa_score(const qsa_score_args & a, QSA_STREAM_T st) {
    const float w = 1.0f / sqrtf((float) QS_HD);
    if (a.T < 8) {
        const dim3 grid((a.n_pool + 7) / 8, a.T);
        k_qsa_score_vec<<<grid, 256, 0, st>>>(a, w);
    } else {
        const dim3 grid((a.n_pool + 255) / 256, (a.T + 7) / 8);
        k_qsa_score_tile<8><<<grid, 256, 0, st>>>(a, w);
    }
}

// ============================================================ C: select + mask
__device__ __forceinline__ void qs_bitonic_step(const float * x, int * dst, int ncols, int col, int k, int j) {
    const int ixj = col ^ j;
    if (ixj <= col) return;
    if ((col & k) == 0) {
        if (dst[col] >= ncols || (dst[ixj] < ncols && x[dst[col]] < x[dst[ixj]])) {
            const int tmp = dst[col]; dst[col] = dst[ixj]; dst[ixj] = tmp;
        }
    } else {
        if (dst[ixj] >= ncols || (dst[col] < ncols && x[dst[col]] > x[dst[ixj]])) {
            const int tmp = dst[col]; dst[col] = dst[ixj]; dst[ixj] = tmp;
        }
    }
}

__device__ __forceinline__ uint32_t qs_ord(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t mask = (uint32_t)(-(int32_t)(bits >> 31)) | 0x80000000u;
    return bits ^ mask;
}

// inclusive scan of v over the QS_SEL_NT threads (wave32 shuffles, then the warp totals)
__device__ __forceinline__ int qs_block_scan(int v, int * wtot, int * wsum) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int nw = QS_SEL_NT / 32;
    int x = v;
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(QSA_FULL_MASK, x, off, 32);
        if (lane >= off) x += n;
    }
    if (lane == 31) wtot[wid] = x;
    __syncthreads();
    if (wid == 0) {
        int y = lane < nw ? wtot[lane] : 0;
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(QSA_FULL_MASK, y, off, 32);
            if (lane >= off) y += n;
        }
        wsum[lane] = y;
    }
    __syncthreads();
    return x + (wid ? wsum[wid - 1] : 0);
}

__global__ __launch_bounds__(QS_SEL_NT) void k_qsa_select_mask(qsa_select_args a, int n_top, int pad) {
    __shared__ int dst[1024];
    __shared__ float xs[1024];
    __shared__ int hist[256];
    __shared__ int wtot[32], wsum[32];
    __shared__ uint32_t s_prefix, s_pmask;
    __shared__ int s_rank, s_eqrun;

    const int t = blockIdx.x, tid = threadIdx.x;
    const int n_pool = a.n_pool, n_kv = a.n_kv;
    const float * row = a.score + (size_t) t * n_pool;
    __half * mrow = a.mask + (size_t) t * n_kv;
    const __half ninf = __ushort_as_half((unsigned short) 0xFC00);
    const __half zero = __ushort_as_half((unsigned short) 0x0000);

    for (int i = tid; i < n_kv; i += QS_SEL_NT) mrow[i] = ninf;
    __syncthreads();

#define QS_MARK_POOL(p)                                                             \
    do {                                                                            \
        for (int _j = 0; _j < QS_KP; ++_j) {                                        \
            const int _c = a.pool_members[(p) * QS_KP + _j];                        \
            if (_c >= 0 && _c < n_kv) mrow[_c] = zero;                              \
        }                                                                           \
    } while (0)

    if (n_pool <= 1024) {
        for (int col = tid; col < pad; col += QS_SEL_NT) dst[col] = col;
        for (int i = tid; i < n_pool; i += QS_SEL_NT) xs[i] = row[i];
        __syncthreads();
        for (int k = 2; k <= pad; k *= 2)
            for (int j = k / 2; j > 0; j /= 2) {
                for (int col = tid; col < pad; col += QS_SEL_NT) qs_bitonic_step(xs, dst, n_pool, col, k, j);
                __syncthreads();
            }
        for (int i = tid; i < n_top; i += QS_SEL_NT) {
            const int p = dst[i];
            if (row[p] > -INFINITY) QS_MARK_POOL(p);
        }
    } else {
        if (tid == 0) { s_prefix = 0; s_pmask = 0; s_rank = n_top; s_eqrun = 0; }
        __syncthreads();
        for (int shift = 24; shift >= 0; shift -= 8) {
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            for (int i = tid; i < n_pool; i += QS_SEL_NT) {
                const uint32_t key = qs_ord(row[i]);
                if ((key & s_pmask) == s_prefix) atomicAdd(&hist[(key >> shift) & 255], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int bin = 255, rk = s_rank;
                while (bin > 0 && hist[bin] < rk) { rk -= hist[bin]; --bin; }
                s_prefix |= (uint32_t) bin << shift;
                s_pmask  |= 255u << shift;
                s_rank = rk;
            }
            __syncthreads();
        }
        const uint32_t thr = s_prefix;
        const int r = s_rank;
        for (int base = 0; base < n_pool; base += QS_SEL_NT) {
            const int i = base + tid;
            int isg = 0, ise = 0;
            if (i < n_pool) {
                const uint32_t key = qs_ord(row[i]);
                isg = key > thr;
                ise = key == thr;
            }
            const int incl = qs_block_scan(ise, wtot, wsum);
            const int excl = incl - ise;
            const int eqb = s_eqrun + excl;
            const int sel = isg || (ise && eqb < r);
            if (sel && row[i] > -INFINITY) QS_MARK_POOL(i);
            const int total = wsum[QS_SEL_NT / 32 - 1];
            __syncthreads();
            if (tid == 0) s_eqrun += total;
            __syncthreads();
        }
    }
#undef QS_MARK_POOL
    __syncthreads();
    if (tid < QS_KP - 1) {
        const int c = a.tail[t * (QS_KP - 1) + tid];
        if (c >= 0 && c < n_kv) mrow[c] = zero;
    }
}

static int qs_pow2_ceil(int x) { int n = 1; while (n < x) n *= 2; return n; }

void qsa_select_mask(const qsa_select_args & a, QSA_STREAM_T st) {
    const int n_top = a.n_pool < QS_TOPK / QS_KP ? a.n_pool : QS_TOPK / QS_KP;
    const int pad = qs_pow2_ceil(a.n_pool);
    k_qsa_select_mask<<<a.T, QS_SEL_NT, 0, st>>>(a, n_top, pad);
}

// ============================================================ P: attention prologue
// block (t, r): r < 24 -> q head r (rms over 256, weight, rope, gate copy); r in {24, 25} -> kv head r - 24
__global__ __launch_bounds__(QA_HD) void k_qa_prologue(qsa_prologue_args a) {
    __shared__ float y[QA_HD];
    const int per = QA_NH + QA_NKV;
    const int t = blockIdx.x / per, r = blockIdx.x % per;
    const int d = threadIdx.x;
    int pz[4];
    for (int k = 0; k < 4; ++k) pz[k] = a.pos4[k * a.T + t];
    if (r < QA_NH) {
        const float * qh = a.qfull + (size_t) t * QA_NH * 2 * QA_HD + (size_t) r * 2 * QA_HD;
        const float out = qsa_norm_rope<QA_HD>(qh[d], a.wqn, y, a.rope, pz);
        const size_t o = ((size_t) t * QA_NH + r) * QA_HD + d;
        a.qrot[o] = out;
        a.gate[o] = qh[QA_HD + d];
    } else {
        const int kh = r - QA_NH;
        const float out = qsa_norm_rope<QA_HD>(a.kfull[((size_t) t * QA_NKV + kh) * QA_HD + d], a.wkn, y, a.rope, pz);
        a.krot[((size_t) t * QA_NKV + kh) * QA_HD + d] = out;
    }
}

void qa_prologue(const qsa_prologue_args & a, QSA_STREAM_T st) {
    k_qa_prologue<<<a.T * (QA_NH + QA_NKV), QA_HD, 0, st>>>(a);
}

// ============================================================ E: epilogue
__global__ __launch_bounds__(256) void k_qa_epilogue(const float * __restrict__ attn,
                                                     const float * __restrict__ gate,
                                                     float * __restrict__ out, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) {
        const float sg = 1.0f / (1.0f + expf(-gate[i]));
        out[i] = attn[i] * sg;
    }
}

void qa_epilogue(const float * attn, const float * gate, float * out, int n, QSA_STREAM_T st) {
    k_qa_epilogue<<<(n + 255) / 256, 256, 0, st>>>(attn, gate, out, n);
}
