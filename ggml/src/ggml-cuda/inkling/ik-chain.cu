// ik-chain.cu -- IKF_CHAIN: device-chained speculative round (Phase A kernels + the M1 bench helpers).
//
// One speculative round of S slots, W rows per slot (anchor + W-1 drafts), runs without a host decision when the accept,
// the next verify batch and the conv rewind are device kernels driven by a per-slot control row (CTL):
//   A1 ikf_chain_accept   greedy accept of the verified batch (IDS vs the batch tokens DFT): n_acc, bonus, next position
//   A2 ikf_chain_build    next verify batch from CTL: MS | TOK | POS, IDX and the gathered bf16 embedding rows
//   A3 ikf_chain_rewind   conv history of each slot's sequence = the recorded step 1 + n_acc (IKF_REWIND_FAST layout)
//   ikf_chain_oracle      (bench only) stands in for the drafter: drafts from a truth stream with one corrupted position
// plus the bench runtime helpers (timed events, zero-copy host table). All kernels are stream-ordered and host-sync free.
// The engine side is src/llama-inkling-fast.cpp (IKF_CHAIN_BENCH): the CTL layout below is duplicated there (keep in sync).
//
// CTL row of slot s (int32, IKF_CH_CTL words):
//   [SEQ]   engine sequence of the slot                [P]     position of the anchor of the next (or in-flight) batch
//   [NACC]  drafts accepted by the last accept          [BONUS] target id after the accepted prefix (the next anchor)
//   [ANCH]  anchor of the next batch (== BONUS after an accept; host-set before the first round)
//   [SNAP]  decode snapshot slot written by this round's rewind   [SNAPN] next decode snapshot slot (ring of sn_dec)
//   [BASE]  position of truth[0] (oracle only)          [DRAFT + i] draft i of the next batch, i < W - 1
//   [LK]    IKF_CHAIN_LOOKUP flag of the next batch: 1 drafts from the committed history (ikf_chain_lookup), 2 history length != P
//   [LKA]   lookup rows accepted (IKF_CHAIN_LOOKUP_PRICED counter)   [LKT] lookup rows tried (same counter, trials)
// Prompt-lookup history (IKF_CHAIN_LOOKUP, DFlash2 sessions): ikf_chain_hist appends each round's committed tokens after the accept.
// LKA / LKT (words 17, 18) are zeroed by chain_begin and updated by ikf_chain_hist when LK == 1.

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "inkling-fast.h"

#define IKF_CH_CTL   32   // words per CTL row
#define IKF_CH_SEQ   0
#define IKF_CH_P     1
#define IKF_CH_NACC  2
#define IKF_CH_BONUS 3
#define IKF_CH_ANCH  4
#define IKF_CH_SNAP  5
#define IKF_CH_SNAPN 6
#define IKF_CH_BASE  7
#define IKF_CH_DRAFT 8    // W - 1 <= IKF_CH_CTL - IKF_CH_DRAFT
#define IKF_CH_LK    16   // IKF_CHAIN_LOOKUP flag of the next batch: 1 drafts from the history, 2 history length != P (no lookup)
#define IKF_CH_LKA   17   // lookup rows accepted (priced lookup)
#define IKF_CH_LKT   18   // lookup rows tried (priced lookup)
#define IKF_CH_MAX_EOG 256

// per-row sampler parameters of ikf_chain_sample (mirrored in tests/test-ikf-chain-sample.cpp)
struct ikf_samp_params {
    float   temp;
    float   top_p;
    float   min_p;
    int32_t top_k;
};

namespace {

// Corrupted draft index of (round r, slot s): k = hash(r, s) % W; k == W - 1 (past the last draft) means no corruption, so
// about one round in W accepts every draft. The engine's host oracle (pass B) uses the same function (keep in sync).
__device__ __forceinline__ uint32_t ikf_chain_hash(uint32_t r, uint32_t s) {
    uint32_t x = r * 0x9E3779B1u ^ (s + 1u) * 0x85EBCA77u;
    x ^= x >> 15;
    x *= 0x2C1B3C6Du;
    x ^= x >> 12;
    x *= 0x297A2D39u;
    x ^= x >> 15;
    return x;
}

// A1: one thread per slot. The batch tokens of slot s are dft[s*W + 0..W) (anchor, drafts); ids[s*W + i] is the target's
// greedy id after token i. Same rule as common_sampler_sample_and_accept_n: draft i is accepted while it equals the id of
// row i and that id is not EOG (an EOG id is accepted only as the last draft). rec[s] = {n_acc, P, ids row (W)}.
__global__ void __launch_bounds__(32) ikf_chain_accept_k(const int32_t * ids, const int32_t * dft, int32_t * ctl,
                                                         const int32_t * eog, int n_eog, int S, int W, int sn_dec,
                                                         int32_t * rec) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int32_t * id = ids + (size_t) s * W;
    const int32_t * tk = dft + (size_t) s * W;
    int nacc = W - 1;
    for (int i = 0; i < W - 1; ++i) {
        const int32_t v = id[i];
        bool is_eog = false;
        for (int e = 0; e < n_eog; ++e) is_eog = is_eog || eog[e] == v;
        if (tk[1 + i] != v || (is_eog && i + 1 < W - 1)) {
            nacc = i;
            break;
        }
    }
    const int32_t p = c[IKF_CH_P];
    const int32_t bonus = id[nacc];
    if (rec) {
        int32_t * r = rec + (size_t) s * (W + 2);
        r[0] = nacc;
        r[1] = p;
        for (int i = 0; i < W; ++i) r[2 + i] = id[i];
    }
    c[IKF_CH_NACC]  = nacc;
    c[IKF_CH_BONUS] = bonus;
    c[IKF_CH_ANCH]  = bonus;
    c[IKF_CH_P]     = p + 1 + nacc;
    const int32_t sn = c[IKF_CH_SNAPN];
    c[IKF_CH_SNAP]  = sn;
    c[IKF_CH_SNAPN] = (sn + 1) % sn_dec;
}

// A2: one block per batch row t = s*W + i. MS | TOK | POS is the engine's device block (inkling-fast.h, IKF_MS_T): the
// segment of slot s starts at s*W and has W rows. emb_dst[t] = the bf16 row of TOK[t] (emb_src row stride in bytes).
__global__ void __launch_bounds__(256) ikf_chain_build_k(const int32_t * ctl, int32_t * ms, int32_t * idx, const uint16_t * emb_src,
                                                         size_t emb_stride, uint16_t * emb_dst, int32_t * dft, int W, int D) {
    const int t = blockIdx.x;
    const int s = t / W, i = t - s * W;
    const int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int32_t tok = i == 0 ? c[IKF_CH_ANCH] : c[IKF_CH_DRAFT + i - 1];
    if (threadIdx.x == 0) {
        int32_t * TOK = ms + 3 * IKF_MS_T;
        int32_t * POS = TOK + IKF_MAX_CHUNK;
        ms[t]                = c[IKF_CH_SEQ];
        ms[IKF_MS_T + t]     = s * W;
        ms[2 * IKF_MS_T + t] = W;
        TOK[t] = tok;
        POS[t] = c[IKF_CH_P] + i;
        if (idx) idx[t] = t;
        if (dft) dft[t] = tok;
    }
    const uint16_t * src = (const uint16_t *) ((const char *) emb_src + (size_t) tok * emb_stride);
    uint16_t * dst = emb_dst + (size_t) t * D;
    for (int d = threadIdx.x; d < D; d += 256) dst[d] = src[d];
}

// A3: grid (blocks, S). conv of slot s's sequence = step j = 1 + n_acc of the last batch (steps[(seq*n_tok + j-1)*conv_seq],
// the IKF_REWIND_FAST record), unchanged when j == W (every draft accepted); the resulting state is also written to the
// decode snapshot slot CTL[SNAP].
__global__ void __launch_bounds__(256) ikf_chain_rewind_k(float * conv, const float * steps, float * snap, const int32_t * ctl,
                                                          size_t conv_seq, int n_tok, int sn_tot, int W) {
    const int s = blockIdx.y;
    const int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int seq = c[IKF_CH_SEQ];
    const int j = 1 + c[IKF_CH_NACC];
    float * dc = conv + (size_t) seq * conv_seq;
    float * ds = snap + ((size_t) seq * sn_tot + (size_t) c[IKF_CH_SNAP]) * conv_seq;
    const bool cp = j < W;
    const float * src = cp ? steps + ((size_t) seq * n_tok + (size_t) (j - 1)) * conv_seq : dc;
    for (size_t e = (size_t) blockIdx.x * 256 + threadIdx.x; e < conv_seq; e += (size_t) gridDim.x * 256) {
        const float v = src[e];
        if (cp) dc[e] = v;
        ds[e] = v;
    }
}

// Oracle drafter: draft i of slot s = truth[s][P - BASE + 1 + i] (truth[s][0] is the anchor at BASE), draft k = hash(r, s) % W
// replaced by (truth + 1) % V. Reads 0 past the end of the truth stream (the engine sizes it so that never happens).
__global__ void __launch_bounds__(32) ikf_chain_oracle_k(int32_t * ctl, const int32_t * truth, int truth_len, int r, int S, int W, int V) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S) return;
    int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int off = c[IKF_CH_P] - c[IKF_CH_BASE];
    const int k = (int) (ikf_chain_hash((uint32_t) r, (uint32_t) s) % (uint32_t) W);
    for (int i = 0; i < W - 1; ++i) {
        const int q = off + 1 + i;
        int32_t d = q >= 0 && q < truth_len ? truth[(size_t) s * truth_len + q] : 0;
        if (i == k) d = (int32_t) (((uint32_t) d + 1u) % (uint32_t) V);
        c[IKF_CH_DRAFT + i] = d;
    }
}

// Draft-step inputs of every slot, from CTL (grid S, 256 threads, one block per slot). Writes:
//   anchor[s] = ANCH; tok_rows[s*E + e] = bf16 emb[ANCH*stride + e] widened to f32 (exact); pos[s*W + i] = P + i;
//   ring_idx[s] = P-1 < Pd ? s : S + s*2W + (P-1) % 2W; cnt0[s] = n_snap[s] + (P - Pd[s]);
//   SWA cells of the sequence: lo = max(0, P - n_swa), entry j = s*Rsz + (lo+j) % Rsz at cpos lo+j, cnt1[s] = P - lo;
//   first == 0 (inject the W rows of the previous round): p_old = P-1-NACC, row i has q = p_old + i and writes
//     inj_pos = q, inj_cell0 = resv[s*R + q - Pd[s]], inj_cell1 = s*Rsz + q % Rsz, inj_ring = S + s*2W + q % 2W.
// err bits (atomicOr): 1 resv index out of [0, R), 2 cnt0 > cap0, 4 SWA count > cap1, 8 negative anchor or position.
// Out-of-range entries are written as -1 (or clamped counts) so no kernel reads past its list.
__global__ void __launch_bounds__(256) ikf_chain_dft_prep_k(const int32_t * ctl, int S, int W, int first, const uint16_t * emb,
        size_t emb_stride, int E, const int32_t * Pd, const int32_t * n_snap, int cap0, int n_swa, int Rsz, int cap1,
        int32_t * anchor, float * tok_rows, int32_t * pos, int32_t * ring_idx, int32_t * cnt0, int32_t * swa_cell,
        int32_t * swa_cpos, int32_t * cnt1, const int32_t * resv, int R, int32_t * inj_pos, int32_t * inj_cell0,
        int32_t * inj_cell1, int64_t * inj_ring, int32_t * err) {
    const int s = blockIdx.x, t = threadIdx.x;
    const int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int P = c[IKF_CH_P], A = c[IKF_CH_ANCH], nacc = c[IKF_CH_NACC];
    const int pd = Pd[s];
    const int ns = n_snap[s];
    const int Wd = 2 * W;
    if (t == 0) {
        const int pm = P - 1 < 0 ? 0 : P - 1;
        uint32_t bad = (P < 1 || A < 0) ? 8u : 0u;
        anchor[s]   = A < 0 ? 0 : A;
        ring_idx[s] = (P - 1 < pd) ? s : S + s * Wd + pm % Wd;
        const int c0 = ns + (P - pd);
        if (c0 > cap0) bad |= 2u;
        cnt0[s] = c0 > cap0 ? cap0 : c0;
        const int lo = P - n_swa > 0 ? P - n_swa : 0;
        const int n1 = P - lo;
        if (n1 > cap1) bad |= 4u;
        cnt1[s] = n1 > cap1 ? cap1 : n1;
        if (bad) atomicOr((unsigned int *) err, bad);
    }
    // anchor embedding row: bf16 bits widened exactly (u16 << 16), A >= 0 (else zeros)
    const uint16_t * src = emb + (size_t) (A < 0 ? 0 : A) * emb_stride;
    for (int e = t; e < E; e += 256) {
        tok_rows[(size_t) s * E + e] = A < 0 ? 0.f : __uint_as_float((uint32_t) src[e] << 16);
    }
    for (int i = t; i < W; i += 256) {
        pos[s * W + i] = P + i;
    }
    // SWA cell list of the sequence (entries j < cnt1)
    const int lo = P - n_swa > 0 ? P - n_swa : 0;
    const int n1 = cnt1[s];
    for (int j = t; j < n1; j += 256) {
        swa_cell[(size_t) s * cap1 + j] = s * Rsz + (lo + j) % Rsz;
        swa_cpos[(size_t) s * cap1 + j] = lo + j;
    }
    if (!first) {
        const int pold = P - 1 - nacc;
        for (int i = t; i < W; i += 256) {
            const int q = pold + i;
            const int32_t tt = s * W + i;
            const int idx = q - pd;
            uint32_t bad = 0;
            if (q < 0) bad |= 8u;
            if (idx < 0 || idx >= R) bad |= 1u;
            if (bad) atomicOr((unsigned int *) err, bad);
            const int qq = q < 0 ? 0 : q;
            inj_pos[tt]   = q < 0 ? -1 : q;
            inj_cell0[tt] = (idx < 0 || idx >= R) ? -1 : resv[(size_t) s * R + idx];
            inj_cell1[tt] = s * Rsz + qq % Rsz;
            inj_ring[tt]  = (int64_t) (S + s * Wd + qq % Wd);
        }
    }
}

// Copies n rows: src row src_rows[i] -> dst row dst_rows[i], row_bytes each. mode 2: 16-byte vectors, 1: 4-byte, 0: bytes
// (chosen on the host from the alignment of both bases and row_bytes). Grid n, 256 threads.
template <typename V>
__global__ void __launch_bounds__(256) ikf_chain_rows_gather_k(char * dst, const char * src, const int32_t * src_rows,
                                                                const int32_t * dst_rows, size_t row_bytes) {
    const int i = blockIdx.x;
    const V * sr = (const V *) (src + (size_t) src_rows[i] * row_bytes);
    V * dr = (V *) (dst + (size_t) dst_rows[i] * row_bytes);
    const size_t nv = row_bytes / sizeof(V);
    for (size_t k = threadIdx.x; k < nv; k += blockDim.x) {
        dr[k] = sr[k];
    }
}

// CTL[DRAFT + i - 1] = out_ids[s*W + i] for i = 1..W-1 (grid S, 256 threads). out_ids: the drafter output rows (row 0 unused).
__global__ void __launch_bounds__(256) ikf_chain_dft_out_k(int32_t * ctl, const int32_t * out_ids, int W) {
    const int s = blockIdx.x;
    int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    for (int i = 1 + threadIdx.x; i < W; i += 256) {
        c[IKF_CH_DRAFT + i - 1] = out_ids[s * W + i];
    }
}

// ---- device sampler (ikf_chain_sample): llama chain top_k -> top_p -> min_p -> temp -> dist, one draw per row ----
// Same semantics as src/llama-sampler.cpp with canonical ties (logit desc, id asc). Kernel 1: IKF_SAMP_NB blocks per row,
// each keeps the top IKF_SAMP_K of its V slice. Kernel 2: one block per row merges them and draws (Gumbel-max).
#define IKF_SAMP_K        128     // max top_k on device
#define IKF_SAMP_NB       32      // blocks per row in kernel 1
#define IKF_SAMP_SLICE    8192    // max slice per block: V <= IKF_SAMP_NB * IKF_SAMP_SLICE
#define IKF_SAMP_NT       256     // threads per block (8 wave32)
#define IKF_SAMP_MAX_ROWS 32

__device__ float ikf_samp_cv[IKF_SAMP_MAX_ROWS * IKF_SAMP_NB * IKF_SAMP_K];
__device__ int   ikf_samp_ci[IKF_SAMP_MAX_ROWS * IKF_SAMP_NB * IKF_SAMP_K];

__device__ __forceinline__ uint32_t ikf_samp_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// Gumbel noise G = -log(E), E ~ Exp(1): same counter hash as ikf_gum_G (ik-engine-misc.cu)
__device__ __forceinline__ float ikf_samp_G(const uint64_t key, const int i) {
    const uint32_t k0 = (uint32_t) key, k1 = (uint32_t) (key >> 32);
    uint32_t h = (uint32_t) i * 0x9E3779B9u ^ k0;
    h = ikf_samp_fmix32(h);
    h ^= k1;
    h = ikf_samp_fmix32(h);
    float v = ((float) h + 0.5f) * 2.3283064365386963e-10f;
    v = v < 1.0f ? v : 0.99999994f;
    const float E = -log1pf(-v);
    return -logf(E);
}

// candidate order: larger value first, then lower id
__device__ __forceinline__ bool ikf_samp_better(const float v0, const int i0, const float v1, const int i1) {
    return v0 > v1 || (v0 == v1 && i0 < i1);
}

// Top IKF_SAMP_K of the n entries of sv (block of IKF_SAMP_NT threads, sv destroyed). id = ci[j] or base + j.
// ov/oi receive the sorted result; id -1 marks a non-finite entry. Ends with a barrier.
__device__ void ikf_samp_extract(float * sv, const int * ci, int base, int n, float * ov, int * oi, float * wv, int * wi,
                                 int * wj) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    for (int it = 0; it < IKF_SAMP_K; ++it) {
        float bv = -__builtin_inff();
        int   bi = 0x7fffffff, bj = -1;
        for (int j = t; j < n; j += IKF_SAMP_NT) {
            const int id = ci ? ci[j] : base + j;
            const float v = sv[j];
            if (ikf_samp_better(v, id, bv, bi)) {
                bv = v;
                bi = id;
                bj = j;
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float v2 = __shfl_xor(bv, o, 32);
            const int   i2 = __shfl_xor(bi, o, 32);
            const int   j2 = __shfl_xor(bj, o, 32);
            if (ikf_samp_better(v2, i2, bv, bi)) {
                bv = v2;
                bi = i2;
                bj = j2;
            }
        }
        if (lane == 0) {
            wv[w] = bv;
            wi[w] = bi;
            wj[w] = bj;
        }
        __syncthreads();
        if (t == 0) {
            float gv = wv[0];
            int   gi = wi[0], gj = wj[0];
            for (int q = 1; q < IKF_SAMP_NT / 32; ++q) {
                if (ikf_samp_better(wv[q], wi[q], gv, gi)) {
                    gv = wv[q];
                    gi = wi[q];
                    gj = wj[q];
                }
            }
            if (gj >= 0) {
                sv[gj] = -__builtin_inff();
            }
            ov[it] = gv;
            oi[it] = gv > -__builtin_inff() ? gi : -1;
        }
        __syncthreads();
    }
}

// Kernel 1: row r, slice c of V. Non-finite logits (NaN, -inf) are treated as -inf and never win.
__global__ void __launch_bounds__(IKF_SAMP_NT) ikf_samp_k1(const float * logits, int64_t ld, int V) {
    __shared__ float sv[IKF_SAMP_SLICE];
    __shared__ float ov[IKF_SAMP_K];
    __shared__ int   oi[IKF_SAMP_K];
    __shared__ float wv[IKF_SAMP_NT / 32];
    __shared__ int   wi[IKF_SAMP_NT / 32];
    __shared__ int   wj[IKF_SAMP_NT / 32];
    const int c = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    const float * x = logits + (size_t) r * (size_t) ld;
    const int per = (V + IKF_SAMP_NB - 1) / IKF_SAMP_NB;
    const int i0 = c * per;
    const int n = max(0, min(V, i0 + per) - i0);
    for (int j = t; j < n; j += IKF_SAMP_NT) {
        const float l = x[i0 + j];
        sv[j] = l > -__builtin_inff() ? l : -__builtin_inff();
    }
    __syncthreads();
    ikf_samp_extract(sv, nullptr, i0, n, ov, oi, wv, wi, wj);
    const size_t o = ((size_t) r * IKF_SAMP_NB + c) * IKF_SAMP_K;
    for (int it = t; it < IKF_SAMP_K; it += IKF_SAMP_NT) {
        ikf_samp_cv[o + it] = ov[it];
        ikf_samp_ci[o + it] = oi[it];
    }
}

// One draw from the sorted top-k list (thread 0). Returns -1 for invalid params or no finite logit.
__device__ int32_t ikf_samp_pick(const float * ov, const int * oi, const ikf_samp_params p, const uint64_t key) {
    if (p.top_k < 1 || p.top_k > IKF_SAMP_K || p.temp != p.temp || p.top_p != p.top_p || p.min_p != p.min_p) {
        return -1;
    }
    int n = 0;
    while (n < p.top_k && ov[n] > -__builtin_inff()) {
        ++n;
    }
    if (n == 0) {
        return -1;
    }
    if (p.top_p < 1.0f) {   // llama_sampler_top_p_apply: softmax (T = 1) over the top-k set, shortest prefix with cum >= top_p
        float pr[IKF_SAMP_K];
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            pr[i] = expf(ov[i] - ov[0]);
            sum  += pr[i];
        }
        float cum = 0.0f;
        for (int i = 0; i < n; ++i) {
            cum += pr[i] / sum;
            if (cum >= p.top_p) {
                n = i + 1;
                break;
            }
        }
    }
    if (p.min_p > 0.0f) {   // llama_sampler_min_p_apply: keep logit >= max + log(min_p) (prefix of the sorted list)
        const float thr = ov[0] + logf(p.min_p);
        int m = 1;
        while (m < n && ov[m] >= thr) {
            ++m;
        }
        n = m;
    }
    if (p.temp <= 0.0f) {
        return oi[0];
    }
    int   best = -1;
    float bs   = -__builtin_inff();
    for (int i = 0; i < n; ++i) {
        const float s = ov[i] / p.temp + ikf_samp_G(key, oi[i]);
        if (best < 0 || s > bs) {
            bs   = s;
            best = i;
        }
    }
    return oi[best];
}

// Kernel 2: merge the NB per-slice lists of row r and draw with the row parameters.
__global__ void __launch_bounds__(IKF_SAMP_NT) ikf_samp_k2(const ikf_samp_params * prm, const uint64_t * keys, int32_t * out) {
    constexpr int M = IKF_SAMP_NB * IKF_SAMP_K;
    __shared__ float sv[M];
    __shared__ int   si[M];
    __shared__ float ov[IKF_SAMP_K];
    __shared__ int   oi[IKF_SAMP_K];
    __shared__ float wv[IKF_SAMP_NT / 32];
    __shared__ int   wi[IKF_SAMP_NT / 32];
    __shared__ int   wj[IKF_SAMP_NT / 32];
    const int r = blockIdx.x, t = threadIdx.x;
    for (int j = t; j < M; j += IKF_SAMP_NT) {
        sv[j] = ikf_samp_cv[(size_t) r * M + j];
        si[j] = ikf_samp_ci[(size_t) r * M + j];
    }
    __syncthreads();
    ikf_samp_extract(sv, si, 0, M, ov, oi, wv, wi, wj);
    if (t == 0) {
        out[r] = ikf_samp_pick(ov, oi, prm[r], keys[r]);
    }
}

// Stream keys of the sampled rows: key[s*W + i] = splitmix64(seed[s] ^ splitmix64(P_s + i)), P_s = CTL position of the batch.
__device__ __forceinline__ uint64_t ikf_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__global__ void __launch_bounds__(256) ikf_chain_keys_k(const int32_t * ctl, const uint64_t * seeds, int W, uint64_t * keys) {
    const int s = blockIdx.x, i = threadIdx.x;
    if (i >= W) {
        return;
    }
    const int32_t P = ctl[(size_t) s * IKF_CH_CTL + IKF_CH_P];
    keys[(size_t) s * W + i] = ikf_splitmix64(seeds[s] ^ ikf_splitmix64((uint64_t) (P + i)));
}

// ---- prompt lookup (IKF_CHAIN_LOOKUP): n-gram copy drafter over the committed history of the ring sequences ----
// th[seq * cap + pos] = committed token at pos, len[seq] = committed length. For a slot with P = CTL[P] and anchor A = CTL[ANCH]
// the virtual stream is V(i) = th[seq][i] for i < P and V(P) = A. Key = V(P-n .. P) (n + 1 tokens, the last n committed tokens
// and the anchor). A candidate start m (m + n <= P - 1) matches when V(m .. m + n) == key; its match length is the backward
// extension from the anchor (at least n + 1, capped at IKF_CH_LK_CAP). The most recent candidate with length >= min_match wins.
// Drafts: draft i = V(m + n + 1 + i) for i < W - 1 while that index is <= P; the other draft words keep the drafter's values.
#define IKF_CH_LK_CAP 64
#define IKF_CH_LK_NT  1024

// Appends the committed tokens of the round just accepted (grid S, 32 threads; after ikf_chain_accept): batch rows 0..NACC of
// the slot (anchor and accepted drafts) at positions pold..pold + NACC, pold = P - 1 - NACC (accept moved P to P + 1 + NACC).
// len[seq] = P. dft = the batch tokens of the round (DFT, S x W).
__global__ void __launch_bounds__(32) ikf_chain_hist_k(int32_t * ctl, const int32_t * dft, int32_t * th, int32_t * len,
                                                       size_t cap, int W) {
    const int s = blockIdx.x;
    int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int seq = c[IKF_CH_SEQ], P = c[IKF_CH_P], nacc = c[IKF_CH_NACC];
    const int pold = P - 1 - nacc;
    for (int i = threadIdx.x; i <= nacc && i < W; i += 32) {
        const int q = pold + i;
        if (q >= 0 && (size_t) q < cap) th[(size_t) seq * cap + q] = dft[s * W + i];
    }
    if (threadIdx.x != 0) return;
    len[seq] = P;
    // lookup rows: trials are the draft words 0 .. min(NACC, W-2), accepts the trials below NACC
    if (c[IKF_CH_LK] == 1) {
        const int nt = (nacc < W - 2 ? nacc : W - 2) + 1;
        c[IKF_CH_LKT] += nt;
        c[IKF_CH_LKA] += nacc < nt ? nacc : nt;
    }
}

// Lookup drafter (grid S, IKF_CH_LK_NT threads, one block per slot; after the drafter's evD, before ikf_chain_build).
// cnt[0] counts the slots that drafted from the history, cnt[1] the slots whose history length != P.
// prob (nullable, device [S][prob_ld]): the drafter's probability of draft i, row s * prob_ld + i. Non-null = priced: the
// history drafts are used only when E_L > E_D (see below); null = the plain rule (any match >= min_match).
__global__ void __launch_bounds__(IKF_CH_LK_NT) ikf_chain_lookup_k(int32_t * ctl, const int32_t * th, const int32_t * len, size_t cap,
                                                                    int W, int n, int min_match, int32_t * cnt, const float * prob,
                                                                    int prob_ld) {
    __shared__ int sb;
    const int s = blockIdx.x, t = threadIdx.x;
    int32_t * c = ctl + (size_t) s * IKF_CH_CTL;
    const int seq = c[IKF_CH_SEQ], P = c[IKF_CH_P], anc = c[IKF_CH_ANCH];
    if (t == 0) c[IKF_CH_LK] = 0;
    if (P < n + 1 || anc < 0) return;   // block-uniform: no history to key on
    if (len[seq] != P) {
        if (t == 0) {
            c[IKF_CH_LK] = 2;
            atomicAdd(&cnt[1], 1);
        }
        return;
    }
    const int32_t * h = th + (size_t) seq * cap;
    if (t == 0) sb = -1;
    __syncthreads();
    // most recent candidate first: each thread scans its own descending stride and stops at its first qualifying start
    int best = -1;
    for (int m = P - n - 1 - t; m >= 0; m -= IKF_CH_LK_NT) {
        bool ok = true;
        for (int k = 0; k <= n && ok; ++k) {
            const int32_t want = k < n ? h[P - n + k] : anc;
            ok = h[m + k] == want;
        }
        if (!ok) continue;
        int l = n + 1;   // backward extension: V(m + n - j) == V(P - j) for j = l, capped
        while (l < IKF_CH_LK_CAP && m + n - l >= 0 && P - l >= 0 && h[m + n - l] == h[P - l]) ++l;
        if (l >= min_match) {
            best = m;
            break;
        }
    }
    if (best >= 0) atomicMax(&sb, best);
    __syncthreads();
    if (t != 0 || sb < 0) return;
    if (prob) {
        // priced: E_D = sum_k prod_{i<k} q(prob_i) over the drafter rows, E_L = sum_{k<=L} r^k with L the lookup draft count and
        // r = (acc + 0.6) / (trl + 2) of this slot. q(p) = p (raw probability, v1). Lookup only when E_L > E_D.
        int L = 0;
        for (int i = 0; i < W - 1 && sb + n + 1 + i <= P; ++i) ++L;
        float ed = 0.0f, pd = 1.0f;
        for (int i = 0; i < W - 1; ++i) {
            pd *= prob[(size_t) s * prob_ld + i];
            ed += pd;
        }
        const float r = ((float) c[IKF_CH_LKA] + 0.6f) / ((float) c[IKF_CH_LKT] + 2.0f);
        float el = 0.0f, pl = 1.0f;
        for (int k = 0; k < L; ++k) {
            pl *= r;
            el += pl;
        }
        if (!(el > ed)) return;
    }
    for (int i = 0; i < W - 1; ++i) {
        const int f = sb + n + 1 + i;   // V(f): f < P is committed, f == P is the anchor
        if (f > P) break;
        c[IKF_CH_DRAFT + i] = f < P ? h[f] : anc;
    }
    c[IKF_CH_LK] = 1;
    atomicAdd(&cnt[0], 1);
}

} // namespace

extern "C" {

// Device sampler for n_rows <= IKF_SAMP_MAX_ROWS rows: row r = logits + r * ld, V logits each. prm[r] and keys[r] are the
// parameters and the stream key of row r (device arrays). out[r] = the drawn id, -1 for invalid params (top_k outside
// [1, IKF_SAMP_K], NaN params) or no finite logit. The draw is a Gumbel-max over the survivors, so the realisation differs
// from llama's mt19937 dist but the distribution is the same. Stream-ordered, host-sync free.
bool ikf_chain_sample(const float * logits, int64_t ld, int n_rows, int V, const ikf_samp_params * prm, const uint64_t * keys,
                      int32_t * out, void * stream) {
    if (!logits || !prm || !keys || !out || n_rows <= 0 || n_rows > IKF_SAMP_MAX_ROWS || V <= 0 ||
        V > IKF_SAMP_NB * IKF_SAMP_SLICE || ld < V) {
        return false;
    }
    hipLaunchKernelGGL(ikf_samp_k1, dim3(IKF_SAMP_NB, (unsigned) n_rows), dim3(IKF_SAMP_NT), 0, (hipStream_t) stream, logits, ld, V);
    hipLaunchKernelGGL(ikf_samp_k2, dim3((unsigned) n_rows), dim3(IKF_SAMP_NT), 0, (hipStream_t) stream, prm, keys, out);
    return hipGetLastError() == hipSuccess;
}

// Sampler keys of S slots of W rows (see ikf_chain_keys_k): ctl = CTL rows (P read from IKF_CH_P), seeds device [S], keys device
// [S*W]. Call before ikf_chain_accept (accept moves P). Stream-ordered, host-sync free.
bool ikf_chain_keys(const int32_t * ctl, const uint64_t * seeds, int S, int W, uint64_t * keys, void * stream) {
    if (!ctl || !seeds || !keys || S <= 0 || W <= 0 || W > IKF_SAMP_NT) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_keys_k, dim3((unsigned) S), dim3(IKF_SAMP_NT), 0, (hipStream_t) stream, ctl, seeds, W, keys);
    return hipGetLastError() == hipSuccess;
}

// A1 (see ikf_chain_accept_k). ids: device [S*W] argmax of the batch rows; dft: the batch tokens; rec (nullable): device
// [S][W + 2] record of this round. eog: device list of EOG ids (n_eog <= IKF_CH_MAX_EOG).
bool ikf_chain_accept(const int32_t * ids, const int32_t * dft, int32_t * ctl, const int32_t * eog, int n_eog, int S, int W,
                      int sn_dec, int32_t * rec, hipStream_t st) {
    if (S <= 0 || W < 2 || W - 1 > IKF_CH_CTL - IKF_CH_DRAFT || S * W > IKF_MS_T || n_eog < 0 || n_eog > IKF_CH_MAX_EOG ||
        (n_eog > 0 && !eog) || sn_dec <= 0) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_accept_k, dim3(1), dim3(32), 0, st, ids, dft, ctl, eog, n_eog, S, W, sn_dec, rec);
    return hipGetLastError() == hipSuccess;
}

// A2 (see ikf_chain_build_k). ms: the device MS | TOK | POS block of the card; idx, dft (nullable): IDX and the batch-token
// copy read by A1 (device 0 only); emb_src: bf16 token table readable by this device (device copy or mapped host memory).
bool ikf_chain_build(const int32_t * ctl, int32_t * ms, int32_t * idx, const void * emb_src, size_t emb_stride, uint16_t * emb_dst,
                     int32_t * dft, int S, int W, int D, hipStream_t st) {
    if (S <= 0 || W < 2 || W - 1 > IKF_CH_CTL - IKF_CH_DRAFT || S * W > IKF_MS_T || D <= 0 || !ms || !emb_src || !emb_dst) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_build_k, dim3(S * W), dim3(256), 0, st, ctl, ms, idx, (const uint16_t *) emb_src, emb_stride,
                       emb_dst, dft, W, D);
    return hipGetLastError() == hipSuccess;
}

// A3 (see ikf_chain_rewind_k). conv / steps / snap: one arena's bases (sequence 0); conv_seq floats per sequence.
bool ikf_chain_rewind(float * conv, const float * steps, float * snap, const int32_t * ctl, size_t conv_seq, int n_tok, int sn_tot,
                      int W, int S, hipStream_t st) {
    if (S <= 0 || W < 2 || W > n_tok || conv_seq == 0 || sn_tot <= 0 || !conv || !steps || !snap) {
        return false;
    }
    size_t nb = (conv_seq + 255) / 256;
    if (nb > 256) nb = 256;
    hipLaunchKernelGGL(ikf_chain_rewind_k, dim3((unsigned) nb, S), dim3(256), 0, st, conv, steps, snap, ctl, conv_seq, n_tok,
                       sn_tot, W);
    return hipGetLastError() == hipSuccess;
}

// Oracle drafter (see ikf_chain_oracle_k): writes CTL[DRAFT..] of round r from truth [S][truth_len].
bool ikf_chain_oracle(int32_t * ctl, const int32_t * truth, int truth_len, int r, int S, int W, int V, hipStream_t st) {
    if (S <= 0 || W < 2 || W - 1 > IKF_CH_CTL - IKF_CH_DRAFT || truth_len <= 0 || V <= 1 || !truth) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_oracle_k, dim3(1), dim3(32), 0, st, ctl, truth, truth_len, r, S, W, V);
    return hipGetLastError() == hipSuccess;
}

// Draft-step inputs from CTL (see ikf_chain_dft_prep_k). emb_bf16: bf16 token rows, emb_stride_elems elements apart, E used.
// Pd, n_snap [S]; cap0 / cap1: list capacities (cnt0 / SWA count are checked against them); n_swa: SWA window; Rsz: SWA
// ring rows per slot. resv [S][R] (device) is read only when first == 0; R = its row length. err: device int32 word,
// OR-ed with the error bits (never cleared here). All outputs are device arrays of the layouts listed in the kernel.
bool ikf_chain_dft_prep(const int32_t * ctl, int S, int W, int first, const uint16_t * emb_bf16, size_t emb_stride_elems, int E,
                        const int32_t * Pd, const int32_t * n_snap, int cap0, int n_swa, int Rsz, int cap1,
                        int32_t * anchor, float * tok_rows, int32_t * pos, int32_t * ring_idx, int32_t * cnt0,
                        int32_t * swa_cell, int32_t * swa_cpos, int32_t * cnt1,
                        const int32_t * resv, int R, int32_t * inj_pos, int32_t * inj_cell0, int32_t * inj_cell1,
                        int64_t * inj_ring, int32_t * err, void * stream) {
    if (!ctl || S <= 0 || W < 2 || E <= 0 || !emb_bf16 || emb_stride_elems < (size_t) E || !Pd || !n_snap ||
        cap0 <= 0 || n_swa <= 0 || Rsz <= 0 || cap1 <= 0 || !anchor || !tok_rows || !pos || !ring_idx || !cnt0 ||
        !swa_cell || !swa_cpos || !cnt1 || !err) {
        return false;
    }
    if (!first && (!resv || R <= 0 || !inj_pos || !inj_cell0 || !inj_cell1 || !inj_ring)) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_dft_prep_k, dim3((unsigned) S), dim3(256), 0, (hipStream_t) stream, ctl, S, W, first,
                       (const uint16_t *) emb_bf16, emb_stride_elems, E, Pd, n_snap, cap0, n_swa, Rsz, cap1, anchor, tok_rows,
                       pos, ring_idx, cnt0, swa_cell, swa_cpos, cnt1, resv, R, inj_pos, inj_cell0, inj_cell1, inj_ring, err);
    return hipGetLastError() == hipSuccess;
}

// Row gather: dst row dst_rows[i] = src row src_rows[i] (row_bytes each, n rows). Vector copies when both bases and the
// row size allow 16 / 4 bytes. n == 0 is a no-op.
bool ikf_chain_rows_gather(void * dst, const void * src, const int32_t * src_rows, const int32_t * dst_rows, int n,
                           size_t row_bytes, void * stream) {
    if (n < 0 || !dst || !src || !src_rows || !dst_rows) {
        return false;
    }
    if (n == 0 || row_bytes == 0) {
        return true;
    }
    const uintptr_t al = (uintptr_t) dst | (uintptr_t) src;
    hipStream_t st = (hipStream_t) stream;
    if (row_bytes % 16 == 0 && (al & 15) == 0) {
        hipLaunchKernelGGL(ikf_chain_rows_gather_k<uint4>, dim3((unsigned) n), dim3(256), 0, st, (char *) dst,
                           (const char *) src, src_rows, dst_rows, row_bytes);
    } else if (row_bytes % 4 == 0 && (al & 3) == 0) {
        hipLaunchKernelGGL(ikf_chain_rows_gather_k<uint32_t>, dim3((unsigned) n), dim3(256), 0, st, (char *) dst,
                           (const char *) src, src_rows, dst_rows, row_bytes);
    } else {
        hipLaunchKernelGGL(ikf_chain_rows_gather_k<uint8_t>, dim3((unsigned) n), dim3(256), 0, st, (char *) dst,
                           (const char *) src, src_rows, dst_rows, row_bytes);
    }
    return hipGetLastError() == hipSuccess;
}

// CTL draft words from the drafter output: CTL[s][DRAFT + i - 1] = out_ids[s*W + i], i = 1..W-1 (see ikf_chain_dft_out_k).
bool ikf_chain_dft_out(int32_t * ctl, const int32_t * out_ids, int S, int W, void * stream) {
    if (!ctl || !out_ids || S <= 0 || W < 2 || W - 1 > IKF_CH_CTL - IKF_CH_DRAFT) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_dft_out_k, dim3((unsigned) S), dim3(256), 0, (hipStream_t) stream, ctl, out_ids, W);
    return hipGetLastError() == hipSuccess;
}

// IKF_CHAIN_LOOKUP history append (see ikf_chain_hist_k): th [4][cap] and len [4] device arrays (ring sequences). Call after
// ikf_chain_accept of the round, with the round's batch tokens dft.
bool ikf_chain_hist(int32_t * ctl, const int32_t * dft, int32_t * th, int32_t * len, size_t cap, int S, int W, void * stream) {
    if (!ctl || !dft || !th || !len || cap == 0 || S <= 0 || W < 2 || W - 1 > IKF_CH_LK - IKF_CH_DRAFT) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_hist_k, dim3((unsigned) S), dim3(32), 0, (hipStream_t) stream, ctl, dft, th, len, cap, W);
    return hipGetLastError() == hipSuccess;
}

// IKF_CHAIN_LOOKUP drafter (see ikf_chain_lookup_k): n = key length (1..16), min_match = least backward match (1..IKF_CH_LK_CAP).
// cnt: device int32 [2] (cumulative counters, zeroed by the caller). Call after the drafter round, before ikf_chain_build.
// prob: nullable device [S][prob_ld] drafter probabilities (priced lookup; prob_ld >= W - 1), null = unpriced.
bool ikf_chain_lookup(int32_t * ctl, const int32_t * th, const int32_t * len, size_t cap, int S, int W, int n, int min_match,
                      int32_t * cnt, const float * prob, int prob_ld, void * stream) {
    if (!ctl || !th || !len || !cnt || cap == 0 || S <= 0 || W < 2 || W - 1 > IKF_CH_LK - IKF_CH_DRAFT || n < 1 || n > 16 ||
        min_match < 1 || min_match > IKF_CH_LK_CAP || (prob && prob_ld < W - 1)) {
        return false;
    }
    hipLaunchKernelGGL(ikf_chain_lookup_k, dim3((unsigned) S), dim3(IKF_CH_LK_NT), 0, (hipStream_t) stream, ctl, th, len, cap, W, n,
                       min_match, cnt, prob, prob_ld);
    return hipGetLastError() == hipSuccess;
}

// ---- bench runtime helpers ----

// event with timing enabled (the engine's ikf_event_new events have timing disabled); free with ikf_event_free
void * ikf_chain_tev_new(void) {
    hipEvent_t e = nullptr;
    return hipEventCreate(&e) == hipSuccess ? (void *) e : nullptr;
}

// milliseconds between two completed timed events (host waits for b); 0 on success
int ikf_chain_tev_ms(void * a, void * b, float * ms) {
    if (!a || !b || !ms || hipEventSynchronize((hipEvent_t) b) != hipSuccess) return -1;
    return hipEventElapsedTime(ms, (hipEvent_t) a, (hipEvent_t) b) == hipSuccess ? 0 : -1;
}

// Makes the host range [p, p + n) readable by every device. *mode: 1 = registered in place (page-aligned enclosing range,
// read-only when supported), 3 = already pinned and mapped (nothing to undo), 2 = a pinned mapped copy was made (the
// return value). Returns the host pointer to pass to ikf_chain_host_devptr / ikf_chain_host_unmap, or nullptr.
void * ikf_chain_host_map(void * p, size_t n, int * mode) {
    if (!p || n == 0 || !mode) return nullptr;
    const uintptr_t pg = 4096;
    const uintptr_t b = (uintptr_t) p & ~(pg - 1), e = ((uintptr_t) p + n + pg - 1) & ~(pg - 1);
    const unsigned fl[2] = { hipHostRegisterPortable | hipHostRegisterMapped | hipHostRegisterReadOnly,
                             hipHostRegisterPortable | hipHostRegisterMapped };
    for (unsigned f : fl) {
        if (hipHostRegister((void *) b, (size_t) (e - b), f) == hipSuccess) {
            *mode = 1;
            return p;
        }
        (void) hipGetLastError();
    }
    void * d = nullptr;
    if (hipHostGetDevicePointer(&d, p, 0) == hipSuccess && d) {
        *mode = 3;
        return p;
    }
    (void) hipGetLastError();
    void * h = nullptr;
    if (hipHostMalloc(&h, n, hipHostMallocPortable | hipHostMallocMapped) != hipSuccess || !h) {
        (void) hipGetLastError();
        return nullptr;
    }
    if (hipMemcpy(h, p, n, hipMemcpyHostToHost) != hipSuccess) {
        (void) hipHostFree(h);
        (void) hipGetLastError();
        return nullptr;
    }
    *mode = 2;
    return h;
}

// device pointer of a mapped host pointer for the current device, or nullptr
void * ikf_chain_host_devptr(void * h) {
    void * d = nullptr;
    if (!h || hipHostGetDevicePointer(&d, h, 0) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    return d;
}

// undoes ikf_chain_host_map (h and mode as returned / set by it)
void ikf_chain_host_unmap(void * h, int mode) {
    if (!h) return;
    if (mode == 1) {
        const uintptr_t b = (uintptr_t) h & ~(uintptr_t) 4095;
        (void) hipHostUnregister((void *) b);
    } else if (mode == 2) {
        (void) hipHostFree(h);
    }
    (void) hipGetLastError();
}

} // extern "C"

// Streaming-read benchmark kernel (tests/test-rfp-gemv-bench BENCH_MODE=read): 16-byte grid-stride loads over up to 8
// segments, XOR-accumulated per block and written to out[block] so the loads cannot be removed.
#define IKF_BR_THREADS 256
#define IKF_BR_SEGS 8
struct ikf_br_segs { const uint4 * p[IKF_BR_SEGS]; size_t n16[IKF_BR_SEGS]; int n; };
__global__ void __launch_bounds__(IKF_BR_THREADS) ikf_bench_read_k(ikf_br_segs rs, uint32_t * out) {
    __shared__ uint32_t sh[IKF_BR_THREADS];
    uint32_t acc = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (int s = 0; s < rs.n; ++s) {
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < rs.n16[s]; i += stride) {
            const uint4 v = rs.p[s][i];
            acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) sh[threadIdx.x] ^= sh[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = sh[0];
}

extern "C" bool ikf_bench_read(const void * const * segs, const size_t * n16, int nseg, int blocks, uint32_t * out, void * stream) {
    if (nseg <= 0 || nseg > IKF_BR_SEGS || blocks <= 0 || !out) return false;
    ikf_br_segs rs = {};
    rs.n = nseg;
    for (int i = 0; i < nseg; ++i) { rs.p[i] = (const uint4 *) segs[i]; rs.n16[i] = n16[i]; }
    hipLaunchKernelGGL(ikf_bench_read_k, dim3((unsigned) blocks), dim3(IKF_BR_THREADS), 0, (hipStream_t) stream, rs, out);
    return hipGetLastError() == hipSuccess;
}

// ---- IKF_HEAD_SPLIT: LM head vocab split across the two TP cards (chain rounds, greedy) ----
// Device 0 holds the head rows [0, V0), device 1 rows [V0, V). Each card computes its logits slice (softcapped) and the
// per-row argmax of its slice with the rule of ikf_argmax_k (larger value wins, ties to the lower index, NaN / -inf never
// win). Device 1's last block per row writes {value, id + V0} and then a stamp into rec[row] (device-0 fine-grained memory,
// system-scope release); device 0's merge (last block per row) waits for the stamp it expects and takes the better of the
// two with the same rule (device 0's ids are lower, so it wins ties): the same id as ikf_argmax_rows over the full row.
// Stamps: per-row counters (one copy per device, __device__), advanced by the last block of each row: both cards advance
// row r once per launch covering r, so they stay in lockstep; ikf_hs_reset zeroes the current device's copy.
#define IKF_HS_S 16
#define IKF_HS_MAXR 64
struct ikf_hs_rec { float v; int32_t i; uint32_t stamp; uint32_t pad; };
__device__ float        ikf_hs_v[IKF_HS_MAXR * IKF_HS_S];
__device__ int          ikf_hs_i[IKF_HS_MAXR * IKF_HS_S];
__device__ unsigned int ikf_hs_ctr[IKF_HS_MAXR];
__device__ unsigned int ikf_hs_seq[IKF_HS_MAXR];

__device__ __forceinline__ void ikf_hs_elem(float & bv, int & bi, float v, int i) {
    if (v > bv || (v == bv && v > -__builtin_inff() && i < bi)) { bv = v; bi = i; }
}
__device__ __forceinline__ void ikf_hs_take(float & bv, int & bi, float v, int i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

// partial (max, first index) of block c of row `row` over x[0..n) (plain scalar loads: n need not be aligned); returns true
// in thread 0 of the row's last block, with (bv, bi) the row's result
__device__ __forceinline__ bool ikf_hs_row(const float * x, int n, int row, float & bv, int & bi) {
    __shared__ float sv[256];
    __shared__ int   si[256];
    __shared__ int   s_last;
    const int c = blockIdx.x, t = threadIdx.x;
    const int per = (n + IKF_HS_S - 1) / IKF_HS_S;
    const int i0 = c * per, i1 = min(n, i0 + per);
    float best = -__builtin_inff();
    int   b    = 0x7fffffff;
    for (int i = i0 + t; i < i1; i += 256) ikf_hs_elem(best, b, x[i], i);
    sv[t] = best;
    si[t] = b;
    __syncthreads();
    for (int s2 = 128; s2 > 0; s2 >>= 1) {
        if (t < s2) ikf_hs_take(sv[t], si[t], sv[t + s2], si[t + s2]);
        __syncthreads();
    }
    if (t == 0) {
        ikf_hs_v[row * IKF_HS_S + c] = sv[0];
        ikf_hs_i[row * IKF_HS_S + c] = si[0];
        __threadfence();
        const unsigned int prev = __hip_atomic_fetch_add(&ikf_hs_ctr[row], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = prev + 1u == (unsigned int) IKF_HS_S;
    }
    __syncthreads();
    if (!s_last || t != 0) return false;
    __threadfence();
    bv = -__builtin_inff();
    bi = 0x7fffffff;
    for (int k = 0; k < IKF_HS_S; ++k)
        ikf_hs_take(bv, bi, ((const volatile float *) ikf_hs_v)[row * IKF_HS_S + k], ((const volatile int *) ikf_hs_i)[row * IKF_HS_S + k]);
    __hip_atomic_store(&ikf_hs_ctr[row], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return true;
}

__global__ void __launch_bounds__(256) ikf_hs_push_k(const float * L, int ld, int n, int off, ikf_hs_rec * rec) {
    const int row = blockIdx.y;
    float bv; int bi;
    if (!ikf_hs_row(L + (size_t) row * ld, n, row, bv, bi)) return;
    const unsigned int stamp = ikf_hs_seq[row] + 1u;
    ikf_hs_seq[row] = stamp;
    ikf_hs_rec * r = rec + row;
    r->v = bv;
    r->i = bi == 0x7fffffff ? 0x7fffffff : bi + off;
    __threadfence_system();
    __hip_atomic_store(&r->stamp, stamp, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void __launch_bounds__(256) ikf_hs_merge_k(const float * L, int ld, int n, const ikf_hs_rec * rec, int32_t * out,
                                                      unsigned int * err) {
    const int row = blockIdx.y;
    float bv; int bi;
    if (!ikf_hs_row(L + (size_t) row * ld, n, row, bv, bi)) return;
    const unsigned int stamp = ikf_hs_seq[row] + 1u;
    ikf_hs_seq[row] = stamp;
    const ikf_hs_rec * r = rec + row;
    const unsigned long long t0 = (unsigned long long) wall_clock64();
    bool ok = true;
    while (__hip_atomic_load(&r->stamp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != stamp) {
        if ((unsigned long long) wall_clock64() - t0 > 200000000ull) { ok = false; break; }   // 2 s at 100 MHz
        __builtin_amdgcn_s_sleep(1);
    }
    if (ok) {
        const float v1 = __hip_atomic_load(&r->v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const int   i1 = __hip_atomic_load(&r->i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        ikf_hs_take(bv, bi, v1, i1);
    } else if (err) {
        atomicAdd(err, 1u);
    }
    out[row] = bi == 0x7fffffff ? 0 : bi;
}

__global__ void ikf_hs_reset_k() {
    for (int i = threadIdx.x; i < IKF_HS_MAXR; i += blockDim.x) { ikf_hs_seq[i] = 0u; ikf_hs_ctr[i] = 0u; }
}

// device 1: argmax of L[row][0..n) (row stride ld) for rows 0..T-1 -> rec[row] = {max, id + off, stamp} (rec: device-0 memory)
extern "C" bool ikf_hs_push(const float * L, int ld, int n, int off, int T, void * rec, void * stream) {
    if (!L || !rec || n <= 0 || T <= 0 || T > IKF_HS_MAXR || ld < n) return false;
    hipLaunchKernelGGL(ikf_hs_push_k, dim3(IKF_HS_S, (unsigned) T), dim3(256), 0, (hipStream_t) stream, L, ld, n, off,
                       (ikf_hs_rec *) rec);
    return hipGetLastError() == hipSuccess;
}
// device 0: argmax of L[row][0..n) merged with device 1's rec[row] -> out[row] (full-vocab argmax id); err counts timeouts
extern "C" bool ikf_hs_merge(const float * L, int ld, int n, int T, const void * rec, int32_t * out, unsigned int * err, void * stream) {
    if (!L || !rec || !out || n <= 0 || T <= 0 || T > IKF_HS_MAXR || ld < n) return false;
    hipLaunchKernelGGL(ikf_hs_merge_k, dim3(IKF_HS_S, (unsigned) T), dim3(256), 0, (hipStream_t) stream, L, ld, n,
                       (const ikf_hs_rec *) rec, out, err);
    return hipGetLastError() == hipSuccess;
}
// zeroes the current device's stamps (call on both devices with nothing in flight)
extern "C" bool ikf_hs_reset(void * stream) {
    hipLaunchKernelGGL(ikf_hs_reset_k, dim3(1), dim3(64), 0, (hipStream_t) stream);
    return hipGetLastError() == hipSuccess;
}
