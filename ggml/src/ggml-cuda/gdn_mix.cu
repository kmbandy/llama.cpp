// GGML_OP_GDN_MIX on CUDA/HIP (see ggml.h): the qwen4exp GatedDeltaNet token mixer as one launch.
// Replaces the decode op chain gate/beta -> conv (+ conv state write) -> q/k l2 norm -> delta-rule scan
// on the gathered recurrent state -> gated rmsnorm and sigmoid(z) gate.
// Grid: (NVH value heads, n_seqs). Block: 256 threads. Math matches the ggml op chain and the CPU
// reference (ggml_compute_forward_gdn_mix_f32 in ggml-cpu/ops.cpp); f32 throughout.
// Heads are fixed at HK = HV = 128 and CK = 4 (see ggml_cuda_gdn_mix_supported).
#include "common.cuh"

#include <cstring>

#define GDN_MIX_BS    256
#define GDN_MIX_MAXT  18     // max tokens per sequence in one launch
#define GDN_MIX_HK    128
#define GDN_MIX_HV    128
#define GDN_MIX_CK    4
#define GDN_MIX_CS    3      // conv state columns (CK - 1)

struct gdn_mix_args {
    const char * qkv;  int64_t qkv_nb1, qkv_nb2;            // [C, Tp, n_seqs]: element (c, t, s) at c*4 + t*nb1 + s*nb2
    const char * z;    int64_t z_nb1;                       // [VD, Tp*n_seqs]: element (vd, tok) at vd*4 + tok*nb1
    const char * beta; int64_t beta_nb1, beta_nb2, beta_nb3; // [1, NVH, Tp, n_seqs]
    const char * alpha; int64_t alpha_nb1, alpha_nb2;       // [NVH, Tp, n_seqs]: element (h, t, s) at h*4 + t*nb1 + s*nb2
    const float * conv_w;  // [CK, C]
    const float * dt;      // [NVH]
    const float * ssm_a;   // [NVH]
    const float * norm_w;  // [HV]
    const char * conv_in;  int64_t conv_in_nb1;   // per-seq conv state row, (CS*C) floats
    const char * ssm_in;   int64_t ssm_in_nb1;    // per-seq recurrent state row, (HK*HK*NVH) floats
    float * out;       // [VD, Tp*n_seqs]
    float * conv_out;  // n_seqs rows of CS*C
    float * ssm_out;   // n_seqs rows of HK*HK*NVH
    int Tp, NKH, NVH, C, VD;
    float eps;
    // replay outputs (K > 0, ggml.h mode 0 with k_log): K conv slots (Kw written), group 1, log rows of the last L tokens
    int K, Kw, L;
    int64_t row;
    float * g1_out;    // n_seqs rows of HK*HK*NVH
    float * log_out;   // n_seqs * L rows of `row`
};

static __device__ __forceinline__ float gdn_mix_qkv(const gdn_mix_args & a, int c, int t, int s) {
    return *(const float *) (a.qkv + (int64_t) c * 4 + (int64_t) t * a.qkv_nb1 + (int64_t) s * a.qkv_nb2);
}

__global__ void __launch_bounds__(GDN_MIX_BS)
gdn_mix_kernel(const gdn_mix_args a) {
    constexpr int HK = GDN_MIX_HK, HV = GDN_MIX_HV, CK = GDN_MIX_CK, CS = GDN_MIX_CS;
    constexpr int KSEG = 3 * HK;   // 128 q + 128 k + 128 v channels per head

    const int h   = blockIdx.x;          // value head
    const int s   = blockIdx.y;          // sequence
    const int kh  = h % a.NKH;           // q/k head (ggml: iq1 = iv1 % neq1)
    const int tid = threadIdx.x;
    const int C   = a.C;
    const int Tp  = a.Tp;

    __shared__ float sq[GDN_MIX_MAXT][HK];
    __shared__ float sk[GDN_MIX_MAXT][HK];
    __shared__ float sv[GDN_MIX_MAXT][HV];
    __shared__ float so[GDN_MIX_MAXT][HV];
    __shared__ float sg[GDN_MIX_MAXT];   // gate
    __shared__ float sb[GDN_MIX_MAXT];   // beta
    __shared__ float red[GDN_MIX_BS];

    const int qoff = kh * HK;
    const int koff = HK * a.NKH + kh * HK;
    const int voff = 2 * HK * a.NKH + h * HV;

    const float * cin = (const float *) (a.conv_in + (int64_t) s * a.conv_in_nb1);   // [C][CS]

    // ---- Phase A: depthwise conv + silu for this head's q, k, v channels, all Tp tokens --------
    for (int idx = tid; idx < Tp * KSEG; idx += GDN_MIX_BS) {
        const int t = idx / KSEG, r = idx % KSEG;
        const int seg = r / HK, i = r % HK;
        const int c = seg == 0 ? qoff + i : (seg == 1 ? koff + i : voff + i);
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < CK; ++tap) {
            const int m = t + tap;                  // row of conv_input (0..CS-1 = state, then tokens)
            const float xin = m < CS ? cin[c * CS + m] : gdn_mix_qkv(a, c, m - CS, s);
            acc += xin * a.conv_w[c * CK + tap];
        }
        const float y = acc / (1.0f + expf(-acc));  // silu
        if (seg == 0)      sq[t][i] = y;
        else if (seg == 1) sk[t][i] = y;
        else               sv[t][i] = y;
    }
    // conv state write (out of place): q/k channels by head kh's owner block, v channels by every block.
    // slot sl (slot-major, (sl*n_seqs + s)*CS*C floats) is the window starting Tp - sl columns into conv_input
    for (int idx = tid; idx < a.Kw * KSEG; idx += GDN_MIX_BS) {
        const int sl = idx / KSEG, rr = idx % KSEG;
        const int seg = rr / HK, i = rr % HK;
        if (seg < 2 && h >= a.NKH) continue;
        const int c = seg == 0 ? qoff + i : (seg == 1 ? koff + i : voff + i);
        float * cout = a.conv_out + ((int64_t) sl * gridDim.y + s) * CS * C;
#pragma unroll
        for (int r = 0; r < CS; ++r) {
            const int m = Tp - sl + r;
            const float v = m < CS ? cin[c * CS + m] : gdn_mix_qkv(a, c, m - CS, s);
            cout[c * CS + r] = v;
        }
    }
    __syncthreads();

    // ---- Phase B: q/k l2 norm per token; gate and beta per token -----------------------------
    for (int t = 0; t < Tp; ++t) {
        // threads 0..127 reduce q, 128..255 reduce k (two independent 128-element trees)
        const float x = tid < HK ? sq[t][tid] : sk[t][tid - HK];
        red[tid] = x * x;
        __syncthreads();
        for (int st = HK / 2; st > 0; st >>= 1) {
            const int base = tid & HK, lane = tid & (HK - 1);
            if (lane < st) red[base + lane] += red[base + lane + st];
            __syncthreads();
        }
        const float inv_q = 1.0f / sqrtf(red[0] + a.eps);
        const float inv_k = 1.0f / sqrtf(red[HK] + a.eps);
        if (tid < HK) sq[t][tid] *= inv_q; else sk[t][tid - HK] *= inv_k;
        __syncthreads();
    }
    if (tid < Tp) {
        const float * alpha_p = (const float *) (a.alpha + (int64_t) h * 4 + (int64_t) tid * a.alpha_nb1 + (int64_t) s * a.alpha_nb2);
        const float * beta_p  = (const float *) (a.beta + (int64_t) h * a.beta_nb1 + (int64_t) tid * a.beta_nb2 + (int64_t) s * a.beta_nb3);
        const float av = *alpha_p + a.dt[h];
        const float sp = av > 20.0f ? av : logf(1.0f + expf(av));
        sg[tid] = sp * a.ssm_a[h];
        sb[tid] = 1.0f / (1.0f + expf(-*beta_p));
    }
    __syncthreads();

    // replay log (K > 0): the last L tokens' k (owner block of head kh = h), v, gate and beta, from smem
    if (a.L > 0) {
        float * lbase = a.log_out + (int64_t) s * a.L * a.row;
        if (h < a.NKH) {
            for (int idx = tid; idx < a.L * HK; idx += GDN_MIX_BS) {
                const int tl = idx / HK, i = idx % HK;
                lbase[(int64_t) tl * a.row + h * HK + i] = sk[Tp - a.L + tl][i];
            }
        }
        for (int idx = tid; idx < a.L * HV; idx += GDN_MIX_BS) {
            const int tl = idx / HV, j2 = idx % HV;
            lbase[(int64_t) tl * a.row + a.NKH * HK + h * HV + j2] = sv[Tp - a.L + tl][j2];
        }
        if (tid < a.L) {
            const int t2 = Tp - a.L + tid;
            lbase[(int64_t) tid * a.row + a.NKH * HK + a.NVH * HV + h]           = sg[t2];
            lbase[(int64_t) tid * a.row + a.NKH * HK + a.NVH * HV + a.NVH + h]   = sb[t2];
        }
    }

    // ---- Phase C: delta-rule scan, state in registers ---------------------------------------
    const int j    = tid >> 1;               // state column = value index
    const int half = tid & 1;                // key-row half
    const int ib   = half * 64;
    const float scale = 1.0f / sqrtf((float) HV);
    const int64_t state_off = (int64_t) h * HV * HK + (int64_t) j * HK + ib;
    const int64_t seq_state = (int64_t) s * GDN_MIX_HK * GDN_MIX_HV * a.NVH;

    const float * sin_ = (const float *) (a.ssm_in + (int64_t) s * a.ssm_in_nb1) + state_off;
    float st[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) st[k] = sin_[k];

    // replay: group 1 is the input state when the ubatch fits the log (Tp <= K), else the snapshot below
    float * g1p = a.g1_out + seq_state + state_off;
    if (a.K > 0 && Tp <= a.K) {
#pragma unroll
        for (int k = 0; k < 64; ++k) g1p[k] = st[k];
    }

    for (int t = 0; t < Tp; ++t) {
        const float eg = expf(sg[t]);
        const float bt = sb[t];
        float part = 0.0f;
#pragma unroll
        for (int k = 0; k < 64; ++k) { st[k] *= eg; part += st[k] * sk[t][ib + k]; }
        const float full  = part + __shfl_xor_sync(0xffffffff, part, 1);
        const float delta = (sv[t][j] - full) * bt;
        float p2 = 0.0f;
#pragma unroll
        for (int k = 0; k < 64; ++k) { st[k] += sk[t][ib + k] * delta; p2 += st[k] * sq[t][ib + k]; }
        const float o = p2 + __shfl_xor_sync(0xffffffff, p2, 1);
        if (half == 0) so[t][j] = o * scale;
        // snapshot: the state K tokens back, i.e. after the first Tp - K tokens (uniform over the block)
        if (a.K > 0 && Tp > a.K && t == Tp - a.K - 1) {
#pragma unroll
            for (int k = 0; k < 64; ++k) g1p[k] = st[k];
        }
    }
    float * sout = a.ssm_out + seq_state + state_off;
#pragma unroll
    for (int k = 0; k < 64; ++k) sout[k] = st[k];
    __syncthreads();

    // ---- Phase D: gated rmsnorm and sigmoid(z) output gate, per token -----------------------
    for (int t = 0; t < Tp; ++t) {
        const float o = tid < HV ? so[t][tid] : 0.0f;
        red[tid] = o * o;
        __syncthreads();
        for (int s2 = HV / 2; s2 > 0; s2 >>= 1) {
            if (tid < s2) red[tid] += red[tid + s2];
            __syncthreads();
        }
        const float scl = 1.0f / sqrtf(red[0] / (float) HV + a.eps);
        if (tid < HV) {
            const int tok = s * Tp + t;
            const float y = (o * scl) * a.norm_w[tid];
            const float zv = *(const float *) (a.z + (int64_t) (h * HV + tid) * 4 + (int64_t) tok * a.z_nb1);
            const float g = 1.0f / (1.0f + expf(-zv));
            a.out[(int64_t) tok * a.VD + h * HV + tid] = y * g;
        }
        __syncthreads();
    }
}

// GGML_OP_GDN_MIX mode 1 (ggml.h, replay-state node): out[s] = state_in[s] with the first nrep[s] logged tokens
// (log rows s*K + t) applied. Same arithmetic and thread layout as the scan in gdn_mix_kernel: thread = (state
// column j, key half), state in registers, grid (NVH, n_seqs). A seq with nrep = 0 is copied through.
__global__ void __launch_bounds__(GDN_MIX_BS)
gdn_mix_replay_state_kernel(const float * __restrict__ state_in, const float * __restrict__ log,
                            const int32_t * __restrict__ nrep, float * __restrict__ out,
                            int NVH, int NKH, int K, int64_t row) {
    constexpr int HK = GDN_MIX_HK, HV = GDN_MIX_HV;
    const int h   = blockIdx.x;
    const int s   = blockIdx.y;
    const int tid = threadIdx.x;
    const int nr  = nrep[s];                 // uniform over the block
    const int kh  = h % NKH;

    __shared__ float sk[HK];
    __shared__ float sv[HV];

    const int j    = tid >> 1;
    const int half = tid & 1;
    const int ib   = half * 64;
    const int64_t seq_state = (int64_t) s * HK * HV * NVH;
    const int64_t state_off = (int64_t) h * HV * HK + (int64_t) j * HK + ib;

    float st[64];
#pragma unroll
    for (int k = 0; k < 64; ++k) st[k] = state_in[seq_state + state_off + k];

    for (int t = 0; t < nr; ++t) {
        const float * rw = log + ((int64_t) s * K + t) * row;
        if (tid < HK) sk[tid] = rw[kh * HK + tid];
        if (tid < HV) sv[tid] = rw[NKH * HK + h * HV + tid];
        const float gs = expf(rw[NKH * HK + NVH * HV + h]);
        const float bt = rw[NKH * HK + NVH * HV + NVH + h];
        __syncthreads();

        float part = 0.0f;
#pragma unroll
        for (int k = 0; k < 64; ++k) { st[k] *= gs; part += st[k] * sk[ib + k]; }
        const float full  = part + __shfl_xor_sync(0xffffffff, part, 1);
        const float delta = (sv[j] - full) * bt;
#pragma unroll
        for (int k = 0; k < 64; ++k) { st[k] += sk[ib + k] * delta; }
        __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < 64; ++k) out[seq_state + state_off + k] = st[k];
}

// the shapes the kernel is written for; anything else falls back to the op chain
bool ggml_cuda_gdn_mix_supported(const ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 6) == 1) {
        // replay-state node: state [HK*HK*NVH, n_seqs], log [row, K*n_seqs], nrep [n_seqs] i32
        const ggml_tensor * st  = dst->src[0];
        const ggml_tensor * lg  = dst->src[1];
        const ggml_tensor * nr  = dst->src[2];
        const int32_t NKH = ggml_get_op_params_i32(dst, 1);
        const int32_t HK  = ggml_get_op_params_i32(dst, 2);
        const int32_t K   = ggml_get_op_params_i32(dst, 5);
        if (HK != GDN_MIX_HK || NKH < 1 || K < 1 || K > 16) return false;
        const int64_t NVH = st->ne[0] / ((int64_t) HK * HK);
        if (st->ne[0] != (int64_t) HK * HK * NVH || NVH < 1 || NVH % NKH != 0) return false;
        if (st->ne[1] < 1 || st->ne[1] > 65535 || nr->ne[0] != st->ne[1]) return false;
        if (lg->ne[0] != (int64_t) NKH * HK + (int64_t) HK * NVH + 2 * NVH || lg->ne[1] != (int64_t) K * st->ne[1]) return false;
        return st->type == GGML_TYPE_F32 && lg->type == GGML_TYPE_F32 && nr->type == GGML_TYPE_I32;
    }

    const ggml_tensor * qkv = dst->src[0];
    const ggml_tensor * z   = dst->src[1];
    const ggml_tensor * alpha = dst->src[3];
    const ggml_tensor * conv_w = dst->src[4];
    const ggml_tensor * conv_st = dst->src[8];
    const ggml_tensor * ssm_st  = dst->src[9];

    const int32_t Tp  = ggml_get_op_params_i32(dst, 0);
    const int32_t NKH = ggml_get_op_params_i32(dst, 1);
    const int32_t HK  = ggml_get_op_params_i32(dst, 2);
    const int32_t HV  = ggml_get_op_params_i32(dst, 3);

    const int64_t C    = qkv->ne[0];
    const int64_t NVH  = alpha->ne[0];
    const int64_t n_seqs = qkv->ne[2];

    if (HK != GDN_MIX_HK || HV != GDN_MIX_HV || conv_w->ne[0] != GDN_MIX_CK) return false;
    if (Tp < 1 || Tp > GDN_MIX_MAXT || NKH < 1 || NVH < 1) return false;
    const int32_t K = ggml_get_op_params_i32(dst, 5);
    if (K < 0 || K > 16) return false;   // replay: K log rows / conv slots per seq (K == 0: plain op)
    if (C != 2 * (int64_t) HK * NKH + (int64_t) HV * NVH || z->ne[0] != (int64_t) HV * NVH) return false;
    if (n_seqs < 1 || n_seqs > 65535) return false;
    if (conv_st->ne[0] != GDN_MIX_CS * C || ssm_st->ne[0] != (int64_t) HK * HK * NVH) return false;
    return true;
}

void ggml_cuda_op_gdn_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_gdn_mix_supported(dst));
    if (ggml_get_op_params_i32(dst, 6) == 1) {
        const ggml_tensor * st = dst->src[0];
        const ggml_tensor * lg = dst->src[1];
        const ggml_tensor * nr = dst->src[2];
        const int NKH = ggml_get_op_params_i32(dst, 1);
        const int K   = ggml_get_op_params_i32(dst, 5);
        const int NVH = (int) (st->ne[0] / ((int64_t) GDN_MIX_HK * GDN_MIX_HK));
        gdn_mix_replay_state_kernel<<<dim3((unsigned) NVH, (unsigned) st->ne[1]), GDN_MIX_BS, 0, ctx.stream()>>>(
            (const float *) st->data, (const float *) lg->data, (const int32_t *) nr->data, (float *) dst->data,
            NVH, NKH, K, lg->ne[0]);
        return;
    }

    const ggml_tensor * qkv     = dst->src[0];
    const ggml_tensor * z       = dst->src[1];
    const ggml_tensor * beta_t  = dst->src[2];
    const ggml_tensor * alpha_t = dst->src[3];
    const ggml_tensor * conv_w  = dst->src[4];
    const ggml_tensor * dt      = dst->src[5];
    const ggml_tensor * ssm_a   = dst->src[6];
    const ggml_tensor * norm_w  = dst->src[7];
    const ggml_tensor * conv_st = dst->src[8];
    const ggml_tensor * ssm_st  = dst->src[9];

    const int32_t Tp  = ggml_get_op_params_i32(dst, 0);
    const int32_t NKH = ggml_get_op_params_i32(dst, 1);
    const int32_t K   = ggml_get_op_params_i32(dst, 5);
    const float   eps = ggml_get_op_params_f32(dst, 4);

    const int64_t C      = qkv->ne[0];
    const int64_t n_seqs = qkv->ne[2];
    const int64_t VD     = z->ne[0];
    const int64_t NVH    = alpha_t->ne[0];
    const int64_t CS     = GDN_MIX_CS;
    const int64_t Kw     = K > 0 ? (Tp < K ? Tp : K) : 1;   // conv slots written
    const int64_t L      = K > 0 ? (Tp < K ? Tp : K) : 0;   // log rows per sequence

    gdn_mix_args a = {};
    a.qkv = (const char *) qkv->data;  a.qkv_nb1 = qkv->nb[1];  a.qkv_nb2 = qkv->nb[2];
    a.z   = (const char *) z->data;    a.z_nb1   = z->nb[1];
    a.beta = (const char *) beta_t->data;  a.beta_nb1 = beta_t->nb[1];  a.beta_nb2 = beta_t->nb[2];  a.beta_nb3 = beta_t->nb[3];
    a.alpha = (const char *) alpha_t->data; a.alpha_nb1 = alpha_t->nb[1]; a.alpha_nb2 = alpha_t->nb[2];
    a.conv_w  = (const float *) conv_w->data;
    a.dt      = (const float *) dt->data;
    a.ssm_a   = (const float *) ssm_a->data;
    a.norm_w  = (const float *) norm_w->data;
    a.conv_in = (const char *) conv_st->data;  a.conv_in_nb1 = conv_st->nb[1];
    a.ssm_in  = (const char *) ssm_st->data;   a.ssm_in_nb1  = ssm_st->nb[1];

    // dst layout (ggml.h): [out | K conv slots | group 0 | group 1 | log]; a plain op has one conv slot and no g1/log
    const int64_t nslot = K > 0 ? K : 1;
    const int64_t D     = (int64_t) GDN_MIX_HK * GDN_MIX_HV * NVH;
    float * out = (float *) dst->data;
    a.out      = out;
    a.conv_out = out + VD * Tp * n_seqs;
    a.ssm_out  = a.conv_out + nslot * n_seqs * CS * C;
    a.g1_out   = a.ssm_out + n_seqs * D;
    a.log_out  = a.g1_out + n_seqs * D;
    a.K   = K;
    a.Kw  = (int) Kw;
    a.L   = (int) L;
    a.row = (int64_t) NKH * GDN_MIX_HK + NVH * GDN_MIX_HV + 2 * NVH;

    a.Tp  = Tp;
    a.NKH = NKH;
    a.NVH = (int) NVH;
    a.C   = (int) C;
    a.VD  = (int) VD;
    a.eps = eps;

    const dim3 grid((unsigned) NVH, (unsigned) n_seqs);
    gdn_mix_kernel<<<grid, GDN_MIX_BS, 0, ctx.stream()>>>(a);
}
