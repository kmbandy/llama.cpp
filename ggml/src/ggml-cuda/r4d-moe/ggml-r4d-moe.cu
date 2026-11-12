// GGML_OP_ML8_MUL_MAT_ID through radiance's r4d_rad_moe_gemm_w4a8 with dtype "ml8_4" (form 5).
//
// Operands and quantisation follow tests/test-r4d-moe-ml8.hip (silicon-tested form 5):
//   - x is one row per (token, slot). The GEMM runs with a_order "sorted": the quantise kernel
//     gathers x row sorted[i] into Aq row i, so Aq, As and Y all use the sorted order.
//   - Weights are repacked on device once per weight tensor (cached by data pointer) into
//     codes [E][N][K/2] and bf16 scales [E][N][K/64]. The two expert classes are stacked planes:
//     class c starts at expert c with stride0 = 2 * per-expert size.
//   - The LUT tensor is the table plane as-is (per expert 16 * K/64 bytes).
//   - sorted/off/pos are built on the host from ids (one sync, as in ml8.cu).

// common.cuh selects the HIP/CUDA ggml-common declarations; do not define them here
#include "../common.cuh"
#include "ggml-r4d-moe.h"
#include "r4d_moe_ml8.h"

#include <cstdint>
#include <initializer_list>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

// Matches r4d_moesort::kMaxExpert in r4d_moe_sort.h.
static constexpr int64_t kR4dMoeMaxExpert = 512;

// ---- link-time stubs for radiance symbols not vendored (see tests/test-r4d-moe-ml8.hip) ----
const void ** r4d_dispatch_log = nullptr;
int           r4d_dispatch_cap = 0;
int           r4d_dispatch_n   = 0;

extern "C" void r4d_cfg_gemm(const RadArgs *, R4dGemmCfg * out) {
    out->wv = out->sk = out->mb = out->npw = out->nt = 0;
}

// ---- device helpers ----

static __device__ __forceinline__ uint32_t r4d_ml8_4_nibble(const block_ml8_4 * row, int64_t k) {
    const int64_t e = k % 64;
    const uint8_t byte = row[k / 64].qs[e >> 1];
    return (e & 1) ? (byte >> 4) : (byte & 0x0F);
}

static __device__ __forceinline__ uint16_t r4d_f32_to_bf16_rne(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// OCP E4M3fn encode, round to nearest even, saturating at +-448.
static __device__ __forceinline__ uint8_t r4d_f32_to_e4m3_rne(float v) {
    const uint8_t sign = (uint8_t) ((__float_as_uint(v) >> 24) & 0x80u);
    const float a = fminf(fabsf(v), 448.0f);
    if (a == 0.0f) {
        return sign;
    }
    int ex = 0;
    frexpf(a, &ex);            // a = m * 2^ex, m in [0.5, 1)
    int e = ex - 1;
    uint32_t code;
    if (e < -6) {              // subnormal: step 2^-9; code 8 is 2^-6
        code = (uint32_t) rintf(ldexpf(a, 9));
    } else {
        uint32_t mant = (uint32_t) rintf(ldexpf(a, 3 - e) - 8.0f);
        if (mant == 8) {
            mant = 0;
            ++e;
        }
        code = ((uint32_t) (e + 7) << 3) | mant;
    }
    return (uint8_t) (sign | code);
}

// ---- weight repack (ml8_4 blocks -> radiance codes and bf16 scales) ----

// codes [E][N][K/2]: byte j of row holds k0+b (low) and k0+b+4 (high), k0 = 8 * (j / 4), b = j % 4.
static __global__ void r4d_ml8_4_repack_codes_kernel(const block_ml8_4 * __restrict__ w,
                                                     uint8_t * __restrict__ codes,
                                                     int64_t K, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) {
        return;
    }
    const int64_t row_bytes = K / 2;
    const block_ml8_4 * blk = w + (i / row_bytes) * (K / 64);
    const int64_t j  = i % row_bytes;
    const int64_t k0 = (j / 4) * 8;
    const int64_t b  = j % 4;
    codes[i] = (uint8_t) (r4d_ml8_4_nibble(blk, k0 + b) | (r4d_ml8_4_nibble(blk, k0 + b + 4) << 4));
}

// scales [E][N][K/64] bf16, one per block.
static __global__ void r4d_ml8_4_repack_scales_kernel(const block_ml8_4 * __restrict__ w,
                                                      uint16_t * __restrict__ scales, int64_t total) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        scales[i] = r4d_f32_to_bf16_rne(w[i].scale);
    }
}

struct r4d_moe_repack_t {
    uint8_t * codes  = nullptr;
    uint16_t * scales = nullptr;
    int64_t K = 0, N = 0, E = 0;
};

static std::mutex                                       g_r4d_moe_mu;
static std::unordered_map<const void *, r4d_moe_repack_t> g_r4d_moe_cache;

// Repacks w once per data pointer. The planes are never freed, like the other ml8 weight caches.
// Returns nullptr when the device allocation fails.
static const r4d_moe_repack_t * r4d_moe_get_or_repack(cudaStream_t stream, const ggml_tensor * w) {
    const int64_t K = w->ne[0], N = w->ne[1], E = w->ne[2];
    std::lock_guard<std::mutex> lock(g_r4d_moe_mu);
    auto it = g_r4d_moe_cache.find(w->data);
    if (it != g_r4d_moe_cache.end() && it->second.K == K && it->second.N == N && it->second.E == E) {
        return &it->second;
    }

    r4d_moe_repack_t rp;
    rp.K = K;
    rp.N = N;
    rp.E = E;
    const size_t code_bytes  = (size_t) E * (size_t) N * (size_t) (K / 2);
    const size_t scale_elems = (size_t) E * (size_t) N * (size_t) (K / 64);
    if (cudaMalloc((void **) &rp.codes, code_bytes) != cudaSuccess) {
        return nullptr;
    }
    if (cudaMalloc((void **) &rp.scales, scale_elems * sizeof(uint16_t)) != cudaSuccess) {
        cudaFree(rp.codes);
        return nullptr;
    }

    const block_ml8_4 * blk = (const block_ml8_4 *) w->data;
    constexpr int kThreads = 256;
    const int64_t n_code = (int64_t) code_bytes;
    const int64_t n_scale = (int64_t) scale_elems;
    r4d_ml8_4_repack_codes_kernel<<<(unsigned) ((n_code + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        blk, rp.codes, K, n_code);
    r4d_ml8_4_repack_scales_kernel<<<(unsigned) ((n_scale + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
        blk, rp.scales, n_scale);
    if (cudaGetLastError() != cudaSuccess) {
        return nullptr;
    }
    auto ins = g_r4d_moe_cache.insert_or_assign(w->data, rp);
    return &ins.first->second;
}

// ---- activation quantise + gather (x row sorted[i] -> Aq row i, E4M3 with one scale per 128) ----

// Grid (S, K/128), block 128. Matches the test's quantize_acts: scale = amax / 448 (1 if zero),
// codes = RNE(x * (1 / scale)).
static __global__ void r4d_moe_quant_gather_kernel(const float * __restrict__ x,
                                                   const int32_t * __restrict__ sorted,
                                                   uint8_t * __restrict__ aq,
                                                   float * __restrict__ as, int64_t K) {
    __shared__ float red[128];
    const int64_t i = blockIdx.x;
    const int64_t b = blockIdx.y;
    const int     t = threadIdx.x;
    const int64_t f = sorted[i];
    const float xv = x[f * K + b * 128 + t];

    red[t] = fabsf(xv);
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (t < s) {
            red[t] = fmaxf(red[t], red[t + s]);
        }
        __syncthreads();
    }
    const float amax  = red[0];
    const float scale = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv   = 1.0f / scale;

    aq[i * K + b * 128 + t] = r4d_f32_to_e4m3_rne(xv * inv);
    if (t == 0) {
        as[i * (K / 128) + b] = scale;
    }
}

// Y is [S][N] bf16 in sorted order. dst is [N][S] f32 with flat slot f at row f.
static __global__ void r4d_moe_scatter_kernel(const uint16_t * __restrict__ y,
                                              const int32_t * __restrict__ pos,
                                              float * __restrict__ dst, int64_t N) {
    const int64_t n = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t f = blockIdx.y;
    if (n >= N) {
        return;
    }
    const uint32_t bits = y[(int64_t) pos[f] * N + n];
    dst[f * N + n] = __uint_as_float(bits << 16);
}

// ---- RadArgs helpers ----

static RadTensor r4d_tensor(void * data, uint32_t dtype, std::initializer_list<int64_t> shape,
                            int64_t stride0 = -1) {
    RadTensor t;
    std::memset(&t, 0, sizeof t);
    t.data  = data;
    t.dtype = dtype;
    t.rank  = (uint32_t) shape.size();
    int i = 0;
    for (int64_t s : shape) {
        t.shape[i++] = s;
    }
    int64_t acc = 1;
    for (int j = (int) t.rank - 1; j >= 0; --j) {
        t.stride[j] = acc;
        acc *= t.shape[j];
    }
    if (stride0 >= 0) {
        t.stride[0] = stride0;
    }
    return t;
}

static RadParam r4d_pint(const char * k, long long v) {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key  = k;
    p.kind = RAD_P_INT;
    p.ival = v;
    return p;
}

static RadParam r4d_pstr(const char * k, const char * v) {
    RadParam p;
    std::memset(&p, 0, sizeof p);
    p.key  = k;
    p.kind = RAD_P_STR;
    p.sval = v;
    return p;
}

// ---- entry point ----

bool ggml_cuda_r4d_moe_ml8_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w   = dst->src[0];
    const ggml_tensor * lut = dst->src[1];
    const ggml_tensor * x   = dst->src[2];
    const ggml_tensor * ids = dst->src[3];
    if (!w || !lut || !x || !ids) {
        return false;
    }
    if (w->type != GGML_TYPE_ML8_4 || lut->type != GGML_TYPE_F8_E4M3 || x->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(lut) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(ids) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t K = w->ne[0], N = w->ne[1], E = w->ne[2];
    const int64_t n_used = x->ne[1], n_tok = x->ne[2];
    if (K <= 0 || K % 128 != 0 || N <= 0 || N % 64 != 0) {
        return false;
    }
    if (E < 2 || E % 2 != 0 || E > kR4dMoeMaxExpert) {
        return false;
    }
    if (n_used < 1 || n_used > E || n_tok < 1) {
        return false;
    }
    // x must have one row per slot. A broadcast x (ne[1] == 1) is not handled here.
    if (x->ne[0] != K || x->ne[1] != n_used || x->ne[2] != n_tok) {
        return false;
    }
    if (ids->ne[0] != n_used || ids->ne[1] != n_tok) {
        return false;
    }
    if (lut->ne[0] != 16 || lut->ne[1] != K / 64 || lut->ne[2] != E) {
        return false;
    }
    if (dst->ne[0] != N || dst->ne[1] != n_used || dst->ne[2] != n_tok) {
        return false;
    }
    if (!w->data || !lut->data || !x->data || !ids->data || !dst->data) {
        return false;
    }

    const int64_t S = n_used * n_tok;
    cudaStream_t stream = ctx.stream();

    const r4d_moe_repack_t * rp = r4d_moe_get_or_repack(stream, w);
    if (!rp) {
        return false;
    }

    // Routing on the host: stable counting sort of flat slots f = t * n_used + s by expert.
    std::vector<int32_t> h_ids((size_t) S);
    CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), ids->data, (size_t) S * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> h_off((size_t) E + 1, 0), h_sorted((size_t) S), h_pos((size_t) S);
    std::vector<int32_t> h_cnt((size_t) E, 0);
    for (int64_t f = 0; f < S; ++f) {
        const int32_t e = h_ids[(size_t) f];
        GGML_ASSERT(e >= 0 && e < E);
        h_cnt[(size_t) e] += 1;
    }
    for (int64_t e = 0; e < E; ++e) {
        h_off[(size_t) e + 1] = h_off[(size_t) e] + h_cnt[(size_t) e];
    }
    std::vector<int32_t> cursor(h_off.begin(), h_off.end() - 1);
    for (int64_t f = 0; f < S; ++f) {
        const int32_t i = cursor[(size_t) h_ids[(size_t) f]]++;
        h_sorted[(size_t) i] = (int32_t) f;
        h_pos[(size_t) f]    = i;
    }

    ggml_cuda_pool_alloc<int32_t> d_sorted(ctx.pool(), (size_t) S);
    ggml_cuda_pool_alloc<int32_t> d_off(ctx.pool(), (size_t) E + 1);
    ggml_cuda_pool_alloc<int32_t> d_pos(ctx.pool(), (size_t) S);
    CUDA_CHECK(cudaMemcpyAsync(d_sorted.get(), h_sorted.data(), (size_t) S * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_off.get(), h_off.data(), ((size_t) E + 1) * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos.get(), h_pos.data(), (size_t) S * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));

    ggml_cuda_pool_alloc<uint8_t> d_aq(ctx.pool(), (size_t) S * (size_t) K);
    ggml_cuda_pool_alloc<float>   d_as(ctx.pool(), (size_t) S * (size_t) (K / 128));
    r4d_moe_quant_gather_kernel<<<dim3((unsigned) S, (unsigned) (K / 128)), 128, 0, stream>>>(
        (const float *) x->data, d_sorted.get(), d_aq.get(), d_as.get(), K);

    ggml_cuda_pool_alloc<uint16_t> d_y(ctx.pool(), (size_t) S * (size_t) N);

    // Two expert classes as stacked planes: class c starts at expert c, stride0 = 2 * per-expert.
    const int64_t kcls = E / 2;
    const int64_t code_stride0  = 2 * N * K;               // 4-bit elements
    const int64_t scale_stride0 = 2 * N * (K / 64);        // bf16 elements
    const int64_t tab_stride0   = 2 * (K / 64) * 16;       // bytes
    uint8_t * codes_odd  = rp->codes + N * (K / 2);
    uint16_t * scales_odd = rp->scales + N * (K / 64);
    uint8_t * tab_base   = (uint8_t *) lut->data;
    uint8_t * tab_odd    = tab_base + (K / 64) * 16;

    RadTensor ops[11];
    ops[0]  = r4d_tensor(d_aq.get(), RAD_F8E4M3, { S, K });
    ops[1]  = r4d_tensor(d_as.get(), RAD_F32, { S, K / 128 });
    ops[2]  = r4d_tensor(rp->codes, (uint32_t) R4D_DT_MOEW4, { kcls, N, K }, code_stride0);
    ops[3]  = r4d_tensor(rp->scales, RAD_BF16, { kcls, N, K / 64 }, scale_stride0);
    ops[4]  = r4d_tensor(d_sorted.get(), RAD_I32, { S });
    ops[5]  = r4d_tensor(d_off.get(), RAD_I32, { E + 1 });
    ops[6]  = r4d_tensor(codes_odd, (uint32_t) R4D_DT_MOEW4, { kcls, N, K }, code_stride0);
    ops[7]  = r4d_tensor(scales_odd, RAD_BF16, { kcls, N, K / 64 }, scale_stride0);
    ops[8]  = r4d_tensor(d_y.get(), RAD_BF16, { S, N });
    ops[9]  = r4d_tensor(tab_base, RAD_F8E4M3, { kcls, K / 64, 16 }, tab_stride0);
    ops[10] = r4d_tensor(tab_odd, RAD_F8E4M3, { kcls, K / 64, 16 }, tab_stride0);

    RadParam params[9];
    params[0] = r4d_pint("N", N);
    params[1] = r4d_pint("K", K);
    params[2] = r4d_pint("n_expert", E);
    params[3] = r4d_pint("top_k", n_used);
    params[4] = r4d_pint("M", n_tok);
    params[5] = r4d_pint("parts", 1);
    params[6] = r4d_pint("group", 128);
    params[7] = r4d_pstr("a_order", "sorted");
    params[8] = r4d_pstr("dtype", "ml8_4");

    RadArgs args;
    std::memset(&args, 0, sizeof args);
    args.t = ops;
    args.n_t = 11;
    args.p = params;
    args.n_p = 9;
    args.scratch = nullptr;
    args.scratch_bytes = 0;
    args.world_size = 1;
    args.kv_used_max_h = -1;

    const int rc = r4d_rad_moe_gemm_w4a8(&args, (RadStream) stream);
    if (rc != RAD_OK) {
        GGML_ABORT("ggml_cuda_r4d_moe_ml8_mul_mat_id: r4d_rad_moe_gemm_w4a8 returned %d", rc);
    }

    constexpr int kBlock = 64;
    r4d_moe_scatter_kernel<<<dim3((unsigned) ((N + kBlock - 1) / kBlock), (unsigned) S), kBlock, 0, stream>>>(
        d_y.get(), d_pos.get(), (float *) dst->data, N);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
