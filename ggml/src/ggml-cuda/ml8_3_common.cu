// ml8_3_common.cu — GGML_TYPE_ML8_3 in-place device layout, weight view, dispatch, supports_op.
//
// ============================================================================
// IN-PLACE DEVICE LAYOUT (canonical; frozen contract with gemm_ml83_decode.h)
// ============================================================================
// An ML8_3 weight tensor w (ne0 = K, ne1 = N, K % 64 == 0, N % 16 == 0) is stored on the
// device in its OWN buffer, repacked once at upload time. The repacked bytes occupy exactly
// the same footprint as the on-disk AOS blocks (28 bytes per 64 weights = 7*N*K/16 bytes):
//
//   offset 0            : B_lo   uint8 [K/64][N/16][32 lanes][8 bytes]   = N*K/4 bytes
//   offset N*K/4        : B_hi   uint8 [K/64][N/16][32 lanes][4 bytes]   = N*K/8 bytes
//   offset 3*N*K/8      : b_scale fp32 [K/64][N]  (b_scale[g*N + n])      = N*K/16 bytes
//   total               : 7*N*K/16 bytes == ggml_nbytes(w)               (no duplicate copy)
//
// B_lo / B_hi are exactly the bytes rdna4_ml83_decode_pack() (gemm_ml83_decode.h) produces
// from the planar layout; this file's kernel reproduces that packer from the AOS blocks on
// the device (no host round trip). Per (group g, 16-column tile nt, lane L): the lane owns
// column n = nt*16 + (L&15) and k-half c = L>>4, and for K-step s=0..3 the 8 elements
// kk = 16s + 8c + i (i = 0..7) of group g. B_lo bytes 0..3 hold the 16-bit lo field of steps
// 0,1 (step s at bits 16*(s&1)); bytes 4..7 steps 2,3. B_hi bytes 0..3 hold the 8-bit hi
// field of steps 0..3 (step s in byte s). Element i of a step is at lo bits 2i..2i+1 and
// hi bit i. Tile index is tile = g*(N/16) + nt, so the lane record is at (tile*32 + L).
//
// Source AOS (ggml block_ml8_3, row-major [N][K/64], 28 bytes each): scale, lo[16], hi[8].
// Within a block element kk: lo2 = (lo[kk>>2] >> 2*(kk&3)) & 3, hi = (hi[kk>>3] >> (kk&7)) & 1,
// idx = lo2 | hi<<2, w = e4m3(lut[g][idx]) * scale.
//
// Lifecycle: ggml_cuda_ml8_inplace_set (ml8.cu) stages the uploaded AOS bytes in a temporary
// cudaMalloc scratch; when the tensor is complete ml8_3_pack_for_layout() writes the packed
// layout into w->data and the scratch is freed. The tensor is then "packed" (ml8.cu registry)
// and is never repacked unless the whole tensor is re-uploaded. get_tensor / CPU readback
// unpacks back to the ORIGINAL AOS bytes (ml8_3_unpack_for_layout), so the readback contract
// is exact.
// ============================================================================

#include "ml8_3.cuh"

#include "ml8.cuh"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "ggml.h"

#include <cstring>
#include <map>
#include <mutex>

// ---------------------------------------------------------------------------
// Pack (AOS staging -> packed in-place layout). One thread per (g, nt, lane).
// ---------------------------------------------------------------------------
static __global__ void ml83_pack_aos_kernel(
        const block_ml8_3 * __restrict__ aos,
        uint8_t           * __restrict__ lo_out,
        uint8_t           * __restrict__ hi_out,
        float             * __restrict__ scale_out,
        int32_t N, int32_t K) {
    const int64_t NG = K / 64;
    const int64_t NT = N / 16;
    const int64_t t  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= NG * NT * 32) {
        return;
    }
    const int     lane = (int) (t & 31);
    const int64_t q    = t >> 5;
    const int64_t nt   = q % NT;
    const int64_t g    = q / NT;
    const int     n    = (int) (nt * 16 + (lane & 15));
    const int     c    = lane >> 4;

    const block_ml8_3 * b = aos + (int64_t) n * NG + g;
    if (c == 0) {
        scale_out[g * N + n] = b->scale;
    }

    uint32_t D0 = 0, D1 = 0, D2 = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t lo16 = 0, hi8 = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kk = 16 * s + 8 * c + i;
            const uint32_t lo2 = ((uint32_t) b->lo[kk >> 2] >> (2 * (kk & 3))) & 3u;
            const uint32_t hb  = ((uint32_t) b->hi[kk >> 3] >> (kk & 7)) & 1u;
            lo16 |= lo2 << (2 * i);
            hi8  |= hb  << i;
        }
        if (s < 2) {
            D0 |= lo16 << (16 * s);
        } else {
            D1 |= lo16 << (16 * (s - 2));
        }
        D2 |= hi8 << (8 * s);
    }

    const int64_t tile = g * NT + nt;
    uint8_t * lp = lo_out + (tile * 32 + lane) * 8;
    uint8_t * hp = hi_out + (tile * 32 + lane) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        lp[j]     = (uint8_t) (D0 >> (8 * j));
        lp[4 + j] = (uint8_t) (D1 >> (8 * j));
        hp[j]     = (uint8_t) (D2 >> (8 * j));
    }
}

// ---------------------------------------------------------------------------
// Unpack (packed in-place layout -> AOS). One thread per (n, g) block.
// ---------------------------------------------------------------------------
static __global__ void ml83_unpack_aos_kernel(
        const uint8_t * __restrict__ lo_in,
        const uint8_t * __restrict__ hi_in,
        const float   * __restrict__ scale_in,
        block_ml8_3   * __restrict__ aos,
        int32_t N, int32_t K) {
    const int64_t NG = K / 64;
    const int64_t NT = N / 16;
    const int64_t t  = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (int64_t) N * NG) {
        return;
    }
    const int64_t n  = t / NG;
    const int64_t g  = t % NG;
    const int64_t nt = n >> 4;
    const int     ln = (int) (n & 15);
    const int64_t tile = g * NT + nt;

    block_ml8_3 out;
    out.scale = scale_in[g * N + n];
    #pragma unroll
    for (int j = 0; j < 16; ++j) out.lo[j] = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j)  out.hi[j] = 0;

    for (int kk = 0; kk < 64; ++kk) {
        const int s = kk >> 4;
        const int c = (kk >> 3) & 1;
        const int i = kk & 7;
        const int lane = ln | (c << 4);
        const uint8_t * lp = lo_in + (tile * 32 + lane) * 8;
        const uint8_t * hp = hi_in + (tile * 32 + lane) * 4;
        const int byte = (s >> 1) * 4 + 2 * (s & 1) + (i >> 2);
        const uint32_t lo2 = ((uint32_t) lp[byte] >> ((2 * i) & 7)) & 3u;
        const uint32_t hb  = ((uint32_t) hp[s] >> i) & 1u;
        out.lo[kk >> 2] |= (uint8_t) (lo2 << (2 * (kk & 3)));
        out.hi[kk >> 3] |= (uint8_t) (hb  << (kk & 7));
    }
    aos[t] = out;
}

void ml8_3_pack_for_layout(cudaStream_t stream, const uint8_t * staging, uint8_t * packed_base, int32_t N, int32_t K) {
    GGML_ASSERT(N > 0 && K > 0 && N % 16 == 0 && K % 64 == 0);
    const int64_t total = (int64_t) (K / 64) * (N / 16) * 32;
    uint8_t * lo = packed_base;
    uint8_t * hi = packed_base + (size_t) N * K / 4;
    float   * sc = (float *) (packed_base + (size_t) N * K / 4 + (size_t) N * K / 8);
    const int threads = 256;
    const int blocks  = (int) ((total + threads - 1) / threads);
    ml83_pack_aos_kernel<<<blocks, threads, 0, stream>>>((const block_ml8_3 *) staging, lo, hi, sc, N, K);
}

void ml8_3_unpack_for_layout(cudaStream_t stream, const uint8_t * packed_base, uint8_t * aos_out, int32_t N, int32_t K) {
    GGML_ASSERT(N > 0 && K > 0 && N % 16 == 0 && K % 64 == 0);
    const int64_t total = (int64_t) N * (K / 64);
    const uint8_t * lo = packed_base;
    const uint8_t * hi = packed_base + (size_t) N * K / 4;
    const float   * sc = (const float *) (packed_base + (size_t) N * K / 4 + (size_t) N * K / 8);
    const int threads = 128;
    const int blocks  = (int) ((total + threads - 1) / threads);
    ml83_unpack_aos_kernel<<<blocks, threads, 0, stream>>>(lo, hi, sc, (block_ml8_3 *) aos_out, N, K);
}

// ---------------------------------------------------------------------------
// Registry of packed weights per device (prewarm needs the widest one).
// ---------------------------------------------------------------------------
namespace {
std::mutex g_ml83_reg_mu;
std::map<int, ml8_3_packed_info> g_ml83_widest;   // device -> widest packed weight
}  // namespace

// Called by the pack path (ml8.cu) after a weight is fully packed. Pointers are the
// tensor's own buffer, so they remain valid for the life of the weight.
static void ml83_register_packed(const uint8_t * packed_base, int32_t N, int32_t K) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::lock_guard<std::mutex> lock(g_ml83_reg_mu);
    auto it = g_ml83_widest.find(device);
    if (it != g_ml83_widest.end() && it->second.N >= N) {
        return;
    }
    ml8_3_packed_info info;
    info.b_lo    = packed_base;
    info.b_hi    = packed_base + (size_t) N * K / 4;
    info.b_scale = (const float *) (packed_base + (size_t) N * K / 4 + (size_t) N * K / 8);
    info.N = N;
    info.K = K;
    g_ml83_widest[device] = info;
}

bool ml8_3_packed_widest(int device, ml8_3_packed_info * out) {
    std::lock_guard<std::mutex> lock(g_ml83_reg_mu);
    auto it = g_ml83_widest.find(device);
    if (it == g_ml83_widest.end() || out == nullptr) {
        return false;
    }
    *out = it->second;
    return true;
}

// Hook for ml8.cu's pack-on-complete path: packs and registers in one call.
void ml8_3_pack_and_register(cudaStream_t stream, const uint8_t * staging, uint8_t * packed_base, int32_t N, int32_t K) {
    ml8_3_pack_for_layout(stream, staging, packed_base, N, K);
    ml83_register_packed(packed_base, N, K);
}

// ---------------------------------------------------------------------------
// Weight view.
// ---------------------------------------------------------------------------
bool ggml_cuda_ml8_3_weight_view(const ggml_tensor * w, const ggml_tensor * cent, ml8_3_weight_view * out) {
    if (w == nullptr || cent == nullptr || out == nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_ML8_3 || cent->type != GGML_TYPE_F8_E4M3) {
        return false;
    }
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    if (K <= 0 || N <= 0 || K % 64 != 0 || N % 16 != 0 || K > INT32_MAX || N > INT32_MAX) {
        return false;
    }
    if (cent->ne[0] != 8 || cent->ne[1] < K / 64) {
        return false;
    }
    if (!ggml_cuda_ml8_inplace_is_packed(w->data)) {
        return false;
    }
    uint8_t * base = (uint8_t *) w->data;
    out->b_lo    = base;
    out->b_hi    = base + (size_t) N * K / 4;
    out->b_scale = (const float *) (base + (size_t) N * K / 4 + (size_t) N * K / 8);
    out->lut     = (const uint8_t *) cent->data;
    out->N       = (int32_t) N;
    out->K       = (int32_t) K;
    return true;
}

// ---------------------------------------------------------------------------
// Device gate and supports_op.
// ---------------------------------------------------------------------------
bool ggml_cuda_ml8_3_device_supported(int device) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_AITER)
    // gfx1201 only: the ML8_3 kernels compile to empty bodies on other arches.
    return ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1201;
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_cuda_ml8_3_supports_op(int device, const ggml_tensor * op) {
    if (op == nullptr || !ggml_cuda_ml8_3_device_supported(device)) {
        return false;
    }
    if (op->op == GGML_OP_ML8_MUL_MAT) {
        const ggml_tensor * w    = op->src[0];
        const ggml_tensor * cent = op->src[1];
        const ggml_tensor * x    = op->src[2];
        if (!w || !cent || !x) return false;
        if (w->type != GGML_TYPE_ML8_3) return false;
        if (cent->type != GGML_TYPE_F8_E4M3 || cent->ne[0] != 8) return false;
        if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_I8) return false;
        if (op->type != GGML_TYPE_F32) return false;
        if (!ggml_is_contiguous(w) || !ggml_is_contiguous(cent) || !ggml_is_contiguous(x)) return false;
        const int64_t K = w->ne[0];
        const int64_t N = w->ne[1];
        if (K % 64 != 0 || N % 16 != 0) return false;
        if (x->type == GGML_TYPE_I8 && x->ne[0] != K + 4) return false;
        if (x->type == GGML_TYPE_F32 && x->ne[0] != K) return false;
        // Tiled (radiance) activations have no interim route; decline so the scheduler
        // falls back instead of the dispatcher aborting.
        if (x->type == GGML_TYPE_I8 && (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED)) {
            return false;
        }
        const int32_t off = ggml_get_op_params_i32(op, 0);
        if (off < 0 || (int64_t) off + K / 64 > cent->ne[1]) return false;
        return true;
    }
    if (op->op == GGML_OP_ML8_GET_ROWS) {
        const ggml_tensor * w    = op->src[0];
        const ggml_tensor * cent = op->src[1];
        const ggml_tensor * ids  = op->src[2];
        if (!w || !cent || !ids) return false;
        if (w->type != GGML_TYPE_ML8_3) return false;
        if (cent->type != GGML_TYPE_F8_E4M3 || cent->ne[0] != 8) return false;
        if (ids->type != GGML_TYPE_I32) return false;
        if (op->type != GGML_TYPE_F32) return false;
        if (w->ne[0] % 64 != 0) return false;
        if (cent->ne[1] != w->ne[0] / 64) return false;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Dispatcher (called from ml8_mul_mat_core for ML8_3 weights, before the ML8_4 path).
// ---------------------------------------------------------------------------
void ggml_cuda_ml8_3_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
    const ggml_tensor * w = dst->src[0];
    GGML_ASSERT(w != nullptr && dst->src[1] != nullptr && x != nullptr);
    GGML_ASSERT(w->type == GGML_TYPE_ML8_3);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && "ml8-3 GEMM writes F32 only");

    const bool    tiled = x->type == GGML_TYPE_I8 &&
        (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED);
    const int64_t M     = x->ne[1] * x->ne[2] * x->ne[3];

    bool done = false;
    if (ggml_cuda_ml8_3_device_supported(ctx.device)) {
        if (tiled || M > 64) {
            done = ggml_cuda_ml8_3_prefill(ctx, dst, x);
        } else {
            done = ggml_cuda_ml8_3_decode(ctx, dst, x);
        }
    }
    if (!done && !tiled) {
        done = ggml_cuda_ml8_3_generic(ctx, dst, x);
    }
    if (!done) {
        GGML_ABORT("ml8-3 GEMM: no route accepted M=%lld N=%lld K=%lld tiled=%d on device %d "
                   "(gfx1201 decode/prefill declined and the generic path is not implemented)",
                   (long long) M, (long long) dst->ne[0], (long long) w->ne[0], (int) tiled, ctx.device);
    }
}
