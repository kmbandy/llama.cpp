// ml8.cu — GGML_TYPE_ML8_4 on-device repack for the HIP backend.
// See ml8.cuh for the contract and motivation. MAD-223 Phase G.4.d.

#include <execinfo.h>
#include "ml8.cuh"
#include "xgate.cuh"
#include "ml8_3.cuh"       // ML8_3 in-place pack/unpack + dispatch (ml8_3_common.cu)
#include "unary.cuh"

#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"

#include "ggml.h"
#include "ggml-ml8.h"    // FP8_B128 phase 2: GGML_FP8_QUANT_ROT_KIND_* constants
#include "common.cuh"
#include "convert.cuh"
#include "dequantize.cuh"
#include "vecdotq.cuh"      // get_int_from_table_16 (generic ML8_4 skinny GEMM)
#include "mmvq.cuh"         // ggml_cuda_ml8_4_mul_mat_vec_q
#include "mmq.cuh"          // ggml_cuda_ml8_4_mul_mat_q

#ifdef GGML_USE_HIP
#ifdef GGML_HIP_AITER
// The ml8 GEMM dispatch goes through the AITER Triton-AOT kernels. Their headers
// only live on the include path when ggml-hip is configured with -DGGML_HIP_AITER=ON
// (see ggml-hip/CMakeLists.txt). Gate the includes so ml8.cu compiles on any build
// WITHOUT that toolchain — ml8 inference is then unavailable (calibration-only /
// cross-arch builds), but the rest of ggml-hip (repack, rotation, the pager) builds.
#include "mt_ml8_gemm.h"
#include "mt_ml8_moe_gemm.h"       // G.7: ml8 MoE GEMM Triton wrapper
#include "mt_fp8_b128_gemm.h"      // FP8_B128 phase 2: AITER preshuffle GEMM
#endif // GGML_HIP_AITER
#endif // GGML_USE_HIP
// MAD-305 Phase 5: hand-written gfx1201 WMMA "trfeed" block-scale GEMM for
// GGML_TYPE_ML8_FP8 (production integration). Pure HIP, no Triton AOT
// dependency — included unconditionally (unlike the AITER wrapper headers
// above) because the RDNA4 packed-weight LAYOUT is chosen at load time
// (ggml_cuda_ml8_inplace_set, below), which runs regardless of whether
// ggml-hip was configured with -DGGML_HIP_AITER=ON. Only the GEMM COMPUTE
// dispatch (ggml_cuda_op_fp8_mul_mat) is AITER-gated, matching FP8_B128.
#ifdef GGML_USE_HIP
#include "aiter-integration/rdna4_fp8_gemm/gemm_capi.h"
#endif // GGML_USE_HIP
#include "allreduce.cuh"       // MT_ML8_4_EXPAND_ON_AR_STREAM: reuse the AR pipeline's
                               // per-device stream as the expand-cache lookahead's
                               // second queue (ggml_cuda_ar_stream_for_device)
// ML8_4 RDNA4_TRFEED packed-layout addressing (ml84_trfeed_nk_to_pos /
// ml84_get_nibble / ml84_set_nibble) -- shared, byte-for-byte, with
// rdna4_pack_ml84_trfeed's own packer kernel (gemm_ml84_prod.hip) so the
// unpack path below (ml84_trfeed_unpack_kernel) is provably the same
// bijection, not an independently-derived inverse. Pure host+device byte
// arithmetic (no gfx12 intrinsics), so this include is unconditional like
// gemm_capi.h above. NOTE: this header's own `#include "../../../ggml-common.h"`
// only resolves once ggml-hip/CMakeLists.txt adds the rdna4_fp8_gemm directory
// itself to the include path (added alongside gemm_ml84_prod.hip; see that
// CMakeLists.txt comment) -- the standalone bench/build.sh has always passed
// this same directory via -I for exactly that reason.
#ifdef GGML_USE_HIP
#include "aiter-integration/rdna4_fp8_gemm/bench/ml84_trfeed_layout.h"
#include "turbo_fp8_hadamard.cuh"  // G.6.f: FWHT for rotation H_b leg
#endif // GGML_USE_HIP

// MT_ML8_4_DECODE_V2: optional second decode-splitk launcher, written
// concurrently by another agent (gemm_ml84_decode_v2.h/.hip — not this
// file's to create/edit). Per gemm_ml84_decode_v2.h's own header comment,
// its arguments are the rdna4_gemm_ml84_trfeed_decode_splitk call site's
// (A, B_nib, lut, C_f32, a_scale, b_scale_g, M_pad, N, K, n_splits, stream)
// verbatim, with real `M` added as a new LEADING argument (needed because
// it sizes its own DTM tile off real M instead of always doing 32-row
// work) -- so the call is
// rdna4_gemm_ml84_decode_v2(M, A, B_nib, lut, C_f32, a_scale, b_scale_g,
//                            M_pad, N, K, n_splits, stream).
// It returns bool, not hipError_t: false means "shape unsupported / scratch
// not sized for N, no launch, no side effects -- fall back to
// rdna4_gemm_ml84_trfeed_decode_splitk"; true means a kernel WAS launched
// (same as the old launcher's hipGetLastError()-returning contract), so the
// caller must still hipGetLastError()/GGML_ASSERT after a true return.
// Contract: writes exactly M rows of N directly into dst (no M_pad padding
// rows touched), fp32, same row-major/stride-N layout as every other path
// here -- no hipMemsetAsync, no M!=M_pad D2D copy-out needed on this branch.
// If the header does not exist yet (built concurrently), compile against a
// stub matching that same signature that always returns false, so the tree
// builds either way and MT_ML8_4_DECODE_V2=1 is a no-op until it lands.
// The default split-K width (rdna4_ml84_trfeed_splitk_default_splits) is tuned for M=1; at a
// speculative-verify M (2..16) the split partials cost more than the fill gains, and the per-shape
// best measured at M=8 on the R9700 (Qwen3.8-27B shapes) is the M=1 default halved.
// MT_ML8_4_V2_MSPLIT_DIV=d divides it by d for M > 1 (default 2; 1 = off).
static inline int ml84_v2_splits_for_m(int splits, int64_t M) {
    static const int div = [] {
        const char * e = std::getenv("MT_ML8_4_V2_MSPLIT_DIV");
        return e ? std::max(1, std::atoi(e)) : 2;
    }();
    if (M <= 1 || div <= 1) {
        return splits;
    }
    return std::max(1, splits / div);
}

#if __has_include("aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.h")
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.h"
#define ML8_4_DECODE_V2_AVAILABLE 1
#else
#define ML8_4_DECODE_V2_AVAILABLE 0
static inline bool rdna4_gemm_ml84_decode_v2(
    int /*M*/, const void * /*A*/, const uint8_t * /*B_nib*/, const uint8_t * /*lut*/,
    float * /*C_f32*/, const float * /*a_scale*/, const float * /*b_scale_g*/,
    int /*M_pad*/, int /*N*/, int /*K*/, int /*n_splits*/, hipStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_gemm_ml84_decode_v2_m64(
    int /*M*/, const void * /*A*/, const uint8_t * /*B_nib*/, const uint8_t * /*lut*/,
    float * /*C_f32*/, const float * /*a_scale*/, const float * /*b_scale_g*/,
    int /*M_pad*/, int /*N*/, int /*K*/, int /*n_splits*/, hipStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_gemm_ml84_decode_v2_pair_m64(
    int /*M*/, const void * /*A*/,
    const uint8_t * /*B_nib0*/, const uint8_t * /*lut0*/, float * /*C0*/, const float * /*b_scale0*/,
    const uint8_t * /*B_nib1*/, const uint8_t * /*lut1*/, float * /*C1*/, const float * /*b_scale1*/,
    const float * /*a_scale*/, int /*M_pad*/, int /*N*/, int /*K*/, hipStream_t /*stream*/) {
    return false;
}
#endif

// MT_ML8_4_PREFILL_RADIANCE: ported radiance prefill GEMM
// (gemm_ml84_radiance.h/.hip -- also not this file's to create/edit). Same
// __has_include guard pattern as gemm_ml84_decode_v2.h above, for the same
// reason (this file must keep building even if that pair is mid-flight on
// another branch). See gemm_ml84_radiance.h's own header comment for the
// full contract of all three entry points; stubs below always decline
// (return false) so MT_ML8_4_PREFILL_RADIANCE is a no-op until the header
// is present.
#if __has_include("aiter-integration/rdna4_fp8_gemm/gemm_ml84_radiance.h")
#include "aiter-integration/rdna4_fp8_gemm/gemm_ml84_radiance.h"
#define ML8_4_RADIANCE_AVAILABLE 1
#else
#define ML8_4_RADIANCE_AVAILABLE 0
static inline bool rdna4_gemm_ml84_radiance_prep(
    const uint8_t * /*lut*/, const float * /*b_scale_g*/, int /*N*/, int /*K*/,
    float * /*colscale_out*/, hipStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_gemm_ml84_radiance_retile_a(
    int /*M*/, int /*K*/, const uint8_t * /*A_rowmajor_fp8*/, uint8_t * /*AT_out*/, hipStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_gemm_ml84_radiance(
    int /*M*/, const void * /*A_fp8*/, const float * /*a_scale*/, const uint8_t * /*B_nib*/,
    const uint8_t * /*lut*/, const float * /*b_scale_g*/, const float * /*colscale*/,
    float * /*C_f32*/, int /*N*/, int /*K*/, hipStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_gemm_ml84_radiance_bf16(
    int /*M*/, const void * /*A_fp8*/, const float * /*a_scale*/, const uint8_t * /*B_nib*/,
    const uint8_t * /*lut*/, const float * /*b_scale_g*/, const float * /*colscale*/,
    uint16_t * /*C_bf16*/, int /*N*/, int /*K*/, hipStream_t /*stream*/) {
    return false;
}
#endif

// radiance_quant.h (also not this file's to create/edit): the bandwidth-
// oriented, TILED-store rewrite of this file's OWN ml8_fp8_qrot_v3_kernel
// (see radiance_quant.hip's header comment) -- ggml_cuda_op_fp8_quant_rot[
// _fused_norm] below prefer rdna4_ml8_qrot_tiled/_add_tiled over the
// v3/v4 launchers when MT_ML8_4_PREFILL_RADIANCE!=0 and the shape/M%16==0
// gate holds (see the ML8_QROT_FLAG_TILED doc comment in ml8.cuh for why
// M%16==0 specifically). Same __has_include guard pattern as the two
// headers above: stubs always decline so this file keeps building even if
// radiance_quant.{h,hip} are mid-flight on another branch.
#if __has_include("aiter-integration/rdna4_fp8_gemm/radiance_quant.h")
#include "aiter-integration/rdna4_fp8_gemm/radiance_quant.h"
#define ML8_4_RADIANCE_QUANT_AVAILABLE 1
#else
#define ML8_4_RADIANCE_QUANT_AVAILABLE 0
#define RDNA4_ML8_QROT_KIND_KRONECKER      1
#define RDNA4_ML8_QROT_KIND_BLOCK_HADAMARD 2
static inline bool rdna4_ml8_qrot_tiled(
    const float * /*x*/, const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/,
    const float * /*norm_w*/, float /*norm_eps*/, int /*M*/, int /*K*/, uint8_t * /*A_tiled*/,
    float * /*a_scale*/, hipStream_t /*stream*/, float * /*y_out*/ = nullptr) {
    return false;
}
#endif

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <string>
#include <vector>
#include <algorithm>

#ifdef GGML_USE_HIP
// G.6.g.C: debug hooks to dump rotation input + ml8_mul_mat output to /tmp
// for Python-side bit-equivalence comparison. Set env var ML8_DUMP=1 to
// enable. First-call-only; the static atomics track which dumps have fired.
namespace {
// ML8_DUMP harness: dumps the first ML8_DUMP_N (env, default 1) rotation /
// mul_mat calls to /tmp/ml8_hip_{rot,mm}<i>_*.bin and appends one line per
// call to /tmp/ml8_hip_index.txt (node name, weight name, shape) so a
// Python check can recompute each from the GGUF's own weights.
std::atomic<int> g_ml8_dump_rot_n   {0};
std::atomic<int> g_ml8_dump_mm_n    {0};
int ml8_dump_limit() {
    static const int n = std::getenv("ML8_DUMP_N") ? std::atoi(std::getenv("ML8_DUMP_N")) : 1;
    return n;
}
void ml8_dump_index(const char * kind, int i, const char * node, const char * w, int64_t K, int64_t N, int64_t M, int a_dim, int b_dim, bool has_h_a) {
    FILE * f = std::fopen("/tmp/ml8_hip_index.txt", "a");
    if (!f) return;
    std::fprintf(f, "%s %d node=%s w=%s K=%lld N=%lld M=%lld a_dim=%d b_dim=%d h_a=%d\n", kind, i, node, w ? w : "-", (long long) K, (long long) N, (long long) M, a_dim, b_dim, (int) has_h_a);
    std::fclose(f);
}

void ml8_dump_u8(const char * path, const uint8_t * d_ptr, size_t n_elems,
                cudaStream_t stream, int ndim, const int64_t * shape) {
    std::vector<uint8_t> host(n_elems);
    cudaMemcpyAsync(host.data(), d_ptr, n_elems, cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    FILE * f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "[ml8-dump] open %s failed\n", path); return; }
    std::fwrite(&ndim, sizeof(int32_t), 1, f);
    std::fwrite(shape, sizeof(int64_t), (size_t) ndim, f);
    std::fwrite(host.data(), 1, n_elems, f);
    std::fclose(f);
    std::fprintf(stderr, "[ml8-dump] wrote %s  ndim=%d  n=%zu\n", path, ndim, n_elems);
}

bool ml8_dump_enabled() {
    static const bool e = (std::getenv("ML8_DUMP") != nullptr);
    return e;
}

void ml8_dump_fp32(const char * path, const float * d_ptr, size_t n_elems,
                  cudaStream_t stream, int ndim, const int64_t * shape) {
    std::vector<float> host(n_elems);
    cudaMemcpyAsync(host.data(), d_ptr, n_elems * sizeof(float),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    FILE * f = std::fopen(path, "wb");
    if (!f) { std::fprintf(stderr, "[ml8-dump] open %s failed\n", path); return; }
    // Header: int32 ndim, int64 * shape, then fp32 data
    std::fwrite(&ndim, sizeof(int32_t), 1, f);
    std::fwrite(shape, sizeof(int64_t), (size_t) ndim, f);
    std::fwrite(host.data(), sizeof(float), n_elems, f);
    std::fclose(f);
    std::fprintf(stderr, "[ml8-dump] wrote %s  ndim=%d  n=%zu\n", path, ndim, n_elems);
}
} // namespace

// On-disk per-block layout: 4-byte fp32 scale, then QK_ML8/2 = 32 packed
// nibble bytes covering 64 K-elements. sizeof(block_ml8_4) == 36.
static constexpr int ML8_BLOCK_BYTES   = (int) sizeof(block_ml8_4);
static constexpr int ML8_GROUP_NIBBLES = QK_ML8 / 2;   // == 32

// One thread per (n, g) pair. Reads the (4-byte scale + 32-byte nibbles)
// block from the on-disk row-major (N, n_groups_k * 36) layout and
// scatters into the separated (b_packed[K/2, N], b_scale[n_groups_k, N])
// layout. group_size is currently always QK_ML8 = 64 (ML8_GROUP_NIBBLES).
//
// Memory pattern: source reads are coalesced per warp (consecutive n
// threads → consecutive 36-byte blocks in memory). Destination writes
// are strided by N for b_packed and by N for b_scale, which is the
// price we pay for the [K/2, N] / [n_groups_k, N] layout the kernel
// downstream consumes — done once at load, never on the inference path.
static __global__ void ml8_repack_kernel(
    const uint8_t * __restrict__ src,        // (N, n_groups_k * 36) bytes
    uint8_t       * __restrict__ b_packed,   // (K/2, N) row-major
    float         * __restrict__ b_scale,    // (n_groups_k, N) row-major
    int N,
    int n_groups_k) {

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (n >= N || g >= n_groups_k) {
        return;
    }

    const uint8_t * blk = src
        + (size_t) n * (size_t) n_groups_k * (size_t) ML8_BLOCK_BYTES
        + (size_t) g * (size_t) ML8_BLOCK_BYTES;

    // Scale: 4 bytes at the start of the block.
    float scale;
    memcpy(&scale, blk, sizeof(float));
    b_scale[(size_t) g * (size_t) N + (size_t) n] = scale;

    // Nibbles: 32 bytes after the scale, covering K-half rows
    // [g * ML8_GROUP_NIBBLES, (g + 1) * ML8_GROUP_NIBBLES).
    const uint8_t * nibbles      = blk + sizeof(float);
    const int       k_half_base  = g * ML8_GROUP_NIBBLES;
    #pragma unroll
    for (int j = 0; j < ML8_GROUP_NIBBLES; ++j) {
        b_packed[((size_t) (k_half_base + j)) * (size_t) N + (size_t) n] = nibbles[j];
    }
}

void ggml_cuda_ml8_repack_blocks(
    cudaStream_t stream,
    const void * src_blocks,
    void *       dst_b_packed,
    float *      dst_b_scale,
    int32_t      N,
    int32_t      K,
    int32_t      group_size) {

    GGML_ASSERT(group_size == QK_ML8 && "ml8-4 repack only supports group_size == QK_ML8 (64)");
    GGML_ASSERT(N > 0);
    GGML_ASSERT(K > 0);
    GGML_ASSERT(K % group_size == 0);

    const int n_groups_k = K / group_size;

    constexpr int BLOCK_N = 64;
    const dim3 grid((N + BLOCK_N - 1) / BLOCK_N, n_groups_k, 1);
    const dim3 block(BLOCK_N, 1, 1);

    ml8_repack_kernel<<<grid, block, 0, stream>>>(
        (const uint8_t *) src_blocks,
        (uint8_t *)       dst_b_packed,
        dst_b_scale,
        N,
        n_groups_k);
}

// ─────────────────────────────────────────────────────────────────────
// MAD-305 ML8_4 (4.5 bpw) GEMM weight LAYOUT switch (generic "triton" /
// RDNA4 "trfeed"), the ML8_4 sibling of ML8_FP8_GEMM_LAYOUT_*/FP8_B128_LAYOUT_*
// further below. Both layouts share the exact same footprint
// (ggml_cuda_ml8_inplace_alloc_size's ML8_4 formula, (K/2)*N nibbles +
// (K/64)*N fp32 scales -- rdna4_pack_ml84_trfeed's B_nib is a pure
// tile-shuffled repacking of the same nibble stream, and b_scale_g is
// byte-for-byte the SAME [K/64,N] fp32 table ggml_cuda_ml8_repack_blocks's
// TRITON layout already produces -- see gemm_capi.h's ML84_TRFEED comment):
//   TRITON (was the only layout): b_packed is the straight [K/2,N] nibble
//     transpose (ml8_repack_kernel's layout) -- read by mt_ml8_gemm's
//     WEIGHT_FORMAT=1 LUT path, the M=1 GEMV kernel (ml8_gemv_dispatch_env)
//     and the native GET_ROWS packed gather (ml8_packed_get_rows_kernel).
//   RDNA4_TRFEED (new default): b_packed is B_nib, the SAME nibble stream
//     tile-shuffled into the frozen fp8 trfeed kernel's 16(K)x16(N)
//     addressing (rdna4_pack_ml84_trfeed, gemm_capi.h) -- read by
//     rdna4_gemm_ml84_trfeed_decode_splitk (M<=32) and, via
//     rdna4_expand_ml84_to_trfeed + the UNCHANGED rdna4_gemm_fp8_trfeed,
//     for M>32 prefill. 9070 XT (2026-09-17 bench, gemm_capi.h): decode
//     0.158ms vs Triton's 0.304ms at N=17408/K=5120; prefill M=2048 132 TF
//     vs Triton's 57 TF.
// Read ONCE (static), same rationale as the sibling layout switches: a live
// env flip would desync already-packed weights from a dispatch expecting
// the other layout. Recorded per-tensor in ml8_weight_repack_t::layout.
// MT_ML8_4_LAYOUT=triton restores the old path; MT_ML8_4_LAYOUT=trfeed (or
// unset) is the default. The RDNA4_TRFEED prefill expander needs whole
// 128-wide N tiles (rdna4_expand_ml84_to_trfeed / rdna4_gemm_fp8_trfeed both
// require N%128==0); a tensor whose N isn't a multiple of 128 (e.g. a TP
// N-slice sliced to a 16-multiple) is packed TRITON regardless of the env
// choice -- see ml8_4_layout_for_tensor below, which both repack paths
// (in-place ggml_cuda_ml8_inplace_set and the cache-copy
// ggml_cuda_ml8_get_or_repack) call to decide a given tensor's layout once,
// at pack time, so ml8_mul_mat_core's dispatch can just follow
// repack->layout with no further shape checks.
// ─────────────────────────────────────────────────────────────────────
enum {
    ML8_4_LAYOUT_TRITON       = 0,
    ML8_4_LAYOUT_RDNA4_TRFEED = 1,
};

static int32_t ml8_4_env_layout() {
    static const int32_t layout = [] {
        const char * e = getenv("MT_ML8_4_LAYOUT");
        if (e != nullptr && std::strcmp(e, "triton") == 0) {
            return (int32_t) ML8_4_LAYOUT_TRITON;
        }
        if (e != nullptr && std::strcmp(e, "trfeed") != 0 && std::strlen(e) > 0) {
            fprintf(stderr, "[ml8-4] MT_ML8_4_LAYOUT=%s not recognized, using 'trfeed'\n", e);
        }
        return (int32_t) ML8_4_LAYOUT_RDNA4_TRFEED;   // default: gfx1201 trfeed decode/prefill kernels
    }();
    return layout;
}

static int32_t ml8_4_layout_for_tensor(int32_t N) {
    if (ml8_4_env_layout() == ML8_4_LAYOUT_RDNA4_TRFEED && N % 128 == 0) {
        return ML8_4_LAYOUT_RDNA4_TRFEED;
    }
    return ML8_4_LAYOUT_TRITON;
}

// LLAMA_ACT_BF16 (2026-09-18 phase 2): see declaration in ml8.cuh. Only the
// RDNA4_TRFEED prefill tile (M_pad > 32, N%128==0) has a bf16 epilogue that
// writes straight to dst — see the M_pad==32 branch of
// ggml_cuda_op_ml8_mul_mat below, which stays fp32-only (split-K decode
// kernel, no bf16 output).
int64_t ggml_cuda_ml8_4_decode_band_max_m() {
    static const int64_t max_m = [] {
        const char * e = std::getenv("MT_ML8_4_DECODE_V2_M64");
        return e != nullptr && std::atoi(e) != 0 ? 64 : 32;
    }();
    return max_m;
}

bool ggml_cuda_ml8_4_mul_mat_supports_bf16_out(int64_t N, int64_t M) {
    return M > ggml_cuda_ml8_4_decode_band_max_m() && ml8_4_layout_for_tensor((int32_t) N) == ML8_4_LAYOUT_RDNA4_TRFEED;
}

// Pack the on-disk ML8_4 blocks into `dst_packed`/`dst_scale` according to
// `layout`. TRITON reuses the existing straight [K/2,N] repack kernel;
// RDNA4_TRFEED calls the out-of-place device packer (rdna4_pack_ml84_trfeed,
// gemm_capi.h) directly against `staging` (the on-disk bytes) -- no
// intermediate buffer needed, unlike ML8_FP8's RDNA4 layout, since the
// packer already reads block_ml8_4 rows straight from `staging`.
static void ml8_4_pack_for_layout(
    cudaStream_t stream, const uint8_t * staging, uint8_t * dst_packed, float * dst_scale,
    int32_t N, int32_t K, int32_t n_groups_k, int32_t layout) {
    if (layout == ML8_4_LAYOUT_TRITON) {
        constexpr int BLOCK_N = 64;
        const dim3 grid((N + BLOCK_N - 1) / BLOCK_N, n_groups_k, 1);
        const dim3 block(BLOCK_N, 1, 1);
        ml8_repack_kernel<<<grid, block, 0, stream>>>(staging, dst_packed, dst_scale, N, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const hipError_t rc = rdna4_pack_ml84_trfeed(staging, N, K, dst_packed, dst_scale, stream);
    CUDA_CHECK(cudaGetLastError());
    GGML_ASSERT(rc == hipSuccess && "rdna4_pack_ml84_trfeed failed");
}

// ─────────────────────────────────────────────────────────────────────
// Cache layer.
// ─────────────────────────────────────────────────────────────────────

namespace {

struct cache_entry_t {
    ml8_weight_repack_t info;
};

std::mutex                                            g_ml8_cache_mu;
std::unordered_map<const void *, cache_entry_t>       g_ml8_cache;

// ML8_FP8 (scaled-fp8) repack cache. Here info.b_packed holds raw e4m3 bytes
// [K, N] (no nibbles). Keyed purely by device pointer, exactly like the ml8-4
// cache above: in production a weight's w->data is stable for the model's
// lifetime, so the pointer is a valid key and lookups are a free hash hit on
// the hot path (α/β run every token). Stale-pointer aliasing — a freed buffer's
// address reused for a different weight — is handled by the invariant that
// ggml_cuda_ml8_clear_cache() runs whenever a CUDA device buffer that contains
// a cached key is freed (ggml_cuda_ml8_cache_has_key_in_range, checked in
// ggml_backend_cuda_buffer_free_buffer), so no entry outlives the buffer its
// key points into. Buffers holding no cached key leave the caches intact. That
// also covers test-backend-ops, which frees and recycles device buffers across
// cases.
std::mutex                                       g_ml8_fp8_cache_mu;
std::unordered_map<const void *, cache_entry_t>  g_ml8_fp8_cache;

// FP8_B128 (design 4(a)) cache-copy fallback repack, mirroring g_ml8_fp8_cache
// above: used when a FP8_B128 weight isn't in-place eligible (WP_ML8_INPLACE=0
// or N not a multiple of 128). info.b_packed is the preshuffled [N,K] byte
// permutation, info.b_scale is the fp32 [K/128, N/128] scale table.
std::mutex                                       g_fp8_b128_cache_mu;
std::unordered_map<const void *, cache_entry_t>  g_fp8_b128_cache;

// MAD-305 Phase 5 (round 2): the legacy WP_ML8_FP8_LEGACY=1 plain-MUL_MAT
// path (ggml_cuda_op_ml8_fp8_mul_mat below) dispatches the mt_ml8_gemm
// Triton WEIGHT_FORMAT=0 kernel, which only understands the original
// straight-[K,N]-transpose "triton" packed layout -- but MT_ML8_FP8_GEMM now
// defaults to "rdna4" (fragment-tile shuffled), so that weight's ACTUAL
// packed bytes are usually not what the Triton kernel expects. Rather than
// abort, cache a built-once [K,N] "triton view" (an on-demand
// rdna4_unshuffle_b_ml8fp8 of the rdna4-packed bytes) keyed by the weight's
// device pointer, exactly like the repack caches above -- so the legacy path
// pays the unshuffle cost once per weight, not once per token.
std::mutex                                       g_ml8_fp8_triton_view_mu;
std::unordered_map<const void *, void *>         g_ml8_fp8_triton_view;

// In-place (load-time) ML8_FP8 repack registry, keyed by the tensor's own
// device pointer. `staging` holds the on-disk block bytes while a tensor is
// being written in pieces; once `received == nbytes` the repack kernel
// scatters staging -> info.{b_packed,b_scale} (both inside the tensor's
// allocation), staging is freed and `packed` flips to true.
struct inplace_entry_t {
    ml8_weight_repack_t info;
    ggml_type           type;       // GGML_TYPE_ML8_4 or GGML_TYPE_ML8_FP8
    size_t              nbytes;     // on-disk block bytes (ggml_nbytes)
    uint8_t *           staging;    // device, nbytes; null once packed
    size_t              received;
    bool                packed;
};
std::mutex                                        g_ml8_inplace_mu;
std::unordered_map<const void *, inplace_entry_t> g_ml8_inplace;

} // namespace

// MT_ML8_REPACK_EPHEMERAL=1: for weights whose device memory is reused for
// other weights (the expert worker's page slots), the device-pointer-keyed
// g_ml8_cache below is wrong twice over -- a slot re-filled with another
// expert would get the previous expert's packed copy back, and every slot
// ever touched keeps its own cudaMalloc'd copy. This mode packs into one
// scratch buffer per stream on every call instead. The returned info is
// valid until the next call on the same stream, which is stream-ordered
// after the GEMM that consumes it.
static bool ml8_repack_ephemeral() {
    static const bool on = [] {
        const char * e = getenv("MT_ML8_REPACK_EPHEMERAL");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

namespace {
struct ml8_ephemeral_t {
    void *              b_packed = nullptr;
    float *             b_scale  = nullptr;
    size_t              packed_cap = 0;
    size_t              scale_cap  = 0;
    ml8_weight_repack_t info{};
};
std::mutex                                     g_ml8_ephemeral_mu;
std::unordered_map<cudaStream_t, ml8_ephemeral_t> g_ml8_ephemeral;
} // namespace

static const ml8_weight_repack_t * ml8_repack_ephemeral_get(
    cudaStream_t stream, const ggml_tensor * w, int32_t K, int32_t N, int32_t n_groups_k, int32_t group_size) {
    const size_t b_packed_bytes = (size_t) (K / 2) * (size_t) N;
    const size_t b_scale_bytes  = (size_t) n_groups_k * (size_t) N * sizeof(float);
    std::lock_guard<std::mutex> lock(g_ml8_ephemeral_mu);
    ml8_ephemeral_t & e = g_ml8_ephemeral[stream];
    if (e.packed_cap < b_packed_bytes || e.scale_cap < b_scale_bytes) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone) {
            GGML_ABORT("MT_ML8_REPACK_EPHEMERAL grows its scratch with cudaMalloc, which a capturing "
                       "stream does not allow: run with graphs disabled, or serve pre-packed pages "
                       "(GGML_TENSOR_FLAG_ML8_PACKED / WP_ML8_PREPACKED=1)");
        }
        // growth only: the old buffers may still feed a GEMM queued on this stream
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (e.b_packed) { CUDA_CHECK(cudaFree(e.b_packed)); }
        if (e.b_scale)  { CUDA_CHECK(cudaFree(e.b_scale)); }
        CUDA_CHECK(cudaMalloc(&e.b_packed, b_packed_bytes));
        CUDA_CHECK(cudaMalloc((void **) &e.b_scale, b_scale_bytes));
        e.packed_cap = b_packed_bytes;
        e.scale_cap  = b_scale_bytes;
    }
    const int32_t layout = ml8_4_layout_for_tensor(N);
    ml8_4_pack_for_layout(stream, (const uint8_t *) w->data, (uint8_t *) e.b_packed, e.b_scale,
        N, K, n_groups_k, layout);
    CUDA_CHECK(cudaGetLastError());
    e.info.b_packed   = e.b_packed;
    e.info.b_scale    = e.b_scale;
    e.info.N          = N;
    e.info.K          = K;
    e.info.n_groups_k = n_groups_k;
    e.info.group_size = group_size;
    e.info.layout     = layout;
    return &e.info;
}

void ggml_cuda_ml8_prewarm_for_capture(int device, cudaStream_t stream) {
    // ML8_3 needs no prewarm: its decode GEMM keeps no scratch (split-K is in-block).
#if defined(GGML_HIP_AITER) && ML8_4_DECODE_V2_AVAILABLE
    static const bool v2_enabled = [] {
        const char * e  = std::getenv("MT_ML8_4_DECODE_V2");
        const char * e2 = std::getenv("MT_ML8_4_DECODE_V2_M64");
        return (e != nullptr && std::atoi(e) != 0) || (e2 != nullptr && std::atoi(e2) != 0);
    }();
    if (v2_enabled) {
        (void) rdna4_gemm_ml84_decode_v2_prewarm(device, stream);
    }
#else
    GGML_UNUSED(device); GGML_UNUSED(stream);
#endif
}

const ml8_weight_repack_t * ggml_cuda_ml8_get_or_repack(
    cudaStream_t        stream,
    const ggml_tensor * w) {

    if (w == nullptr || w->data == nullptr) {
        return nullptr;
    }
    if (w->type != GGML_TYPE_ML8_4) {
        return nullptr;
    }

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    if (K <= 0 || N <= 0 || K % QK_ML8 != 0) {
        return nullptr;
    }
    const int32_t group_size = QK_ML8;
    const int32_t n_groups_k = K / group_size;

    const void * key = w->data;

    // Pre-packed weight (e.g. an expert page stored packed on disk): the tensor's
    // own bytes are the kernel layout, exactly what the in-place repack writes.
    // Nothing is cached per pointer, so re-filled page slots are always read fresh.
    if (w->flags & GGML_TENSOR_FLAG_ML8_PACKED) {
        static thread_local ml8_weight_repack_t info;
        info.b_packed   = w->data;
        info.b_scale    = (char *) w->data + (size_t) (K / 2) * (size_t) N;
        info.N          = N;
        info.K          = K;
        info.n_groups_k = n_groups_k;
        info.group_size = group_size;
        info.layout     = ml8_4_layout_for_tensor(N);
        return &info;
    }

    // Load-time in-place repack: the tensor's own allocation is the kernel layout.
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(key);
        if (it != g_ml8_inplace.end() && it->second.packed) {
            return &it->second.info;
        }
    }

    if (ml8_repack_ephemeral()) {
        return ml8_repack_ephemeral_get(stream, w, K, N, n_groups_k, group_size);
    }

    {
        std::lock_guard<std::mutex> lock(g_ml8_cache_mu);
        auto it = g_ml8_cache.find(key);
        if (it != g_ml8_cache.end()) {
            return &it->second.info;
        }
    }

    // Allocate device side buffers. These live until clear_cache() or
    // process exit.
    void *  d_b_packed = nullptr;
    float * d_b_scale  = nullptr;

    const size_t b_packed_bytes = (size_t) (K / 2) * (size_t) N;
    const size_t b_scale_bytes  = (size_t) n_groups_k * (size_t) N * sizeof(float);

    if (ggml_cuda_wp_vram_log_enabled()) {
        size_t fb = 0, tot = 0; int dev = -1; (void) cudaGetDevice(&dev); (void) cudaMemGetInfo(&fb, &tot);
        fprintf(stderr, "wp vram-budget: ml8_repack %.1f MiB on device %d (free before %.1f MiB) K=%d N=%d\n",
                (b_packed_bytes + b_scale_bytes) / 1048576.0, dev, fb / 1048576.0, (int) K, (int) N); fflush(stderr);
    }
    cudaError_t err = cudaMalloc(&d_b_packed, b_packed_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8] cudaMalloc(b_packed=%zu) failed: %s\n",
                b_packed_bytes, cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaMalloc((void **) &d_b_scale, b_scale_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8] cudaMalloc(b_scale=%zu) failed: %s\n",
                b_scale_bytes, cudaGetErrorString(err));
        cudaFree(d_b_packed);
        return nullptr;
    }

    // MAD-305: layout-aware, mirroring the in-place path (ggml_cuda_ml8_inplace_set)
    // -- test-backend-ops and any WP_ML8_INPLACE=0 build take this cache-copy
    // path, and both must produce the same packed layout the dispatch expects.
    const int32_t layout = ml8_4_layout_for_tensor(N);
    ml8_4_pack_for_layout(stream, (const uint8_t *) w->data, (uint8_t *) d_b_packed, d_b_scale,
        N, K, n_groups_k, layout);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8] repack kernel launch failed: %s\n",
                cudaGetErrorString(err));
        cudaFree(d_b_packed);
        cudaFree(d_b_scale);
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_ml8_cache_mu);
    // Re-check in case another thread raced us. If so, free ours and
    // return the winner's.
    auto it = g_ml8_cache.find(key);
    if (it != g_ml8_cache.end()) {
        cudaFree(d_b_packed);
        cudaFree(d_b_scale);
        return &it->second.info;
    }
    cache_entry_t entry{};
    entry.info.b_packed   = d_b_packed;
    entry.info.b_scale    = d_b_scale;
    entry.info.N          = N;
    entry.info.K          = K;
    entry.info.n_groups_k = n_groups_k;
    entry.info.group_size = group_size;
    entry.info.layout     = layout;
    auto [ins_it, _ins_ok] = g_ml8_cache.emplace(key, entry);
    return &ins_it->second.info;
}

// ─────────────────────────────────────────────────────────────────────
// MT_ML8_4_PREFILL_RADIANCE=2 (cached mode): per-weight cache of the
// radiance per-column colscale only (gemm_ml84_radiance.h's
// rdna4_gemm_ml84_radiance_prep output -- the per-K-slab conversion
// table is now built in LDS from lut + b_scale_g inside the kernel),
// built once and reused on every
// subsequent prefill call against the same weight -- mirroring
// g_ml8_cache's device-pointer-keyed lifetime/invalidation above, but kept
// as its own map (not folded into cache_entry_t) since cache_entry_t's
// info also backs g_ml8_fp8_cache/g_fp8_b128_cache and the in-place ML8_4
// registry, whose entries can be pointer-adjusted on buffer reuse
// (ggml_cuda_ml8_inplace_set) -- a table cache keyed the same way as those
// but independent of their bookkeeping is simplest to get right and to
// tear down. Freed by ggml_cuda_ml8_clear_cache() below alongside every
// other ml8 cache, so a paged-out/reloaded weight never reads a stale
// table.
namespace {
struct ml8_4_radiance_cache_entry {
    float   * colscale = nullptr;
    int32_t   N = 0;
    int32_t   K = 0;
};
std::mutex                                                   g_ml8_4_radiance_cache_mu;
std::unordered_map<const void *, ml8_4_radiance_cache_entry> g_ml8_4_radiance_cache;
std::atomic<uint64_t>                                        g_ml8_4_radiance_cache_bytes{0};
std::atomic<uint64_t>                                        g_ml8_4_radiance_cache_count{0};
} // namespace

// Look up (or build, on first call for this weight) the cached colscale
// buffer. `key` is the weight's device pointer, same convention as every
// other cache in this file. Returns false if the ported prep kernel
// declines the shape (same contract as rdna4_gemm_ml84_radiance_prep
// itself) or a device allocation fails -- either way the caller falls
// through to the existing expand+frozen prefill path.
static bool ml8_4_radiance_cache_get_or_build(
    const void * key, const uint8_t * lut, const float * b_scale_g,
    int32_t N, int32_t K, hipStream_t stream, const float ** out_colscale) {
    {
        std::lock_guard<std::mutex> lock(g_ml8_4_radiance_cache_mu);
        auto it = g_ml8_4_radiance_cache.find(key);
        if (it != g_ml8_4_radiance_cache.end() && it->second.N == N && it->second.K == K) {
            *out_colscale = it->second.colscale;
            return true;
        }
    }
    if (N <= 0 || K <= 0 || K % QK_ML8 != 0 || N % 16 != 0) {
        return false;
    }
    const size_t colscale_bytes = (size_t) 2 * (size_t) N * sizeof(float);

    float * d_colscale = nullptr;
    if (cudaMalloc((void **) &d_colscale, colscale_bytes) != cudaSuccess) {
        return false;
    }
    const bool prep_ok = rdna4_gemm_ml84_radiance_prep(lut, b_scale_g, N, K, d_colscale, stream);
    if (!prep_ok) {
        cudaFree(d_colscale);
        return false;
    }
    const hipError_t prep_rc = cudaGetLastError();
    GGML_ASSERT(prep_rc == hipSuccess && "rdna4_gemm_ml84_radiance_prep (cache build) dispatch failed");

    std::lock_guard<std::mutex> lock(g_ml8_4_radiance_cache_mu);
    auto it = g_ml8_4_radiance_cache.find(key);
    if (it != g_ml8_4_radiance_cache.end()) {
        // Raced with another thread building the same weight's colscale.
        // Free ours, keep theirs (weights don't change shape at runtime,
        // so N/K matching is just defensive).
        cudaFree(d_colscale);
        *out_colscale = it->second.colscale;
        return it->second.N == N && it->second.K == K;
    }
    ml8_4_radiance_cache_entry entry;
    entry.colscale = d_colscale; entry.N = N; entry.K = K;
    g_ml8_4_radiance_cache.emplace(key, entry);

    const uint64_t total_bytes = g_ml8_4_radiance_cache_bytes.fetch_add(
        colscale_bytes, std::memory_order_relaxed) + colscale_bytes;
    const uint64_t n_weights = g_ml8_4_radiance_cache_count.fetch_add(1, std::memory_order_relaxed) + 1;
    // GGML_LOG_INFO is dropped by llama-server's logging config, so use
    // fprintf directly -- this is the only way the cached colscale's VRAM
    // cost is visible outside a profiler. Logged at power-of-two weight
    // counts only, so a full model load emits ~10 lines instead of one per weight.
    if ((n_weights & (n_weights - 1)) == 0) {
        fprintf(stderr, "ml8-4 radiance colscale cache: %llu bytes for %llu weights\n",
                (unsigned long long) total_bytes, (unsigned long long) n_weights);
    }

    *out_colscale = d_colscale;
    return true;
}

static void ml8_4_radiance_cache_clear_all(void) {
    std::lock_guard<std::mutex> lock(g_ml8_4_radiance_cache_mu);
    for (auto & kv : g_ml8_4_radiance_cache) {
        cudaFree(kv.second.colscale);
    }
    g_ml8_4_radiance_cache.clear();
    g_ml8_4_radiance_cache_bytes.store(0, std::memory_order_relaxed);
    g_ml8_4_radiance_cache_count.store(0, std::memory_order_relaxed);
}

// MT_ML8_FP8_RADIANCE=1 (default off): ML8_FP8 dense GEMMs on the prefill path
// go to radiance's fp8a8 tiled GEMM (r4d-fp8a8/, adapter ml8fp8_radiance.h)
// instead of the trfeed block-scale kernel. Per-weight radiance-layout copy
// (fragment-order e4m3 + bf16 128x128 scales), built on first use from the
// trfeed repack and freed by ggml_cuda_ml8_clear_cache() below.
#if defined(GGML_HIP_R4D_FP8A8)
#include "r4d-fp8a8/ml8fp8_radiance.h"
#endif
// Converted-weight registry (MT_ML8_FP8_RADIANCE). A converted ML8_FP8 weight's own
// device bytes now hold radiance's layout: wq at data[0, K*N), bf16 block scales at
// data[K*N, K*N + (N/128)*(K/128)*2). Nothing may read it as ML8_FP8/trfeed afterwards;
// ggml_cuda_ml8_fp8_get_or_repack returns nullptr for it. Entries are dropped when the
// tensor's data is rewritten (ggml_cuda_ml8_inplace_set) or its range is forgotten
// (ggml_cuda_ml8_inplace_forget_range). Not cleared by ggml_cuda_ml8_clear_cache,
// because the registry state must outlive cache teardown.
struct ml8_fp8_conv_t {
    int32_t N;
    int32_t K;
    bool    checked;   // MT_ML8_FP8_RADIANCE_CHECK: first-call comparison done
    // Device buffer holding wq + ws when the padded radiance layout does not fit in the weight's
    // own storage (K or N not a multiple of 128). nullptr = in place at the weight's data.
    void *  rad = nullptr;
};
static std::mutex g_ml8_fp8_conv_mu;
static std::unordered_map<const void *, ml8_fp8_conv_t> g_ml8_fp8_conv;

static bool ml8_fp8_is_converted(const void * data) {
    std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
    return g_ml8_fp8_conv.find(data) != g_ml8_fp8_conv.end();
}

// True only when the weight was converted IN PLACE (its own bytes are radiance-format now).
static bool ml8_fp8_is_converted_in_place(const void * data) {
    std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
    auto it = g_ml8_fp8_conv.find(data);
    return it != g_ml8_fp8_conv.end() && it->second.rad == nullptr;
}

static void ml8_fp8_forget_converted_range(const void * base, size_t size) {
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
    for (auto it = g_ml8_fp8_conv.begin(); it != g_ml8_fp8_conv.end(); ) {
        const char * p = (const char *) it->first;
        if (p >= lo && p < hi) {
            if (it->second.rad != nullptr) {
                cudaFree(it->second.rad);
            }
            it = g_ml8_fp8_conv.erase(it);
        } else {
            ++it;
        }
    }
}

// Forward decl: ml8_expand_cache_clear_all() is defined much later in this
// file (it needs ml8_expand_cache_entry, declared alongside the ML8_4
// prefill expander below) but must be invoked from
// ggml_cuda_ml8_clear_cache() here, on every CUDA device buffer teardown.
#ifdef GGML_HIP_AITER
static void ml8_expand_cache_clear_all(void);
static void ml8_expand_prefetch_clear_all(void);
static bool ml8_expand_cache_has_key_in_range(const void * base, size_t size);
static bool ml8_expand_prefetch_has_state(void);
#endif

// [lo, hi) containment test for a cache key (a device weight pointer).
static inline bool ml8_key_in_range(const void * p, const char * lo, const char * hi) {
    return p != nullptr && (const char *) p >= lo && (const char *) p < hi;
}

void ggml_cuda_ml8_clear_cache(void) {
    {
        std::lock_guard<std::mutex> lock(g_ml8_cache_mu);
        for (auto & kv : g_ml8_cache) {
            cudaFree(kv.second.info.b_packed);
            cudaFree(kv.second.info.b_scale);
        }
        g_ml8_cache.clear();
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_cache_mu);
        for (auto & kv : g_ml8_fp8_cache) {
            cudaFree(kv.second.info.b_packed);
            cudaFree(kv.second.info.b_scale);
        }
        g_ml8_fp8_cache.clear();
    }
    {
        std::lock_guard<std::mutex> lock(g_fp8_b128_cache_mu);
        for (auto & kv : g_fp8_b128_cache) {
            cudaFree(kv.second.info.b_packed);
            cudaFree(kv.second.info.b_scale);
        }
        g_fp8_b128_cache.clear();
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_triton_view_mu);
        for (auto & kv : g_ml8_fp8_triton_view) {
            cudaFree(kv.second);
        }
        g_ml8_fp8_triton_view.clear();
    }
    ml8_4_radiance_cache_clear_all();
    ggml_cuda_ml8_3_clear_radiance_cache();   // ML8_3 colscale+T tables (ml8_3_prefill.cu)
#ifdef GGML_HIP_AITER
    // Weight paging / buffer reload: a cached expand-cache entry's w_data key
    // could otherwise alias a freshly-loaded weight at the same address.
    ml8_expand_cache_clear_all();
    // Expander prefetch successor/slot state holds ggml_tensor* and
    // ml8_weight_repack_t* keys/values into the repack maps torn down above.
    ml8_expand_prefetch_clear_all();
#endif
}

// True if any cached key lies in [base, base + size), i.e. the buffer being freed
// holds a weight whose repack/view/radiance entries must be dropped. Keys are
// weight device pointers, so a buffer with none of them cannot create an alias
// and the caller may skip ggml_cuda_ml8_clear_cache() (which would re-pack every
// ML8 weight). Each map is checked under its own mutex.
// Caches that cannot be range-tested cheaply: the expand prefetch state keys on
// ggml_tensor* (host memory), so it is treated as "hit" whenever it is non-empty
// (see ml8_expand_prefetch_has_state).
bool ggml_cuda_ml8_cache_has_key_in_range(const void * base, size_t size) {
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    {
        std::lock_guard<std::mutex> lock(g_ml8_cache_mu);
        for (const auto & kv : g_ml8_cache) {
            if (ml8_key_in_range(kv.first, lo, hi)) { return true; }
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_cache_mu);
        for (const auto & kv : g_ml8_fp8_cache) {
            if (ml8_key_in_range(kv.first, lo, hi)) { return true; }
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_fp8_b128_cache_mu);
        for (const auto & kv : g_fp8_b128_cache) {
            if (ml8_key_in_range(kv.first, lo, hi)) { return true; }
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_triton_view_mu);
        for (const auto & kv : g_ml8_fp8_triton_view) {
            if (ml8_key_in_range(kv.first, lo, hi)) { return true; }
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_4_radiance_cache_mu);
        for (const auto & kv : g_ml8_4_radiance_cache) {
            if (ml8_key_in_range(kv.first, lo, hi)) { return true; }
        }
    }
    if (ggml_cuda_ml8_3_radiance_cache_has_key_in_range(base, size)) {
        return true;
    }
#ifdef GGML_HIP_AITER
    if (ml8_expand_cache_has_key_in_range(base, size)) {
        return true;
    }
    if (ml8_expand_prefetch_has_state()) {
        return true;   // conservative: prefetch keys are ggml_tensor*, not range-testable
    }
#endif
    return false;
}

// ─────────────────────────────────────────────────────────────────────
// ML8_FP8 (scaled-fp8) repack — no LUT.
//
// On-disk per-block layout: 2-byte fp16 scale, then QK_ML8_FP8 = 32 raw
// OCP e4m3fn weight bytes covering 32 K-elements. sizeof(block_ml8_fp8)==34.
// Rows are [N, K] laid out as per-row sequences of n_groups_k blocks.
//
// The WF=0 Triton path wants B as raw e4m3 [K, N] (transposed, same dtype
// as A) plus a fp16 per-(K-group, N) scale [n_groups_k, N] — copied through
// verbatim from the on-disk fp16 scale (no widen/narrow round-trip), so the
// packed layout stays 8.5 bpw. So this repack is the FP8 sibling of
// ml8_repack_kernel: copy the e4m3 byte straight through (no 4-bit unpack,
// no centroid) and the fp16 group scale straight through (no widen).
// group_size is QK_ML8_FP8 = 32.
// ─────────────────────────────────────────────────────────────────────
static constexpr int ML8_FP8_BLOCK_BYTES = (int) sizeof(block_ml8_fp8);  // 34

// One thread per (n, g) pair. Reads the (2-byte fp16 scale + 32 e4m3 bytes)
// block from the on-disk row-major (N, n_groups_k * 34) layout and scatters
// into the separated (b_fp8[K, N], b_scale[n_groups_k, N]) layout.
static __global__ void ml8_fp8_repack_kernel(
    const uint8_t * __restrict__ src,        // (N, n_groups_k * 34) bytes
    uint8_t       * __restrict__ b_fp8,      // (K, N) row-major raw e4m3
    __half        * __restrict__ b_scale,    // (n_groups_k, N) row-major, fp16
    int N,
    int n_groups_k) {

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (n >= N || g >= n_groups_k) {
        return;
    }

    const uint8_t * blk = src
        + (size_t) n * (size_t) n_groups_k * (size_t) ML8_FP8_BLOCK_BYTES
        + (size_t) g * (size_t) ML8_FP8_BLOCK_BYTES;

    // Scale: 2-byte fp16 at the start of the block, copied through verbatim
    // (no widen to fp32 — the packed layout keeps fp16 scales at 8.5 bpw).
    __half scale_h;
    memcpy(&scale_h, blk, sizeof(__half));
    b_scale[(size_t) g * (size_t) N + (size_t) n] = scale_h;

    // Weights: 32 raw e4m3 bytes after the scale, covering K-rows
    // [g * QK_ML8_FP8, (g + 1) * QK_ML8_FP8). Copied straight through.
    const uint8_t * qs     = blk + sizeof(uint16_t);
    const int       k_base = g * QK_ML8_FP8;
    #pragma unroll
    for (int j = 0; j < QK_ML8_FP8; ++j) {
        b_fp8[((size_t) (k_base + j)) * (size_t) N + (size_t) n] = qs[j];
    }
}

// ─────────────────────────────────────────────────────────────────────
// MAD-305 Phase 5 — ML8_FP8 GEMM weight LAYOUT switch (generic "triton" /
// RDNA4 "trfeed"), the ML8_FP8 sibling of the FP8_B128_LAYOUT_* switch further
// below. Both layouts share the exact same footprint
// (ggml_cuda_ml8_inplace_alloc_size's ML8_FP8 formula, K*N + (K/32)*N fp16 —
// the RDNA4 preshuffle is a byte permutation of the same K*N weight bytes,
// and the fp16 [K/32,N] scale table is IDENTICAL in both layouts, upcast to
// fp32 only inside the GEMM's per-K-tile scale fold):
//   TRITON (selectable, was the only layout before Phase 5): b_packed is the
//     raw e4m3 weight TRANSPOSED to [K,N] row-major (ml8_fp8_repack_kernel's
//     layout) — read by the mt_ml8_gemm Triton WEIGHT_FORMAT=0 kernel.
//   RDNA4 (new default): b_packed is that SAME transposed [K,N] byte matrix,
//     further pre-shuffled into `global_load_tr_b64` fragment-tile order
//     (rdna4_fp8_gemm/gemm_capi.h::rdna4_preshuffle_b_ml8fp8) — read by
//     rdna4_gemm_ml8fp8_blockscale (gemm_blockscale.hip), the hand-written
//     gfx1201 WMMA kernel that hits hipBLASLt parity (RESULT.md).
// Read ONCE (static) for the same reason as MT_FP8_B128_LAYOUT: flipping the
// env var mid-process would desync already-packed weights from a dispatch
// expecting the other layout. Recorded per-tensor in ml8_weight_repack_t::layout.
// ─────────────────────────────────────────────────────────────────────
enum {
    ML8_FP8_GEMM_LAYOUT_TRITON = 0,
    ML8_FP8_GEMM_LAYOUT_RDNA4  = 1,
};

// The RDNA4 layout's preshuffle (rdna4_preshuffle_b_ml8fp8) and its readers need K and N multiples of 16; a weight
// outside that (e.g. a 200058-row LM head) packs in the TRITON layout instead of shuffling past its buffers.
static int32_t ml8_fp8_layout_for(int64_t N, int64_t K);

static int32_t ml8_fp8_gemm_current_layout() {
    static const int32_t layout = [] {
        const char * e = getenv("MT_ML8_FP8_GEMM");
        if (e != nullptr && std::strcmp(e, "triton") == 0) {
            return (int32_t) ML8_FP8_GEMM_LAYOUT_TRITON;
        }
        if (e != nullptr && std::strcmp(e, "rdna4") != 0 && std::strlen(e) > 0) {
            fprintf(stderr, "[ml8-fp8] MT_ML8_FP8_GEMM=%s not recognized, using 'rdna4'\n", e);
        }
        return (int32_t) ML8_FP8_GEMM_LAYOUT_RDNA4;   // default: our own trfeed WMMA kernel
    }();
    return layout;
}

static int32_t ml8_fp8_layout_for(int64_t N, int64_t K) {
    const int32_t l = ml8_fp8_gemm_current_layout();
    return (l == ML8_FP8_GEMM_LAYOUT_RDNA4 && (N % 16 != 0 || K % 16 != 0)) ? (int32_t) ML8_FP8_GEMM_LAYOUT_TRITON : l;
}

// Pack the on-disk ML8_FP8 blocks into `dst_packed`/`dst_scale` according to
// `layout`. Scale is always the straight fp16 [n_groups_k,N] copy (identical
// bytes in both layouts); the weight bytes either land directly in `dst_packed`
// (TRITON, [K,N] transpose) or are staged through a temporary [K,N] buffer and
// then shuffled into `dst_packed` (RDNA4, fragment-tile order — device-side,
// no host round trip, via rdna4_preshuffle_b_ml8fp8).
static void ml8_fp8_pack_for_layout(
    cudaStream_t stream, const uint8_t * staging, uint8_t * dst_packed, __half * dst_scale,
    int32_t N, int32_t K, int32_t n_groups_k, int32_t layout) {
    // ML8_PACK_TRACE=1 (debug): name every pack with its caller stack (runtime re-packs of drafter weights, 2026-11-30)
    static const bool pack_trace = [] { const char * e = std::getenv("ML8_PACK_TRACE"); return e && e[0] == '1'; }();
    if (pack_trace) {
        void * bt[12];
        const int nb = backtrace(bt, 12);
        fprintf(stderr, "ML8_PACK_TRACE N=%d K=%d staging=%p dst=%p layout=%d\n", N, K, (const void *) staging, (void *) dst_packed, layout);
        backtrace_symbols_fd(bt, nb, 2);
        fflush(stderr);
    }
    constexpr int BLOCK_N = 64;
    const dim3 grid((N + BLOCK_N - 1) / BLOCK_N, n_groups_k, 1);
    const dim3 block(BLOCK_N, 1, 1);
    if (layout == ML8_FP8_GEMM_LAYOUT_TRITON) {
        ml8_fp8_repack_kernel<<<grid, block, 0, stream>>>(staging, dst_packed, dst_scale, N, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    uint8_t * tmp_kn = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp_kn, (size_t) K * (size_t) N));
    ml8_fp8_repack_kernel<<<grid, block, 0, stream>>>(staging, tmp_kn, dst_scale, N, n_groups_k);
    CUDA_CHECK(cudaGetLastError());
    const hipError_t rc = rdna4_preshuffle_b_ml8fp8(tmp_kn, dst_packed, K, N, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(tmp_kn);
    GGML_ASSERT(rc == hipSuccess && "rdna4_preshuffle_b_ml8fp8 failed");
}

// Returns a TRITON-layout [K,N] view of `repack`'s weight bytes, regardless
// of which layout it's actually packed in -- straight-through if it's
// already TRITON, else a cached, built-once rdna4_unshuffle_b_ml8fp8. `key`
// is the owning weight's device pointer (same key ggml_cuda_ml8_fp8_get_or_repack
// uses). Used only by the legacy WP_ML8_FP8_LEGACY=1 plain-MUL_MAT Triton
// dispatch (ggml_cuda_op_ml8_fp8_mul_mat) -- the production path
// (GGML_OP_FP8_MUL_MAT) reads whatever layout the weight is actually packed
// in directly, no view needed.
static const void * ml8_fp8_triton_view(
    cudaStream_t stream, const void * key, const ml8_weight_repack_t * repack, int32_t K, int32_t N) {
    if (repack->layout == ML8_FP8_GEMM_LAYOUT_TRITON) {
        return repack->b_packed;
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_triton_view_mu);
        auto it = g_ml8_fp8_triton_view.find(key);
        if (it != g_ml8_fp8_triton_view.end()) {
            return it->second;
        }
    }
    void * tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&tmp, (size_t) K * (size_t) N));
    const hipError_t rc = rdna4_unshuffle_b_ml8fp8(repack->b_packed, tmp, K, N, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    GGML_ASSERT(rc == hipSuccess && "rdna4_unshuffle_b_ml8fp8 (legacy triton view) failed");

    std::lock_guard<std::mutex> lock(g_ml8_fp8_triton_view_mu);
    auto it = g_ml8_fp8_triton_view.find(key);
    if (it != g_ml8_fp8_triton_view.end()) {
        cudaFree(tmp);   // another thread raced us
        return it->second;
    }
    g_ml8_fp8_triton_view.emplace(key, tmp);
    return tmp;
}

// Cache-keyed ML8_FP8 repack. Mirrors ggml_cuda_ml8_get_or_repack but for
// the scaled-fp8 weight: b_packed holds raw e4m3 bytes [K, N], b_scale holds
// fp32 [n_groups_k, N]. group_size is QK_ML8_FP8 (32).
static const ml8_weight_repack_t * ggml_cuda_ml8_fp8_get_or_repack(
    cudaStream_t        stream,
    const ggml_tensor * w) {

    if (w == nullptr || w->data == nullptr) {
        return nullptr;
    }
    if (w->type != GGML_TYPE_ML8_FP8) {
        return nullptr;
    }
    // MT_ML8_FP8_RADIANCE converted this weight in place: its bytes are radiance's
    // layout, not trfeed's. See g_ml8_fp8_conv above.
    if (ml8_fp8_is_converted(w->data)) {
        return nullptr;
    }

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    if (K <= 0 || N <= 0 || K % QK_ML8_FP8 != 0) {
        return nullptr;
    }
    const int32_t group_size = QK_ML8_FP8;
    const int32_t n_groups_k = K / group_size;

    const void * key = w->data;

    // Load-time in-place repack: the tensor's own allocation already holds
    // the kernel layout, so there is nothing to build and nothing to cache.
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(key);
        if (it != g_ml8_inplace.end() && it->second.packed) {
            return &it->second.info;
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_cache_mu);
        auto it = g_ml8_fp8_cache.find(key);
        if (it != g_ml8_fp8_cache.end()) {
            return &it->second.info;
        }
    }

    void *   d_b_fp8   = nullptr;
    __half * d_b_scale = nullptr;

    const size_t b_fp8_bytes   = (size_t) K * (size_t) N;            // [K, N] raw e4m3
    const size_t b_scale_bytes = (size_t) n_groups_k * (size_t) N * sizeof(__half);

    if (ggml_cuda_wp_vram_log_enabled()) {
        size_t fb = 0, tot = 0; int dev = -1; (void) cudaGetDevice(&dev); (void) cudaMemGetInfo(&fb, &tot);
        fprintf(stderr, "wp vram-budget: ml8_repack_fp8 %.1f MiB on device %d (free before %.1f MiB) K=%d N=%d\n",
                (b_fp8_bytes + b_scale_bytes) / 1048576.0, dev, fb / 1048576.0, (int) K, (int) N); fflush(stderr);
    }
    cudaError_t err = cudaMalloc(&d_b_fp8, b_fp8_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8-fp8] cudaMalloc(b_fp8=%zu) failed: %s\n",
                b_fp8_bytes, cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaMalloc((void **) &d_b_scale, b_scale_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8-fp8] cudaMalloc(b_scale=%zu) failed: %s\n",
                b_scale_bytes, cudaGetErrorString(err));
        cudaFree(d_b_fp8);
        return nullptr;
    }

    const int32_t layout = ml8_fp8_layout_for(N, K);
    ml8_fp8_pack_for_layout(
        stream, (const uint8_t *) w->data, (uint8_t *) d_b_fp8, d_b_scale,
        N, K, n_groups_k, layout);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8-fp8] repack kernel launch failed: %s\n",
                cudaGetErrorString(err));
        cudaFree(d_b_fp8);
        cudaFree(d_b_scale);
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_ml8_fp8_cache_mu);
    // Re-check in case another thread raced us. If so, free ours and
    // return the winner's.
    auto it = g_ml8_fp8_cache.find(key);
    if (it != g_ml8_fp8_cache.end()) {
        cudaFree(d_b_fp8);
        cudaFree(d_b_scale);
        return &it->second.info;
    }
    cache_entry_t entry{};
    entry.info.b_packed   = d_b_fp8;     // raw e4m3 [K, N] (TRITON) or trfeed-shuffled (RDNA4)
    entry.info.b_scale    = d_b_scale;
    entry.info.N          = N;
    entry.info.K          = K;
    entry.info.n_groups_k = n_groups_k;
    entry.info.group_size = group_size;
    entry.info.layout     = layout;
    auto [ins_it, _ins_ok] = g_ml8_fp8_cache.emplace(key, entry);
    return &ins_it->second.info;
}

// ─────────────────────────────────────────────────────────────────────
// ML8_FP8 in-place repack (see ml8.cuh).
// ─────────────────────────────────────────────────────────────────────

// Inverse of ml8_fp8_repack_kernel: gather the kernel layout back into the
// on-disk {fp16 scale, 32 e4m3} blocks. One thread per (n, g).
static __global__ void ml8_fp8_unpack_kernel(
    const uint8_t * __restrict__ b_fp8,      // (K, N) row-major raw e4m3
    const __half  * __restrict__ b_scale,    // (n_groups_k, N) row-major, fp16
    uint8_t       * __restrict__ dst,        // (N, n_groups_k * 34) bytes
    int N,
    int n_groups_k) {

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (n >= N || g >= n_groups_k) {
        return;
    }

    uint8_t * blk = dst
        + (size_t) n * (size_t) n_groups_k * (size_t) ML8_FP8_BLOCK_BYTES
        + (size_t) g * (size_t) ML8_FP8_BLOCK_BYTES;

    // Copied through verbatim — b_scale is already fp16, no round-trip.
    const __half scale_h = b_scale[(size_t) g * (size_t) N + (size_t) n];
    memcpy(blk, &scale_h, sizeof(__half));

    uint8_t * qs     = blk + sizeof(__half);
    const int k_base = g * QK_ML8_FP8;
    #pragma unroll
    for (int j = 0; j < QK_ML8_FP8; ++j) {
        qs[j] = b_fp8[((size_t) (k_base + j)) * (size_t) N + (size_t) n];
    }
}

// Inverse of ml8_fp8_pack_for_layout: reconstruct the on-disk block bytes
// (dst, (N, n_groups_k*34)) from a packed ML8_FP8 entry of the given layout.
// RDNA4 layout first unshuffles b_shuf back into the [K,N] transpose
// (device-side, no host round trip, via rdna4_unshuffle_b_ml8fp8) and then
// runs the same ml8_fp8_unpack_kernel the TRITON layout uses directly.
static void ml8_fp8_unpack_for_layout(
    cudaStream_t stream, const uint8_t * src_packed, const __half * src_scale, uint8_t * dst,
    int32_t N, int32_t K, int32_t n_groups_k, int32_t layout) {
    constexpr int BLOCK_N = 64;
    const dim3 grid((N + BLOCK_N - 1) / BLOCK_N, n_groups_k, 1);
    const dim3 block(BLOCK_N, 1, 1);
    if (layout == ML8_FP8_GEMM_LAYOUT_TRITON) {
        ml8_fp8_unpack_kernel<<<grid, block, 0, stream>>>(src_packed, src_scale, dst, N, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    uint8_t * tmp_kn = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp_kn, (size_t) K * (size_t) N));
    const hipError_t rc = rdna4_unshuffle_b_ml8fp8(src_packed, tmp_kn, K, N, stream);
    GGML_ASSERT(rc == hipSuccess && "rdna4_unshuffle_b_ml8fp8 failed");
    ml8_fp8_unpack_kernel<<<grid, block, 0, stream>>>(tmp_kn, src_scale, dst, N, n_groups_k);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(tmp_kn);
}

// Inverse of ml8_repack_kernel (ML8_4): gather nibbles + fp32 scale back into
// the on-disk block_ml8_4 {float scale; uint8_t qs[32]} blocks.
static __global__ void ml8_unpack_kernel(
    const uint8_t * __restrict__ b_packed,   // (K/2, N)
    const float   * __restrict__ b_scale,    // (n_groups_k, N)
    uint8_t       * __restrict__ dst,        // (N, n_groups_k * 36) bytes
    int N,
    int n_groups_k) {

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (n >= N || g >= n_groups_k) {
        return;
    }
    uint8_t * blk = dst + ((size_t) n * (size_t) n_groups_k + (size_t) g) * sizeof(block_ml8_4);
    const float scale = b_scale[(size_t) g * (size_t) N + (size_t) n];
    memcpy(blk, &scale, sizeof(float));
    uint8_t * qs = blk + sizeof(float);
    const int k_half_base = g * ML8_GROUP_NIBBLES;
    #pragma unroll
    for (int j = 0; j < ML8_GROUP_NIBBLES; ++j) {
        qs[j] = b_packed[((size_t) (k_half_base + j)) * (size_t) N + (size_t) n];
    }
}

// Inverse of ml84_pack_kernel (gemm_ml84_prod.hip): gather B_nib nibbles +
// b_scale_g back into the on-disk block_ml8_4 {float scale; uint8_t qs[32]}
// blocks. One thread per (n, g), mirroring ml8_unpack_kernel's TRITON
// inverse above but reading through ml84_trfeed_nk_to_pos's tile-shuffled
// addressing (bench/ml84_trfeed_layout.h) instead of a straight [K/2,N]
// stride.
static __global__ void ml84_trfeed_unpack_kernel(
    const uint8_t * __restrict__ B_nib,      // ML84_TRFEED nibble layout
    const float   * __restrict__ b_scale_g,  // (n_groups_k, N) row-major
    uint8_t       * __restrict__ dst,        // (N, n_groups_k * 36) bytes
    int N, int K, int n_groups_k) {

    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (n >= N || g >= n_groups_k) {
        return;
    }
    uint8_t * blk = dst + ((size_t) n * (size_t) n_groups_k + (size_t) g) * sizeof(block_ml8_4);
    const float scale = b_scale_g[(size_t) g * (size_t) N + (size_t) n];
    memcpy(blk, &scale, sizeof(float));
    uint8_t * qs = blk + sizeof(float);
    #pragma unroll
    for (int i = 0; i < QK_ML8 / 2; ++i) {
        const int k_lo = g * QK_ML8 + 2 * i;
        const int k_hi = k_lo + 1;
        const uint8_t lo_idx = ml84_get_nibble(B_nib, ml84_trfeed_nk_to_pos(n, k_lo, N, K));
        const uint8_t hi_idx = ml84_get_nibble(B_nib, ml84_trfeed_nk_to_pos(n, k_hi, N, K));
        qs[i] = (uint8_t) ((hi_idx << 4) | lo_idx);
    }
}

// Inverse of ml8_4_pack_for_layout: reconstruct the on-disk block bytes
// (dst, (N, n_groups_k*36)) from a packed ML8_4 entry of the given layout.
static void ml8_4_unpack_for_layout(
    cudaStream_t stream, const uint8_t * src_packed, const float * src_scale, uint8_t * dst,
    int32_t N, int32_t K, int32_t n_groups_k, int32_t layout) {
    constexpr int BLOCK_N = 64;
    const dim3 grid((N + BLOCK_N - 1) / BLOCK_N, n_groups_k, 1);
    const dim3 block(BLOCK_N, 1, 1);
    if (layout == ML8_4_LAYOUT_TRITON) {
        ml8_unpack_kernel<<<grid, block, 0, stream>>>(src_packed, src_scale, dst, N, n_groups_k);
    } else {
        ml84_trfeed_unpack_kernel<<<grid, block, 0, stream>>>(src_packed, src_scale, dst, N, K, n_groups_k);
    }
    CUDA_CHECK(cudaGetLastError());
}

// FP8_B128 phase 2: on-disk block is { ggml_half d; uint8_t qs[128]; }, 130
// bytes / 128 elems (== block_fp8_b128 in ggml-common.h). blck_size 128.
static constexpr int FP8_B128_BLOCK_SIZE  = 128;
static constexpr int FP8_B128_BLOCK_BYTES = (int) sizeof(block_fp8_b128);  // 130

// ─────────────────────────────────────────────────────────────────────
// FP8_B128 weight LAYOUT switch (generic default / preshuffle A-B).
//
// Two packed byte layouts share the same total footprint
// (ggml_cuda_ml8_inplace_alloc_size's FP8_B128 formula) and the same
// [K/128, N/128] fp32 scale table — they differ only in how the e4m3
// weight bytes [0, N*K) are permuted:
//   GENERIC:     b_packed = e4m3 weight TRANSPOSED to [K, N] row-major
//                (exactly the ML8_FP8 WEIGHT_FORMAT=0 b_packed convention —
//                see ml8_fp8_repack_kernel above); GEMM dispatch launches
//                the generic `_gemm_a8w8_blockscale_kernel` (WF=0) via
//                mt_fp8_b128_gemm_generic. Faster on gfx1201 (measured
//                4.36ms vs 5.2-9.5ms for preshuffle at K=5120 N=17408
//                M=2048) so this is the default.
//   PRESHUFFLE:  b_packed = AITER shuffle_weight(layout=(16,16)) permutation
//                (see the comment below); GEMM dispatch launches
//                `_gemm_a8w8_blockscale_preshuffle_kernel` via mt_fp8_b128_gemm.
//                Kept selectable for A/B via MT_FP8_B128_LAYOUT=preshuffle.
//
// Read ONCE (static): the layout decides the packed byte layout at load
// time, so flipping the env var mid-process would desync already-packed
// weights from a dispatch that expects the other layout. Each packed
// tensor's chosen layout is also recorded in ml8_weight_repack_t::layout
// so the GEMM dispatch and the unpack paths (get_tensor/cpy_tensor via
// ggml_cuda_ml8_inplace_get, and the GET_ROWS fallback via
// ggml_cuda_ml8_inplace_fp8_b128_unpack_to_device) always pick the kernel
// matching how that tensor was actually packed.
// ─────────────────────────────────────────────────────────────────────
enum {
    FP8_B128_LAYOUT_GENERIC    = 0,
    FP8_B128_LAYOUT_PRESHUFFLE = 1,
    // MAD-305 Phase 5 (round 2): B [K,N] transposed then pre-shuffled into
    // the same global_load_tr_b64 fragment-tile layout ML8_FP8's rdna4
    // layout uses (the shuffle is a pure e4m3-byte permutation, independent
    // of which on-disk quant format the bytes came from) + the SAME
    // [K/128,N/128] fp32 scale table as GENERIC/PRESHUFFLE. Read by the
    // hand-written gfx1201 WMMA "trfeed" kernel (rdna4_gemm_fp8b128_blockscale,
    // gemm_blockscale.hip) with a 128-wide (== FP8_B128_BLOCK_SIZE) scale
    // fold instead of ML8_FP8's 32-wide one -- RDNA shares the WMMA and VALU
    // issue port, so folding every 32 K (8 WMMA/wave) pays ~150% VALU
    // overhead; folding every 128 K (32 WMMA/wave) cuts that to ~1/6 and
    // hits hipBLASLt-parity (RESULT.md). SUPERSEDED as the default by
    // FP8_B128_LAYOUT_RDNA4_TRFEED below (round 3): its consumer
    // (rdna4_gemm_fp8b128_blockscale, gemm_blockscale.hip) is abandoned --
    // every in-loop scale-fold width tried (32, 128) spilled/VALU-starved to
    // 7-35 TF. Kept selectable (MT_FP8_B128_LAYOUT=rdna4_tile) for A/B only;
    // no default-path code reads it anymore.
    FP8_B128_LAYOUT_RDNA4      = 2,
    // MAD-305 Phase 5 (round 3, DEFAULT) — same B [K,N] transpose + the SAME
    // global_load_tr_b64 fragment-tile preshuffle as FP8_B128_LAYOUT_RDNA4
    // above (rdna4_preshuffle_b_ml8fp8 is reused unchanged for the weight
    // bytes), but the scale table is now fp32 b_scale[N] -- ONE scalar per
    // output row n, not a [K/128,N/128] tile table -- because the frozen
    // Phase-1 "trfeed" kernel (rdna4_gemm_fp8_trfeed, gemm_capi.h) applies
    // a_scale[m] * b_scale[n] ONLY in the epilogue, after the full K
    // reduction (no in-loop fold at all). The converter guarantees the
    // on-disk per-(n, k-group) block scale is replicated identically across
    // every k-group of a given row n (see fp8_b128_pack_scale_row_kernel),
    // so the packer reads it once from block (n, kblock 0). Paired with the
    // GGML_OP_FP8_QUANT_ROT "per-row" (G=0) activation contract: a->ne[0] ==
    // K + 4 (a single fp32 a_scale per row, not per K-group) -- distinct
    // from GENERIC/PRESHUFFLE/RDNA4's a->ne[0] == K + K/32 "block packing"
    // contract, which those three keep serving unchanged.
    FP8_B128_LAYOUT_RDNA4_TRFEED = 3,
};

static int32_t fp8_b128_current_layout() {
    static const int32_t layout = [] {
        const char * e = getenv("MT_FP8_B128_LAYOUT");
        if (e != nullptr && std::strcmp(e, "preshuffle") == 0) {
            return (int32_t) FP8_B128_LAYOUT_PRESHUFFLE;
        }
        if (e != nullptr && std::strcmp(e, "generic") == 0) {
            return (int32_t) FP8_B128_LAYOUT_GENERIC;
        }
        // Escape hatch to the abandoned round-2 in-loop-fold kernel (A/B only,
        // no production dispatch reads FP8_B128_LAYOUT_RDNA4 by default anymore).
        if (e != nullptr && std::strcmp(e, "rdna4_tile") == 0) {
            return (int32_t) FP8_B128_LAYOUT_RDNA4;
        }
        if (e != nullptr && std::strcmp(e, "rdna4") != 0 && std::strlen(e) > 0) {
            fprintf(stderr, "[fp8_b128] MT_FP8_B128_LAYOUT=%s not recognized, using 'rdna4'\n", e);
        }
        return (int32_t) FP8_B128_LAYOUT_RDNA4_TRFEED;   // default: frozen trfeed WMMA kernel
    }();
    return layout;
}

bool ggml_cuda_fp8_b128_layout_is_per_row(void) {
    return fp8_b128_current_layout() == FP8_B128_LAYOUT_RDNA4_TRFEED;
}

// ─────────────────────────────────────────────────────────────────────
// FP8_B128 in-place pack/unpack (design 4(a)).
//
// Packed layout (bytes [0, N*K)): the raw e4m3 qs bytes of the on-disk
// [N, K] weight, permuted into AITER's shuffle_weight(layout=(16,16))
// order: for row-block nb16 (16 rows) and 32-wide K-chunk kc, a 512-byte
// chunk at offset (nb16*(K/32) + kc)*512 holds, in [half(2)][n_in(16)][k_in(16)]
// order, W[nb16*16 + n_in, kc*32 + half*16 + k_in]'s raw e4m3 byte.
// (PRESHUFFLE layout only — see FP8_B128_LAYOUT_* above for GENERIC.)
//
// Packed layout (bytes [N*K, N*K + 4*(K/128)*(N/128))): fp32 scale table in
// kernel order [K/128 (kb, outer), N/128 (tile_n, inner)]: w_scale[kb*(N/128)
// + tile_n] = f32(on-disk fp16 `d` of block (row tile_n*128, k-group kb)).
// The converter replicates `d` across all 128 rows of a tile; the packer
// reads it once from the tile's first row (see WP_FP8B128_CHECK_SCALE
// below for a debug assert that the other 127 rows agree). SAME order and
// kernel for both GENERIC and PRESHUFFLE layouts.
// ─────────────────────────────────────────────────────────────────────

// One thread per (n, k) output byte. Grid-stride loop over N*K bytes.
static __global__ void fp8_b128_pack_weight_kernel(
    const uint8_t * __restrict__ src,   // on-disk (N, n_groups_k * 130) bytes
    uint8_t       * __restrict__ dst,   // preshuffled [N*K] bytes
    int N, int K, int n_groups_k) {

    const size_t total = (size_t) N * (size_t) K;
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int n = (int) (idx / (size_t) K);
        const int k = (int) (idx % (size_t) K);
        const int g = k / FP8_B128_BLOCK_SIZE;
        const uint8_t qbyte = src[(size_t) n * row_bytes + (size_t) g * FP8_B128_BLOCK_BYTES
                                   + sizeof(ggml_half) + (k % FP8_B128_BLOCK_SIZE)];

        const int nb16  = n / 16;
        const int n_in  = n % 16;
        const int kc    = k / 32;
        const int half  = (k % 32) / 16;
        const int k_in  = k % 16;
        const size_t dst_off = ((size_t) nb16 * (size_t) (K / 32) + (size_t) kc) * 512
                              + (size_t) half * 256 + (size_t) n_in * 16 + (size_t) k_in;
        dst[dst_off] = qbyte;
    }
}

// One thread per (kb, tile_n) scale-table entry.
static __global__ void fp8_b128_pack_scale_kernel(
    const uint8_t * __restrict__ src,     // on-disk blocks
    float         * __restrict__ b_scale, // [K/128, N/128], kb outer, tile_n inner
    int N, int K, int n_groups_k) {

    const int tiles_n = N / FP8_B128_BLOCK_SIZE;
    const int idx     = blockIdx.x * blockDim.x + threadIdx.x;
    const int total   = n_groups_k * tiles_n;
    if (idx >= total) return;
    const int kb = idx / tiles_n;
    const int tn = idx % tiles_n;
    const int n0 = tn * FP8_B128_BLOCK_SIZE;

    __half d;
    memcpy(&d, src + (size_t) n0 * (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES
                    + (size_t) kb * (size_t) FP8_B128_BLOCK_BYTES, sizeof(__half));
    b_scale[(size_t) kb * (size_t) tiles_n + (size_t) tn] = __half2float(d);
}

// MAD-305 Phase 5 (round 3) — FP8_B128_LAYOUT_RDNA4_TRFEED's scale table:
// fp32 b_scale[N], one scalar per output row n. The converter replicates the
// on-disk `d` across every one of a row's n_groups_k blocks (a DIFFERENT
// invariant from fp8_b128_pack_scale_kernel's "same tile-of-128-rows" one
// above), so the packer reads block (n, kblock 0) only. One thread per n.
static __global__ void fp8_b128_pack_scale_row_kernel(
    const uint8_t * __restrict__ src,     // on-disk blocks, (N, n_groups_k*130) bytes
    float         * __restrict__ b_scale, // [N]
    int N, int n_groups_k) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    __half d;
    memcpy(&d, src + (size_t) n * (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES, sizeof(__half));
    b_scale[n] = __half2float(d);
}

// Inverse of fp8_b128_pack_scale_row_kernel: broadcast each row's fp32 scale
// (narrowed to fp16) into every one of that row's n_groups_k on-disk blocks.
static __global__ void fp8_b128_unpack_scale_row_kernel(
    const float * __restrict__ b_scale, uint8_t * __restrict__ dst,
    int N, int n_groups_k) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    const __half d = __float2half(b_scale[n]);
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    for (int g = 0; g < n_groups_k; g++) {
        memcpy(dst + (size_t) n * row_bytes + (size_t) g * FP8_B128_BLOCK_BYTES, &d, sizeof(__half));
    }
}

// Debug-only (WP_FP8B128_CHECK_SCALE=1): warns if a tile's 128 rows don't
// actually share the same on-disk scale for a given K-group — expected for
// converter-produced weights (the CONVERTER INVARIANT), NOT guaranteed for
// ad-hoc test-quantized tensors (test-backend-ops' test_fp8_mul_mat
// quantizes each row independently — see ggml-turbo-quant.c
// quantize_row_fp8_b128_ref). One thread per (tile_n, kb) tile.
static __global__ void fp8_b128_check_scale_kernel(
    const uint8_t * __restrict__ src, int N, int K, int n_groups_k) {
    const int tn = blockIdx.x;
    const int kb = blockIdx.y;
    const int n0 = tn * FP8_B128_BLOCK_SIZE;
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    uint16_t d0;
    memcpy(&d0, src + (size_t) n0 * row_bytes + (size_t) kb * FP8_B128_BLOCK_BYTES, 2);
    for (int r = 1; r < FP8_B128_BLOCK_SIZE && (n0 + r) < N; r++) {
        uint16_t dr;
        memcpy(&dr, src + (size_t) (n0 + r) * row_bytes + (size_t) kb * FP8_B128_BLOCK_BYTES, 2);
        if (dr != d0) {
            printf("[fp8_b128] WARNING: tile scale mismatch tile_n=%d (rows %d..%d) kb=%d: "
                   "row %d scale bits 0x%04x != row %d scale bits 0x%04x\n",
                   tn, n0, n0 + FP8_B128_BLOCK_SIZE - 1, kb, n0 + r, (unsigned) dr, n0, (unsigned) d0);
        }
    }
}

// Inverse of fp8_b128_pack_weight_kernel: gather the preshuffled bytes back
// into the on-disk block_fp8_b128 qs[] layout.
static __global__ void fp8_b128_unpack_weight_kernel(
    const uint8_t * __restrict__ packed, // preshuffled [N*K] bytes
    uint8_t       * __restrict__ dst,    // on-disk (N, n_groups_k * 130) bytes
    int N, int K, int n_groups_k) {

    const size_t total = (size_t) N * (size_t) K;
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int n = (int) (idx / (size_t) K);
        const int k = (int) (idx % (size_t) K);
        const int nb16  = n / 16;
        const int n_in  = n % 16;
        const int kc    = k / 32;
        const int half  = (k % 32) / 16;
        const int k_in  = k % 16;
        const size_t src_off = ((size_t) nb16 * (size_t) (K / 32) + (size_t) kc) * 512
                              + (size_t) half * 256 + (size_t) n_in * 16 + (size_t) k_in;
        const uint8_t qbyte = packed[src_off];
        const int g = k / FP8_B128_BLOCK_SIZE;
        dst[(size_t) n * row_bytes + (size_t) g * FP8_B128_BLOCK_BYTES
            + sizeof(ggml_half) + (k % FP8_B128_BLOCK_SIZE)] = qbyte;
    }
}

// ─────────────────────────────────────────────────────────────────────
// FP8_B128 GENERIC layout pack/unpack: byte [0, N*K) is the e4m3 weight
// TRANSPOSED to [K, N] row-major — the same b_packed convention the
// ML8_FP8 WEIGHT_FORMAT=0 path uses (see ml8_fp8_repack_kernel above) —
// instead of the AITER preshuffle permutation. The [K/128, N/128] fp32
// scale table (fp8_b128_pack_scale_kernel / fp8_b128_unpack_scale_kernel)
// is unchanged and shared with the preshuffle layout.
// ─────────────────────────────────────────────────────────────────────

// One thread per (n, k) output byte. Grid-stride loop over N*K bytes.
static __global__ void fp8_b128_pack_weight_generic_kernel(
    const uint8_t * __restrict__ src,   // on-disk (N, n_groups_k * 130) bytes
    uint8_t       * __restrict__ dst,   // transposed [K, N] bytes, row-major over K
    int N, int K, int n_groups_k) {

    const size_t total = (size_t) N * (size_t) K;
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int n = (int) (idx / (size_t) K);
        const int k = (int) (idx % (size_t) K);
        const int g = k / FP8_B128_BLOCK_SIZE;
        const uint8_t qbyte = src[(size_t) n * row_bytes + (size_t) g * FP8_B128_BLOCK_BYTES
                                   + sizeof(ggml_half) + (k % FP8_B128_BLOCK_SIZE)];
        dst[(size_t) k * (size_t) N + (size_t) n] = qbyte;
    }
}

// Inverse of fp8_b128_pack_weight_generic_kernel: gather the transposed
// [K, N] bytes back into the on-disk block_fp8_b128 qs[] layout.
static __global__ void fp8_b128_unpack_weight_generic_kernel(
    const uint8_t * __restrict__ packed, // transposed [K, N] bytes, row-major over K
    uint8_t       * __restrict__ dst,    // on-disk (N, n_groups_k * 130) bytes
    int N, int K, int n_groups_k) {

    const size_t total = (size_t) N * (size_t) K;
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
         idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const int n = (int) (idx / (size_t) K);
        const int k = (int) (idx % (size_t) K);
        const uint8_t qbyte = packed[(size_t) k * (size_t) N + (size_t) n];
        const int g = k / FP8_B128_BLOCK_SIZE;
        dst[(size_t) n * row_bytes + (size_t) g * FP8_B128_BLOCK_BYTES
            + sizeof(ggml_half) + (k % FP8_B128_BLOCK_SIZE)] = qbyte;
    }
}

// Inverse of fp8_b128_pack_scale_kernel: broadcast each tile's fp32 scale
// (narrowed back to fp16) into all 128 on-disk block `d` fields it covers.
static __global__ void fp8_b128_unpack_scale_kernel(
    const float * __restrict__ b_scale, uint8_t * __restrict__ dst,
    int N, int K, int n_groups_k) {

    const int tiles_n = N / FP8_B128_BLOCK_SIZE;
    const int idx     = blockIdx.x * blockDim.x + threadIdx.x;
    const int total   = n_groups_k * tiles_n;
    if (idx >= total) return;
    const int kb = idx / tiles_n;
    const int tn = idx % tiles_n;
    const __half d = __float2half(b_scale[(size_t) kb * (size_t) tiles_n + (size_t) tn]);
    const size_t row_bytes = (size_t) n_groups_k * (size_t) FP8_B128_BLOCK_BYTES;
    for (int r = 0; r < FP8_B128_BLOCK_SIZE; r++) {
        const int n = tn * FP8_B128_BLOCK_SIZE + r;
        memcpy(dst + (size_t) n * row_bytes + (size_t) kb * FP8_B128_BLOCK_BYTES, &d, sizeof(__half));
    }
}

// Pack the on-disk FP8_B128 blocks (`staging`, on-disk (N, n_groups_k*130)
// bytes) into `dst_packed` (N*K bytes) + `dst_scale` (fp32 [K/128,N/128])
// according to `layout`. The scale table is IDENTICAL across all three
// layouts (fp8_b128_pack_scale_kernel doesn't care how the weight bytes
// are permuted); only the weight-byte packing differs:
//   GENERIC:     straight [K,N] transpose.
//   PRESHUFFLE:  AITER shuffle_weight(16,16).
//   RDNA4:       [K,N] transpose (reusing the GENERIC kernel as a pure
//                transpose step into a temp buffer), then shuffled into the
//                trfeed fragment-tile layout via rdna4_preshuffle_b_ml8fp8
//                (device-side, no host round trip -- the same byte-shuffle
//                ML8_FP8's rdna4 layout uses; it only permutes e4m3 bytes,
//                agnostic to which quant format produced them).
static void fp8_b128_pack_for_layout(
    cudaStream_t stream, const uint8_t * staging, uint8_t * dst_packed, float * dst_scale,
    int32_t N, int32_t K, int32_t n_groups_k, int32_t layout) {
    constexpr int TPB = 256;
    const size_t total_bytes = (size_t) N * (size_t) K;
    const int grid_x = (int) std::min<size_t>((total_bytes + TPB - 1) / TPB, (size_t) 65535);
    if (layout == FP8_B128_LAYOUT_PRESHUFFLE) {
        fp8_b128_pack_weight_kernel<<<grid_x, TPB, 0, stream>>>(staging, dst_packed, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
    } else if (layout == FP8_B128_LAYOUT_GENERIC) {
        fp8_b128_pack_weight_generic_kernel<<<grid_x, TPB, 0, stream>>>(staging, dst_packed, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
    } else {
        uint8_t * tmp_kn = nullptr;
        CUDA_CHECK(cudaMalloc((void **) &tmp_kn, (size_t) K * (size_t) N));
        fp8_b128_pack_weight_generic_kernel<<<grid_x, TPB, 0, stream>>>(staging, tmp_kn, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        const hipError_t rc = rdna4_preshuffle_b_ml8fp8(tmp_kn, dst_packed, K, N, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(tmp_kn);
        GGML_ASSERT(rc == hipSuccess && "rdna4_preshuffle_b_ml8fp8 (fp8_b128) failed");
    }
    if (layout == FP8_B128_LAYOUT_RDNA4_TRFEED) {
        // Weight bytes: [0, N*K) preshuffled e4m3, identical to the RDNA4
        // (round 2) branch above -- both fall into the `else` arm. Scale:
        // fp32[N], one scalar per output row (see fp8_b128_pack_scale_row_kernel).
        // Buffer-fit invariant (gemm_capi.h): the in-place allocator sizes
        // this tensor's data buffer to fit the on-disk (N, n_groups_k*130)
        // footprint (130*N*K/128 bytes); this layout only ever needs
        // N*K + 4*N bytes, which is always <= that for FP8_B128_BLOCK_SIZE=128.
        GGML_ASSERT((size_t) 130 * (size_t) N * (size_t) K / 128 >=
                     (size_t) N * (size_t) K + 4 * (size_t) N &&
                     "FP8_B128_LAYOUT_RDNA4_TRFEED: N*K+4N exceeds the in-place buffer footprint");
        fp8_b128_pack_scale_row_kernel<<<(N + 255) / 256, 256, 0, stream>>>(staging, dst_scale, N, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int tiles_n = N / FP8_B128_BLOCK_SIZE;
    const int scale_total = n_groups_k * tiles_n;
    fp8_b128_pack_scale_kernel<<<(scale_total + 255) / 256, 256, 0, stream>>>(staging, dst_scale, N, K, n_groups_k);
    CUDA_CHECK(cudaGetLastError());
    if (getenv("WP_FP8B128_CHECK_SCALE") != nullptr) {
        const dim3 grid_chk((unsigned) tiles_n, (unsigned) n_groups_k, 1);
        fp8_b128_check_scale_kernel<<<grid_chk, 1, 0, stream>>>(staging, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
    }
}

// Inverse of fp8_b128_pack_for_layout: reconstruct the on-disk block bytes
// (dst, (N, n_groups_k*130)) from a packed FP8_B128 entry of the given layout.
static void fp8_b128_unpack_for_layout(
    cudaStream_t stream, const uint8_t * src_packed, const float * src_scale, uint8_t * dst,
    int32_t N, int32_t K, int32_t n_groups_k, int32_t layout) {
    constexpr int TPB = 256;
    const size_t total_bytes = (size_t) N * (size_t) K;
    const int grid_x = (int) std::min<size_t>((total_bytes + TPB - 1) / TPB, (size_t) 65535);
    if (layout == FP8_B128_LAYOUT_PRESHUFFLE) {
        fp8_b128_unpack_weight_kernel<<<grid_x, TPB, 0, stream>>>(src_packed, dst, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
    } else if (layout == FP8_B128_LAYOUT_GENERIC) {
        fp8_b128_unpack_weight_generic_kernel<<<grid_x, TPB, 0, stream>>>(src_packed, dst, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
    } else {
        uint8_t * tmp_kn = nullptr;
        CUDA_CHECK(cudaMalloc((void **) &tmp_kn, (size_t) K * (size_t) N));
        const hipError_t rc = rdna4_unshuffle_b_ml8fp8(src_packed, tmp_kn, K, N, stream);
        GGML_ASSERT(rc == hipSuccess && "rdna4_unshuffle_b_ml8fp8 (fp8_b128) failed");
        fp8_b128_unpack_weight_generic_kernel<<<grid_x, TPB, 0, stream>>>(tmp_kn, dst, N, K, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(tmp_kn);
    }
    if (layout == FP8_B128_LAYOUT_RDNA4_TRFEED) {
        fp8_b128_unpack_scale_row_kernel<<<(N + 255) / 256, 256, 0, stream>>>(src_scale, dst, N, n_groups_k);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const int tiles_n = N / FP8_B128_BLOCK_SIZE;
    const int scale_total = n_groups_k * tiles_n;
    fp8_b128_unpack_scale_kernel<<<(scale_total + 255) / 256, 256, 0, stream>>>(src_scale, dst, N, K, n_groups_k);
    CUDA_CHECK(cudaGetLastError());
}

// Cache-keyed FP8_B128 repack (second-copy fallback), mirroring
// ggml_cuda_ml8_fp8_get_or_repack above. Used by GGML_OP_FP8_MUL_MAT when
// the weight isn't in-place eligible (WP_ML8_INPLACE=0, or N not a multiple
// of 128 — e.g. some test-backend-ops shapes) so the AITER preshuffle GEMM
// still has somewhere to read the preshuffled layout + scale table from.
// (g_fp8_b128_cache_mu / g_fp8_b128_cache declared near g_ml8_fp8_cache above.)
static const ml8_weight_repack_t * ggml_cuda_fp8_b128_get_or_repack(
    cudaStream_t stream, const ggml_tensor * w) {

    if (w == nullptr || w->data == nullptr || w->type != GGML_TYPE_FP8_B128) {
        return nullptr;
    }
    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    if (K <= 0 || N <= 0 || K % FP8_B128_BLOCK_SIZE != 0 || N % FP8_B128_BLOCK_SIZE != 0) {
        return nullptr;
    }
    const int32_t n_groups_k = K / FP8_B128_BLOCK_SIZE;
    const int32_t tiles_n    = N / FP8_B128_BLOCK_SIZE;
    const void * key = w->data;

    // Prefer the in-place registry if this weight happens to be packed
    // there already (e.g. it WAS eligible and WP_ML8_INPLACE wasn't 0).
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(key);
        if (it != g_ml8_inplace.end() && it->second.packed && it->second.type == GGML_TYPE_FP8_B128) {
            return &it->second.info;
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_fp8_b128_cache_mu);
        auto it = g_fp8_b128_cache.find(key);
        if (it != g_fp8_b128_cache.end()) {
            return &it->second.info;
        }
    }

    void *  d_packed = nullptr;
    float * d_scale  = nullptr;
    const size_t packed_bytes = (size_t) K * (size_t) N;
    const int32_t layout_for_alloc = fp8_b128_current_layout();
    // FP8_B128_LAYOUT_RDNA4_TRFEED's scale table is fp32[N] (one scalar per
    // output row), NOT the [K/128,N/128] tile table the other three layouts
    // share -- and N can exceed n_groups_k*tiles_n for K < N (e.g. K=5120,
    // N=17408: n_groups_k*tiles_n = 40*136 = 5440 < 17408), so reusing the
    // tile-table formula here would under-allocate and let
    // fp8_b128_pack_scale_row_kernel write past the buffer.
    const size_t scale_bytes = (layout_for_alloc == FP8_B128_LAYOUT_RDNA4_TRFEED)
        ? (size_t) N * sizeof(float)
        : (size_t) n_groups_k * (size_t) tiles_n * sizeof(float);

    cudaError_t err = cudaMalloc(&d_packed, packed_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[fp8_b128] cudaMalloc(packed=%zu) failed: %s\n", packed_bytes, cudaGetErrorString(err));
        return nullptr;
    }
    err = cudaMalloc((void **) &d_scale, scale_bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[fp8_b128] cudaMalloc(scale=%zu) failed: %s\n", scale_bytes, cudaGetErrorString(err));
        cudaFree(d_packed);
        return nullptr;
    }

    const int32_t layout = layout_for_alloc;
    fp8_b128_pack_for_layout(stream, (const uint8_t *) w->data, (uint8_t *) d_packed, d_scale,
        N, K, n_groups_k, layout);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[fp8_b128] repack kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_packed);
        cudaFree(d_scale);
        return nullptr;
    }

    std::lock_guard<std::mutex> lock(g_fp8_b128_cache_mu);
    auto it = g_fp8_b128_cache.find(key);
    if (it != g_fp8_b128_cache.end()) {
        cudaFree(d_packed);
        cudaFree(d_scale);
        return &it->second.info;
    }
    cache_entry_t entry{};
    entry.info.b_packed   = d_packed;
    entry.info.b_scale    = d_scale;
    entry.info.N          = N;
    entry.info.K          = K;
    entry.info.n_groups_k = n_groups_k;
    entry.info.group_size = FP8_B128_BLOCK_SIZE;
    entry.info.layout     = layout;
    auto [ins_it, _ins_ok] = g_fp8_b128_cache.emplace(key, entry);
    return &ins_it->second.info;
}

bool ggml_cuda_ml8_inplace_eligible(const ggml_tensor * t) {
    // Pre-converted radiance bytes (GGUF-marked) are uploaded raw, never trfeed-packed.
    if (t != nullptr && (t->flags & GGML_TENSOR_FLAG_ML8_RADIANCE_PRE)) {
        return false;
    }
    static const bool disabled = [] {
        const char * e = getenv("WP_ML8_INPLACE");
        if (e != nullptr && atoi(e) == 0) {
            return true;
        }
        // RDNA4_INKLING_FAST=1: the Inkling fast path reads 2-D ML8_FP8 weights in their on-disk block layout and
        // repacks them itself (llama-inkling-fast.cpp, ikf_ml8_repack); the in-place FP8-WMMA layout would corrupt that
        const char * f = getenv("RDNA4_INKLING_FAST");
        return f != nullptr && strcmp(f, "1") == 0;
    }();
    if (disabled || t == nullptr || t->view_src != nullptr) {
        return false;
    }
    if (t->type != GGML_TYPE_ML8_FP8 && t->type != GGML_TYPE_ML8_4 && t->type != GGML_TYPE_FP8_B128 &&
        t->type != GGML_TYPE_ML8_3) {
        return false;
    }
    const bool is_fp8_b128 = t->type == GGML_TYPE_FP8_B128;
    const int    qk  = t->type == GGML_TYPE_ML8_4 ? QK_ML8
                      : t->type == GGML_TYPE_ML8_3 ? QK_ML8
                      : is_fp8_b128               ? FP8_B128_BLOCK_SIZE
                                                    : QK_ML8_FP8;
    const size_t bsz = t->type == GGML_TYPE_ML8_4 ? sizeof(block_ml8_4)
                      : t->type == GGML_TYPE_ML8_3 ? sizeof(block_ml8_3)
                      : is_fp8_b128               ? (size_t) FP8_B128_BLOCK_BYTES
                                                    : (size_t) ML8_FP8_BLOCK_BYTES;
    if (t->ne[2] != 1 || t->ne[3] != 1 || t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[0] % qk != 0) {
        return false;
    }
    // ML8_3 in-place layout (ml8_3_common.cu) needs whole 16-column tiles.
    if (t->type == GGML_TYPE_ML8_3 && t->ne[1] % 16 != 0) {
        return false;
    }
    if (t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX) {
        return false;
    }
    // FP8_B128's preshuffled packed layout (design 4(a)) needs whole 128x128
    // N x K tiles for the [K/128, N/128] scale table; N not a multiple of
    // 128 (e.g. some test-backend-ops shapes) falls back to the cache-copy
    // repack path in ggml_cuda_fp8_b128_get_or_repack instead of in-place.
    if (is_fp8_b128 && t->ne[1] % 128 != 0) {
        return false;
    }
    // The trfeed layout stores N*K preshuffled bytes + fp32 [N] row scales; that
    // only fits the on-disk footprint (130*N*K/128) when K >= 256. Smaller K
    // (test shapes only) takes the cache-copy path.
    if (is_fp8_b128 && fp8_b128_current_layout() == FP8_B128_LAYOUT_RDNA4_TRFEED && t->ne[0] < 256) {
        return false;
    }
    // The rdna4 preshuffle (16x16 fragment tiles) needs N % 16 == 0 and K % 16 == 0
    // for ML8_FP8 weights; anything else (small GET_ROWS test tables) stays unpacked.
    if (t->type == GGML_TYPE_ML8_FP8 && ml8_fp8_gemm_current_layout() == ML8_FP8_GEMM_LAYOUT_RDNA4 &&
        (t->ne[1] % 16 != 0 || t->ne[0] % 16 != 0)) {
        return false;
    }
    // Contiguous rows of whole blocks (the loader never hands us anything else).
    return t->nb[0] == bsz && t->nb[1] == (size_t) (t->ne[0] / qk) * bsz;
}

size_t ggml_cuda_ml8_inplace_alloc_size(const ggml_tensor * t) {
    const size_t K = (size_t) t->ne[0];
    const size_t N = (size_t) t->ne[1];
    if (t->type == GGML_TYPE_ML8_3) {
        // lo [N*K/4] + hi [N*K/8] + fp32 scales [K/64, N] == 28 B per 64 weights == ggml_nbytes
        return K * N / 4 + K * N / 8 + (K / QK_ML8) * N * sizeof(float);
    }
    if (t->type == GGML_TYPE_ML8_4) {
        // nibbles [K/2, N] + fp32 scales [K/64, N] == 4.5 bpw, same as on disk
        return K * N / 2 + (K / QK_ML8) * N * sizeof(float);
    }
    if (t->type == GGML_TYPE_FP8_B128) {
        // preshuffled raw e4m3 [N, K] (byte-for-byte permutation of the
        // on-disk qs bytes, same total count) + fp32 scale table
        // [K/128, N/128]. Always smaller than ggml_nbytes(t) (== N*K +
        // 2*N*(K/128) on-disk) since 4*(N/128) < 2*N — see design 4(a).
        return K * N + 4 * (K / FP8_B128_BLOCK_SIZE) * (N / FP8_B128_BLOCK_SIZE);
    }
    // raw e4m3 [K, N] + fp16 scales [K/32, N] == 8.5 bpw, same as on disk
    // (== ggml_nbytes(t)).
    return K * N + (K / QK_ML8_FP8) * N * sizeof(__half);
}

bool ggml_cuda_ml8_inplace_is_packed(const void * data) {
    std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
    auto it = g_ml8_inplace.find(data);
    return it != g_ml8_inplace.end() && it->second.packed;
}

void ggml_cuda_ml8_inplace_alias(const void * src_data, const void * dst_data) {
    std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
    auto it = g_ml8_inplace.find(src_data);
    if (it == g_ml8_inplace.end() || !it->second.packed) {
        return;
    }
    inplace_entry_t e = it->second;
    const ptrdiff_t delta = (const char *) dst_data - (const char *) src_data;
    e.info.b_packed = (void *) ((char *) e.info.b_packed + delta);
    e.info.b_scale  = (void *) ((char *) e.info.b_scale  + delta);
    g_ml8_inplace[dst_data] = e;
}

void ggml_cuda_ml8_inplace_forget_range(const void * base, size_t size) {
    ml8_fp8_forget_converted_range(base, size);
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
    for (auto it = g_ml8_inplace.begin(); it != g_ml8_inplace.end(); ) {
        const char * p = (const char *) it->first;
        if (p >= lo && p < hi) {
            if (it->second.staging != nullptr) {
                cudaFree(it->second.staging);
            }
            it = g_ml8_inplace.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_ml8_inplace_set(
    cudaStream_t  stream,
    ggml_tensor * t,
    const void *  data,
    size_t        offset,
    size_t        size,
    size_t        n_copies,
    size_t        stride_tensor,
    size_t        stride_data) {

    GGML_ASSERT(ggml_cuda_ml8_inplace_eligible(t));
    // New bytes are being written into this tensor: any radiance conversion of the old ones is void.
    ml8_fp8_forget_converted_range(t->data, ggml_nbytes(t));
    const bool    is_ml8_4    = t->type == GGML_TYPE_ML8_4;
    const bool    is_ml8_3    = t->type == GGML_TYPE_ML8_3;
    const bool    is_fp8_b128 = t->type == GGML_TYPE_FP8_B128;
    const int32_t K          = (int32_t) t->ne[0];
    const int32_t N          = (int32_t) t->ne[1];
    const int32_t group_size = (is_ml8_4 || is_ml8_3) ? QK_ML8 : is_fp8_b128 ? FP8_B128_BLOCK_SIZE : QK_ML8_FP8;
    const int32_t n_groups_k = K / group_size;
    // FP8_B128's preshuffled bytes are also K*N (a byte permutation, same
    // count as raw e4m3 [K,N]) — same packed_sz formula as ML8_FP8.
    // ML8_3: lo [K*N/4] then hi [K*N/8]; b_scale follows at 3*K*N/8 (ml8_3_common.cu).
    const size_t  packed_sz  = is_ml8_3 ? (size_t) K * (size_t) N / 4 + (size_t) K * (size_t) N / 8
                             : is_ml8_4 ? (size_t) K * (size_t) N / 2 : (size_t) K * (size_t) N;
    const size_t  nbytes     = ggml_nbytes(t);
    GGML_ASSERT(n_copies >= 1);
    GGML_ASSERT(offset + (n_copies - 1) * stride_tensor + size <= nbytes);

    std::unique_lock<std::mutex> lock(g_ml8_inplace_mu);
    inplace_entry_t & e = g_ml8_inplace[t->data];
    if (e.info.b_packed == nullptr) {
        e.info.b_packed   = t->data;
        e.info.b_scale    = (void *) ((char *) t->data + packed_sz);
        e.info.N          = N;
        e.info.K          = K;
        e.info.n_groups_k = n_groups_k;
        e.info.group_size = group_size;
        e.info.layout     = is_fp8_b128 ? fp8_b128_current_layout()
                          : (t->type == GGML_TYPE_ML8_FP8) ? ml8_fp8_layout_for(N, K)
                          : is_ml8_4 ? ml8_4_layout_for_tensor(N)
                          : 0;
        e.type            = t->type;
        e.nbytes          = nbytes;
        e.staging         = nullptr;
        e.received        = 0;
        e.packed          = false;
    }
    if (e.packed) {
        // Re-writing an already packed tensor: start over from a fresh staging.
        e.packed   = false;
        e.received = 0;
    }
    if (e.staging == nullptr) {
        CUDA_CHECK(cudaMalloc((void **) &e.staging, nbytes));
    }
    uint8_t * staging = e.staging;
    lock.unlock();

    if (n_copies == 1 || (stride_tensor == size && stride_data == size)) {
        CUDA_CHECK(cudaMemcpyAsync(staging + offset, data, size * n_copies, cudaMemcpyHostToDevice, stream));
    } else {
        CUDA_CHECK(cudaMemcpy2DAsync(staging + offset, stride_tensor, data, stride_data, size, n_copies,
                                     cudaMemcpyHostToDevice, stream));
    }

    lock.lock();
    e.received += size * n_copies;
    const bool complete = e.received >= nbytes;
    if (complete) {
        if (is_fp8_b128) {
            fp8_b128_pack_for_layout(stream, staging, (uint8_t *) e.info.b_packed, (float *) e.info.b_scale,
                N, K, n_groups_k, e.info.layout);
            CUDA_CHECK(cudaGetLastError());
        } else if (is_ml8_4) {
            // MAD-305: layout-aware (RDNA4_TRFEED default on gfx1201, TRITON
            // via MT_ML8_4_LAYOUT=triton or a non-128-multiple N).
            ml8_4_pack_for_layout(
                stream, staging, (uint8_t *) e.info.b_packed, (float *) e.info.b_scale,
                N, K, n_groups_k, e.info.layout);
            CUDA_CHECK(cudaGetLastError());
        } else if (is_ml8_3) {
            // ML8_3: AOS staging -> canonical in-place layout (ml8_3_common.cu).
            ml8_3_pack_on_complete(stream, staging, (uint8_t *) e.info.b_packed, N, K);
            CUDA_CHECK(cudaGetLastError());
        } else {
            // GGML_TYPE_ML8_FP8: layout-aware (MAD-305 Phase 5) -- TRITON packs
            // straight into e.info.b_packed; RDNA4 stages through a temp [K,N]
            // buffer and shuffles into the trfeed fragment-tile layout.
            ml8_fp8_pack_for_layout(
                stream, staging, (uint8_t *) e.info.b_packed, (__half *) e.info.b_scale,
                N, K, n_groups_k, e.info.layout);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    lock.unlock();

    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (complete) {
        lock.lock();
        CUDA_CHECK(cudaFree(staging));
        e.staging  = nullptr;
        e.received = 0;
        e.packed   = true;
    }
}

void ggml_cuda_ml8_inplace_get(
    cudaStream_t        stream,
    const ggml_tensor * t,
    void *              data,
    size_t              offset,
    size_t              size) {

    // A radiance-converted ML8_FP8 weight has no trfeed/ML8 bytes to unpack back to block form.
    GGML_ASSERT(!ml8_fp8_is_converted_in_place(t->data) &&
                "ggml_cuda_ml8_inplace_get: MT_ML8_FP8_RADIANCE converted this ML8_FP8 weight in place; "
                "its bytes are radiance-format and cannot be read back as ML8_FP8");

    ml8_weight_repack_t info;
    size_t nbytes;
    ggml_type type;
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(t->data);
        GGML_ASSERT(it != g_ml8_inplace.end() && it->second.packed &&
            "ml8 in-place tensor read before it was fully written");
        info   = it->second.info;
        nbytes = it->second.nbytes;
        type   = it->second.type;
    }
    GGML_ASSERT(offset + size <= nbytes);

    uint8_t * tmp = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, nbytes));
    if (type == GGML_TYPE_FP8_B128) {
        fp8_b128_unpack_for_layout(stream, (const uint8_t *) info.b_packed, (const float *) info.b_scale, tmp,
            info.N, info.K, info.n_groups_k, info.layout);
    } else if (type == GGML_TYPE_ML8_4) {
        ml8_4_unpack_for_layout(stream, (const uint8_t *) info.b_packed, (const float *) info.b_scale, tmp,
            info.N, info.K, info.n_groups_k, info.layout);
    } else if (type == GGML_TYPE_ML8_3) {
        // Readback returns the ORIGINAL AOS block bytes (exact inverse of the pack).
        ml8_3_unpack_for_layout(stream, (const uint8_t *) info.b_packed, tmp, info.N, info.K);
    } else {
        // GGML_TYPE_ML8_FP8: layout-aware (MAD-305 Phase 5).
        ml8_fp8_unpack_for_layout(
            stream, (const uint8_t *) info.b_packed, (const __half *) info.b_scale, tmp,
            info.N, info.K, info.n_groups_k, info.layout);
    }
    CUDA_CHECK(cudaMemcpyAsync(data, tmp + offset, size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(tmp));
}

// Device-side variant of ggml_cuda_ml8_inplace_get: unpacks into a fresh
// device buffer instead of copying to a host pointer. Used by the generic
// GET_ROWS dequant fallback (getrows.cu) so it can read the on-disk block
// layout without a host round-trip. Returns nullptr if `t->data` isn't a
// fully-packed FP8_B128 entry.
void * ggml_cuda_ml8_inplace_fp8_b128_unpack_to_device(
    cudaStream_t stream, const ggml_tensor * t) {

    ml8_weight_repack_t info;
    size_t nbytes;
    ggml_type type;
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(t->data);
        if (it == g_ml8_inplace.end() || !it->second.packed) {
            return nullptr;
        }
        info   = it->second.info;
        nbytes = it->second.nbytes;
        type   = it->second.type;
    }
    if (type != GGML_TYPE_FP8_B128) {
        return nullptr;
    }

    uint8_t * tmp = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, nbytes));
    fp8_b128_unpack_for_layout(stream, (const uint8_t *) info.b_packed, (const float *) info.b_scale, tmp,
        info.N, info.K, info.n_groups_k, info.layout);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return tmp;
}

// ML8_FP8 sibling of ggml_cuda_ml8_inplace_fp8_b128_unpack_to_device above:
// unpacks a packed in-place GGML_TYPE_ML8_FP8 entry into a freshly cudaMalloc'd
// device buffer of on-disk block_ml8_fp8 bytes, layout-aware (MAD-305 Phase 5
// -- mirrors how FP8_B128's GENERIC/PRESHUFFLE pair is handled). Used by the
// GET_ROWS dequant fallback (getrows.cu) when the fast packed-layout kernel
// (ggml_cuda_ml8_inplace_get_rows) declines an RDNA4-layout weight. Caller
// owns the returned pointer and must cudaFree it. Returns nullptr if
// `t->data` isn't a fully-packed ML8_FP8 entry.
void * ggml_cuda_ml8_inplace_ml8fp8_unpack_to_device(
    cudaStream_t stream, const ggml_tensor * t) {

    ml8_weight_repack_t info;
    size_t nbytes;
    ggml_type type;
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(t->data);
        if (it == g_ml8_inplace.end() || !it->second.packed) {
            return nullptr;
        }
        info   = it->second.info;
        nbytes = it->second.nbytes;
        type   = it->second.type;
    }
    if (type != GGML_TYPE_ML8_FP8) {
        return nullptr;
    }

    uint8_t * tmp = nullptr;
    CUDA_CHECK(cudaMalloc((void **) &tmp, nbytes));
    ml8_fp8_unpack_for_layout(
        stream, (const uint8_t *) info.b_packed, (const __half *) info.b_scale, tmp,
        info.N, info.K, info.n_groups_k, info.layout);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return tmp;
}

// get_rows over the packed layout: row n of the logical [N, K] weight is
// column n of b_fp8 [K, N]. One block per output row, threads stride K.
//
// RDNA4 layout: b_fp8 is the tile-major global_load_tr_b64 fragment layout
// written by rdna4_preshuffle_b_ml8fp8 (aiter-integration/rdna4_fp8_gemm/
// gemm_blockscale.hip): 16x16 tiles of 256 bytes, tile (kt,nt) at
// (kt*NT + nt)*256, element (kl,nl) at lane L = nl | ((kl>>3)&1)<<4,
// slot s = kl&7, byte trperm(L,s). Reading it in place keeps token_embd
// lookups free of the full-table unpack (and its malloc + stream syncs, which
// are illegal while a HIP graph is capturing -- the DFlash draft's shared
// ML8_FP8 token_embd hit exactly that).
static __device__ __forceinline__ size_t ml8_fp8_rdna4_offset(int k, int n, int NT) {
    const int kt = k >> 4, nt = n >> 4, kl = k & 15, nl = n & 15;
    const int L  = nl | (((kl >> 3) & 1) << 4);
    const int sl = kl & 7;
    const int tr = (L & 7) + ((L >> 3) & 1) * 32 + ((L >> 4) & 1) * 128 + (sl & 3) * 8 + ((sl >> 2) & 1) * 64;
    return (size_t) (kt * NT + nt) * 256 + (size_t) tr;
}

template <typename dst_t, bool rdna4>
static __global__ void ml8_fp8_packed_get_rows_kernel(
    const uint8_t * __restrict__ b_fp8,     // (K, N), or RDNA4 tile layout
    const __half  * __restrict__ b_scale,   // (K/32, N), fp16
    const int32_t * __restrict__ ids,
    dst_t         * __restrict__ dst,
    int K, int N,
    int64_t ne10, int64_t ne11,
    size_t nb10, size_t nb11, size_t nb12,
    size_t nb1,  size_t nb2,  size_t nb3) {

    const int64_t i10 = blockIdx.x;
    const int64_t i11 = blockIdx.y;
    const int64_t i12 = blockIdx.z;
    if (i10 >= ne10 || i11 >= ne11) {
        return;
    }
    const int32_t n = *(const int32_t *) ((const char *) ids + i10*nb10 + i11*nb11 + i12*nb12);
    if (n < 0 || n >= N) {
        return;
    }
    dst_t * out = (dst_t *) ((char *) dst + i10*nb1 + i11*nb2 + i12*nb3);
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float scale = __half2float(b_scale[(size_t) (k / QK_ML8_FP8) * N + n]);
        const size_t off = rdna4 ? ml8_fp8_rdna4_offset(k, n, N >> 4) : (size_t) k * N + n;
        const float v = ggml_cuda_e4m3fn_to_fp32(b_fp8[off]) * scale;
        out[k] = ggml_cuda_cast<dst_t>(v);
    }
}

bool ggml_cuda_ml8_inplace_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (src0->type != GGML_TYPE_ML8_FP8) {
        return false;
    }
    ml8_weight_repack_t info;
    {
        std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
        auto it = g_ml8_inplace.find(src0->data);
        if (it == g_ml8_inplace.end() || !it->second.packed) {
            return false;
        }
        info = it->second.info;
    }
    // TRITON = straight [K,N] transpose; RDNA4 = fragment-tile shuffle, read in
    // place via ml8_fp8_rdna4_offset (needs K,N multiples of 16, as the
    // preshuffle itself does). Anything else falls back to the caller's unpack.
    const bool rdna4 = info.layout == ML8_FP8_GEMM_LAYOUT_RDNA4;
    if (!(info.layout == ML8_FP8_GEMM_LAYOUT_TRITON || (rdna4 && info.K % 16 == 0 && info.N % 16 == 0))) {
        return false;
    }
    GGML_ASSERT(src1->type == GGML_TYPE_I32);
    GGML_ASSERT(src1->ne[3] == 1);
    GGML_ASSERT(src0->ne[2] == 1 && src0->ne[3] == 1);

    const dim3 grid((unsigned) src1->ne[0], (unsigned) src1->ne[1], (unsigned) src1->ne[2]);
    const dim3 block(256, 1, 1);
    cudaStream_t stream = ctx.stream();
    switch (dst->type) {
        case GGML_TYPE_F32:
            (rdna4 ? ml8_fp8_packed_get_rows_kernel<float, true> : ml8_fp8_packed_get_rows_kernel<float, false>)<<<grid, block, 0, stream>>>(
                (const uint8_t *) info.b_packed, (const __half *) info.b_scale, (const int32_t *) src1->data, (float *) dst->data,
                info.K, info.N, src1->ne[0], src1->ne[1], src1->nb[0], src1->nb[1], src1->nb[2],
                dst->nb[1], dst->nb[2], dst->nb[3]);
            break;
        case GGML_TYPE_F16:
            (rdna4 ? ml8_fp8_packed_get_rows_kernel<half, true> : ml8_fp8_packed_get_rows_kernel<half, false>)<<<grid, block, 0, stream>>>(
                (const uint8_t *) info.b_packed, (const __half *) info.b_scale, (const int32_t *) src1->data, (half *) dst->data,
                info.K, info.N, src1->ne[0], src1->ne[1], src1->nb[0], src1->nb[1], src1->nb[2],
                dst->nb[1], dst->nb[2], dst->nb[3]);
            break;
        default:
            GGML_ABORT("ml8_fp8 packed get_rows: unsupported dst type %s", ggml_type_name(dst->type));
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// ─────────────────────────────────────────────────────────────────────
// Per-row activation fp32 → e4m3 + scale.
// ─────────────────────────────────────────────────────────────────────

// Standard (non-fnuz) e4m3: bias = 7, m_bits = 3, max representable
// = ±448 (S.1111.110 = 2^8 × 1.75). NaN encoding = S.1111.111. Mirrors
// quantize_row_f8_e4m3_ref in ggml-turbo-quant.c (round-to-nearest-even,
// saturate at ±448). Pulled into a device function here because the
// existing ggml_cuda_fp32_to_ue4m3 in common.cuh targets NVFP4 sub-block
// scales on Blackwell (different format, different range) and isn't
// usable on RDNA.
static __device__ __forceinline__ uint8_t ml8_fp32_to_e4m3(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    // NaN or Inf input → e4m3 NaN (S.1111.111).
    if (exp_b == 0xFFu) {
        return (uint8_t)((sign << 7) | 0x7Fu);
    }
    // Zero (and fp32 subnormals, which underflow to e4m3 zero).
    if (exp_b == 0) {
        return (uint8_t)(sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

    // Saturate to ±448 = e=15, m=6.
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
    }

    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t)(e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m_e4m3 = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m_e4m3 += 1;
        uint32_t e_out = e_e4m3;
        if (m_e4m3 == 8) {
            m_e4m3 = 0;
            e_out += 1;
            // G.6.g.C BUGFIX (2026-05-26): was `e_out >= 15`, which prematurely
            // saturated valid e=15, m=0..6 values (256, 288, ..., 448) to ±448.
            // Only e>15 (= e_real > 8) overflows the E4M3 finite range. The
            // m=7 NaN slot is handled by the `m_e4m3 == 7` guard below. This
            // bug cost ~+0.33 PPL on Cell E vs the Python kernel reference.
            if (e_out > 15) {
                return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t)((sign << 7) | (e_out << 3) | m_e4m3);
    }

    // Subnormal e4m3: |x| < 2^-6. m = round(|x| * 2^9) ∈ {0..7}.
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return (uint8_t)(sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m_e4m3   = implicit >> shift;
    const uint32_t lsb      = m_e4m3 & 1u;
    if (guard && (sticky || lsb)) m_e4m3 += 1;
    if (m_e4m3 >= 8) {
        // Rounded into smallest normal e4m3 (e=1, m=0).
        return (uint8_t)((sign << 7) | (1u << 3));
    }
    return (uint8_t)((sign << 7) | m_e4m3);
}

// E4M3 max representable value. Used to compute per-row scale such
// that `x / scale` lies in roughly [-448, +448].
static constexpr float ML8_FP8_E4M3_MAX = 448.0f;

// Epsilon to avoid divide-by-zero on all-zero rows. Picked so the
// scale stays representable in fp32 while making the cast a no-op
// (every element rounds to fp8 zero).
static constexpr float ML8_ACT_SCALE_EPS = 1e-12f;

// MT_FP8_TRFEED_F32OUT=0 restores the bf16-store + convert path of the
// frozen trfeed prefill GEMM (A/B against the fp32 epilogue).
static bool ml8_trfeed_f32out_disabled() {
    static const bool off = [] {
        const char * e = std::getenv("MT_FP8_TRFEED_F32OUT");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    return off;
}

// MT_ML8_4_GEMM_LOG=1: log once per distinct (M, N, K, path) which ML8_4
// RDNA4_TRFEED GEMM path was taken and its split count, to stderr -- lets
// engagement of the env-gated dispatch branches below (MT_ML8_4_PREFILL_FUSED,
// MT_ML8_4_DECODE_V2) be verified from the router journal (e.g. grepped out
// of a captured stderr log) without instrumenting the caller.
static bool ml8_gemm_log_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_GEMM_LOG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static void ml8_gemm_log_once(const char * path, int64_t M, int32_t N, int32_t K, int splits) {
    if (!ml8_gemm_log_enabled()) {
        return;
    }
    static std::mutex mu;
    static std::unordered_map<std::string, bool> seen;
    char key_buf[160];
    std::snprintf(key_buf, sizeof(key_buf), "%s|%lld|%d|%d", path, (long long) M, N, K);
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(key_buf);
    if (it == seen.end()) {
        seen.emplace(key_buf, true);
        fprintf(stderr, "[ml8-4][gemm-log] path=%s M=%lld N=%d K=%d splits=%d\n",
                path, (long long) M, N, K, splits);
    }
}

// MT_ML8_4_PREFILL_RADIANCE: shared accessor so both the qrot dispatch
// (ggml_cuda_op_fp8_quant_rot[_fused_norm], below) and ml8_mul_mat_core's
// own prefill-radiance GEMM branch read the SAME cached value of the SAME
// env var -- the qrot side only sets ML8_QROT_FLAG_TILED when this is
// nonzero, and the consumer side only trusts that bit when this is nonzero
// too, so the two can never disagree about whether radiance routing is on.
int ggml_cuda_ml8_4_prefill_radiance_mode() {
    static const int mode = [] {
        const char * e = std::getenv("MT_ML8_4_PREFILL_RADIANCE");
        return e ? std::atoi(e) : 0;
    }();
    return mode;
}

// MT_ML8_4_GEMM_LOG=1 logging for the qrot TILED fast path (ml8_cuh's
// ML8_QROT_FLAG_TILED): one "active" line the first time it fires at all,
// and one line per DISTINCT decline reason (so a run that never engages it
// still says why, without spamming once per call).
static void ml8_qrot_tiled_log_active(int K, int a_dim, int b_dim) {
    if (!ml8_gemm_log_enabled()) return;
    static std::atomic<bool> logged{false};
    bool expected = false;
    if (logged.compare_exchange_strong(expected, true)) {
        fprintf(stderr, "[ml8-4] qrot: tiled path active (K=%d, a=%d, b=%d)\n", K, a_dim, b_dim);
    }
}
static void ml8_qrot_tiled_log_decline(const char * reason) {
    if (!ml8_gemm_log_enabled()) return;
    static std::mutex mu;
    static std::unordered_map<std::string, bool> seen;
    std::lock_guard<std::mutex> lock(mu);
    auto it = seen.find(reason);
    if (it == seen.end()) {
        seen.emplace(reason, true);
        fprintf(stderr, "[ml8-4] qrot: tiled path declined (%s)\n", reason);
    }
}

// One block per row M. Each block:
//   1. Cooperatively reads K fp32 elements, computing per-thread |x|max.
//   2. Block-reduces to row absmax via shared memory.
//   3. Thread 0 writes a_scale[m] = absmax / 448 (with epsilon).
//   4. All threads quantize their slice: a_fp8[m, k] = e4m3(x / scale).
//
// ─────────────────────────────────────────────────────────────────────
// G.6.h: ml8 GEMV kernel for M=1 (decode hot path).
//
// At M=1 the standard ml8 mul_mat path pads M up to 16 and feeds the
// Triton blockscale gemm, which spends 15/16 of its compute on
// zero-padded rows. rocprofv3 (2026-05-26) showed the ml8 gemm at 70.6%
// of decode GPU time, 4× off memory-bandwidth ceiling.
//
// This naïve GEMV is the first-pass correctness target:
//   - 1 block per N-tile of size BN=64 output columns
//   - 1 thread per output column (no K-cooperative reduction yet)
//   - Each thread does the full K reduction, reading the same a[K]
//     and the per-K-group centroid LUT + scale.
//   - a[K] cached in LDS (loaded once per block, shared by all 64
//     threads = 64 output cols).
//
// Inputs:
//   a       : [K]                fp32 post-rotation activation
//   b_pack  : [K/2, N]           uint8 packed nibbles (lo at k=even, hi at k=odd)
//   b_scale : [n_groups_k, N]    fp32 per-(group, col) scale
//   lut     : [n_groups_k, 16]   fp8 e4m3 centroid LUT per K-group
//   c       : [N]                fp32 output
//
// Per-thread inner loop unrolls the 32-byte K-group as 32 nibble pairs.
// ─────────────────────────────────────────────────────────────────────

// GEMV tile: BN output columns × K_COOP threads per column.
// Block size = BN * K_COOP = 256 threads. 4-way K-cooperative reduction
// per output column splits the K loop across 4 threads, then merges via
// shared memory. Groups are strided over the K_COOP threads, so n_groups_k
// need not divide evenly (TP K-slices do not).
// G.6.h sweep: kernel is templated on <BN, K_COOP, USE_LDS_A, LAYOUT>.
// Dispatch reads env vars ML8_GEMV_BN / ML8_GEMV_K_COOP / ML8_GEMV_LDS_A /
// ML8_GEMV_LAYOUT and routes to the matching instantiation. After the
// sweep picks a winner, collapse to a single non-templated kernel.
//
// LAYOUT semantics:
//   LAYOUT=0 (cross_warp): tid = n_local + k_part * BN. K_COOP threads
//     reducing one col span multiple waves → must use LDS reduction.
//   LAYOUT=1 (within_warp): tid = k_part + n_local * K_COOP. K_COOP
//     threads for one col are consecutive lane IDs within a wave → can
//     use __shfl_xor for in-register reduction.

static __device__ __forceinline__ float ml8_fp8_e4m3_to_fp32(uint8_t b) {
    // Standard E4M3: bias=7, m=3 bits. NaN at S.1111.111.
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp_b = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp_b == 0) {
        // Zero or subnormal: (-1)^s * mant * 2^-9 (OCP e4m3fn; no implicit leading 1).
        const float v = (float) mant * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp_b == 15 && mant == 7) {
        return __builtin_nanf("");
    }
    const int e_real = (int) exp_b - 7;
    const float frac = 1.0f + (float) mant * (1.0f / 8.0f);
    float v;
    // scalbnf is fp32-clean for our exponent range (e_real ∈ [-6, 8]).
    v = frac * exp2f((float) e_real);
    return sign ? -v : v;
}

// Templated GEMV kernel — sweepable on (BN, K_COOP, USE_LDS_A, LAYOUT).
//   LAYOUT=0: cross_warp index, LDS reduce.
//   LAYOUT=1: within_warp index, __shfl_xor reduce.
template <int BN, int K_COOP, bool USE_LDS_A, int LAYOUT>
static __global__ void ml8_gemv_tpl(
    const float   * __restrict__ a,        // [K]
    const uint8_t * __restrict__ b_pack,   // [K/2, N]
    const float   * __restrict__ b_scale,  // [n_groups_k, N]
    const uint8_t * __restrict__ lut,      // [n_groups_k, 16] fp8 e4m3
    float         * __restrict__ c,        // [N]
    int K, int N, int n_groups_k) {

    constexpr int TPB = BN * K_COOP;
    const int tid = threadIdx.x;

    int n_local, k_part;
    if (LAYOUT == 0) {
        n_local = tid % BN;
        k_part  = tid / BN;
    } else {
        n_local = tid / K_COOP;
        k_part  = tid % K_COOP;
    }
    const int n_base = blockIdx.x * BN;
    const int n      = n_base + n_local;

    // K groups are strided across the K_COOP threads of a column so any
    // n_groups_k is covered exactly once (a contiguous n_groups_k / K_COOP
    // split silently dropped the remainder — TP K-slices such as 12544 or
    // 4992 give 196 / 78 groups, and K=256 gives fewer groups than threads).

    // Optional LDS cache for activations.
    extern __shared__ float s_mem[];
    float * s_a = USE_LDS_A ? s_mem : nullptr;
    if (USE_LDS_A) {
        for (int kk = tid; kk < K; kk += TPB) {
            s_a[kk] = a[kk];
        }
        __syncthreads();
    }

    float acc = 0.0f;
    if (n < N) {
        for (int g = k_part; g < n_groups_k; g += K_COOP) {
            const float scale_gn = b_scale[g * N + n];
            const uint8_t * lut_g = lut + g * 16;
            const int k_base = g * 64;
            float group_acc = 0.0f;
            #pragma unroll
            for (int p = 0; p < 32; p++) {
                const int k = k_base + p * 2;
                const uint8_t byte = b_pack[(k / 2) * N + n];
                const uint8_t lo_idx = byte & 0x0F;
                const uint8_t hi_idx = (byte >> 4) & 0x0F;
                const float c_lo = ml8_fp8_e4m3_to_fp32(lut_g[lo_idx]);
                const float c_hi = ml8_fp8_e4m3_to_fp32(lut_g[hi_idx]);
                const float a_lo = USE_LDS_A ? s_a[k]     : a[k];
                const float a_hi = USE_LDS_A ? s_a[k + 1] : a[k + 1];
                group_acc += a_lo * c_lo;
                group_acc += a_hi * c_hi;
            }
            acc += group_acc * scale_gn;
        }
    }

    if (K_COOP == 1) {
        if (n < N) c[n] = acc;
        return;
    }

    if (LAYOUT == 1) {
        // Within-warp reduce via __shfl_xor across K_COOP lanes (lane stride 1).
        #pragma unroll
        for (int off = K_COOP / 2; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off, K_COOP);
        }
        if (k_part == 0 && n < N) c[n] = acc;
    } else {
        // Cross-warp reduce via LDS.
        // Reuse s_mem when USE_LDS_A is false; otherwise allocate after s_a.
        extern __shared__ float s_mem2[];
        float * s_partial = USE_LDS_A ? (s_mem2 + K) : s_mem2;
        s_partial[n_local * K_COOP + k_part] = acc;
        __syncthreads();
        if (k_part == 0 && n < N) {
            float sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < K_COOP; i++) {
                sum += s_partial[n_local * K_COOP + i];
            }
            c[n] = sum;
        }
    }
}

// Dispatch helper: returns true if a matching template was launched.
// We enumerate a curated set of (BN, K_COOP, USE_LDS_A, LAYOUT) tuples;
// the sweep harness sets these via env vars and we route accordingly.
#define ML8_GEMV_DISPATCH(BN, KC, LDS, LAYOUT)                                          \
    if (bn_v == (BN) && kc_v == (KC) && lds_v == (LDS) && layout_v == (LAYOUT)) {       \
        constexpr int TPB = (BN) * (KC);                                                \
        const size_t shmem = (size_t) ((LDS) ? K : 0) * sizeof(float)                   \
                           + (size_t) ((KC) > 1 && (LAYOUT) == 0 ? (BN) * (KC) : 0)     \
                             * sizeof(float);                                           \
        ml8_gemv_tpl<(BN),(KC),(LDS),(LAYOUT)><<<                                       \
            dim3((N + (BN) - 1) / (BN)), dim3(TPB), shmem, stream>>>(                   \
                a, b_pack, b_scale, lut, c, K, N, n_groups_k);                          \
        return true;                                                                    \
    }

static bool ml8_gemv_dispatch_env(
    cudaStream_t stream, const float * a, const uint8_t * b_pack,
    const float * b_scale, const uint8_t * lut, float * c,
    int K, int N, int n_groups_k) {

    auto env_int = [](const char * name, int def) {
        const char * s = std::getenv(name);
        if (!s) return def;
        return std::atoi(s);
    };
    // G.6.h M1 sweep winner (2026-05-26): BN=16, K_COOP=8, LDS=0, LAYOUT=0
    // → 30.66 t/s decode on Qwen3.5-4B Cell E. Env vars override for
    // continued M2/M3 experimentation (vector loads, fp8 intrinsics, etc.).
    const int bn_v     = env_int("ML8_GEMV_BN", 16);
    const int kc_v     = env_int("ML8_GEMV_K_COOP", 8);
    const int lds_v    = env_int("ML8_GEMV_LDS_A", 0);
    const int layout_v = env_int("ML8_GEMV_LAYOUT", 0);

    // BN ∈ {8,16,32,64,128} × K_COOP ∈ {1,2,4,8} × LDS_A ∈ {0,1} × LAYOUT ∈ {0,1}
    // Pruned: K_COOP=1 ignores LAYOUT (use LAYOUT=0); BN*K_COOP must be ≤ 1024.

    // K_COOP=1 family (no reduction; LAYOUT irrelevant — pass 0).
    ML8_GEMV_DISPATCH(  8, 1, 0, 0); ML8_GEMV_DISPATCH(  8, 1, 1, 0);
    ML8_GEMV_DISPATCH( 16, 1, 0, 0); ML8_GEMV_DISPATCH( 16, 1, 1, 0);
    ML8_GEMV_DISPATCH( 32, 1, 0, 0); ML8_GEMV_DISPATCH( 32, 1, 1, 0);
    ML8_GEMV_DISPATCH( 64, 1, 0, 0); ML8_GEMV_DISPATCH( 64, 1, 1, 0);
    ML8_GEMV_DISPATCH(128, 1, 0, 0); ML8_GEMV_DISPATCH(128, 1, 1, 0);

    // K_COOP=2
    ML8_GEMV_DISPATCH(  8, 2, 0, 0); ML8_GEMV_DISPATCH(  8, 2, 0, 1);
    ML8_GEMV_DISPATCH(  8, 2, 1, 0); ML8_GEMV_DISPATCH(  8, 2, 1, 1);
    ML8_GEMV_DISPATCH( 16, 2, 0, 0); ML8_GEMV_DISPATCH( 16, 2, 0, 1);
    ML8_GEMV_DISPATCH( 16, 2, 1, 0); ML8_GEMV_DISPATCH( 16, 2, 1, 1);
    ML8_GEMV_DISPATCH( 32, 2, 0, 0); ML8_GEMV_DISPATCH( 32, 2, 0, 1);
    ML8_GEMV_DISPATCH( 32, 2, 1, 0); ML8_GEMV_DISPATCH( 32, 2, 1, 1);
    ML8_GEMV_DISPATCH( 64, 2, 0, 0); ML8_GEMV_DISPATCH( 64, 2, 0, 1);
    ML8_GEMV_DISPATCH( 64, 2, 1, 0); ML8_GEMV_DISPATCH( 64, 2, 1, 1);
    ML8_GEMV_DISPATCH(128, 2, 0, 0); ML8_GEMV_DISPATCH(128, 2, 0, 1);
    ML8_GEMV_DISPATCH(128, 2, 1, 0); ML8_GEMV_DISPATCH(128, 2, 1, 1);

    // K_COOP=4
    ML8_GEMV_DISPATCH(  8, 4, 0, 0); ML8_GEMV_DISPATCH(  8, 4, 0, 1);
    ML8_GEMV_DISPATCH(  8, 4, 1, 0); ML8_GEMV_DISPATCH(  8, 4, 1, 1);
    ML8_GEMV_DISPATCH( 16, 4, 0, 0); ML8_GEMV_DISPATCH( 16, 4, 0, 1);
    ML8_GEMV_DISPATCH( 16, 4, 1, 0); ML8_GEMV_DISPATCH( 16, 4, 1, 1);
    ML8_GEMV_DISPATCH( 32, 4, 0, 0); ML8_GEMV_DISPATCH( 32, 4, 0, 1);
    ML8_GEMV_DISPATCH( 32, 4, 1, 0); ML8_GEMV_DISPATCH( 32, 4, 1, 1);
    ML8_GEMV_DISPATCH( 64, 4, 0, 0); ML8_GEMV_DISPATCH( 64, 4, 0, 1);
    ML8_GEMV_DISPATCH( 64, 4, 1, 0); ML8_GEMV_DISPATCH( 64, 4, 1, 1);
    ML8_GEMV_DISPATCH(128, 4, 0, 0); ML8_GEMV_DISPATCH(128, 4, 0, 1);
    ML8_GEMV_DISPATCH(128, 4, 1, 0); ML8_GEMV_DISPATCH(128, 4, 1, 1);

    // K_COOP=8
    ML8_GEMV_DISPATCH(  8, 8, 0, 0); ML8_GEMV_DISPATCH(  8, 8, 0, 1);
    ML8_GEMV_DISPATCH(  8, 8, 1, 0); ML8_GEMV_DISPATCH(  8, 8, 1, 1);
    ML8_GEMV_DISPATCH( 16, 8, 0, 0); ML8_GEMV_DISPATCH( 16, 8, 0, 1);
    ML8_GEMV_DISPATCH( 16, 8, 1, 0); ML8_GEMV_DISPATCH( 16, 8, 1, 1);
    ML8_GEMV_DISPATCH( 32, 8, 0, 0); ML8_GEMV_DISPATCH( 32, 8, 0, 1);
    ML8_GEMV_DISPATCH( 32, 8, 1, 0); ML8_GEMV_DISPATCH( 32, 8, 1, 1);
    ML8_GEMV_DISPATCH( 64, 8, 0, 0); ML8_GEMV_DISPATCH( 64, 8, 0, 1);
    ML8_GEMV_DISPATCH( 64, 8, 1, 0); ML8_GEMV_DISPATCH( 64, 8, 1, 1);
    // BN=128, K_COOP=8 = 1024 threads — at block max but legal.
    ML8_GEMV_DISPATCH(128, 8, 0, 0); ML8_GEMV_DISPATCH(128, 8, 0, 1);
    ML8_GEMV_DISPATCH(128, 8, 1, 0); ML8_GEMV_DISPATCH(128, 8, 1, 1);

    std::fprintf(stderr, "[ml8-gemv] no template matches BN=%d K_COOP=%d LDS_A=%d LAYOUT=%d\n",
                 bn_v, kc_v, lds_v, layout_v);
    return false;
}

// (dispatch lives in ml8_gemv_dispatch_env above)

// blockDim.x is fixed at ML8_ACT_QUANT_TPB. We assume K ≥ 1 (caller
// asserts K > 0) but allow K not divisible by TPB — guarded by stride
// loop.
static constexpr int ML8_ACT_QUANT_TPB = 256;

static __global__ void ml8_quantize_activations_kernel(
    const float * __restrict__ src,        // [M_valid, K] row-major
    uint8_t     * __restrict__ a_fp8,      // [M, K] row-major
    float       * __restrict__ a_scale,    // [M]
    int K,
    int M_valid) {

    const int m = blockIdx.x;
    const int tid = threadIdx.x;

    uint8_t       * row_out = a_fp8 + (size_t) m * (size_t) K;

    // GEMM M-padding row: emit zero fp8 + epsilon scale without touching
    // src (which only has M_valid rows). Identical output to the old
    // zero-padded-staging path: quantize(0) = 0x00, absmax 0 → eps scale.
    if (m >= M_valid) {
        for (int k = tid; k < K; k += ML8_ACT_QUANT_TPB) {
            row_out[k] = 0;
        }
        if (tid == 0) {
            a_scale[m] = ML8_ACT_SCALE_EPS;
        }
        return;
    }

    const float   * row_in  = src   + (size_t) m * (size_t) K;

    // Stage 1: per-thread local absmax across the row.
    float local_max = 0.0f;
    for (int k = tid; k < K; k += ML8_ACT_QUANT_TPB) {
        const float v = fabsf(row_in[k]);
        local_max = fmaxf(local_max, v);
    }

    // Stage 2: block reduction via shared memory.
    __shared__ float s_red[ML8_ACT_QUANT_TPB];
    s_red[tid] = local_max;
    __syncthreads();
    #pragma unroll
    for (int off = ML8_ACT_QUANT_TPB / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }
    const float row_absmax = s_red[0];

    // Scale: absmax / 448, floored to epsilon so dividing zero-rows
    // doesn't blow up. Thread 0 writes; everyone uses the same value.
    const float scale     = fmaxf(row_absmax * (1.0f / ML8_FP8_E4M3_MAX), ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        a_scale[m] = scale;
    }

    // Stage 3: quantize.
    for (int k = tid; k < K; k += ML8_ACT_QUANT_TPB) {
        row_out[k] = ml8_fp32_to_e4m3(row_in[k] * inv_scale);
    }
}

void ggml_cuda_ml8_quantize_activations(
    cudaStream_t  stream,
    const float * src_fp32,
    void *        dst_a_fp8,
    float *       dst_a_scale,
    int32_t       M,
    int32_t       K,
    int32_t       M_valid) {

    GGML_ASSERT(M > 0);
    GGML_ASSERT(K > 0);
    GGML_ASSERT(M_valid > 0 && M_valid <= M);
    GGML_ASSERT(src_fp32   != nullptr);
    GGML_ASSERT(dst_a_fp8  != nullptr);
    GGML_ASSERT(dst_a_scale != nullptr);

    const dim3 grid((unsigned) M, 1, 1);
    const dim3 block(ML8_ACT_QUANT_TPB, 1, 1);

    ml8_quantize_activations_kernel<<<grid, block, 0, stream>>>(
        src_fp32,
        (uint8_t *) dst_a_fp8,
        dst_a_scale,
        K,
        M_valid);
}

// ─────────────────────────────────────────────────────────────────────
// G.6.d — fused rotation+quantize GEMM prologue.
//
// One block per output row m: load x[m] into LDS, run the H_b FWHT on each
// of the a_dim slices of length b_dim, apply the small H_a^T left-multiply
// in registers, then absmax-reduce / e4m3-quantize the rotated row straight
// into (a_fp8, a_scale). Replaces the per-GEMM chain
//   memcpy(z) → mt_turbo_fp8_fwht → ml8_h_a_left_multiply →
//   [pad memset+memcpy] → ml8_quantize_activations
// with a single launch.
//
// Bit-equivalence to the unfused chain, piece by piece:
//   * butterfly: same pairing (partner = tid ^ stride) and same lower/upper
//     (a+b) / (partner−self) assignment as mt_turbo_fp8_fwht_kernel, same
//     stage order, same final ×rsqrtf(b_dim) normalize;
//   * H_a^T: same sequential-i accumulation as ml8_h_a_left_multiply_kernel;
//   * quantize: fmaxf absmax is exact regardless of reduction shape, then
//     the same scale/eps/e4m3 math as ml8_quantize_activations_kernel.
//
// blockDim.x = b_dim (pow2, 16..1024); dynamic LDS = K fp32 (gated by
// ggml_cuda_ml8_can_fuse_rot_mm to fit with the static reduce array).
// Rows m ≥ M_valid are GEMM padding: zero fp8 + eps scale, src not read.
static __global__ void ml8_fused_rot_quant_kernel(
    const float * __restrict__ x,        // [M_valid, K] row-major, pre-rotation
    const float * __restrict__ h_a,      // [a_dim, a_dim] row-major
    uint8_t     * __restrict__ a_fp8,    // [M, K] row-major
    float       * __restrict__ a_scale,  // [M]
    int K,
    int a_dim,
    int b_dim,
    int M_valid) {

    extern __shared__ float s_z[];       // K floats: slice a at s_z[a*b_dim ..]
    __shared__ float s_red[1024];        // absmax reduce, blockDim ≤ 1024

    const int m   = blockIdx.x;
    const int tid = threadIdx.x;         // lane l in [0, b_dim)

    uint8_t * row_out = a_fp8 + (size_t) m * (size_t) K;

    if (m >= M_valid) {
        for (int k = tid; k < K; k += b_dim) {
            row_out[k] = 0;
        }
        if (tid == 0) {
            a_scale[m] = ML8_ACT_SCALE_EPS;
        }
        return;
    }

    const float * row_in = x + (size_t) m * (size_t) K;
    for (int k = tid; k < K; k += b_dim) {
        s_z[k] = row_in[k];
    }
    __syncthreads();

    // FWHT per a-slice. Read both pair elements for every slice into
    // registers before any write (the read/sync/write/sync schedule of
    // mt_turbo_fp8_fwht_kernel, with the slice loop hoisted inside).
    float r_new[16];                     // a_dim ≤ 16, gated by can_fuse
    for (int stride = 1; stride < b_dim; stride <<= 1) {
        const int partner = tid ^ stride;
        for (int a = 0; a < a_dim; a++) {
            const float v = s_z[a * b_dim + tid];
            const float p = s_z[a * b_dim + partner];
            r_new[a] = ((tid & stride) == 0) ? (v + p) : (p - v);
        }
        __syncthreads();
        for (int a = 0; a < a_dim; a++) {
            s_z[a * b_dim + tid] = r_new[a];
        }
        __syncthreads();
    }

    // Normalize, then Y[k][l] = sum_i H_a[i, k] * Z[i][l] (per-thread lane).
    const float inv_sqrt_b = rsqrtf((float) b_dim);
    float z_col[16];
    for (int i = 0; i < a_dim; i++) {
        z_col[i] = s_z[i * b_dim + tid] * inv_sqrt_b;
    }
    float y_col[16];
    float local_max = 0.0f;
    for (int k = 0; k < a_dim; k++) {
        float s = 0.0f;
        for (int i = 0; i < a_dim; i++) {
            s += h_a[i * a_dim + k] * z_col[i];
        }
        y_col[k] = s;
        local_max = fmaxf(local_max, fabsf(s));
    }

    s_red[tid] = local_max;
    __syncthreads();
    for (int off = b_dim / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }

    const float scale     = fmaxf(s_red[0] * (1.0f / ML8_FP8_E4M3_MAX), ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        a_scale[m] = scale;
    }

    for (int k = 0; k < a_dim; k++) {
        row_out[k * b_dim + tid] = ml8_fp32_to_e4m3(y_col[k] * inv_scale);
    }
}

// ─────────────────────────────────────────────────────────────────────
// MAD-3xx — fused block_hadamard rotation + per-row quantize (sibling of
// ml8_fused_rot_quant_kernel above, with the H_a^T left-multiply stage
// removed). block_hadamard (Q = I_a ⊗ H_b) has no cross-a_dim mixing, so
// unlike the kronecker kernel this does NOT need a per-thread a_dim-sized
// register array (which would have to be sized for the largest a_dim seen
// in practice, e.g. 38 or 98 for the 4864/12544-wide K-split shards) — every
// output element only ever depends on its own b_dim-wide slice. That lets
// this kernel support ANY a_dim, at the cost of doing the FWHT one a-slice
// at a time (a_dim * 2*log2(b_dim) syncthreads instead of the kronecker
// kernel's 2*log2(b_dim) syncs shared across all slices) — a deliberate
// trade of some sync overhead for no register-array bound. Replaces the
// unfused chain memcpy(z) → mt_turbo_fp8_fwht → [pad] → quantize with one
// launch, same as the kronecker fused kernel does for its case.
//
// blockDim.x = b_dim (pow2, 16..1024); dynamic LDS = K fp32 (same budget
// gate as the kronecker kernel — see ggml_cuda_op_fp8_quant_rot's dispatch).
// Rows m >= M_valid are GEMM padding: zero fp8 + eps scale, src not read.
static __global__ void ml8_fused_blockhad_quant_kernel(
    const float * __restrict__ x,        // [M_valid, K] row-major, pre-rotation
    uint8_t     * __restrict__ a_fp8,    // [M, K] row-major
    float       * __restrict__ a_scale,  // [M]
    int K,
    int a_dim,
    int b_dim,
    int M_valid) {

    extern __shared__ float s_z[];       // K floats: slice a at s_z[a*b_dim ..]
    __shared__ float s_red[1024];        // absmax reduce, blockDim <= 1024

    const int m   = blockIdx.x;
    const int tid = threadIdx.x;         // lane l in [0, b_dim)

    uint8_t * row_out = a_fp8 + (size_t) m * (size_t) K;

    if (m >= M_valid) {
        for (int k = tid; k < K; k += b_dim) {
            row_out[k] = 0;
        }
        if (tid == 0) {
            a_scale[m] = ML8_ACT_SCALE_EPS;
        }
        return;
    }

    const float * row_in = x + (size_t) m * (size_t) K;
    for (int k = tid; k < K; k += b_dim) {
        s_z[k] = row_in[k];
    }
    __syncthreads();

    // FWHT, one a-slice at a time (see the kernel-level comment above for
    // why this trades sync count for no a_dim register-array bound). Each
    // slice's butterfly is the exact same pairing/assignment/stage order as
    // mt_turbo_fp8_fwht_kernel and ml8_fused_rot_quant_kernel's per-a loop.
    for (int a = 0; a < a_dim; a++) {
        float * slice = s_z + a * b_dim;
        for (int stride = 1; stride < b_dim; stride <<= 1) {
            const int partner = tid ^ stride;
            const float v = slice[tid];
            const float p = slice[partner];
            const float newval = ((tid & stride) == 0) ? (v + p) : (p - v);
            __syncthreads();
            slice[tid] = newval;
            __syncthreads();
        }
    }

    // Normalize, then per-row absmax over the WHOLE rotated row (all a_dim
    // slices) — no H_a mixing, so we read straight out of s_z.
    const float inv_sqrt_b = rsqrtf((float) b_dim);
    float local_max = 0.0f;
    for (int a = 0; a < a_dim; a++) {
        const float v = s_z[a * b_dim + tid] * inv_sqrt_b;
        s_z[a * b_dim + tid] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }

    s_red[tid] = local_max;
    __syncthreads();
    for (int off = b_dim / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }

    const float scale     = fmaxf(s_red[0] * (1.0f / ML8_FP8_E4M3_MAX), ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        a_scale[m] = scale;
    }

    for (int a = 0; a < a_dim; a++) {
        row_out[a * b_dim + tid] = ml8_fp32_to_e4m3(s_z[a * b_dim + tid] * inv_scale);
    }
}

// ─────────────────────────────────────────────────────────────────────
// GGML_OP_ML8_MUL_MAT HIP dispatch.
// ─────────────────────────────────────────────────────────────────────

// Process-wide count of ML8_3 rot->mm fused launches (ml8_3_rot_mul_mat). Debug/test only.
static std::atomic<int64_t> g_ml83_rot_fused{0};

int64_t ggml_backend_cuda_ml8_3_rot_fused_count(void) {
    return g_ml83_rot_fused.load(std::memory_order_relaxed);
}

#ifdef GGML_HIP_AITER
// Shared core for the plain and fused ML8_MUL_MAT dispatch. `x` is the fp32
// activation input; when `h_a` is non-null, `x` is the PRE-rotation tensor
// (rot->src[0]) and the fused rotation+quantize prologue runs instead of the
// plain quantize (G.6.d). Shape/gate validation for the fused case happens
// in ggml_cuda_ml8_can_fuse_rot_mm before the graph picks this path.
// ---------------------------------------------------------------------------
// ML8_4 prefill expander prefetch (see the call site in ml8_mul_mat_core).
//
// Two device buffers per GPU (B_shuf fp8 [N*K] + b_scale [N], sized to the
// largest weight seen), a side stream, and per-slot events:
//   ready[s] -- recorded on the side stream after the expand into slot s
//   done[s]  -- recorded on the compute stream after the GEMM that read slot s
// Successor prediction: next_of[w] = the prefill ML8_4 weight that followed w
// last time (the graph order is static per ubatch, so this is exact from the
// second ubatch on; a miss just expands synchronously on the compute stream).
// Acquire(w): if slot s was prefetched for w -> compute stream waits ready[s];
// else expand w into the free slot on the compute stream. Release(w): record
// done[s]; look up w_next; if it has a repack in TRFEED layout, side stream
// waits done[other] then expands w_next into the other slot, records ready.
// Disabled while the compute stream is being captured into a graph (the
// cross-stream fork/join would need explicit capture plumbing) and by
// MT_ML8_4_PREFETCH=0.
// ---------------------------------------------------------------------------
struct ml8_expand_prefetch_slot {
    uint8_t *      b_shuf  = nullptr;
    float *        b_scale = nullptr;
    size_t         cap_nk  = 0;      // bytes allocated for b_shuf
    size_t         cap_n   = 0;      // floats allocated for b_scale
    const void *   w       = nullptr; // weight prefetched into this slot (nullptr = none)
    bool           pending = false;   // expand enqueued on side stream, ready[] valid
    cudaEvent_t    ready   = nullptr;
    cudaEvent_t    done    = nullptr;
    bool           done_valid = false;
};

// What a prefill ML8_4 GEMM needs to expand its weight: the (weight, LUT
// slice, packed layout) triple. cent_data is per NODE (lut_group_off under
// TP), so it is recorded per call, not derived from the weight.
struct ml8_expand_prefetch_src {
    const ggml_tensor *         w         = nullptr;
    const uint8_t *             cent_data = nullptr;
    const ml8_weight_repack_t * repack    = nullptr;
    int                         N = 0, K = 0;
};

struct ml8_expand_prefetch_state {
    int                       device = -1;
    cudaStream_t              side   = nullptr;
    ml8_expand_prefetch_slot  slot[2];
    const void *              last_w = nullptr;
    std::unordered_map<const void *, ml8_expand_prefetch_src> next_of;
};

static ml8_expand_prefetch_state g_ml8_expand_prefetch_states[GGML_CUDA_MAX_DEVICES];

static ml8_expand_prefetch_state * ml8_expand_prefetch_get(int device) {
    // Default: ON for a single GPU (hides the 0.4 s expander behind the GEMMs on the R9700),
    // OFF for multi-GPU tensor parallelism: the side stream is a third stream per device and
    // under the gfx12 2-queue budget it lands on the compute queue of the TB3 card --
    // measured 2026-09-18 on qwen38-27b-ml84-tp 8k: prefetch on 1182 pp, off 1345 pp.
    // MT_ML8_4_PREFETCH=1/0 forces either way.
    static const bool disabled = [] {
        // successor learning is keyed by weight pointer: meaningless (and
        // wrong) when those pointers are reused page slots
        if (ml8_repack_ephemeral()) {
            return true;
        }
        const char * e = std::getenv("MT_ML8_4_PREFETCH");
        if (e != nullptr) {
            return std::strcmp(e, "0") == 0;
        }
        return ggml_cuda_info().device_count > 1;
    }();
    if (disabled) {
        return nullptr;
    }
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    ml8_expand_prefetch_state & st = g_ml8_expand_prefetch_states[device];
    if (st.device < 0) {
        st.device = device;
        CUDA_CHECK(cudaStreamCreateWithFlags(&st.side, cudaStreamNonBlocking));
        for (auto & sl : st.slot) {
            CUDA_CHECK(cudaEventCreateWithFlags(&sl.ready, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&sl.done,  cudaEventDisableTiming));
        }
    }
    return &st;
}

static void ml8_expand_prefetch_reserve(ml8_expand_prefetch_slot & sl, size_t nk, size_t n) {
    if (sl.cap_nk < nk) {
        if (sl.b_shuf) { CUDA_CHECK(cudaFree(sl.b_shuf)); }
        CUDA_CHECK(cudaMalloc(&sl.b_shuf, nk));
        sl.cap_nk = nk;
    }
    if (sl.cap_n < n) {
        if (sl.b_scale) { CUDA_CHECK(cudaFree(sl.b_scale)); }
        CUDA_CHECK(cudaMalloc(&sl.b_scale, n * sizeof(float)));
        sl.cap_n = n;
    }
}

// Returns the slot holding w's expansion, valid on `stream` after this call.
static int ml8_expand_prefetch_acquire(
    ml8_expand_prefetch_state * st, const ggml_tensor * w, const uint8_t * cent_data,
    const ml8_weight_repack_t * repack, int N, int K, cudaStream_t stream) {
    for (int s = 0; s < 2; s++) {
        ml8_expand_prefetch_slot & sl = st->slot[s];
        if (sl.w == w && sl.pending) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, sl.ready, 0));
            sl.pending = false;
            return s;
        }
    }
    // miss: pick the slot not holding last_w's expansion... any slot whose
    // pending expand we won't need. Prefer a slot with no pending expand.
    int s = 0;
    if (st->slot[0].pending && !st->slot[1].pending) { s = 1; }
    else if (st->slot[0].pending && st->slot[1].pending) {
        // both pending (prediction went wrong twice): drain the side stream
        // ordering by waiting on both readies, reuse slot 0
        CUDA_CHECK(cudaStreamWaitEvent(stream, st->slot[0].ready, 0));
        CUDA_CHECK(cudaStreamWaitEvent(stream, st->slot[1].ready, 0));
        st->slot[0].pending = st->slot[1].pending = false;
    }
    ml8_expand_prefetch_slot & sl = st->slot[s];
    // the compute stream is FIFO, so any earlier GEMM that read this slot is
    // ordered before this expand; a pending side-stream expand into it is
    // ordered by the ready wait above.
    if (sl.pending) { CUDA_CHECK(cudaStreamWaitEvent(stream, sl.ready, 0)); sl.pending = false; }
    ml8_expand_prefetch_reserve(sl, (size_t) N * (size_t) K, (size_t) N);
    const hipError_t exp_rc = rdna4_expand_ml84_to_trfeed(
        (const uint8_t *) repack->b_packed, cent_data, (const float *) repack->b_scale,
        N, K, sl.b_shuf, sl.b_scale, stream);
    GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_to_trfeed dispatch failed");
    sl.w = w;
    return s;
}

static void ml8_expand_prefetch_release(
    ml8_expand_prefetch_state * st, int s, const ml8_expand_prefetch_src & cur, cudaStream_t stream) {
    const ggml_tensor * w = cur.w;
    ml8_expand_prefetch_slot & sl = st->slot[s];
    CUDA_CHECK(cudaEventRecord(sl.done, stream));
    sl.done_valid = true;

    // learn the successor of the previous weight, then predict ours
    if (st->last_w != nullptr && st->last_w != w) {
        st->next_of[st->last_w] = cur;
    }
    st->last_w = w;

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }
    auto it = st->next_of.find(w);
    if (it == st->next_of.end()) {
        return;
    }
    const ml8_expand_prefetch_src & nx = it->second;
    const ggml_tensor * wn = nx.w;
    const int o = 1 - s;
    ml8_expand_prefetch_slot & os = st->slot[o];
    if (os.pending) {
        return; // already prefetched something into the other slot
    }
    const int Nn = nx.N;
    const int Kn = nx.K;
    ml8_expand_prefetch_reserve(os, (size_t) Nn * (size_t) Kn, (size_t) Nn);
    // the side stream must not overwrite slot o before the GEMM that last
    // read it (recorded in done[o]) has finished
    if (os.done_valid) {
        CUDA_CHECK(cudaStreamWaitEvent(st->side, os.done, 0));
    }
    const hipError_t exp_rc = rdna4_expand_ml84_to_trfeed(
        (const uint8_t *) nx.repack->b_packed, nx.cent_data, (const float *) nx.repack->b_scale,
        Nn, Kn, os.b_shuf, os.b_scale, st->side);
    GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_to_trfeed (prefetch) dispatch failed");
    CUDA_CHECK(cudaEventRecord(os.ready, st->side));
    os.w = wn;
    os.pending = true;
}

// ---------------------------------------------------------------------------
// ML8_4 prefill expander in-stream cache (multi-GPU tensor-parallel path).
//
// The prefetch machinery above is disabled whenever device_count > 1 (see
// ml8_expand_prefetch_get) because the side stream it needs costs more than
// it saves on the 2-GPU TP path (measured -160 pp). But the TP driver runs
// two 1024-token sub-batches ("slots") interleaved one subgraph step apart:
// slot A computes subgraph i (expand weight W into trfeed layout, run the
// GEMM), then ~4 ms later slot B computes ITS subgraph i, which expands the
// SAME device-resident weight W again (same ggml_tensor, same w->data, same
// per-node cent_data/lut_group_off — TP splits the weight across devices,
// not the LUT or the graph position) and runs its own GEMM. So every weight
// is expanded twice back-to-back on the same device and the same compute
// stream — rocprof chain 141 (8k prompt, per device): 3200 ml84_expand_kernel
// launches / 428-448 ms vs. 1600 for the same prompt single-GPU. Half of that
// is pure waste and, unlike the single-GPU case, sits on the critical path
// (no side stream in TP).
//
// Fix: a small per-device, in-stream cache of the expanded trfeed buffer. If
// the immediately-preceding-or-still-resident expansion for weight W is
// still valid, skip the expand kernel and hand the GEMM the cached buffer
// directly. Everything happens on the single compute stream ctx.stream() —
// same stream as the GEMM that reads it (verified: every rdna4_gemm_fp8_trfeed*
// call in the branch below launches on `stream`, the same variable passed to
// the expand call; there is no side stream on this path), so same-stream FIFO
// ordering alone guarantees the previous GEMM has finished reading a cache
// entry's buffer before this call could overwrite it — no extra sync needed.
//
// Key = (w_data, cent_data, N, K): everything that determines the expansion
// bytes, and nothing else. w->data changes across weight paging / buffer
// reuse, and MT_ML8_4_EXPAND_CACHE hooks the same invalidation point as the
// repack cache (ggml_cuda_ml8_clear_cache, called whenever a CUDA device
// buffer backing a weight is freed — see ggml-cuda.cu) so a paged-out
// weight's stale entry can never alias a new weight at the same address.
// Deliberately NOT keyed on the ggml_tensor * `w`: the two interleaved
// sub-batch slots in the multi-GPU TP graph run as separate graph instances
// (separate ggml_backend_sched, separate tensor objects) for what is the
// same underlying weight, so `w` differs between the two consecutive
// expansions of one weight even though w->data, cent_data, N and K are
// identical — keying on `w` made every second lookup miss (measured: cache
// enabled but ml84_expand_kernel launch count unchanged at 3200/device,
// i.e. every call missed). `w` is retained on the entry purely for
// diagnostics/logging, never compared.
//
// MT_ML8_4_EXPAND_CACHE=<n> overrides the entry count (0 disables); default
// is 2 when device_count > 1, 0 (off) on a single GPU where the prefetch path
// above already hides the expander behind the GEMMs on a side stream.
//
// MT_ML8_4_EXPAND_CACHE_LOG=1 logs one "[ml8-4] expand cache: N hits, N
// misses (of N lookups)" line to stderr every 512 lookups (per process),
// so the orchestrator can confirm hit rate from the server log without
// instrumenting anything else.
struct ml8_expand_cache_entry {
    const ggml_tensor * w         = nullptr;
    const void *         w_data    = nullptr; // weight device data ptr (paging key)
    const uint8_t *       cent_data = nullptr; // per-node LUT slice pointer
    int32_t              N = 0, K = 0;
    uint8_t *            b_shuf  = nullptr;   // owned (not pool), sized to largest seen
    float *              b_scale = nullptr;   // owned (not pool), sized to largest seen
    size_t               cap_nk  = 0;         // bytes allocated for b_shuf
    size_t               cap_n   = 0;         // floats allocated for b_scale
    bool                 valid   = false;
    uint64_t             last_use = 0;

    // --- MT_ML8_4_EXPAND_ON_AR_STREAM additions (see the big comment above
    // ml8_expand_cache_acquire_ar) ---
    // `ready`: recorded on the AR stream right after a lookahead expand fills
    // this entry for a call that hasn't happened yet. `ready_pending` is true
    // from the moment the lookahead is enqueued until the compute stream has
    // waited on `ready` once; every synchronously-filled entry (the plain
    // cache path, or this path's own miss fallback) leaves it false, so a
    // stream-wait is only ever issued when one is actually needed.
    cudaEvent_t          ready          = nullptr;
    bool                 ready_pending  = false;
    // `consumed`: recorded on the compute stream immediately after the GEMM
    // that read this entry is launched. The AR-stream lookahead must wait on
    // an entry's `consumed` before overwriting it for a different key --
    // unlike the plain cache (same stream as the GEMM, FIFO ordering is
    // enough), the AR stream is a different queue and could otherwise race
    // ahead of a GEMM still reading the buffer it's about to overwrite.
    cudaEvent_t          consumed       = nullptr;
    bool                 consumed_valid = false;
};

// What ml8_expand_cache_acquire_ar's successor prediction needs to launch the
// lookahead expand for the weight that follows `key` w_data -- mirrors
// ml8_expand_prefetch_src (same rationale), but keyed on w_data instead of
// the ggml_tensor* (see the big comment above ml8_expand_cache_entry's
// definition for why `w` differs across the two interleaved TP sub-batch
// graph instances while w_data does not).
struct ml8_expand_cache_next {
    const ggml_tensor *         w         = nullptr; // diagnostics only, never compared
    const void *                w_data    = nullptr;
    const uint8_t *              cent_data = nullptr;
    const ml8_weight_repack_t *  repack    = nullptr;
    int32_t                     N = 0, K = 0;
};

struct ml8_expand_cache_state {
    int                                    device = -1;
    std::vector<ml8_expand_cache_entry>    entries;
    uint64_t                               clock = 0;
    uint64_t                               hits  = 0; // MT_ML8_4_EXPAND_CACHE_LOG stats
    uint64_t                               misses = 0;

    // MT_ML8_4_EXPAND_ON_AR_STREAM successor learning: last_w_data is the
    // w_data seen on the previous acquire_ar() call on this device;
    // next_of[last_w_data] records what followed it, so from the second time
    // a given weight is seen the lookahead can be launched with everything
    // it needs (repack pointers etc.) before the successor call ever
    // happens. A miss on next_of (first pass, or prediction genuinely wrong)
    // just skips the lookahead for that step -- exactness is unaffected
    // either way, only how much of the expander is hidden.
    const void *                                             last_w_data = nullptr;
    std::unordered_map<const void *, ml8_expand_cache_next>  next_of;
};

static int ml8_expand_cache_size() {
    static const int n = [] {
        // keyed by weight pointer, so it would hand a re-filled page slot the
        // previous weight's expansion
        if (ml8_repack_ephemeral()) {
            return 0;
        }
        const char * e = std::getenv("MT_ML8_4_EXPAND_CACHE");
        if (e != nullptr) {
            const int v = std::atoi(e);
            return v < 0 ? 0 : v;
        }
        return ggml_cuda_info().device_count > 1 ? 2 : 0;
    }();
    return n;
}

// File-scope so ml8_expand_cache_clear_all() (called from
// ggml_cuda_ml8_clear_cache() on weight-buffer teardown) can reach every
// device's entries regardless of whether ml8_expand_cache_get() has been
// called for that device yet.
static ml8_expand_cache_state g_ml8_expand_cache_states[GGML_CUDA_MAX_DEVICES];

static ml8_expand_cache_state * ml8_expand_cache_get(int device) {
    const int n = ml8_expand_cache_size();
    if (n <= 0) {
        return nullptr;
    }
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    ml8_expand_cache_state & st = g_ml8_expand_cache_states[device];
    if (st.device < 0) {
        st.device = device;
        st.entries.resize((size_t) n);
        static bool logged = false;
        if (!logged) {
            logged = true;
            fprintf(stderr, "[ml8-4] expand cache enabled: %d entries/device "
                    "(MT_ML8_4_EXPAND_CACHE)\n", n);
        }
    }
    return &st;
}

static void ml8_expand_cache_reserve(ml8_expand_cache_entry & e, size_t nk, size_t n) {
    if (e.cap_nk < nk) {
        if (e.b_shuf) { CUDA_CHECK(cudaFree(e.b_shuf)); }
        CUDA_CHECK(cudaMalloc(&e.b_shuf, nk));
        e.cap_nk = nk;
    }
    if (e.cap_n < n) {
        if (e.b_scale) { CUDA_CHECK(cudaFree(e.b_scale)); }
        CUDA_CHECK(cudaMalloc(&e.b_scale, n * sizeof(float)));
        e.cap_n = n;
    }
}

// Returns the (b_shuf, b_scale) trfeed buffers for w's expansion, valid on
// `stream` after this call: either a cache hit (kernel skipped entirely) or a
// fresh expand into the LRU entry.
static bool ml8_expand_cache_log_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_EXPAND_CACHE_LOG");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

static void ml8_expand_cache_acquire(
    ml8_expand_cache_state * st, const ggml_tensor * w, const void * w_data,
    const uint8_t * cent_data, const ml8_weight_repack_t * repack, int32_t N, int32_t K,
    cudaStream_t stream, const uint8_t ** out_b_shuf, const float ** out_b_scale) {
    st->clock++;
    for (auto & e : st->entries) {
        // Key on (w_data, cent_data, N, K) only — never on `w` (the
        // ggml_tensor pointer), which differs between the two interleaved
        // sub-batch graph instances that expand the same weight back to
        // back. See the comment above this struct's definition.
        if (e.valid && e.w_data == w_data && e.cent_data == cent_data &&
            e.N == N && e.K == K) {
            e.last_use = st->clock;
            e.w        = w; // diagnostics only
            *out_b_shuf  = e.b_shuf;
            *out_b_scale = e.b_scale;
            if (ml8_expand_cache_log_enabled()) {
                st->hits++;
                if ((st->hits + st->misses) % 512 == 0) {
                    fprintf(stderr, "[ml8-4] expand cache: %llu hits, %llu misses (of %llu lookups)\n",
                            (unsigned long long) st->hits, (unsigned long long) st->misses,
                            (unsigned long long) (st->hits + st->misses));
                }
            }
            return;
        }
    }
    // Miss: evict the LRU entry (an invalid/never-used entry has last_use==0
    // and sorts first).
    int      victim = 0;
    uint64_t best   = UINT64_MAX;
    for (size_t i = 0; i < st->entries.size(); i++) {
        if (!st->entries[i].valid) { victim = (int) i; best = 0; break; }
        if (st->entries[i].last_use < best) { best = st->entries[i].last_use; victim = (int) i; }
    }
    ml8_expand_cache_entry & e = st->entries[victim];
    ml8_expand_cache_reserve(e, (size_t) N * (size_t) K, (size_t) N);
    const hipError_t exp_rc = rdna4_expand_ml84_to_trfeed(
        (const uint8_t *) repack->b_packed, cent_data, (const float *) repack->b_scale,
        N, K, e.b_shuf, e.b_scale, stream);
    GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_to_trfeed (cache) dispatch failed");
    e.w         = w;
    e.w_data    = w_data;
    e.cent_data = cent_data;
    e.N         = N;
    e.K         = K;
    e.valid     = true;
    e.last_use  = st->clock;
    *out_b_shuf  = e.b_shuf;
    *out_b_scale = e.b_scale;
    if (ml8_expand_cache_log_enabled()) {
        st->misses++;
        if ((st->hits + st->misses) % 512 == 0) {
            fprintf(stderr, "[ml8-4] expand cache: %llu hits, %llu misses (of %llu lookups)\n",
                    (unsigned long long) st->hits, (unsigned long long) st->misses,
                    (unsigned long long) (st->hits + st->misses));
        }
    }
}

// ---------------------------------------------------------------------------
// MT_ML8_4_EXPAND_ON_AR_STREAM=1 (default 0): hide the expand-cache's
// remaining misses (the 50% of ml84_expand_kernel launches the cache above
// doesn't dedupe -- the FIRST of the two interleaved TP sub-batch slots to
// touch each weight) under GEMM execution, without a third HW queue.
//
// On this rig every device has only two hardware queues; the single-GPU
// ml8_expand_prefetch_* mechanism's side stream is disabled for
// device_count > 1 for exactly that reason (see the comment above
// ml8_expand_prefetch_get: a third stream lands on the compute queue via
// time-slicing, measured -160 pp). But each device already runs a SECOND
// stream for AllReduce (allreduce.cu's per-device `streams[i]`, shared for
// both directions under GGML_CUDA_AR_SINGLE_STREAM) -- reusing it costs no
// extra queue.
//
// Design: same LRU entry table as the plain expand cache above (so a normal
// same-stream hit still works exactly as before), plus:
//   - Successor learning keyed on w_data (ml8_expand_cache_next / next_of),
//     exactly mirroring ml8_expand_prefetch_state's next_of but keyed the way
//     the rest of this cache is (w_data, not the ggml_tensor* -- see the
//     big comment above ml8_expand_cache_entry).
//   - acquire_ar(): same lookup as ml8_expand_cache_acquire, except a hit
//     whose `ready_pending` is set (filled by a previous lookahead, not yet
//     waited on) makes the COMPUTE stream wait on that entry's `ready` event
//     before the caller reads b_shuf/b_scale. A miss expands synchronously
//     on the compute stream (same cost as MT_ML8_4_EXPAND_ON_AR_STREAM=0) --
//     a misprediction never makes this path slower than the plain cache, it
//     just doesn't get hidden that step.
//   - release_ar(): called right after the caller launches the GEMM that
//     read the entry from acquire_ar(). Records that entry's `consumed`
//     event on the COMPUTE stream (so a later lookahead into this same slot
//     for a different key knows the GEMM has been launched), learns
//     next_of[this w_data] = (whatever call happens next), then -- if a
//     successor is already known for THIS w_data -- launches that
//     successor's expand on the AR STREAM into a different (LRU, excluding
//     the entry just used) slot, after making the AR stream wait on that
//     slot's own `consumed` event (WAR: the AR stream is a different queue
//     than the compute stream, so unlike the plain cache, FIFO ordering
//     alone does not guarantee the last GEMM to read that slot has been
//     launched, let alone finished being scheduled ahead of the AR-stream
//     write).
//
// Exactness: the lookahead call is byte-for-byte the same
// rdna4_expand_ml84_to_trfeed() call as every other expand path, only
// enqueued on a different stream with an explicit event fence around it --
// the expanded bytes do not depend on which stream produced them.
//
// Falls back to ml8_expand_cache_acquire() (this file, above) whenever no AR
// pipeline is live for the device (single GPU, NCCL transport, or comm not
// yet initialized) -- see ggml_cuda_ar_stream_for_device (allreduce.cuh).
// ---------------------------------------------------------------------------
static bool ml8_expand_on_ar_stream_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_EXPAND_ON_AR_STREAM");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// Returns the index into st->entries used to satisfy this call (pass to
// ml8_expand_cache_release_ar after launching the GEMM that reads it).
static int ml8_expand_cache_acquire_ar(
    ml8_expand_cache_state * st, const ggml_tensor * w, const void * w_data,
    const uint8_t * cent_data, const ml8_weight_repack_t * repack, int32_t N, int32_t K,
    cudaStream_t stream, const uint8_t ** out_b_shuf, const float ** out_b_scale) {
    st->clock++;

    // Learn: whatever followed last_w_data last time is st->next_of's entry
    // for it; this call IS what followed it, so record it now (mirrors
    // ml8_expand_prefetch_release's "learn the successor of the previous
    // weight" -- done here instead of in release_ar so it's keyed on the
    // (w_data) that's actually in scope at both call sites without needing
    // to plumb it back out).
    if (st->last_w_data != nullptr && st->last_w_data != w_data) {
        ml8_expand_cache_next & nx = st->next_of[st->last_w_data];
        nx.w = w; nx.w_data = w_data; nx.cent_data = cent_data; nx.repack = repack;
        nx.N = N; nx.K = K;
    }
    st->last_w_data = w_data;

    for (int i = 0; i < (int) st->entries.size(); i++) {
        ml8_expand_cache_entry & e = st->entries[i];
        if (e.valid && e.w_data == w_data && e.cent_data == cent_data && e.N == N && e.K == K) {
            e.last_use = st->clock;
            e.w        = w; // diagnostics only
            if (e.ready_pending) {
                // Filled by an earlier lookahead on the AR stream -- the
                // compute stream (about to read b_shuf/b_scale, then launch
                // the GEMM on them) must wait for that expand to finish.
                CUDA_CHECK(cudaStreamWaitEvent(stream, e.ready, 0));
                e.ready_pending = false;
            }
            *out_b_shuf  = e.b_shuf;
            *out_b_scale = e.b_scale;
            if (ml8_expand_cache_log_enabled()) {
                st->hits++;
                if ((st->hits + st->misses) % 512 == 0) {
                    fprintf(stderr, "[ml8-4] expand cache (ar-stream): %llu hits, %llu misses (of %llu lookups)\n",
                            (unsigned long long) st->hits, (unsigned long long) st->misses,
                            (unsigned long long) (st->hits + st->misses));
                }
            }
            return i;
        }
    }

    // Miss: expand synchronously on the compute stream, same as the plain
    // cache's miss path -- a wrong prediction costs nothing extra.
    int      victim = 0;
    uint64_t best   = UINT64_MAX;
    for (int i = 0; i < (int) st->entries.size(); i++) {
        if (!st->entries[i].valid) { victim = i; best = 0; break; }
        if (st->entries[i].last_use < best) { best = st->entries[i].last_use; victim = i; }
    }
    ml8_expand_cache_entry & e = st->entries[victim];
    if (e.ready_pending) {
        // Evicting a slot a lookahead is still (or was) filling for some
        // other key -- the compute stream must still wait for that write to
        // land before this synchronous expand overwrites the same buffer.
        CUDA_CHECK(cudaStreamWaitEvent(stream, e.ready, 0));
        e.ready_pending = false;
    }
    ml8_expand_cache_reserve(e, (size_t) N * (size_t) K, (size_t) N);
    const hipError_t exp_rc = rdna4_expand_ml84_to_trfeed(
        (const uint8_t *) repack->b_packed, cent_data, (const float *) repack->b_scale,
        N, K, e.b_shuf, e.b_scale, stream);
    GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_to_trfeed (ar-cache miss) dispatch failed");
    e.w         = w;
    e.w_data    = w_data;
    e.cent_data = cent_data;
    e.N         = N;
    e.K         = K;
    e.valid     = true;
    e.last_use  = st->clock;
    *out_b_shuf  = e.b_shuf;
    *out_b_scale = e.b_scale;
    if (ml8_expand_cache_log_enabled()) {
        st->misses++;
        if ((st->hits + st->misses) % 512 == 0) {
            fprintf(stderr, "[ml8-4] expand cache (ar-stream): %llu hits, %llu misses (of %llu lookups)\n",
                    (unsigned long long) st->hits, (unsigned long long) st->misses,
                    (unsigned long long) (st->hits + st->misses));
        }
    }
    return victim;
}

// Call once, immediately after launching the GEMM that consumed the entry
// ml8_expand_cache_acquire_ar returned `idx` for. `device` is ctx.device
// (used to look up the AR stream again -- cheap linear scan, see
// ggml_cuda_ar_stream_for_device).
static void ml8_expand_cache_release_ar(
    ml8_expand_cache_state * st, int idx, int device, cudaStream_t stream) {
    ml8_expand_cache_entry & used = st->entries[idx];
    if (used.consumed == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&used.consumed, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(used.consumed, stream));
    used.consumed_valid = true;

    // Same rule as ml8_expand_prefetch_release: no cross-stream lookahead
    // while the compute stream is being captured into a graph (the
    // AR-stream fork/join would need explicit capture plumbing this doesn't
    // have).
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return;
    }

    auto it = st->next_of.find(used.w_data);
    if (it == st->next_of.end()) {
        return; // successor not learned yet (first pass), or genuinely none
    }
    const ml8_expand_cache_next & nx = it->second;

    // Already resident or already being fetched for nx's key? Nothing to do.
    for (auto & e : st->entries) {
        if (e.valid && e.w_data == nx.w_data && e.cent_data == nx.cent_data &&
            e.N == nx.N && e.K == nx.K) {
            return;
        }
    }

    cudaStream_t ar_stream = ggml_cuda_ar_stream_for_device(device);
    if (ar_stream == nullptr) {
        return; // no AR pipeline live for this device -- nothing to reuse
    }

    // Victim: LRU entry other than the one just used (that one's GEMM was
    // only just launched -- it's the least safe to touch).
    int victim = -1;
    uint64_t best = UINT64_MAX;
    for (int i = 0; i < (int) st->entries.size(); i++) {
        if (i == idx) {
            continue;
        }
        if (!st->entries[i].valid) { victim = i; best = 0; break; }
        if (st->entries[i].last_use < best) { best = st->entries[i].last_use; victim = i; }
    }
    if (victim < 0) {
        return; // only one entry configured (MT_ML8_4_EXPAND_CACHE=1) -- no room to prefetch into
    }
    ml8_expand_cache_entry & v = st->entries[victim];
    if (v.ready_pending) {
        return; // a lookahead is already in flight for this slot
    }
    if (v.consumed_valid) {
        // WAR: the AR stream is a different queue than the compute stream,
        // so (unlike the plain cache's same-stream FIFO guarantee) it could
        // otherwise overwrite this slot's buffer while a GEMM launched
        // earlier is still reading it.
        CUDA_CHECK(cudaStreamWaitEvent(ar_stream, v.consumed, 0));
    }
    ml8_expand_cache_reserve(v, (size_t) nx.N * (size_t) nx.K, (size_t) nx.N);
    const hipError_t exp_rc = rdna4_expand_ml84_to_trfeed(
        (const uint8_t *) nx.repack->b_packed, nx.cent_data, (const float *) nx.repack->b_scale,
        nx.N, nx.K, v.b_shuf, v.b_scale, ar_stream);
    GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_to_trfeed (ar lookahead) dispatch failed");
    if (v.ready == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&v.ready, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(v.ready, ar_stream));
    v.w             = nx.w;
    v.w_data        = nx.w_data;
    v.cent_data     = nx.cent_data;
    v.N             = nx.N;
    v.K             = nx.K;
    v.valid         = true;
    v.ready_pending = true;
    v.last_use      = st->clock; // claim it now so the next acquire's LRU scan doesn't immediately evict it
}

// Invalidate every device's expand cache. Wired into ggml_cuda_ml8_clear_cache()
// (called whenever a CUDA device buffer is freed, ggml-cuda.cu) so a weight
// paged out from under a cached w->data pointer can never alias a stale entry.
// Frees the owned device buffers rather than just clearing `valid`, mirroring
// ggml_cuda_ml8_clear_cache()'s own repack-buffer teardown.
static void ml8_expand_cache_clear_all(void) {
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        ml8_expand_cache_state & st = g_ml8_expand_cache_states[d];
        if (st.device < 0) {
            continue;
        }
        for (auto & e : st.entries) {
            if (e.b_shuf)  { CUDA_CHECK(cudaFree(e.b_shuf));  e.b_shuf  = nullptr; }
            if (e.b_scale) { CUDA_CHECK(cudaFree(e.b_scale)); e.b_scale = nullptr; }
            // MT_ML8_4_EXPAND_ON_AR_STREAM events, if this entry ever had a
            // lookahead land in it -- must be destroyed here, not just
            // default-reset below, or they leak on every weight-buffer
            // teardown (each cudaEventCreate above is unconditional-once,
            // never reused across an `e = {}` reset).
            if (e.ready)    { CUDA_CHECK(cudaEventDestroy(e.ready));    e.ready    = nullptr; }
            if (e.consumed) { CUDA_CHECK(cudaEventDestroy(e.consumed)); e.consumed = nullptr; }
            e = ml8_expand_cache_entry{};
        }
        // w_data keys in next_of (and last_w_data) can alias a freshly loaded
        // weight at the same address after paging, exactly like the entries
        // above -- drop the learned successors along with them.
        st.last_w_data = nullptr;
        st.next_of.clear();
    }
}

// Invalidate the expander prefetch state (ml8_expand_prefetch_get). Called from
// ggml_cuda_ml8_clear_cache() on every weight-buffer teardown, after the repack
// caches / in-place registry it points into have been freed or erased.
// next_of[w] keys on ggml_tensor* (test-backend-ops and any per-graph rebuild
// reuse the same tensor address for a different weight) and its values carry
// repack pointers into those freed maps, so a successor predicted from a
// previous graph would dereference freed host memory and feed garbage pointers
// to rdna4_expand_ml84_to_trfeed on the side stream. Drain the side stream first
// (its in-flight expands read the repack buffers being freed), then forget the
// learned successors and slot ownership. The slot buffers themselves are kept.
static void ml8_expand_prefetch_clear_all(void) {
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        ml8_expand_prefetch_state & st = g_ml8_expand_prefetch_states[d];
        if (st.device < 0) {
            continue;
        }
        CUDA_CHECK(cudaStreamSynchronize(st.side));
        for (auto & sl : st.slot) {
            sl.w       = nullptr;
            sl.pending = false;
        }
        st.last_w = nullptr;
        st.next_of.clear();
    }
}

// Range test for the expand cache: its entries and successor map are keyed on
// the weight's device data pointer (w_data), so they are testable directly.
static bool ml8_expand_cache_has_key_in_range(const void * base, size_t size) {
    const char * lo = (const char *) base;
    const char * hi = lo + size;
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        const ml8_expand_cache_state & st = g_ml8_expand_cache_states[d];
        if (st.device < 0) {
            continue;
        }
        if (ml8_key_in_range(st.last_w_data, lo, hi)) {
            return true;
        }
        for (const auto & e : st.entries) {
            if (ml8_key_in_range(e.w_data, lo, hi)) {
                return true;
            }
        }
        for (const auto & kv : st.next_of) {
            if (ml8_key_in_range(kv.first, lo, hi) || ml8_key_in_range(kv.second.w_data, lo, hi)) {
                return true;
            }
        }
    }
    return false;
}

// Non-empty test for the expander prefetch state. Its keys are ggml_tensor*
// (host memory, not a device pointer), so no range test is possible; the caller
// treats any live prefetch state as a hit.
static bool ml8_expand_prefetch_has_state(void) {
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; d++) {
        const ml8_expand_prefetch_state & st = g_ml8_expand_prefetch_states[d];
        if (st.device < 0) {
            continue;
        }
        if (st.last_w != nullptr || st.slot[0].w != nullptr || st.slot[1].w != nullptr || !st.next_of.empty()) {
            return true;
        }
    }
    return false;
}

// Shared tail of the MT_ML8_4_PREFILL_RADIANCE dispatch: given an already-
// built radiance colscale and an already-tiled fp8 A (radiance's
// tiled layout, M padded to a multiple of 16 rows), launch the ported
// radiance GEMM and write fp32 dst. Used by both the fp32-activation
// PREFILL_RADIANCE branch in ml8_mul_mat_core (which retiles a_fp8_ptr
// itself first) and ggml_cuda_ml8_4_mul_mat_prequant (whose caller already
// hands it radiance-tiled A, e.g. the ggml-cuda.cu graph-fusion kernels).
// Returns false ("not handled", no side effects) iff rdna4_gemm_ml84_radiance
// itself declines the shape; a `true` return means a kernel was launched,
// dst->data was written, and the caller must not run any fallback path.
static bool ml8_4_radiance_gemm_tail(
    int32_t              M,
    const uint8_t *      a_tiled,
    const float *        a_scale,
    const uint8_t *      b_packed,
    const uint8_t *      lut,
    const float *        b_scale_g,
    const float *        radiance_colscale,
    int32_t              N,
    int32_t              K,
    ggml_tensor *        dst,
    cudaStream_t         stream,
    const char *         log_tag) {
    // dst F32 -> fp32 epilogue; dst BF16 (LLAMA_ACT_BF16) -> the same kernel
    // with a bf16 epilogue (RNE of the identical fp32 value, bitwise).
    const bool gemm_ok = dst->type == GGML_TYPE_BF16
        ? rdna4_gemm_ml84_radiance_bf16(
              (int) M, a_tiled, a_scale, b_packed,
              lut, b_scale_g, radiance_colscale, (uint16_t *) dst->data, N, K, stream)
        : rdna4_gemm_ml84_radiance(
              (int) M, a_tiled, a_scale, b_packed,
              lut, b_scale_g, radiance_colscale, (float *) dst->data, N, K, stream);
    if (!gemm_ok) {
        return false;
    }
    const hipError_t gemm_rc = cudaGetLastError();
    GGML_ASSERT(gemm_rc == hipSuccess && "rdna4_gemm_ml84_radiance dispatch failed");
    ml8_gemm_log_once(log_tag, M, N, K, 0);
    return true;
}

// ML8_3 fused rotation (ML8_APPLY_ROTATION -> ML8_MUL_MAT). Same prologue as the ML8_4 path in
// ml8_mul_mat_core: ml8_fused_rot_quant_kernel rotates the raw fp32 x by H_a / block-FWHT and
// quantizes it to e4m3 + per-row scale, written in the ggml_fp8_quant_rot(G=0) I8 layout
// ([M*K e4m3 bytes | M fp32 scales]). The ML8_3 routes (decode and prefill, ml8_3_*.cu) then
// consume that as a pre-quantized activation, so they stay unchanged and both get a rotated,
// quantized x. The rotated view is a stack tensor (I8 [K+4, M], no tiled flag) passed to the
// shared dispatcher.
static void ml8_3_rot_mul_mat(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst,
    const ggml_tensor *         x,
    const ggml_tensor *         h_a,
    int32_t                     a_dim,
    int32_t                     b_dim) {
    const ggml_tensor * w = dst->src[0];
    GGML_ASSERT(w->type == GGML_TYPE_ML8_3);
    GGML_ASSERT(h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(a_dim > 0 && a_dim <= 16 && b_dim > 0);
    const int64_t K = w->ne[0];
    const int64_t M = x->ne[1] * x->ne[2] * x->ne[3];
    GGML_ASSERT((int64_t) a_dim * (int64_t) b_dim == K);
    GGML_ASSERT(x->ne[0] == K);
    GGML_ASSERT(K % QK_ML8 == 0);

    cudaStream_t stream = ctx.stream();
    // K % 64 == 0, so the fp32 scales at byte M*K are 4-byte aligned.
    ggml_cuda_pool_alloc<uint8_t> a_buf(ctx.pool());
    a_buf.alloc((size_t) M * (size_t) K + (size_t) M * sizeof(float));
    uint8_t * a_fp8   = a_buf.get();
    float *   a_scale = reinterpret_cast<float *>(a_fp8 + (size_t) M * (size_t) K);

    const dim3   grid((unsigned) M, 1, 1);
    const dim3   block((unsigned) b_dim, 1, 1);
    const size_t lds_bytes = (size_t) K * sizeof(float);
    ml8_fused_rot_quant_kernel<<<grid, block, lds_bytes, stream>>>(
        (const float *) x->data, (const float *) h_a->data, a_fp8, a_scale,
        (int) K, a_dim, b_dim, (int) M);
    CUDA_CHECK(cudaGetLastError());

    ggml_tensor qv = {};
    qv.type  = GGML_TYPE_I8;
    qv.ne[0] = K + 4;
    qv.ne[1] = M;
    qv.ne[2] = 1;
    qv.ne[3] = 1;
    qv.nb[0] = 1;
    qv.nb[1] = K + 4;
    qv.nb[2] = (K + 4) * M;
    qv.nb[3] = (K + 4) * M;
    qv.data  = a_fp8;
    ggml_cuda_ml8_3_mul_mat(ctx, dst, &qv);
    g_ml83_rot_fused.fetch_add(1, std::memory_order_relaxed);
}

static void ml8_mul_mat_core(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst,
    const ggml_tensor *         x,
    const ggml_tensor *         h_a,
    int32_t                     a_dim,
    int32_t                     b_dim) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];

    GGML_ASSERT(w    != nullptr && cent != nullptr && x != nullptr);
    // ML8_3 (3-bit weights, 8-entry LUT): own in-place layout and routes (ml8_3_*.cu).
    // h_a != nullptr: fused rotation prologue (ml8_3_rot_mul_mat), then the same routes.
    if (w->type == GGML_TYPE_ML8_3) {
        if (h_a != nullptr) {
            ml8_3_rot_mul_mat(ctx, dst, x, h_a, a_dim, b_dim);
        } else {
            ggml_cuda_ml8_3_mul_mat(ctx, dst, x);
        }
        return;
    }
    GGML_ASSERT(w->type    == GGML_TYPE_ML8_4);
    GGML_ASSERT(cent->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_I8);
    // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 dst only reachable through
    // the RDNA4_TRFEED prefill (M_pad>32) branch below — supports_op's
    // ggml_cuda_ml8_4_mul_mat_supports_bf16_out already gated this at graph
    // build time, so any other path hitting bf16 here is a caller bug.
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(cent));
    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    // M = total columns across ALL batch dims, not just ne[1]. qwen35's ssm_out
    // feeds a 3D input [K, n_seq_tokens, n_seqs] (reshape_3d in the delta-net); with
    // M=ne[1] only the first sequence is computed and the rest are garbage — the
    // chunk-1-good / rest-explode signature. 2D inputs have ne[2]=ne[3]=1 so this is
    // unchanged. Mirrors the ml8_apply_rotation fix (n_tokens = ne[1]*ne[2]*ne[3]).
    const int32_t M = (int32_t) (x->ne[1] * x->ne[2] * x->ne[3]);

    // MAD-3xx activation fusion: x is EITHER the legacy raw fp32 activation
    // [K, M] (this function quantizes it below) OR the pre-quantized per-row
    // I8 output of ggml_fp8_quant_rot(..., G=0), [K+4, M] — bytes [0,M*K) are
    // every row's e4m3 A bytes back-to-back (row m at byte m*K), then bytes
    // [M*K, M*K+4*M) are fp32 a_scale[m] at byte 4*m (see the
    // GGML_OP_FP8_QUANT_ROT doc comment in ggml.h). The two are mutually
    // exclusive with h_a (the legacy fused-rotation path): a pre-quantized x
    // has already had its rotation applied by FP8_QUANT_ROT.
    const bool x_prequant = (x->type == GGML_TYPE_I8);
    // ML8_QROT_FLAG_TILED: FP8_QUANT_ROT already wrote radiance's fragment-TILED
    // A into x->data (M*K bytes) with a_scale at +M*K. ml8_mul_mat_core must
    // skip rdna4_gemm_ml84_radiance_retile_a and must NOT fall through to any
    // row-major consumer (decode-v2, frozen trfeed, Triton). See ml8.cuh.
    const bool x_tiled = x_prequant &&
        (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED);
    if (x_prequant) {
        GGML_ASSERT(h_a == nullptr &&
            "pre-quantized activation path is mutually exclusive with the h_a fused-rotation path");
        GGML_ASSERT(x->ne[0] == K + 4 &&
            "pre-quantized x must be the ggml_fp8_quant_rot(..., G=0) per-row output");
    } else {
        GGML_ASSERT(x->ne[0] == K);
    }
    GGML_ASSERT(dst->ne[0] == N);
    GGML_ASSERT((int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] == (int64_t) M);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(dst));
    GGML_ASSERT(K % QK_ML8         == 0);
    GGML_ASSERT(N % MT_ML8_BLOCK_SIZE_N == 0);

    const int32_t group_size  = QK_ML8;
    const int32_t n_groups_k  = K / group_size;
    const int32_t n_centroids = 16;
    GGML_ASSERT(cent->ne[0] == n_centroids);
    // lut_group_off (op_params[0] on the ML8_MUL_MAT node `dst`): first
    // centroid K-group this node reads. Under tensor parallelism w holds
    // only a K-slice while cent is mirrored in full, so cent->ne[1] may
    // exceed n_groups_k — see ggml.h.
    const int32_t lut_group_off = ggml_get_op_params_i32(dst, 0);
    GGML_ASSERT(lut_group_off >= 0 && (int64_t) lut_group_off + n_groups_k <= cent->ne[1]);
    const uint8_t * cent_data = (const uint8_t *) cent->data + (size_t) lut_group_off * n_centroids;

    if (h_a != nullptr) {
        GGML_ASSERT(h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
        GGML_ASSERT(a_dim > 0 && a_dim <= 16);
        GGML_ASSERT((int64_t) a_dim * (int64_t) b_dim == (int64_t) K);
        GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
    }

    cudaStream_t stream = ctx.stream();

    // ── 1. Repack weights (cached after first call for this w).
    const ml8_weight_repack_t * repack = ggml_cuda_ml8_get_or_repack(stream, w);
    GGML_ASSERT(repack != nullptr);

    // ── 1b. M=1 GEMV path (G.6.h). Default ON after sweep landed winner
    // BN=16, K_COOP=8, LDS=0, LAYOUT=0 → 30.66 t/s decode (1.51× Triton M=16
    // path at 20.30 t/s, 60% of f16 reference 50.89 t/s). Set ML8_NO_GEMV=1
    // to disable and fall back to the Triton blockscale path (kept for A/B).
    // GEMV reads repack->b_packed as a straight [K/2,N] nibble stride --
    // only valid for the TRITON layout; RDNA4_TRFEED's B_nib is tile-shuffled
    // and falls through to the M<=32 decode-splitk branch below instead.
    static const bool ml8_no_gemv = (std::getenv("ML8_NO_GEMV") != nullptr);
    if (M == 1 && !ml8_no_gemv && h_a == nullptr && !x_prequant && repack->layout == ML8_4_LAYOUT_TRITON) {
        const bool ok = ml8_gemv_dispatch_env(
            stream,
            (const float *)   x->data,
            (const uint8_t *) repack->b_packed,
            (const float *)   repack->b_scale,
            cent_data,
            (float *)         dst->data,
            K, N, n_groups_k);
        if (ok) return;
        // fall through to Triton path if dispatch missed
    }

    // ── 2. Pad M to a multiple of the tuned tier's BLOCK_SIZE_M.
    // Pick the same config the dispatch will pick (decode for M<=16, prefill
    // otherwise) so M_pad % cfg.bm == 0 after padding. Pre-paged paths
    // (M = 1..16) align to 16; prefill (M > 16) aligns to 128.
    // RDNA4_TRFEED uses the frozen trfeed kernel's OWN tile rule instead
    // (gemm_capi.h): M<=32 -> the (32,1) decode/verify tile exactly (not a
    // round_up(M,16) -- the frozen kernel's A-tile fill is unguarded against
    // M), M>32 -> round_up(M,128) prefill tile.
    const int32_t M_pad = (repack->layout == ML8_4_LAYOUT_RDNA4_TRFEED)
        ? ((M <= 32) ? 32 : ((M + 127) / 128) * 128)
        : [&] {
              const mt_ml8_tuned_cfg pad_cfg = ml8_pick_config(M, K, N);
              return ((M + pad_cfg.bm - 1) / pad_cfg.bm) * pad_cfg.bm;
          }();

    // ── 3. Obtain fp8 activation + per-row scale at M_pad rows.
    //
    // Pre-quantized (x_prequant): x already IS the fp8+scale pair (produced
    // upstream by FP8_QUANT_ROT, G=0) — no quantize kernel, no allocation, no
    // launch at all when the caller's M is already M_pad-aligned (the common
    // prefill case). When M isn't tile-aligned (ragged prefill ubatch /
    // decode), pad into a small scratch buffer with a zero-memset + 2 D2D
    // memcpys — the same pattern ggml_cuda_op_fp8_mul_mat's per-row (G=0)
    // branch uses to pad an unpadded FP8_QUANT_ROT output for FP8_B128/
    // ML8_FP8 GEMMs; the copies here move only K+4 bytes/row (fp8+scale)
    // instead of a fresh quantize pass, and never move the pre-rotation fp32
    // activation at all (that memcpy is what this whole change eliminates).
    //
    // Legacy (!x_prequant): quantize fp32 → fp8 + per-row scale here, same as
    // before — either the h_a!=nullptr fused rotate+quantize prologue or the
    // plain quantize kernel. M-padding is folded into those kernels (rows ≥
    // M emit zero fp8 + eps scale), so no zero-padded fp32 staging copy of x
    // is needed in that branch.
    ggml_cuda_pool_alloc<uint8_t> a_fp8_scratch(ctx.pool());
    ggml_cuda_pool_alloc<float>   a_scale_scratch(ctx.pool());
    const uint8_t * a_fp8_ptr;
    const float   * a_scale_ptr;

    // G.6.g.C dump harness only covers the legacy fp32 path (it dumps the
    // pre-quant fp32 activation, which doesn't exist when x is already
    // pre-quantized).
    const int dump_i = (!x_prequant && ml8_dump_enabled()) ? g_ml8_dump_mm_n.load() : ml8_dump_limit();
    const bool dump_this = dump_i < ml8_dump_limit();
    char dump_path[128];

    if (x_prequant) {
        const uint8_t * qs_base    = (const uint8_t *) x->data;
        const float   * scale_base = (const float *) ((const uint8_t *) x->data +
            (x_tiled ? ml8_qrot_tiled_scale_offset(M, K) : (size_t) M * (size_t) K));
        // a TILED A already carries its own 16-row padding and the radiance GEMM takes any M,
        // so it is consumed in place (no M_pad copy, which would also truncate its tiles)
        if (M_pad == M || x_tiled) {
            a_fp8_ptr   = qs_base;
            a_scale_ptr = scale_base;
        } else {
            // MT_ML8_4_V2_NOCOPY (default 1; 0 = old path): the M-tile band
            // 16 < M <= 64 (rdna4_gemm_ml84_decode_v2_m64) reads only rows < M of A
            // and a_scale (A fill and epilogue are predicated on m < M), so it takes
            // the unpadded qrot output directly and the pad copies below are skipped.
            // Same bytes feed the WMMA, so the result is bit-identical. A decline
            // falls through to the padded path.
            static const bool v2_m64_nocopy = [] {
                const char * e = std::getenv("MT_ML8_4_V2_NOCOPY");
                return e == nullptr || e[0] != '0';
            }();
            static const bool v2_m64_on = [] {
                const char * e = std::getenv("MT_ML8_4_DECODE_V2_M64");
                return e != nullptr && std::atoi(e) != 0;
            }();
            if (v2_m64_nocopy && v2_m64_on && M > 16 && M <= 64 && dst->type == GGML_TYPE_F32 &&
                    repack->layout == ML8_4_LAYOUT_RDNA4_TRFEED) {
                if (rdna4_gemm_ml84_decode_v2_m64((int) M, qs_base, (const uint8_t *) repack->b_packed, cent_data,
                                                  (float *) dst->data, scale_base, (const float *) repack->b_scale,
                                                  M_pad, N, K, /*n_splits=*/0, stream)) {
                    const hipError_t rc_nc = cudaGetLastError();
                    GGML_ASSERT(rc_nc == hipSuccess && "rdna4_gemm_ml84_decode_v2_m64 (nocopy) dispatch failed");
                    ml8_gemm_log_once("decode-v2-m64-nocopy", M, N, K, 0);
                    return;
                }
            }
#if ML8_4_DECODE_V2_AVAILABLE
            // With MT_ML8_4_DECODE_V2=1, decode-v2 zero-fills A rows >= M itself,
            // so hand it the unpadded pre-quantized activation and skip the 2
            // memsets + 2 copies of the padding below. Same split count as the
            // padded v2 call further down. Default ON since 2026-10-16 (R9700,
            // Qwen3.8-27B ml8-4: 16k decode 110 -> 119 t/s, prefill unchanged);
            // MT_ML8_4_DECODE_V2_NOPAD=0 restores the padded path.
            static const bool v2_nopad = [] {
                const char * e  = std::getenv("MT_ML8_4_DECODE_V2_NOPAD");
                const char * e2 = std::getenv("MT_ML8_4_DECODE_V2");
                return (e == nullptr || e[0] != '0') && e2 != nullptr && std::atoi(e2) != 0;
            }();
            if (v2_nopad && !x_tiled && M_pad == 32 && dst->type == GGML_TYPE_F32 &&
                    repack->layout == ML8_4_LAYOUT_RDNA4_TRFEED) {
                static const int splits_override_np = [] {
                    const char * e = std::getenv("MT_ML8_4_SPLITS");
                    return e ? std::atoi(e) : 0;
                }();
                const int n_splits_np = splits_override_np > 0 ? splits_override_np
                                                               : ml84_v2_splits_for_m(rdna4_ml84_trfeed_splitk_default_splits(N, K), M);
                if (rdna4_gemm_ml84_decode_v2((int) M, qs_base, (const uint8_t *) repack->b_packed, cent_data,
                                              (float *) dst->data, scale_base, (const float *) repack->b_scale,
                                              M_pad, N, K, n_splits_np, stream)) {
                    CUDA_CHECK(cudaGetLastError());
                    ml8_gemm_log_once("decode-v2-nopad", M, N, K, n_splits_np);
                    return;
                }
            }
#endif
            // One scratch holds [M_pad*K fp8 | M_pad fp32 scale]. Pad rows (>= M) are not
            // zeroed: GEMM rows are independent (a row's output depends only on
            // its own A row and scale) and rows >= M are never stored (decode-v2
            // writes m < M; split-K copies out M rows), so the two pad memsets
            // were dead work (~2 of the ~6 runtime launches per decode projection).
            // This replaces the old MT_ML8_4_PAD_NO_ZERO opt-in, which is gone.
            const size_t fp8_bytes = (size_t) M_pad * (size_t) K;   // K%4==0 keeps the scale 4B-aligned
            a_fp8_scratch.alloc(fp8_bytes + (size_t) M_pad * sizeof(float));
            // Two copies: the source scales sit at qs_base + M*K but the scratch
            // scales start at M_pad*K, so the regions are not one contiguous copy.
            CUDA_CHECK(cudaMemcpyAsync(a_fp8_scratch.get(), qs_base, (size_t) M * (size_t) K,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(a_fp8_scratch.get() + fp8_bytes, scale_base, (size_t) M * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            a_fp8_ptr   = a_fp8_scratch.get();
            a_scale_ptr = reinterpret_cast<const float *>(a_fp8_scratch.get() + fp8_bytes);
        }
    } else {
        a_fp8_scratch.alloc((size_t) M_pad * (size_t) K);
        a_scale_scratch.alloc((size_t) M_pad);

        const float * x_src = (const float *) x->data;

        // G.6.g.C: dump pre-quant fp32 activation that the kernel will see.
        // (The fused-rotation path never dumps: can_fuse gates on ML8_DUMP off.)
        if (dump_this) {
            const int64_t shp[2] = { (int64_t) K, (int64_t) M };
            std::snprintf(dump_path, sizeof(dump_path), "/tmp/ml8_hip_mm%d_x_prequant.bin", dump_i);
            ml8_dump_fp32(dump_path, x_src, (size_t) M * (size_t) K, stream, 2, shp);
            ml8_dump_index("mm", dump_i, dst->name, w->name, K, N, M, a_dim, b_dim, h_a != nullptr);
        }

        if (h_a != nullptr) {
            // G.6.d fused prologue: FWHT + H_a^T + quantize in one launch.
            const dim3   grid((unsigned) M_pad, 1, 1);
            const dim3   block((unsigned) b_dim, 1, 1);
            const size_t lds_bytes = (size_t) K * sizeof(float);
            ml8_fused_rot_quant_kernel<<<grid, block, lds_bytes, stream>>>(
                x_src,
                (const float *) h_a->data,
                a_fp8_scratch.get(),
                a_scale_scratch.get(),
                K, a_dim, b_dim, M);
        } else {
            ggml_cuda_ml8_quantize_activations(
                stream,
                x_src,
                a_fp8_scratch.get(),
                a_scale_scratch.get(),
                M_pad,
                K,
                M);
        }

        // G.6.g.C: dump fp8 quantized activations + per-row scale on first call.
        if (dump_this) {
            const int64_t shp_fp8[2]   = { (int64_t) K,     (int64_t) M_pad };
            const int64_t shp_scale[1] = { (int64_t) M_pad };
            std::snprintf(dump_path, sizeof(dump_path), "/tmp/ml8_hip_mm%d_a_fp8.bin", dump_i);
            ml8_dump_u8(dump_path, a_fp8_scratch.get(), (size_t) M_pad * (size_t) K, stream, 2, shp_fp8);
            std::snprintf(dump_path, sizeof(dump_path), "/tmp/ml8_hip_mm%d_a_scale.bin", dump_i);
            ml8_dump_fp32(dump_path, a_scale_scratch.get(), (size_t) M_pad, stream, 1, shp_scale);
        }

        a_fp8_ptr   = a_fp8_scratch.get();
        a_scale_ptr = a_scale_scratch.get();
    }

    // ── 4 (RDNA4_TRFEED). Default dispatch on gfx1201: decode/verify
    // (M_pad==32) via the split-K nibble-native kernel, no fp8 expansion;
    // prefill (M_pad>32) via the expander + UNCHANGED frozen fp8 trfeed
    // kernel. See gemm_capi.h's ML84_TRFEED section for both contracts.
    if (repack->layout == ML8_4_LAYOUT_RDNA4_TRFEED) {
        GGML_ASSERT(N % 128 == 0 && "ML8_4_LAYOUT_RDNA4_TRFEED requires N%128==0 "
            "(ml8_4_layout_for_tensor should have picked TRITON otherwise)");
        if (x_tiled) {
            // Producer already wrote tiled A. The only legal consumer is the
            // radiance prefill GEMM; every other branch in this function
            // treats a_fp8_ptr as row-major (and the retile below would
            // scramble an already-tiled buffer). Chain 228: greedy garbage
            // until this skip-retile landed.
            GGML_ASSERT((dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16) &&
                "ML8_QROT_FLAG_TILED is only produced for the f32/bf16 prefill-radiance path");
            GGML_ASSERT(M > 32 && "ML8_QROT_FLAG_TILED is only set when M>32");
            const int prefill_radiance_mode = ggml_cuda_ml8_4_prefill_radiance_mode();
            GGML_ASSERT(prefill_radiance_mode != 0 &&
                "ML8_QROT_FLAG_TILED cannot be set when MT_ML8_4_PREFILL_RADIANCE=0");
            const float   * radiance_colscale = nullptr;
            ggml_cuda_pool_alloc<float>   radiance_colscale_scratch(ctx.pool());
            bool radiance_table_ready = false;
            if (prefill_radiance_mode == 2 && !(w->flags & GGML_TENSOR_FLAG_ML8_PACKED)) {  // per-pointer cache: not for re-filled page slots
                radiance_table_ready = ml8_4_radiance_cache_get_or_build(
                    w->data, cent_data, (const float *) repack->b_scale,
                    N, K, stream, &radiance_colscale);
            } else {
                radiance_colscale_scratch.alloc((size_t) 2 * N);
                radiance_table_ready = rdna4_gemm_ml84_radiance_prep(
                    cent_data, (const float *) repack->b_scale,
                    N, K, radiance_colscale_scratch.get(), stream);
                if (radiance_table_ready) {
                    const hipError_t prep_rc = cudaGetLastError();
                    GGML_ASSERT(prep_rc == hipSuccess && "rdna4_gemm_ml84_radiance_prep dispatch failed");
                    radiance_colscale = radiance_colscale_scratch.get();
                }
            }
            if (!radiance_table_ready ||
                !ml8_4_radiance_gemm_tail(
                    M, a_fp8_ptr, a_scale_ptr, (const uint8_t *) repack->b_packed,
                    cent_data, (const float *) repack->b_scale, radiance_colscale, N, K, dst, stream,
                    "prefill-radiance-tiled")) {
                GGML_ABORT("rdna4_gemm_ml84_radiance declined ML8_QROT_FLAG_TILED input; "
                           "the row-major fallback cannot consume a tiled A");
            }
            return;
        }
        // MT_ML8_4_DECODE_V2_M64=1 (default 0): speculative-verify band
        // 16 < M <= 64 through the M-tile v2 kernel (rdna4_gemm_ml84_decode_v2_m64).
        // M 17..32 pads to M_pad==32 and M 33..64 to M_pad==128 (prefill tile),
        // so this must sit ahead of both branches. The kernel reads only rows
        // < M of A and a_scale and writes only M rows of dst, so the M_pad
        // padding is irrelevant to it. n_splits=0 takes its own fill-law split.
        // A decline (false) falls through to the branches below unchanged.
        static const bool decode_v2_m64_enabled = [] {
            const char * e = std::getenv("MT_ML8_4_DECODE_V2_M64");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (decode_v2_m64_enabled && M > 16 && M <= 64 && dst->type == GGML_TYPE_F32) {
            if (rdna4_gemm_ml84_decode_v2_m64((int) M, a_fp8_ptr, (const uint8_t *) repack->b_packed, cent_data,
                                              (float *) dst->data, a_scale_ptr, (const float *) repack->b_scale,
                                              M_pad, N, K, /*n_splits=*/0, stream)) {
                const hipError_t rc_m64 = cudaGetLastError();
                GGML_ASSERT(rc_m64 == hipSuccess && "rdna4_gemm_ml84_decode_v2_m64 dispatch failed");
                ml8_gemm_log_once("decode-v2-m64", M, N, K, 0);
                return;
            }
        }

        if (M_pad == 32) {
            // Decode/verify: fp32 output straight from the split-K kernel, no
            // bf16 intermediate (see rdna4_gemm_ml84_trfeed_decode_splitk's
            // contract). LLAMA_ACT_BF16 does not extend to this path (M<=32
            // is never a prefill ubatch, see
            // ggml_cuda_ml8_4_mul_mat_supports_bf16_out's M>32 gate) — dst
            // must be fp32 here.
            GGML_ASSERT(dst->type == GGML_TYPE_F32);
            // MT_ML8_4_SPLITS overrides the heuristic split count
            // for A/B; unset uses rdna4_ml84_trfeed_splitk_default_splits.
            static const int splits_override = [] {
                const char * e = std::getenv("MT_ML8_4_SPLITS");
                return e ? std::atoi(e) : 0;
            }();
            const int n_splits = splits_override > 0 ? splits_override
                                                      : ml84_v2_splits_for_m(rdna4_ml84_trfeed_splitk_default_splits(N, K), M);

            // MT_ML8_4_DECODE_V2=1 (default 0): try the v2 split-K launcher
            // first. Its contract (see the declaration/stub near the top of
            // this file): it owns its own scratch and writes exactly M rows
            // of N directly into dst with the same layout/dtype as this
            // function's own final dst (fp32, dst->data-shaped, row-major
            // stride N) -- so unlike the path below, NO hipMemsetAsync and
            // NO M!=M_pad D2D copy-out here; dst->data is passed straight
            // through. Returns false ("not handled") when unavailable
            // (header not yet present -- see ML8_4_DECODE_V2_AVAILABLE) or
            // when it declines a shape/config at runtime; either way we fall
            // through to the existing production split-K path unchanged.
            static const bool decode_v2_enabled = [] {
                const char * e = std::getenv("MT_ML8_4_DECODE_V2");
                return e != nullptr && std::atoi(e) != 0;
            }();
            if (decode_v2_enabled) {
                // Argument order per gemm_ml84_decode_v2.h: real M leads,
                // then the decode-splitk call site's own args verbatim.
                const bool v2_ok = rdna4_gemm_ml84_decode_v2(
                    (int) M, a_fp8_ptr, (const uint8_t *) repack->b_packed, cent_data,
                    (float *) dst->data, a_scale_ptr, (const float *) repack->b_scale,
                    M_pad, N, K, n_splits, stream);
                if (v2_ok) {
                    // A `true` return means a kernel WAS launched (v2 has no
                    // hipError_t return of its own) -- check for an async
                    // launch/execution error same as every other launcher here.
                    const hipError_t rc_v2 = cudaGetLastError();
                    GGML_ASSERT(rc_v2 == hipSuccess && "rdna4_gemm_ml84_decode_v2 dispatch failed");
                    ml8_gemm_log_once("decode-v2", M, N, K, n_splits);
                    return;
                }
                // fall through to the existing split-K path below
            }

            ggml_cuda_pool_alloc<float> c_pad(ctx.pool());
            float * c_ptr;
            if (M == M_pad) {
                c_ptr = (float *) dst->data;
            } else {
                c_pad.alloc((size_t) M_pad * (size_t) N);
                c_ptr = c_pad.get();
            }
            const hipError_t rc = rdna4_gemm_ml84_trfeed_decode_splitk(
                a_fp8_ptr, (const uint8_t *) repack->b_packed, cent_data,
                c_ptr, a_scale_ptr, (const float *) repack->b_scale,
                M_pad, N, K, n_splits, stream);
            GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_ml84_trfeed_decode_splitk dispatch failed");
            if (c_ptr != (float *) dst->data) {
                CUDA_CHECK(cudaMemcpyAsync((float *) dst->data, c_ptr, (size_t) M * (size_t) N * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            ml8_gemm_log_once("decode-splitk", M, N, K, n_splits);
            return;
        }

        // MT_ML8_4_PREFILL_FUSED=1 (default 0): skip the expand+colmax pass
        // entirely (measured 14% of GEMM time -- 30us colmax + 216us expand
        // vs 1509us for the frozen fp8 GEMM at 16k prefill/Qwen3.8-27B
        // ml8-4) and dispatch straight to rdna4_gemm_ml84_trfeed_prefill
        // (gemm_ml84_prod.hip), the in-kernel-LUT-expand kernel that reuses
        // gemm_ml84_trfeed_splitk<128,2,false> at the frozen prefill tile
        // geometry -- see gemm_capi.h's declaration comment and
        // bench/gemm_ml84_bench.hip's bench_prefill_experiment (the only
        // existing call site, mirrored here) for its contract:
        //   A: fp8 e4m3 [M_pad, K] row-major (== a_fp8_ptr, same buffer the
        //      frozen path feeds); a_scale: fp32[M_pad] (== a_scale_ptr).
        //   B_nib/lut: the RAW ML8_4 repack (repack->b_packed, cent_data) --
        //      NOT the expander's B_shuf, since this kernel dequantizes
        //      in-loop instead of consuming a pre-expanded fp8 B.
        //   b_scale_g: the RAW per-(64-K-group,column) scale array
        //      (repack->b_scale) -- NOT the expander's derived per-column
        //      b_scale_out; this is the same repack->b_scale the decode-
        //      splitk call above and the expander call below both read, so
        //      no separate scale buffer is needed on this branch.
        //   C_f32: fp32 [M_pad, N] row-major; the launcher itself only takes
        //      M_pad (no separate real-M param, unlike rdna4_gemm_fp8_trfeed_f32
        //      below) so M!=M_pad is handled the same way as the decode
        //      path above: scratch-alloc + D2D copy-out of the real M rows.
        //   Preconditions (asserted inside the launcher, returns
        //      hipErrorInvalidValue otherwise): M_pad % 128 == 0, N % BN
        //      (==128 here, already asserted above) == 0, K % QK_ML8 (64)
        //      == 0.
        // Only wired for fp32 dst -- the fused kernel has no bf16 epilogue
        // variant (it is a single f32-output launcher, no rdna4_gemm_ml84_
        // trfeed_prefill_bf16 exists), so a BF16 dst (LLAMA_ACT_BF16) falls
        // through to the existing expand+frozen path below, which does have
        // a bf16 epilogue.
        // NUMERICS: this kernel does NOT re-quantize the dequantized weight
        // to fp8 (unlike the frozen path's expand step, which re-encodes
        // each LUT-dequantized weight into an e4m3 byte against a per-
        // column absmax/448 scale before the frozen GEMM). It keeps the
        // per-64-K-group scale (b_scale_g) applied in fp32 in-loop
        // (ml84_trfeed_group_body/gemm_ml84_trfeed_splitk in
        // trfeed_ml84_kernels.h: `acc[mi][ni] += scale * acc_g[mi][ni]`,
        // scale read straight from b_scale_g per group) and only applies
        // a_scale once in the epilogue (`a_scale[gr] * ws[t]`) -- so it is
        // NOT expected to be bit-exact against the frozen path (which goes
        // through an extra fp8 round-trip on the weight); it should if
        // anything be marginally MORE accurate. Flagged for the task
        // report, not asserted as a correctness risk.
        static const bool prefill_fused_enabled = [] {
            const char * e = std::getenv("MT_ML8_4_PREFILL_FUSED");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (prefill_fused_enabled && dst->type == GGML_TYPE_F32) {
            ggml_cuda_pool_alloc<float> c_pad_prefill(ctx.pool());
            float * c_ptr_prefill;
            if (M == M_pad) {
                c_ptr_prefill = (float *) dst->data;
            } else {
                c_pad_prefill.alloc((size_t) M_pad * (size_t) N);
                c_ptr_prefill = c_pad_prefill.get();
            }
            const hipError_t rc_fused = rdna4_gemm_ml84_trfeed_prefill(
                a_fp8_ptr, (const uint8_t *) repack->b_packed, cent_data,
                c_ptr_prefill, a_scale_ptr, (const float *) repack->b_scale,
                M_pad, N, K, stream);
            GGML_ASSERT(rc_fused == hipSuccess && "rdna4_gemm_ml84_trfeed_prefill dispatch failed");
            if (c_ptr_prefill != (float *) dst->data) {
                CUDA_CHECK(cudaMemcpyAsync((float *) dst->data, c_ptr_prefill, (size_t) M * (size_t) N * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            ml8_gemm_log_once("prefill-fused", M, N, K, 1);
            return;
        }

        // MT_ML8_4_PREFILL_RADIANCE (default 0): route prefill through the
        // ported radiance GEMM (gemm_ml84_radiance.h -- bench-verified
        // bit-identical to the expand+gemm_fp8_trfeed path below, max rel
        // diff 1.5e-7, 1.4-2.0x faster end-to-end) instead of
        // expand+gemm_fp8_trfeed. 1 = build the per-(group,column) T table
        // and colscale from pool scratch on every call; 2 = build them once
        // per weight and cache (ml8_4_radiance_cache_get_or_build above),
        // amortizing the prep kernel across calls. fp32 dst uses the fp32
        // epilogue; BF16 dst (LLAMA_ACT_BF16) uses the same kernel with a
        // bf16 epilogue (rdna4_gemm_ml84_radiance_bf16, bitwise rne of the
        // fp32 value) instead of falling through to expand+frozen. Deliberately independent
        // of MT_ML8_4_EXPAND_CACHE: this path never reads that cache's
        // expanded-fp8 B_shuf (it dequantizes B on the fly via T/colscale,
        // same as the raw repack the frozen path's own expander reads from).
        // Any decline (prep/retile/gemm returning false -- wrong shape) or
        // an allocation failure falls straight through to that same
        // existing path, unchanged.
        static const int prefill_radiance_mode = [] {
            const char * e = std::getenv("MT_ML8_4_PREFILL_RADIANCE");
            return e ? std::atoi(e) : 0;
        }();
        if (prefill_radiance_mode != 0 && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
            const float   * radiance_colscale = nullptr;
            ggml_cuda_pool_alloc<float>   radiance_colscale_scratch(ctx.pool());
            bool radiance_table_ready = false;

            if (prefill_radiance_mode == 2 && !(w->flags & GGML_TENSOR_FLAG_ML8_PACKED)) {  // per-pointer cache: not for re-filled page slots
                radiance_table_ready = ml8_4_radiance_cache_get_or_build(
                    w->data, cent_data, (const float *) repack->b_scale,
                    N, K, stream, &radiance_colscale);
            } else {
                radiance_colscale_scratch.alloc((size_t) 2 * N);
                radiance_table_ready = rdna4_gemm_ml84_radiance_prep(
                    cent_data, (const float *) repack->b_scale,
                    N, K, radiance_colscale_scratch.get(), stream);
                if (radiance_table_ready) {
                    const hipError_t prep_rc = cudaGetLastError();
                    GGML_ASSERT(prep_rc == hipSuccess && "rdna4_gemm_ml84_radiance_prep dispatch failed");
                    radiance_colscale = radiance_colscale_scratch.get();
                }
            }

            // ggml_cuda_ml8_qrot_try_tiled already wrote radiance's fragment-
            // TILED A into x->data and set ML8_QROT_FLAG_TILED. Retiling that
            // buffer as if it were row-major is the chain-228 garbage-text
            // bug (doc comment on the flag promised this skip; it was not
            // wired). No row-major fallback is valid for a tiled src.
            const bool already_tiled = x_prequant &&
                (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED);
            if (already_tiled) {
                if (!radiance_table_ready) {
                    GGML_ABORT("ML8_QROT_FLAG_TILED activation but radiance colscale was not ready");
                }
                const uint8_t * tiled_ptr   = (const uint8_t *) x->data;
                const float   * tiled_scale = (const float *) ((const uint8_t *) x->data
                    + ml8_qrot_tiled_scale_offset(M, K));
                if (ml8_4_radiance_gemm_tail(
                        M, tiled_ptr, tiled_scale, (const uint8_t *) repack->b_packed,
                        cent_data, (const float *) repack->b_scale, radiance_colscale, N, K, dst, stream,
                        "prefill-radiance-tiled")) {
                    return;
                }
                GGML_ABORT("rdna4_gemm_ml84_radiance declined a ML8_QROT_FLAG_TILED activation -- no row-major fallback is valid");
            }

            if (radiance_table_ready) {
                const size_t m_pad16 = ((size_t) M + 15) / 16 * 16;
                ggml_cuda_pool_alloc<uint8_t> a_tiled(ctx.pool(), m_pad16 * (size_t) K);
                const bool retile_ok = rdna4_gemm_ml84_radiance_retile_a(
                    (int) M, (int) K, a_fp8_ptr, a_tiled.get(), stream);
                if (retile_ok) {
                    const hipError_t retile_rc = cudaGetLastError();
                    GGML_ASSERT(retile_rc == hipSuccess && "rdna4_gemm_ml84_radiance_retile_a dispatch failed");
                    if (ml8_4_radiance_gemm_tail(
                            M, a_tiled.get(), a_scale_ptr, (const uint8_t *) repack->b_packed,
                            cent_data, (const float *) repack->b_scale, radiance_colscale, N, K, dst,
                            stream, "prefill-radiance")) {
                        return;
                    }
                }
            }
            // fall through to the existing expand+frozen path below
        }

        // Prefill: re-expand the 4.5bpw ML8_4 weight into the frozen fp8
        // trfeed kernel's B_shuf + per-column b_scale, then reuse
        // rdna4_gemm_fp8_trfeed UNCHANGED. Transient pool scratch -- the
        // largest weight in this model (N=17408,K=5120) is 89 MB, freed back
        // to the pool the moment this call returns.
        // Expander prefetch (2026-09-18): the expander is memory-bound (0.40 s
        // of a 7.2 s 8k prefill, serial before every compute-bound GEMM). The
        // graph's ML8_MUL_MAT order is identical every ubatch, so after the
        // first pass we know which weight follows this one and expand it on a
        // side stream while this GEMM runs (double-buffered, event-fenced).
        // MT_ML8_4_PREFETCH=0 disables (synchronous pool-scratch expand).
        // Pre-packed weights live in page slots that get re-filled with other
        // weights: everything below keyed by the weight pointer (successor
        // prefetch, expand caches) would hand back a previous occupant's expansion.
        const bool w_paged = (w->flags & GGML_TENSOR_FLAG_ML8_PACKED) != 0;
        ml8_expand_prefetch_state * pf = w_paged ? nullptr : ml8_expand_prefetch_get(ctx.device);
        const uint8_t * b_shuf_ptr      = nullptr;
        const float   * b_scale_out_ptr = nullptr;
        ggml_cuda_pool_alloc<uint8_t> b_shuf(ctx.pool());
        ggml_cuda_pool_alloc<float>   b_scale_out(ctx.pool());
        int use_slot = -1;
        // MT_ML8_4_EXPAND_ON_AR_STREAM path state: non-null/non-negative only
        // when this call is using the AR-stream cache, so the two GEMM-branch
        // release call sites below know whether/how to release.
        ml8_expand_cache_state * ec_ar     = nullptr;
        int                      ec_ar_idx = -1;
        if (pf != nullptr) {
            use_slot = ml8_expand_prefetch_acquire(pf, w, cent_data, repack, N, K, stream);
            b_shuf_ptr      = pf->slot[use_slot].b_shuf;
            b_scale_out_ptr = pf->slot[use_slot].b_scale;
        } else if (!w_paged && ml8_expand_on_ar_stream_enabled() &&
                   (ec_ar = ml8_expand_cache_get(ctx.device)) != nullptr) {
            // Multi-GPU TP path, prefetch disabled, AR-stream reuse enabled:
            // hide the cache's remaining misses (see the big comment above
            // ml8_expand_cache_acquire_ar) under the AR pipeline's existing
            // per-device stream instead of the compute stream.
            ec_ar_idx = ml8_expand_cache_acquire_ar(ec_ar, w, w->data, cent_data, repack, N, K, stream,
                                                     &b_shuf_ptr, &b_scale_out_ptr);
        } else if (ml8_expand_cache_state * ec = w_paged ? nullptr : ml8_expand_cache_get(ctx.device)) {
            // Multi-GPU TP path (prefetch disabled): the two interleaved
            // sub-batch "slots" re-expand the same device-resident weight
            // back to back on this same compute stream. Skip the redundant
            // expand kernel on the second hit.
            ml8_expand_cache_acquire(ec, w, w->data, cent_data, repack, N, K, stream,
                                      &b_shuf_ptr, &b_scale_out_ptr);
        } else {
            b_shuf.alloc((size_t) N * (size_t) K);
            b_scale_out.alloc((size_t) N);
            const hipError_t exp_rc = rdna4_expand_ml84_to_trfeed(
                (const uint8_t *) repack->b_packed, cent_data, (const float *) repack->b_scale,
                N, K, b_shuf.get(), b_scale_out.get(), stream);
            GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_to_trfeed dispatch failed");
            b_shuf_ptr      = b_shuf.get();
            b_scale_out_ptr = b_scale_out.get();
        }

        // LLAMA_ACT_BF16 (2026-09-18 phase 2): dst is GGML_TYPE_BF16 (only
        // reachable when supports_op's ggml_cuda_ml8_4_mul_mat_supports_bf16_out
        // gate passed, i.e. this same RDNA4_TRFEED/M_pad>32 branch) — write
        // bf16 straight into dst->data via the M_valid-guarded bf16 epilogue,
        // no fp32 intermediate and no convert pass.
        if (dst->type == GGML_TYPE_BF16) {
            const hipError_t gemm_rc_trfeed = rdna4_gemm_fp8_trfeed_bf16(
                (const uint8_t *) a_fp8_ptr, b_shuf_ptr, dst->data, a_scale_ptr, b_scale_out_ptr,
                M_pad, M, N, K, stream);
            GGML_ASSERT(gemm_rc_trfeed == hipSuccess && "rdna4_gemm_fp8_trfeed_bf16 dispatch failed");
            ml8_gemm_log_once("frozen-expand-bf16", M, N, K, 1);
            if (pf != nullptr) {
                ml8_expand_prefetch_src cur;
                cur.w = w; cur.cent_data = cent_data; cur.repack = repack; cur.N = N; cur.K = K;
                ml8_expand_prefetch_release(pf, use_slot, cur, stream);
            } else if (ec_ar_idx >= 0) {
                ml8_expand_cache_release_ar(ec_ar, ec_ar_idx, ctx.device, stream);
            }
            return;
        }

        // fp32 epilogue straight into dst (M_valid = M rows): no bf16
        // scratch, no convert launch. Measured 2026-09-18 (out/gemm_trfeed_prod_bench,
        // R9700): bit-exact vs the fp32 reference and 2-8% faster than the
        // bf16 store; the convert_unary<bf16,float> it replaces was 0.385 s
        // of a 7.2 s 8k prefill. MT_FP8_TRFEED_F32OUT=0 restores the bf16 path.
        if (!ml8_trfeed_f32out_disabled()) {
            const hipError_t gemm_rc_trfeed = rdna4_gemm_fp8_trfeed_f32(
                (const uint8_t *) a_fp8_ptr, b_shuf_ptr, (float *) dst->data, a_scale_ptr, b_scale_out_ptr,
                M_pad, M, N, K, stream);
            GGML_ASSERT(gemm_rc_trfeed == hipSuccess && "rdna4_gemm_fp8_trfeed_f32 dispatch failed");
        } else {
            ggml_cuda_pool_alloc<nv_bfloat16> c_bf16_trfeed(ctx.pool(), (size_t) M_pad * (size_t) N);
            const hipError_t gemm_rc_trfeed = rdna4_gemm_fp8_trfeed(
                a_fp8_ptr, b_shuf_ptr, c_bf16_trfeed.get(), a_scale_ptr, b_scale_out_ptr, M_pad, N, K, stream);
            GGML_ASSERT(gemm_rc_trfeed == hipSuccess && "rdna4_gemm_fp8_trfeed dispatch failed");

            const to_fp32_cuda_t bf16_to_fp32_trfeed = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
            GGML_ASSERT(bf16_to_fp32_trfeed != nullptr);
            bf16_to_fp32_trfeed(c_bf16_trfeed.get(), (float *) dst->data, (size_t) M * (size_t) N, stream);
        }
        ml8_gemm_log_once("frozen-expand", M, N, K, 1);
        if (pf != nullptr) {
            ml8_expand_prefetch_src cur;
            cur.w = w; cur.cent_data = cent_data; cur.repack = repack; cur.N = N; cur.K = K;
            ml8_expand_prefetch_release(pf, use_slot, cur, stream);
        } else if (ec_ar_idx >= 0) {
            ml8_expand_cache_release_ar(ec_ar, ec_ar_idx, ctx.device, stream);
        }
        return;
    }

    GGML_ASSERT(!x_tiled &&
        "ML8_QROT_FLAG_TILED input reached the TRITON GEMM path; tiled A is radiance-only");

    // ── 4. Allocate bf16 output (M_pad × N) and launch mt_ml8_gemm.
    // LLAMA_ACT_BF16 does not extend to the TRITON layout / mt_ml8_gemm path
    // (only RDNA4_TRFEED prefill has a bf16 dst wired above) — dst must be
    // fp32 here; supports_op's ggml_cuda_ml8_4_mul_mat_supports_bf16_out
    // already restricts bf16 dst to shapes that pick the RDNA4_TRFEED layout.
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    ggml_cuda_pool_alloc<nv_bfloat16> c_bf16(ctx.pool(), (size_t) M_pad * (size_t) N);

    mt_ml8_gemm_args_t args{};
    args.shape.N             = N;
    args.shape.K             = K;
    args.shape.group_size    = group_size;
    args.shape.n_centroids   = n_centroids;
    args.shape.weight_format = 1;  // ml8-4 LUT path

    args.a_fp8             = a_fp8_ptr;
    args.b_packed          = repack->b_packed;
    args.c                 = c_bf16.get();

    args.a_scale_fp32      = a_scale_ptr;
    args.b_scale_fp32      = repack->b_scale;
    args.centroid_lut_fp8  = cent_data;

    args.M                 = M_pad;

    args.stride_am         = K;  args.stride_ak       = 1;
    args.stride_bk         = N;  args.stride_bn       = 1;
    args.stride_cm         = N;  args.stride_cn       = 1;
    args.stride_ascale_m   = 1;
    args.stride_bscale_k   = N;  args.stride_bscale_n = 1;
    args.stride_lut_k      = n_centroids;

    const hipError_t gemm_rc = mt_ml8_gemm(stream, &args);
    GGML_ASSERT(gemm_rc == hipSuccess && "mt_ml8_gemm dispatch failed");

    // ── 5. Convert first M rows of bf16 [M_pad, N] → fp32 [M, N] into dst.
    // Row-major layout means the first M*N bf16 elements correspond
    // exactly to the first M output rows; the trailing (M_pad - M)*N
    // bf16 elements are the padded rows we discard.
    const to_fp32_cuda_t bf16_to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
    GGML_ASSERT(bf16_to_fp32 != nullptr);
    bf16_to_fp32(c_bf16.get(), (float *) dst->data,
                 (size_t) M * (size_t) N, stream);

    // G.6.g.C: dump final mul_mat output on first call.
    if (dump_this) {
        const int64_t shape[2] = { (int64_t) N, (int64_t) M };
        std::snprintf(dump_path, sizeof(dump_path), "/tmp/ml8_hip_mm%d_y_out.bin", dump_i);
        ml8_dump_fp32(dump_path, (const float *) dst->data, (size_t) M * (size_t) N, stream, 2, shape);
        g_ml8_dump_mm_n.fetch_add(1);
    }
}
#endif // GGML_HIP_AITER

void ggml_cuda_op_ml8_mul_mat(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {
#ifndef GGML_HIP_AITER
    // ML8_3 has its own routes (ml8_3_generic.cu needs no AITER); ML8_4 inference dispatches
    // through the AITER Triton-AOT GEMM, only built with -DGGML_HIP_AITER=ON.
    if (dst->src[0]->type == GGML_TYPE_ML8_3) {
        ggml_cuda_ml8_3_mul_mat(ctx, dst, dst->src[2]);
        return;
    }
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("ml8 mul_mat inference requires ggml-hip built with -DGGML_HIP_AITER=ON");
#else
    ml8_mul_mat_core(ctx, dst, dst->src[2], /*h_a=*/nullptr, 0, 0);
#endif // GGML_HIP_AITER
}

// LLAMA_ML8_PAIR_GEMM: one launch for two ML8_MUL_MAT nodes (dst0 first, then
// dst1) that read the same quantized activation x (dst->src[2]) and have the
// same N and K, e.g. FFN gate and up. Returns true only if BOTH outputs were
// written; on false nothing was launched and the caller must run the nodes
// one by one. Mirrors the single-node decode-v2 M-tile route exactly
// (ml8_mul_mat_core: x_prequant, not x_tiled, TRFEED, F32 dst, 16 < M <= 64,
// MT_ML8_4_DECODE_V2_M64 on). Each set's split-K/partials/counters are its own
// (see rdna4_gemm_ml84_decode_v2_pair_m64).
bool ggml_cuda_ml8_mul_mat_pair_m64(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst0,
    ggml_tensor *               dst1) {
#if defined(GGML_HIP_AITER) && ML8_4_DECODE_V2_AVAILABLE
    static const bool m64_on = [] {
        const char * e = std::getenv("MT_ML8_4_DECODE_V2_M64");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!m64_on || dst0 == nullptr || dst1 == nullptr) return false;
    if (dst0->op != GGML_OP_ML8_MUL_MAT || dst1->op != GGML_OP_ML8_MUL_MAT) return false;

    const ggml_tensor * x = dst0->src[2];
    if (x == nullptr || dst1->src[2] != x || x->type != GGML_TYPE_I8 || !ggml_is_contiguous(x)) return false;
    if (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED) return false;
    const int32_t M = (int32_t) (x->ne[1] * x->ne[2] * x->ne[3]);
    if (M <= 16 || M > 64) return false;

    ggml_tensor * const dsts[2] = { dst0, dst1 };
    const ml8_weight_repack_t * repack[2] = { nullptr, nullptr };
    const uint8_t * cent_data[2] = { nullptr, nullptr };
    const ggml_tensor * ws[2] = { nullptr, nullptr };
    int32_t N = -1, K = -1;
    for (int k = 0; k < 2; ++k) {
        const ggml_tensor * dst = dsts[k];
        const ggml_tensor * w    = dst->src[0];
        const ggml_tensor * cent = dst->src[1];
        if (w == nullptr || cent == nullptr || w->type != GGML_TYPE_ML8_4 || cent->type != GGML_TYPE_F8_E4M3) return false;
        if (!ggml_is_contiguous(w) || !ggml_is_contiguous(cent) || !ggml_is_contiguous(dst)) return false;
        if (dst->type != GGML_TYPE_F32 || dst->src[2] != x) return false;
        const int32_t n_k = (int32_t) w->ne[0];
        const int32_t n_n = (int32_t) w->ne[1];
        if (k == 0) { K = n_k; N = n_n; } else if (n_k != K || n_n != N) return false;
        if (dst->ne[0] != N || (int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] != (int64_t) M) return false;
        if (x->ne[0] != K + 4 || K % QK_ML8 != 0 || N % MT_ML8_BLOCK_SIZE_N != 0) return false;
        if (N % 128 != 0) return false;   // TRFEED layout requirement (as in ml8_mul_mat_core)
        const int32_t lut_group_off = ggml_get_op_params_i32(dst, 0);
        if (cent->ne[0] != 16 || lut_group_off < 0 || (int64_t) lut_group_off + K / QK_ML8 > cent->ne[1]) return false;
        cent_data[k] = (const uint8_t *) cent->data + (size_t) lut_group_off * 16;
        ws[k] = w;
    }
    if (dst0->data == dst1->data) return false;
    // Kernel-entry guard: the decode-v2 m64 pair kernel is ML8_4-only. The caller (ggml-cuda.cu
    // ggml_cuda_try_ml8_pair_gemm) routes ML8_3 pairs to ml8_3_decode.cu before reaching here.
    GGML_ASSERT(ws[0]->type == GGML_TYPE_ML8_4 && ws[1]->type == GGML_TYPE_ML8_4 &&
                "ml8-4 decode-v2 pair kernel received a non-ML8_4 weight");

    cudaStream_t stream = ctx.stream();
    repack[0] = ggml_cuda_ml8_get_or_repack(stream, ws[0]);
    repack[1] = ggml_cuda_ml8_get_or_repack(stream, ws[1]);
    if (repack[0] == nullptr || repack[1] == nullptr) return false;
    if (repack[0]->layout != ML8_4_LAYOUT_RDNA4_TRFEED || repack[1]->layout != ML8_4_LAYOUT_RDNA4_TRFEED) return false;

    const int32_t M_pad = (M <= 32) ? 32 : ((M + 127) / 128) * 128;
    // Same A/scale addressing as the single m64 call in ml8_mul_mat_core (non-tiled x).
    const uint8_t * qs_base    = (const uint8_t *) x->data;
    const float   * scale_base = (const float *) ((const uint8_t *) x->data + (size_t) M * (size_t) K);

    const bool ok = rdna4_gemm_ml84_decode_v2_pair_m64(
        (int) M, qs_base,
        (const uint8_t *) repack[0]->b_packed, cent_data[0], (float *) dst0->data, (const float *) repack[0]->b_scale,
        (const uint8_t *) repack[1]->b_packed, cent_data[1], (float *) dst1->data, (const float *) repack[1]->b_scale,
        scale_base, M_pad, N, K, stream);
    if (!ok) return false;
    const hipError_t rc = cudaGetLastError();
    GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_ml84_decode_v2_pair_m64 dispatch failed");
    ml8_gemm_log_once("decode-v2-m64-pair", M, N, K, 0);
    return true;
#else
    GGML_UNUSED(ctx); GGML_UNUSED(dst0); GGML_UNUSED(dst1);
    return false;
#endif
}

// MT_ML8_4_RADIANCE_FUSE: pre-quantized-A entry point for ggml-cuda.cu's
// graph fusion — see ml8.cuh's doc comment for the full contract. Not built
// under GGML_HIP_AITER (like ggml_cuda_op_ml8_mul_mat above): the graph
// fusion call site only ever reaches this when MT_ML8_4_RADIANCE_FUSE=1,
// which is itself gated on MT_ML8_4_PREFILL_RADIANCE!=0, an AITER-only knob
// — so declining unconditionally here (no GGML_ABORT; this is a normal
// "not handled, fall back" return, unlike ggml_cuda_op_ml8_mul_mat's hard
// abort) is the correct behaviour for a non-AITER build.
bool ggml_cuda_ml8_4_mul_mat_prequant(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         w,
    const uint8_t *             A_tiled,
    const float *               a_scale,
    int                         M,
    ggml_tensor *               dst) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(ctx); GGML_UNUSED(w); GGML_UNUSED(A_tiled); GGML_UNUSED(a_scale);
    GGML_UNUSED(M); GGML_UNUSED(dst);
    return false;
#else
    if (w == nullptr || dst == nullptr || A_tiled == nullptr || a_scale == nullptr) {
        return false;
    }
    if (w->type != GGML_TYPE_ML8_4 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(dst)) {
        return false;
    }

    const ggml_tensor * cent = dst->src[1];
    if (cent == nullptr || cent->type != GGML_TYPE_F8_E4M3 || !ggml_is_contiguous(cent)) {
        return false;
    }

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    if (K % QK_ML8 != 0 || N % MT_ML8_BLOCK_SIZE_N != 0 || N % 128 != 0) {
        return false;
    }
    GGML_ASSERT(dst->ne[0] == N);
    GGML_ASSERT((int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] == (int64_t) M);

    const int32_t n_groups_k  = K / QK_ML8;
    const int32_t n_centroids = 16;
    if (cent->ne[0] != n_centroids) {
        return false;
    }
    const int32_t lut_group_off = ggml_get_op_params_i32(dst, 0);
    if (lut_group_off < 0 || (int64_t) lut_group_off + n_groups_k > cent->ne[1]) {
        return false;
    }
    const uint8_t * cent_data = (const uint8_t *) cent->data + (size_t) lut_group_off * n_centroids;

    cudaStream_t stream = ctx.stream();

    // Weight repack cache: every ML8_4 weight is repacked (once) by whichever
    // GEMM entry point (this one or ggml_cuda_op_ml8_mul_mat) touches it
    // first — same cache, same key (w's device pointer), so this never
    // duplicates work.
    const ml8_weight_repack_t * repack = ggml_cuda_ml8_get_or_repack(stream, w);
    if (repack == nullptr || repack->layout != ML8_4_LAYOUT_RDNA4_TRFEED) {
        // Radiance only ever ran the RDNA4_TRFEED path (see
        // MT_ML8_4_PREFILL_RADIANCE above) — a TRITON-layout weight has no
        // radiance colscale story, decline and let the caller run the normal
        // (unfused) op instead.
        return false;
    }

    // Same cache the MT_ML8_4_PREFILL_RADIANCE=2 path uses (mode 2 — build
    // once per weight, reuse on every call): lookup or build the
    // per-column colscale.
    const float   * radiance_colscale = nullptr;
    const bool table_ready = ml8_4_radiance_cache_get_or_build(
        w->data, cent_data, (const float *) repack->b_scale,
        N, K, stream, &radiance_colscale);
    if (!table_ready) {
        return false;
    }

    return ml8_4_radiance_gemm_tail(
        (int32_t) M, A_tiled, a_scale, (const uint8_t *) repack->b_packed,
        cent_data, (const float *) repack->b_scale, radiance_colscale, N, K, dst, stream,
        "prefill-radiance-prequant");
#endif // GGML_HIP_AITER
}

bool ggml_cuda_ml8_can_fuse_rot_mm(
    const ggml_tensor * rot,
    const ggml_tensor * mm) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(rot); GGML_UNUSED(mm);
    return false;
#else
    static const bool no_fuse = (std::getenv("ML8_NO_FUSE") != nullptr);
    if (no_fuse || ml8_dump_enabled()) {  // ML8_DUMP harness expects the unfused chain
        return false;
    }
    if (rot == nullptr || mm == nullptr ||
        rot->op != GGML_OP_ML8_APPLY_ROTATION || mm->op != GGML_OP_ML8_MUL_MAT ||
        mm->src[2] != rot) {
        return false;
    }
    // ML8_4 (h_a GEMM) and ML8_3 (ml8_3_rot_mul_mat: fused rot+quant into I8 x) only.
    if (mm->src[0] == nullptr ||
        (mm->src[0]->type != GGML_TYPE_ML8_4 && mm->src[0]->type != GGML_TYPE_ML8_3)) {
        return false;
    }
    // block_hadamard (h_a == NULL) never feeds an ML8_MUL_MAT in practice —
    // that op family is ML8_4-only, block_hadamard targets ML8_FP8's plain
    // MUL_MAT — but guard explicitly: the fused path unconditionally reads
    // rot->src[1] as H_a and would silently drop the rotation if it were
    // NULL (ml8_mul_mat_core's `if (h_a != nullptr)` quantize branch).
    if (rot->src[1] == nullptr) {
        return false;
    }
    if (mm->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * x = rot->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        return false;
    }
    const int32_t * pp    = (const int32_t *) rot->op_params;
    const int32_t   a_dim = pp[0];
    const int32_t   b_dim = pp[1];
    if (a_dim <= 0 || a_dim > 16) {                          // z/y register arrays
        return false;
    }
    if (b_dim < 16 || b_dim > 1024 || (b_dim & (b_dim - 1)) != 0) {
        return false;
    }
    const int64_t K = (int64_t) a_dim * (int64_t) b_dim;
    if (x->ne[0] != K || mm->src[0] == nullptr || mm->src[0]->ne[0] != K) {
        return false;
    }
    // dynamic K-fp32 LDS + the kernel's static 4KB reduce array must fit.
    if (K * sizeof(float) + 1024 * sizeof(float) > 64 * 1024) {
        return false;
    }
    // M == 1 decode keeps the unfused GEMV fast path.
    const int64_t M = x->ne[1] * x->ne[2] * x->ne[3];
    return M > 1;
#endif // GGML_HIP_AITER
}

void ggml_cuda_op_ml8_mul_mat_fused(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         rot,
    ggml_tensor *               dst) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(ctx); GGML_UNUSED(rot); GGML_UNUSED(dst);
    GGML_ABORT("ml8 mul_mat inference requires ggml-hip built with -DGGML_HIP_AITER=ON");
#else
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        fprintf(stderr, "[ml8-fuse] rotation+mul_mat fusion ACTIVE (first hit: %s)\n",
                dst->name);
    }
    const int32_t * pp = (const int32_t *) rot->op_params;
    ml8_mul_mat_core(ctx, dst, rot->src[0], rot->src[1], pp[0], pp[1]);
#endif // GGML_HIP_AITER
}

// ─────────────────────────────────────────────────────────────────────
// MAD-305 fused-FFN task (2026-09-18): {ML8_MUL_MAT(gate), ML8_MUL_MAT(up),
// GLU(swiglu)} -> one fused GEMM (gemm_capi.h's rdna4_gemm_fp8_trfeed_swiglu_f32
// over rdna4_expand_ml84_pair_to_trfeed's fused B_shuf). See ml8.cuh for the
// full contract; this mirrors ggml_cuda_ml8_can_fuse_rot_mm /
// ggml_cuda_op_ml8_mul_mat_fused's split (cheap boolean gate + a separate
// execute function) one node-pattern up.
// ─────────────────────────────────────────────────────────────────────

bool ggml_cuda_ml8_can_fuse_ffn_swiglu(
    const ggml_tensor * mm_gate,
    const ggml_tensor * mm_up,
    const ggml_tensor * glu) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(mm_gate); GGML_UNUSED(mm_up); GGML_UNUSED(glu);
    return false;
#else
    // Default OFF (2026-09-18): the fused kernel is exact but measures a wash on the R9700 --
    // 5.07 ms vs 4.72 (two GEMMs) + 0.28 (GLU kernel) at M=2048/N_half=17408/K=5120 -- because
    // the SwiGLU epilogue costs +42 VGPRs (occupancy 9 -> 7 waves/SIMD). Enable with
    // MT_ML8_FFN_FUSE=1; revisit with the bf16-output epilogue (halves the store bytes).
    static const bool no_fuse = [] {
        const char * e = std::getenv("MT_ML8_FFN_FUSE");
        return e == nullptr || std::strcmp(e, "1") != 0;
    }();
    if (no_fuse || ml8_dump_enabled()) {   // ML8_DUMP harness expects the unfused chain
        return false;
    }
    if (mm_gate == nullptr || mm_up == nullptr || glu == nullptr) {
        return false;
    }
    if (mm_gate->op != GGML_OP_ML8_MUL_MAT || mm_up->op != GGML_OP_ML8_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        return false;
    }
    if (ggml_get_op_params_i32(glu, 1) != 0) {   // swapped
        return false;
    }
    // ggml_swiglu(a,b) always builds src0=a (SiLU'd), src1=b (multiplied) --
    // the caller (ggml-cuda.cu's fusion match) is responsible for handing
    // this function mm_gate/mm_up in the order that matches glu's actual
    // src0/src1 (the graph may emit the two ML8_MUL_MAT nodes in either
    // index order relative to which is gate vs up); this function does not
    // itself try both orders, it just verifies the one it was given.
    if (glu->src[0] != mm_gate || glu->src[1] != mm_up) {
        return false;
    }
    const ggml_tensor * x = mm_gate->src[2];
    if (x == nullptr || x != mm_up->src[2]) {
        return false;   // must be literally the same shared activation tensor
    }
    if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_I8) {
        return false;
    }
    // ML8_3 weights: own fused route (ggml_cuda_ml8_3_ffn_swiglu_supported, ml8_3_prefill.cu).
    // It also accepts a radiance-TILED qrot activation (the pair GEMM reads A tiles).
    if (mm_gate->src[0]->type == GGML_TYPE_ML8_3 || mm_up->src[0]->type == GGML_TYPE_ML8_3) {
        return ggml_cuda_ml8_3_ffn_swiglu_supported(mm_gate, mm_up, glu);
    }
    // A radiance-TILED qrot output (ML8_QROT_FLAG_TILED) can only be consumed by the
    // radiance prefill GEMM (ml8_mul_mat_core's tiled branch). This fusion's trfeed
    // kernel reads row-major fp8, so decline here (fall back to the two radiance GEMMs
    // + GLU) instead of hitting the assert in ggml_cuda_op_ml8_ffn_gate_up_swiglu.
    if (x->type == GGML_TYPE_I8 &&
        (ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED)) {
        return false;
    }
    if (!ggml_is_contiguous(x)) {
        return false;
    }
    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * c_gate = mm_gate->src[1];
    const ggml_tensor * c_up   = mm_up->src[1];
    if (w_gate == nullptr || w_up == nullptr || c_gate == nullptr || c_up == nullptr) {
        return false;
    }
    if (w_gate->type != GGML_TYPE_ML8_4 || w_up->type != GGML_TYPE_ML8_4) {
        return false;
    }
    if (w_gate->ne[0] != w_up->ne[0] || w_gate->ne[1] != w_up->ne[1]) {
        return false;   // K, N must match between gate and up
    }
    const int32_t K      = (int32_t) w_gate->ne[0];
    const int32_t N_half = (int32_t) w_gate->ne[1];
    if (K <= 0 || K % QK_ML8 != 0 || N_half <= 0 || N_half % 64 != 0) {
        return false;
    }
    // Same lut_group_off (op_params[0]) -- fusing across mismatched TP
    // K-slice offsets would silently mix centroid tables.
    if (ggml_get_op_params_i32(mm_gate, 0) != ggml_get_op_params_i32(mm_up, 0)) {
        return false;
    }
    // Both weights must land in the RDNA4_TRFEED layout at this N (a TP
    // N-slice not a multiple of 128 packs TRITON instead and this fusion
    // does not apply -- ml8_4_layout_for_tensor is the same pure function
    // ggml_cuda_ml8_get_or_repack itself consults, so this is exactly the
    // layout the repack will actually produce, not a guess).
    if (ml8_4_layout_for_tensor(N_half) != ML8_4_LAYOUT_RDNA4_TRFEED) {
        return false;
    }
    // M_pad rule mirrors ml8_mul_mat_core's RDNA4_TRFEED branch: M<=32 stays
    // the decode/verify split-K path (never fused here), M>32 is the 128-wide
    // prefill tile this fusion targets.
    const int64_t M = x->ne[1] * x->ne[2] * x->ne[3];
    if (M <= 32) {
        return false;
    }
    return true;
#endif // GGML_HIP_AITER
}

void ggml_cuda_op_ml8_ffn_gate_up_swiglu(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         mm_gate,
    const ggml_tensor *         mm_up,
    ggml_tensor *               glu_dst) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(ctx); GGML_UNUSED(mm_gate); GGML_UNUSED(mm_up); GGML_UNUSED(glu_dst);
    GGML_ABORT("ml8 mul_mat inference requires ggml-hip built with -DGGML_HIP_AITER=ON");
#else
    if (mm_gate->src[0]->type == GGML_TYPE_ML8_3) {
        // ML8_3 pair route (ml8_3_prefill.cu); the can-fuse gate already verified its shape.
        if (!ggml_cuda_ml8_3_ffn_gate_up_swiglu(ctx, mm_gate, mm_up, glu_dst)) {
            GGML_ABORT("ml8_ffn_gate_up_swiglu: ML8_3 pair route declined after the fusion gate accepted it");
        }
        return;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        fprintf(stderr, "[ml8-fuse] ffn gate/up swiglu fusion ACTIVE (first hit: %s)\n", glu_dst->name);
    }

    const ggml_tensor * w_gate = mm_gate->src[0];
    const ggml_tensor * c_gate = mm_gate->src[1];
    const ggml_tensor * w_up   = mm_up->src[0];
    const ggml_tensor * c_up   = mm_up->src[1];
    const ggml_tensor * x      = mm_gate->src[2];

    GGML_ASSERT(w_gate->type == GGML_TYPE_ML8_4 && w_up->type == GGML_TYPE_ML8_4);
    GGML_ASSERT(c_gate->type == GGML_TYPE_F8_E4M3 && c_up->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_I8);
    GGML_ASSERT(ggml_is_contiguous(w_gate) && ggml_is_contiguous(w_up));
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(glu_dst));

    const int32_t K      = (int32_t) w_gate->ne[0];
    const int32_t N_half = (int32_t) w_gate->ne[1];
    GGML_ASSERT(w_up->ne[0] == K && w_up->ne[1] == N_half);
    const int32_t M = (int32_t) (x->ne[1] * x->ne[2] * x->ne[3]);

    const bool x_prequant = (x->type == GGML_TYPE_I8);
    if (x_prequant) {
        GGML_ASSERT(x->ne[0] == K + 4 &&
            "pre-quantized x must be the ggml_fp8_quant_rot(..., G=0) per-row output");
        // ggml_cuda_ml8_qrot_try_tiled (this file) may have written x->data
        // in radiance's fragment-TILED layout instead of row-major -- this
        // fusion has no code path for that layout (unlike ml8_mul_mat_core's
        // own x_prequant branch). Fail loudly rather than silently read
        // tiled bytes as row-major fp8.
        GGML_ASSERT(!(ggml_get_op_params_i32(x, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED) &&
            "ggml_cuda_op_ml8_ffn_gate_up_swiglu: x is ML8_QROT_FLAG_TILED, which this fusion cannot "
            "consume yet -- ggml_cuda_ml8_qrot_try_tiled's gate needs to exclude whatever graph shape "
            "routes a qrot output here instead of to ml8_mul_mat_core");
    } else {
        GGML_ASSERT(x->ne[0] == K);
    }
    GGML_ASSERT(glu_dst->type == GGML_TYPE_F32);
    GGML_ASSERT((int64_t) glu_dst->ne[0] == N_half);
    GGML_ASSERT((int64_t) glu_dst->ne[1] * glu_dst->ne[2] * glu_dst->ne[3] == (int64_t) M);

    const int32_t group_size  = QK_ML8;
    const int32_t n_groups_k  = K / group_size;
    const int32_t n_centroids = 16;
    GGML_ASSERT(c_gate->ne[0] == n_centroids && c_up->ne[0] == n_centroids);
    const int32_t lut_group_off = ggml_get_op_params_i32(mm_gate, 0);
    GGML_ASSERT(lut_group_off == ggml_get_op_params_i32(mm_up, 0));
    GGML_ASSERT(lut_group_off >= 0 && (int64_t) lut_group_off + n_groups_k <= c_gate->ne[1]
                                    && (int64_t) lut_group_off + n_groups_k <= c_up->ne[1]);
    const uint8_t * cent_gate_data = (const uint8_t *) c_gate->data + (size_t) lut_group_off * n_centroids;
    const uint8_t * cent_up_data   = (const uint8_t *) c_up->data   + (size_t) lut_group_off * n_centroids;

    cudaStream_t stream = ctx.stream();

    const ml8_weight_repack_t * repack_gate = ggml_cuda_ml8_get_or_repack(stream, w_gate);
    const ml8_weight_repack_t * repack_up   = ggml_cuda_ml8_get_or_repack(stream, w_up);
    GGML_ASSERT(repack_gate != nullptr && repack_up != nullptr);
    GGML_ASSERT(repack_gate->layout == ML8_4_LAYOUT_RDNA4_TRFEED && repack_up->layout == ML8_4_LAYOUT_RDNA4_TRFEED &&
        "ggml_cuda_ml8_can_fuse_ffn_swiglu should have already rejected a non-RDNA4_TRFEED weight");

    // M padding: same rule as ml8_mul_mat_core's RDNA4_TRFEED prefill branch
    // (M>32 -> round_up(M,128); this fusion never sees M<=32, see
    // ggml_cuda_ml8_can_fuse_ffn_swiglu).
    GGML_ASSERT(M > 32);
    const int32_t M_pad = ((M + 127) / 128) * 128;

    // Shared activation: quantize/pad ONCE for both gate and up -- the
    // un-fused chain pays this cost TWICE (once inside each
    // ml8_mul_mat_core call on the same x), so this fusion also removes
    // that redundant work, not only the two GEMM stores + GLU pass.
    ggml_cuda_pool_alloc<uint8_t> a_fp8_scratch(ctx.pool());
    ggml_cuda_pool_alloc<float>   a_scale_scratch(ctx.pool());
    const uint8_t * a_fp8_ptr;
    const float   * a_scale_ptr;
    if (x_prequant) {
        const uint8_t * qs_base    = (const uint8_t *) x->data;
        const float   * scale_base = (const float *) ((const uint8_t *) x->data + (size_t) M * (size_t) K);
        if (M_pad == M) {
            a_fp8_ptr   = qs_base;
            a_scale_ptr = scale_base;
        } else {
            // Same scratch layout as ml8_mul_mat_core's x_prequant pad path:
            // [M_pad*K fp8 | M_pad fp32 scale]; pad rows are not zeroed (dead work).
            const size_t fp8_bytes = (size_t) M_pad * (size_t) K;
            a_fp8_scratch.alloc(fp8_bytes + (size_t) M_pad * sizeof(float));
            // Two copies: the source scales sit at qs_base + M*K but the scratch
            // scales start at M_pad*K, so the regions are not one contiguous copy.
            CUDA_CHECK(cudaMemcpyAsync(a_fp8_scratch.get(), qs_base, (size_t) M * (size_t) K,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(a_fp8_scratch.get() + fp8_bytes, scale_base, (size_t) M * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            a_fp8_ptr   = a_fp8_scratch.get();
            a_scale_ptr = reinterpret_cast<const float *>(a_fp8_scratch.get() + fp8_bytes);
        }
    } else {
        a_fp8_scratch.alloc((size_t) M_pad * (size_t) K);
        a_scale_scratch.alloc((size_t) M_pad);
        ggml_cuda_ml8_quantize_activations(
            stream, (const float *) x->data, a_fp8_scratch.get(), a_scale_scratch.get(), M_pad, K, M);
        a_fp8_ptr   = a_fp8_scratch.get();
        a_scale_ptr = a_scale_scratch.get();
    }

    // Dual-source expand: gate+up ML84_TRFEED -> ONE fused B_shuf + fused
    // per-column b_scale (rdna4_expand_ml84_pair_to_trfeed, gemm_ml84_prod.hip).
    // No prefetch double-buffering for this path yet (unlike
    // ml8_mul_mat_core's single-weight prefill path): the existing
    // ml8_expand_prefetch_* machinery is keyed on one weight per slot, and
    // this expander reads two per call -- wiring a pair-aware prefetch is
    // left to a follow-up (noted in the task report), not done here.
    const int32_t N_fused = 2 * N_half;
    ggml_cuda_pool_alloc<uint8_t> b_shuf_fused(ctx.pool(), (size_t) N_fused * (size_t) K);
    ggml_cuda_pool_alloc<float>   b_scale_fused(ctx.pool(), (size_t) N_fused);
    const hipError_t exp_rc = rdna4_expand_ml84_pair_to_trfeed(
        (const uint8_t *) repack_gate->b_packed, cent_gate_data, (const float *) repack_gate->b_scale,
        (const uint8_t *) repack_up->b_packed,   cent_up_data,   (const float *) repack_up->b_scale,
        N_half, K, b_shuf_fused.get(), b_scale_fused.get(), stream);
    GGML_ASSERT(exp_rc == hipSuccess && "rdna4_expand_ml84_pair_to_trfeed dispatch failed");

    // ONE fused GEMM: silu(gate)*up straight into glu_dst->data, fp32
    // [M, N_half] -- no intermediate GEMM output, no separate GLU kernel.
    const hipError_t gemm_rc = rdna4_gemm_fp8_trfeed_swiglu_f32(
        a_fp8_ptr, b_shuf_fused.get(), (float *) glu_dst->data, a_scale_ptr, b_scale_fused.get(),
        M_pad, M, N_fused, K, stream);
    GGML_ASSERT(gemm_rc == hipSuccess && "rdna4_gemm_fp8_trfeed_swiglu_f32 dispatch failed");
#endif // GGML_HIP_AITER
}

// ─────────────────────────────────────────────────────────────────────
// GGML_OP_ML8_GET_ROWS — native 4-bit token-embedding gather.
//
// One CUDA block per gathered row; threads stride over the row's K-groups.
// For each group: read the per-block fp32 scale + 32 packed nibbles from the
// native block_ml8_4 layout, index the shared per-group centroid LUT (16 fp8
// e4m3 each), dequant = centroid * scale, write K fp32. No AITER GEMM, no
// repack — this is a pure gather so it works on any CUDA/HIP build. Mirrors
// the CPU ggml_compute_forward_ml8_get_rows math exactly (same LUT, same
// lo-nibble-first ordering, same e4m3→fp32 helper).
// ─────────────────────────────────────────────────────────────────────
static __global__ void ml8_get_rows_kernel(
    const block_ml8_4 * __restrict__ w,    // [N rows][n_groups_k blocks] native layout
    const uint8_t     * __restrict__ lut,  // [n_groups_k, 16] fp8 e4m3 (flat g*16+i)
    const int32_t     * __restrict__ ids,  // [nr] contiguous
    float             * __restrict__ y,    // [nr, K] row-major (K contiguous per row)
    int K, int N, int n_groups_k, int64_t nr) {

    const int64_t i = blockIdx.x;          // gathered-row index
    if (i >= nr) return;

    const int32_t row = ids[i];
    // out-of-range ids would read garbage rows; clamp defensively to 0.
    const int32_t row_safe = (row >= 0 && row < N) ? row : 0;

    const block_ml8_4 * w_row = w + (int64_t) row_safe * n_groups_k;
    float             * y_row = y + i * (int64_t) K;

    for (int g = threadIdx.x; g < n_groups_k; g += blockDim.x) {
        const block_ml8_4 * blk   = &w_row[g];
        const float         scale = blk->scale;
        const uint8_t     * lut_g = lut + (int64_t) g * 16;
        const int           k_base = g * QK_ML8;
        #pragma unroll
        for (int p = 0; p < QK_ML8 / 2; p++) {
            const uint8_t byte = blk->qs[p];
            const uint8_t lo   = byte & 0x0F;
            const uint8_t hi   = (byte >> 4) & 0x0F;
            y_row[k_base + p * 2]     = ml8_fp8_e4m3_to_fp32(lut_g[lo]) * scale;
            y_row[k_base + p * 2 + 1] = ml8_fp8_e4m3_to_fp32(lut_g[hi]) * scale;
        }
    }
}

// Packed-layout sibling of ml8_get_rows_kernel: row n is column n of the
// nibble matrix [K/2, N]; threads stride K.
static __global__ void ml8_packed_get_rows_kernel(
    const uint8_t * __restrict__ b_packed,  // (K/2, N)
    const float   * __restrict__ b_scale,   // (n_groups_k, N)
    const uint8_t * __restrict__ lut,       // [n_groups_k, 16]
    const int32_t * __restrict__ ids,
    float         * __restrict__ y,         // [nr, K]
    int K, int N, int n_groups_k, int64_t nr) {

    const int64_t i = blockIdx.x;
    if (i >= nr) return;
    const int32_t row = ids[i];
    const int32_t n   = (row >= 0 && row < N) ? row : 0;
    float * y_row = y + i * (int64_t) K;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const int     g    = k / QK_ML8;
        const uint8_t byte = b_packed[(size_t) (k / 2) * (size_t) N + (size_t) n];
        const uint8_t idx  = (k & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
        y_row[k] = ml8_fp8_e4m3_to_fp32(lut[(int64_t) g * 16 + idx]) * b_scale[(size_t) g * (size_t) N + (size_t) n];
    }
    GGML_UNUSED(n_groups_k);
}

void ggml_cuda_op_ml8_get_rows(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(w != nullptr && cent != nullptr && ids != nullptr);
    if (w->type == GGML_TYPE_ML8_3) {
        if (!ggml_cuda_ml8_3_get_rows(ctx, dst)) {
            GGML_ABORT("ml8-3 GET_ROWS: no GPU route yet (ggml_cuda_ml8_3_get_rows declined)");
        }
        return;
    }
    GGML_ASSERT(w->type    == GGML_TYPE_ML8_4);
    GGML_ASSERT(cent->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(cent));
    GGML_ASSERT(ggml_is_contiguous(ids));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    GGML_ASSERT(K % QK_ML8 == 0);
    const int32_t n_groups_k = K / QK_ML8;
    GGML_ASSERT(cent->ne[0] == 16);
    GGML_ASSERT(cent->ne[1] == n_groups_k);
    GGML_ASSERT(dst->ne[0] == K);

    const int64_t nr = ggml_nelements(ids);
    GGML_ASSERT(ggml_nrows(dst) == nr);
    if (nr == 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();

    const block_ml8_4 * w_d   = (const block_ml8_4 *) w->data;
    const uint8_t     * lut_d = (const uint8_t     *) cent->data;
    const int32_t     * ids_d = (const int32_t     *) ids->data;
    float             * y_d   = (float             *) dst->data;

    const int threads = (n_groups_k < 256) ? ((n_groups_k + 31) / 32) * 32 : 256;
    const dim3 grid((unsigned) nr);

    {
        // In-place packed weight (kernel layout) -> gather from the packed form.
        ml8_weight_repack_t info;
        bool packed = false;
        {
            std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
            auto it = g_ml8_inplace.find(w->data);
            if (it != g_ml8_inplace.end() && it->second.packed) {
                info = it->second.info; packed = true;
            }
        }
        if (!packed && (w->flags & GGML_TENSOR_FLAG_ML8_PACKED)) {
            info.b_packed = w->data;
            info.b_scale  = (char *) w->data + (size_t) (K / 2) * (size_t) N;
            info.layout   = ml8_4_layout_for_tensor((int32_t) N);
            packed = true;
        }
        if (packed && info.layout == ML8_4_LAYOUT_TRITON) {
            ml8_packed_get_rows_kernel<<<grid, dim3(256), 0, stream>>>(
                (const uint8_t *) info.b_packed, (const float *) info.b_scale, lut_d, ids_d, y_d, K, N, n_groups_k, nr);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (packed) {
            // RDNA4_TRFEED layout: ml8_packed_get_rows_kernel's straight
            // [K/2,N] stride would read the wrong bytes against a
            // tile-shuffled B_nib. Not on any hot path (token_embd is Q8_0
            // in our model; this only guards a dense ML8_4 weight that
            // happens to also be GET_ROWS'd) -- unpack once into a temp
            // on-disk-layout buffer and reuse the raw-block gather kernel.
            uint8_t * tmp = nullptr;
            CUDA_CHECK(cudaMalloc((void **) &tmp, (size_t) N * (size_t) n_groups_k * sizeof(block_ml8_4)));
            ml8_4_unpack_for_layout(stream, (const uint8_t *) info.b_packed, (const float *) info.b_scale, tmp,
                N, K, n_groups_k, info.layout);
            ml8_get_rows_kernel<<<grid, dim3(threads > 0 ? threads : 32), 0, stream>>>(
                (const block_ml8_4 *) tmp, lut_d, ids_d, y_d, K, N, n_groups_k, nr);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaFree(tmp);
            return;
        }
    }
    ml8_get_rows_kernel<<<grid, dim3(threads > 0 ? threads : 32), 0, stream>>>(
        w_d, lut_d, ids_d, y_d, K, N, n_groups_k, nr);
}

// ─────────────────────────────────────────────────────────────────────
// No-LUT FP8-WMMA mul_mat for scaled-fp8 weights (GGML_TYPE_ML8_FP8).
//
// ML8_FP8 weights are a single self-contained tensor: per-32-element fp16
// scale + raw OCP e4m3fn bytes. Unlike ML8_4 there is NO centroid sidecar,
// so this op has just src[0]=w, src[1]=x. It routes through the SAME Triton
// kernel as ML8_4 but with WEIGHT_FORMAT=0: B is the raw e4m3 weight fragment
// fed straight into tl.dot, and the per-group fp32 scale is applied in the
// fp32 epilogue (accumulator += tl.dot(a, b) * a_scale * b_scale). The M=1
// GEMV fast-path is ml8-LUT-specific and NOT used here.
// MAD Task 11.
// ─────────────────────────────────────────────────────────────────────
void ggml_cuda_op_ml8_fp8_mul_mat(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("ml8 mul_mat inference requires ggml-hip built with -DGGML_HIP_AITER=ON");
#else
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];

    GGML_ASSERT(w != nullptr && x != nullptr);
    GGML_ASSERT(w->type   == GGML_TYPE_ML8_FP8);
    GGML_ASSERT(x->type   == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    // M folds in all batch dims (see the ML8_4 mul_mat above) so a 3D activation
    // [K, n_tokens, n_seqs] computes every sequence, not just the first.
    const int32_t M = (int32_t) (x->ne[1] * x->ne[2] * x->ne[3]);

    GGML_ASSERT(x->ne[0]   == K);
    GGML_ASSERT(dst->ne[0] == N);
    GGML_ASSERT((int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] == (int64_t) M);
    GGML_ASSERT(K % QK_ML8_FP8       == 0);
    if (N % MT_ML8_BLOCK_SIZE_N != 0) {
        fprintf(stderr, "[ml8-fp8] %s: N=%d is not a multiple of %d (K=%d M=%d)\n", w->name, (int) N, MT_ML8_BLOCK_SIZE_N, (int) K, (int) M);
        fflush(stderr);
    }
    GGML_ASSERT(N % MT_ML8_BLOCK_SIZE_N == 0);

    const int32_t group_size = QK_ML8_FP8;          // 32
    const int32_t n_groups_k = K / group_size;

    cudaStream_t stream = ctx.stream();

    // ── 1. Repack weights (cached after first call for this w).
    //   b_packed = raw e4m3 [K, N]; b_scale = fp32 [n_groups_k, N].
    const ml8_weight_repack_t * repack = ggml_cuda_ml8_fp8_get_or_repack(stream, w);
    GGML_ASSERT(repack != nullptr);
    // MAD-305 Phase 5: ML8_FP8 gained a second packed layout (RDNA4 trfeed,
    // now the default -- see ml8_fp8_gemm_current_layout()). mt_ml8_gemm below
    // is the Triton WEIGHT_FORMAT=0 kernel and only understands the original
    // straight [K,N] transpose. This is the WP_ML8_FP8_LEGACY=1 plain-MUL_MAT
    // path (llama-ml8-registry.cpp) kept for A/B comparison -- it must keep
    // working under the new default layout, so read through a cached,
    // built-once [K,N] "triton view" of the weight instead of the raw
    // (possibly RDNA4-shuffled) repack->b_packed. Straight-through (no copy,
    // no cache entry) when the weight actually IS TRITON-packed
    // (MT_ML8_FP8_GEMM=triton).
    const void * b_packed_triton = ml8_fp8_triton_view(stream, w->data, repack, K, N);

    // ── 2. Pad M to a multiple of the tuned tier's BLOCK_SIZE_M (same as ML8_4).
    const mt_ml8_tuned_cfg pad_cfg = ml8_pick_config(M, K, N);
    const int32_t M_pad = ((M + pad_cfg.bm - 1) / pad_cfg.bm) * pad_cfg.bm;

    ggml_cuda_pool_alloc<float> x_padded(ctx.pool());
    const float * x_src;
    if (M_pad == M) {
        x_src = (const float *) x->data;
    } else {
        x_padded.alloc((size_t) M_pad * (size_t) K);
        CUDA_CHECK(cudaMemsetAsync(x_padded.get(), 0,
            (size_t) M_pad * (size_t) K * sizeof(float), stream));
        CUDA_CHECK(cudaMemcpyAsync(x_padded.get(), x->data,
            (size_t) M * (size_t) K * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        x_src = x_padded.get();
    }

    // ── 3. Quantize fp32 → fp8 + per-row scale (identical to ML8_4 path).
    ggml_cuda_pool_alloc<uint8_t> a_fp8(ctx.pool(),    (size_t) M_pad * (size_t) K);
    ggml_cuda_pool_alloc<float>   a_scale(ctx.pool(), (size_t) M_pad);
    ggml_cuda_ml8_quantize_activations(
        stream, x_src, a_fp8.get(), a_scale.get(), M_pad, K, /*M_valid=*/M_pad);

    // ── 4. bf16 output (M_pad × N) and launch mt_ml8_gemm with WEIGHT_FORMAT=0.
    ggml_cuda_pool_alloc<nv_bfloat16> c_bf16(ctx.pool(), (size_t) M_pad * (size_t) N);

    mt_ml8_gemm_args_t args{};
    args.shape.N             = N;
    args.shape.K             = K;
    args.shape.group_size    = group_size;
    args.shape.n_centroids   = 16;   // ignored under WF=0, but kept in the cache key
    args.shape.weight_format = 0;    // scaled-fp8 baseline (no LUT)

    args.a_fp8             = a_fp8.get();
    args.b_packed          = (void *) b_packed_triton;   // raw e4m3 [K, N] (TRITON view)
    args.c                 = c_bf16.get();

    args.a_scale_fp32      = a_scale.get();
    args.b_scale_fp32      = repack->b_scale;
    // WF=0 contract: centroid_lut_ptr is never dereferenced (the LUT branch is
    // DCE'd), but the kernel param list still binds it — pass a non-null dummy
    // (reuse b_scale) so the launcher arg-slot is valid, and stride_lut_k = 0.
    args.centroid_lut_fp8  = repack->b_scale;

    args.M                 = M_pad;

    args.stride_am         = K;  args.stride_ak       = 1;
    // WF=0 B is [K, N] (NOT [K/2, N]): stride_bk = N over full K rows.
    args.stride_bk         = N;  args.stride_bn       = 1;
    args.stride_cm         = N;  args.stride_cn       = 1;
    args.stride_ascale_m   = 1;
    args.stride_bscale_k   = N;  args.stride_bscale_n = 1;
    args.stride_lut_k      = 0;

    const hipError_t gemm_rc = mt_ml8_gemm(stream, &args);
    if (gemm_rc != hipSuccess) {
        const mt_ml8_tuned_cfg cfg = ml8_pick_config(M_pad, K, N);
        fprintf(stderr, "[ml8-fp8] mt_ml8_gemm failed: %s (M=%d M_pad=%d K=%d N=%d w=%s cfg bm=%d bn=%d gsm=%d nw=%d)\n",
                hipGetErrorString(gemm_rc), (int) M, (int) M_pad, (int) K, (int) N, w->name,
                cfg.bm, cfg.bn, cfg.gsm, cfg.nw);
        fflush(stderr);
    }
    GGML_ASSERT(gemm_rc == hipSuccess && "mt_ml8_gemm (fp8 WF=0) dispatch failed");

    // ── 5. Convert first M rows of bf16 [M_pad, N] → fp32 [M, N] into dst.
    const to_fp32_cuda_t bf16_to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
    GGML_ASSERT(bf16_to_fp32 != nullptr);
    bf16_to_fp32(c_bf16.get(), (float *) dst->data,
                 (size_t) M * (size_t) N, stream);
#endif // GGML_HIP_AITER
}

// ─────────────────────────────────────────────────────────────────────
// GGML_OP_ML8_APPLY_ROTATION HIP dispatch.
// G.4.g: original naïve O(b²) dense matmul (46 ms/call, 92% of GPU time).
// G.6.f: rewritten as row-wise FWHT + small H_a^T multiply (~100x less
//   compute on the H_b leg). H_b is the Sylvester orthogonal Hadamard, so
//   X @ H_b == row-wise FWHT(X) normalized by 1/sqrt(b_dim) — exactly what
//   mt_turbo_fp8_fwht (turbo_fp8_hadamard.cuh) produces.
// MAD-266: h_a == NULL selects block_hadamard (Q = I_a ⊗ H_b) for the
//   tensor-parallel ML8_FP8 path — the FWHT leg is unchanged, the H_a^T
//   left-multiply (and its a_dim <= 16 register-array limit) is simply
//   skipped, so block count a_dim is unbounded (e.g. 4864/128 = 38).
// ─────────────────────────────────────────────────────────────────────

// One block per token, blockDim.x = b_dim. Each thread l computes the
// `a_dim` outputs in column l: Y[token][k][l] = sum_i H_a[i,k] * Z[token][i][l].
// a_dim is small (5 for gate/up, 9 for down) — fits in registers.
static __global__ void ml8_h_a_left_multiply_kernel(
    const float * __restrict__ z,     // [n_tokens, a_dim, b_dim] row-major (post-FWHT)
    const float * __restrict__ h_a,   // [a_dim, a_dim] row-major
    float       * __restrict__ y,     // [n_tokens, a_dim, b_dim] row-major
    int a_dim,
    int b_dim) {
    const int t = blockIdx.x;
    const int l = threadIdx.x;
    if (l >= b_dim) return;

    const size_t token_offset = (size_t) t * a_dim * b_dim;
    const float * zt = z + token_offset;
    float       * yt = y + token_offset;

    // Load z[t][i][l] for all i into registers. a_dim ≤ 16 in practice
    // (gate/up=5, down=9 for Qwen3.5-4B; bound is generous).
    float z_col[16];
    for (int i = 0; i < a_dim; i++) {
        z_col[i] = zt[i * b_dim + l];
    }

    // Y[t][k][l] = sum_i H_a[i, k] * Z[t][i][l]
    for (int k = 0; k < a_dim; k++) {
        float s = 0.0f;
        for (int i = 0; i < a_dim; i++) {
            s += h_a[i * a_dim + k] * z_col[i];
        }
        yt[k * b_dim + l] = s;
    }
}

void ggml_cuda_op_ml8_apply_rotation(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {

    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * h_a = dst->src[1];   // NULL => block_hadamard (Q = I_a ⊗ H_b)

    GGML_ASSERT(x   != nullptr);
    GGML_ASSERT(x->type   == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t * pp    = (const int32_t *) dst->op_params;
    const int32_t   a_dim = pp[0];
    const int32_t   b_dim = pp[1];
    const int32_t   d_dim = a_dim * b_dim;

    GGML_ASSERT(a_dim > 0 && "a_dim must be positive");
    GGML_ASSERT(b_dim > 0 && (b_dim & (b_dim - 1)) == 0 && "b_dim must be power of 2");
    GGML_ASSERT(b_dim >= 16 && b_dim <= 1024 && "b_dim must be supported by FWHT kernel (16..1024)");
    GGML_ASSERT(x->ne[0]   == d_dim);
    GGML_ASSERT(dst->ne[0] == d_dim && dst->ne[1] == x->ne[1]);

    if (h_a != nullptr) {
        GGML_ASSERT(h_a->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(h_a));
        // a_dim <= 16 only for the H_a leg: ml8_h_a_left_multiply_kernel keeps
        // a per-thread z_col[16] register array. block_hadamard skips that
        // kernel entirely, so it has no such bound (a_dim = in_features/b_dim,
        // e.g. 38 or 98 in practice).
        GGML_ASSERT(a_dim <= 16 && "a_dim must fit in z_col register array (kronecker path)");
        GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
    }

    cudaStream_t stream = ctx.stream();
    // MAD-244: rotation is per-row; the "n_tokens" the kernel needs is the
    // total number of rows = product of all dims except ne[0]. For dense
    // input [d_dim, n_tokens] this equals ne[1]; for MoE input
    // [d_dim, n_used, n_tokens] it equals ne[1] * ne[2]. Without this
    // generalization the kernel only rotates the first ne[1] rows and leaves
    // the rest unrotated — silently corrupting MoE inference.
    const int n_tokens = (int) (x->ne[1] * x->ne[2] * x->ne[3]);
    const size_t total_elems = (size_t) n_tokens * (size_t) d_dim;

    // G.6.g.C: dump rotation input (pre-rotation activations) on first call.
    const int  rot_dump_i    = ml8_dump_enabled() ? g_ml8_dump_rot_n.load() : ml8_dump_limit();
    const bool rot_dump_this = rot_dump_i < ml8_dump_limit();
    char rot_dump_path[128];
    if (rot_dump_this) {
        const int64_t shape[2] = { (int64_t) d_dim, (int64_t) n_tokens };
        std::snprintf(rot_dump_path, sizeof(rot_dump_path), "/tmp/ml8_hip_rot%d_x_in.bin", rot_dump_i);
        ml8_dump_fp32(rot_dump_path, (const float *) x->data, total_elems, stream, 2, shape);
        ml8_dump_index("rot", rot_dump_i, dst->name, nullptr, d_dim, 0, n_tokens, a_dim, b_dim, h_a != nullptr);
    }

    // (rotation kernel runs below; output dump happens after the kernel returns)

    if (h_a == nullptr) {
        // block_hadamard: Q = I_a ⊗ H_b, no H_a leg. FWHT runs directly on a
        // copy of X in dst — no separate Z scratch buffer or left-multiply
        // kernel needed.
        CUDA_CHECK(cudaMemcpyAsync(dst->data, x->data,
            total_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(mt_turbo_fp8_fwht(stream, (float *) dst->data,
            n_tokens * a_dim, b_dim, b_dim));
    } else {
        // Step 1: copy X into a scratch Z buffer (FWHT is in-place).
        ggml_cuda_pool_alloc<float> z_buf(ctx.pool(), total_elems);
        CUDA_CHECK(cudaMemcpyAsync(z_buf.get(), x->data,
            total_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));

        // Step 2: row-wise FWHT on Z. Each (token, i) slice of length b_dim
        // becomes (X @ H_b)[token][i] (orthogonal Hadamard, normalized).
        CUDA_CHECK(mt_turbo_fp8_fwht(stream, z_buf.get(),
            n_tokens * a_dim, b_dim, b_dim));

        // Step 3: small left-multiply Y = H_a^T @ Z per token.
        const dim3 grid((unsigned) n_tokens, 1, 1);
        const dim3 block((unsigned) b_dim,   1, 1);
        ml8_h_a_left_multiply_kernel<<<grid, block, 0, stream>>>(
            z_buf.get(),
            (const float *) h_a->data,
            (float *) dst->data,
            a_dim,
            b_dim);
    }

    // G.6.g.C: dump rotation output (post-FWHT + H_a^T) on first call.
    if (rot_dump_this) {
        const int64_t shape[2] = { (int64_t) d_dim, (int64_t) n_tokens };
        std::snprintf(rot_dump_path, sizeof(rot_dump_path), "/tmp/ml8_hip_rot%d_x_rotated.bin", rot_dump_i);
        ml8_dump_fp32(rot_dump_path, (const float *) dst->data, total_elems, stream, 2, shape);
        g_ml8_dump_rot_n.fetch_add(1);
    }
}

// ═════════════════════════════════════════════════════════════════════════
// FP8_B128 phase 2 — GGML_OP_FP8_QUANT_ROT (design 4(c)).
// ═════════════════════════════════════════════════════════════════════════

// Bit-exact port of quantize_row_f8_e4m3_ref (ggml-turbo-quant.c) — the CPU
// oracle test-backend-ops compares FP8_QUANT_ROT against byte-for-byte
// (kind=0 tolerance is ~1e-7 on the raw I8 output). Same rollover rule as
// ml8_fp32_to_e4m3 (`e_out > 15`; the CPU codec was fixed to match).
static __device__ __forceinline__ uint8_t fp8_quant_rot_f32_to_e4m3(float xv) {
    uint32_t bits;
    memcpy(&bits, &xv, 4);
    const uint32_t sign  = (bits >> 31) & 1u;
    const uint32_t exp_b = (bits >> 23) & 0xFFu;
    const uint32_t mant  = bits & 0x7FFFFFu;

    // NaN or Inf input → e4m3 NaN (S.1111.111).
    if (exp_b == 0xFFu) {
        return (uint8_t)((sign << 7) | 0x7Fu);
    }
    // Zero (and fp32 subnormals, which underflow to e4m3 zero).
    if (exp_b == 0) {
        return (uint8_t)(sign << 7);
    }

    const int32_t e_un = (int32_t) exp_b - 127;

    // Saturate to ±448 = e=15, m=6.
    if (e_un >= 9 || (e_un == 8 && mant >= 0x600000u)) {
        return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
    }

    if (e_un >= -6) {
        const uint32_t e_e4m3 = (uint32_t)(e_un + 7);
        const uint32_t guard  = (mant >> 19) & 1u;
        const uint32_t sticky = (mant & ((1u << 19) - 1)) != 0 ? 1u : 0u;
        const uint32_t lsb    = (mant >> 20) & 1u;
        uint32_t       m_e4m3 = (mant >> 20) & 0x7u;
        if (guard && (sticky || lsb)) m_e4m3 += 1;
        uint32_t e_out = e_e4m3;
        if (m_e4m3 == 8) {
            m_e4m3 = 0;
            e_out += 1;
            // Same rollover rule as the CPU reference (see comment
            // above) -- deliberately NOT the `> 15` fix ml8_fp32_to_e4m3 uses.
            if (e_out > 15) {
                return (uint8_t)((sign << 7) | (0xFu << 3) | 0x6u);
            }
        }
        if (e_out == 15 && m_e4m3 == 7) m_e4m3 = 6;
        return (uint8_t)((sign << 7) | (e_out << 3) | m_e4m3);
    }

    // Subnormal e4m3: |x| < 2^-6. m = round(|x| * 2^9) ∈ {0..7}.
    const int32_t shift = 23 - (e_un + 9);
    if (shift > 31) {
        return (uint8_t)(sign << 7);
    }
    const uint32_t implicit = (1u << 23) | mant;
    const uint32_t guard    = (implicit >> (shift - 1)) & 1u;
    const uint32_t sticky   = (implicit & ((1u << (shift - 1)) - 1)) != 0 ? 1u : 0u;
    uint32_t       m_e4m3   = implicit >> shift;
    const uint32_t lsb      = m_e4m3 & 1u;
    if (guard && (sticky || lsb)) m_e4m3 += 1;
    if (m_e4m3 >= 8) {
        return (uint8_t)((sign << 7) | (1u << 3));
    }
    return (uint8_t)((sign << 7) | m_e4m3);
}

// Per-128-group e4m3 quantize into the packed I8 row layout (design section
// 3(a)): row m's output bytes [0,K) are the e4m3 qs, [K, K+K/32) are the
// n_groups fp32 group scales. One block per (row, group), 128 threads (one
// per element in the group) — bit-identical math to
// ggml_compute_forward_fp8_quant_rot's per-group loop: same amax reduction
// (max is associative/exact regardless of reduction order), scale computed
// as a REAL division `amax / 448.0f` (not a multiply by a precomputed
// reciprocal — those are not bit-identical in fp32) then clamped to 1e-12,
// inv_scale = 1/scale computed once and applied by multiplication (mirroring
// the CPU reference's `scaled[i] = grp[i] * inv_scale` exactly, rather than
// dividing by scale per element), and fp8_quant_rot_f32_to_e4m3 (NOT the
// shared ml8_fp32_to_e4m3 — see its comment) for the final rounding step.
// G = scale group width (op_params[3]: 32 or 128); one block of G threads per (row, group).
template <int G>
static __global__ void fp8_quant_pack_kernel(
    const float * __restrict__ x,   // [n_rows, K] row-major, post-rotation
    int8_t      * __restrict__ y,   // [n_rows, K + 4*n_groups]
    int K, int n_groups) {

    const int row = blockIdx.x;
    const int g   = blockIdx.y;
    const int tid = threadIdx.x;    // 0..G-1

    const int row_out = K + n_groups * (int) sizeof(float);
    const float * grp = x + (size_t) row * (size_t) K + (size_t) g * G;

    __shared__ float s_red[G];
    const float v = grp[tid];
    s_red[tid] = fabsf(v);
    __syncthreads();
    #pragma unroll
    for (int off = G / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }
    // amax / 448.0f: real division, matching ops.cpp's `amax / 448.0f`
    // exactly (a multiply by a precomputed 1/448 constant rounds
    // differently in the last bit for some amax values).
    const float scale     = fmaxf(s_red[0] / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;

    uint8_t * qs     = (uint8_t *) (y + (size_t) row * (size_t) row_out);
    float   * scales = (float *) (qs + K);
    if (tid == 0) {
        scales[g] = scale;
    }
    qs[g * G + tid] = fp8_quant_rot_f32_to_e4m3(v * inv_scale);
}

// G=32 fast path for fp8_quant_pack_kernel<32> (kind NONE, the prefill activation quant).
// Same bytes as the template: identical amax (fmaxf over |x|, order-independent, same NaN
// behaviour), identical scale expression (amax / 448.0f real division, eps clamp), identical
// inv_scale multiply and fp8_quant_rot_f32_to_e4m3 rounding, identical output layout
// (row: K e4m3 bytes, then K/32 f32 scales).
// Why the template was slow: one 32-thread block per (row, 32-group) -- 327k one-wave blocks
// at M=4096,K=2560 -- each doing a scalar 4-byte load, a 5-level __syncthreads LDS tree and a
// single-byte store per thread. The cost was block dispatch and barrier latency, not bandwidth.
// Here a warp owns 4 consecutive groups (128 contiguous floats): each lane loads one float4,
// the group amax is an 8-lane shuffle butterfly (xor 4,2,1; no LDS, no barrier), and each lane
// writes one packed uint32 (4 e4m3 bytes), so a warp stores 128 contiguous bytes. Block = 8
// warps = 32 groups of one row. Requires K % 32 == 0 (asserted by the caller).
// The radiance requant (ml8fp8_rad_requant_act_kernel, r4d-fp8a8/ml8fp8_radiance.hip) folded into the
// pack below. Both helpers are copies of its expressions: the e4m3 decode of r4d_fp8::e4m3 (r4d_fp8_wmma.h)
// and its f32_to_e4m3 (clamp to +-448, then the hardware cvt_pk_fp8 RNE). Do not change one without the other.
static __device__ __forceinline__ float rad_e4m3_decode(uint32_t b) {
#if __has_builtin(__builtin_amdgcn_cvt_f32_fp8)
    return __builtin_amdgcn_cvt_f32_fp8(b, 0);
#else
    const uint32_t sign = (b & 0x80u) << 24;
    const uint32_t ex   = (b >> 3) & 0x0Fu;
    const uint32_t mn   = b & 0x07u;
    const float nrm = __uint_as_float(((ex + 120u) << 23) | (mn << 20));
    const float sub = (float)mn * (1.0f / 512.0f);
    return __uint_as_float(__float_as_uint(ex ? nrm : sub) | sign);
#endif
}
static __device__ __forceinline__ uint8_t rad_f32_to_e4m3(float v) {
#if defined(CDNA3) || defined(CDNA4) || defined(RDNA4)  // gfx942 / gfx950 / gfx12: fp8-conversion-insts
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t) (__builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0, false) & 0xFF);
#else
    NO_DEVICE_CODE;
    return 0;
#endif
}

// rq != nullptr (WP_RAD_FUSED_LINEAR=2, M <= 64, kind NONE): the same launch also writes the radiance
// plane of its own output: rq [n_rows][Kp] e4m3 and rs [n_rows][Kp/128] f32, Kp = round128(K). A warp
// owns K block kb = blockIdx.y*8 + warp (its four groups), so the block scale is a warp max over the
// four group scales. The launch must then cover ceil((Kp/128)/8) y blocks; warps past Kp/128 return.
static __global__ void __launch_bounds__(256)
fp8_quant_pack32_kernel(
    const float * __restrict__ x,   // [n_rows, K] row-major, post-rotation
    int8_t      * __restrict__ y,   // [n_rows, K + 4*n_groups]
    int K, int n_groups,
    uint8_t * __restrict__ rq, float * __restrict__ rs, int Kp) { XGATE_SCOPE_NOINV();  // GGML_HIP_XGATE

    const int row     = blockIdx.x;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int sub     = lane >> 3;                 // group within this warp's 4
    const int q       = lane & 7;                  // float4 within the 32-float group
    const int g       = blockIdx.y * 32 + warp * 4 + sub;
    const bool valid  = g < n_groups;
    const bool rad    = rq != nullptr;
    const int kb      = blockIdx.y * 8 + warp;     // the warp's 128-K block (rad only)

    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (valid) {
        const float4 * grp4 = reinterpret_cast<const float4 *>(x + (size_t) row * (size_t) K + (size_t) g * 32);
        v = grp4[q];
    }
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    // The 8 lanes of one group are lane/8 == sub, i.e. xor-offsets 4,2,1 stay inside the group.
    a = fmaxf(a, __shfl_xor(a, 4));
    a = fmaxf(a, __shfl_xor(a, 2));
    a = fmaxf(a, __shfl_xor(a, 1));
    // Same as fp8_quant_pack_kernel: real division by 448, eps clamp, reciprocal multiply.
    const float scale     = fmaxf(a / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (rad && kb >= Kp / 128) {
        return;   // warp-uniform: no barrier or shuffle follows
    }

    uint32_t packed = 0;
    if (valid) {
        const int row_out = K + n_groups * (int) sizeof(float);
        uint8_t * row_base = (uint8_t *) (y + (size_t) row * (size_t) row_out);
        // qs byte offset of (g, q) is g*32 + 4q: a 4-byte aligned uint32 (row_out is a multiple of 4).
        packed =
              (uint32_t) fp8_quant_rot_f32_to_e4m3(v.x * inv_scale)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.y * inv_scale) << 8)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.z * inv_scale) << 16)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.w * inv_scale) << 24);
        reinterpret_cast<uint32_t *>(row_base)[g * 8 + q] = packed;
        if (q == 0) {
            reinterpret_cast<float *>(row_base + K)[g] = scale;
        }
    }
    if (!rad) {
        return;
    }

    // Radiance requant, ml8fp8_rad_requant_act_kernel's arithmetic in the same order: the block scale is
    // max(0, the four group scales), with a padding group contributing 0 (gs = 0), so the max is a warp
    // max over the four subs (xor 8 and 16 after this lane's own value). inv = 1/mx; a lane's four codes
    // are its four k of group `sub` (k = kb*128 + 4*lane .. +3), e4m3(decode(c) * scale * inv). The
    // dword layout matches the requant's: qrow[kb*32 + lane].
    const float gs = valid ? scale : 0.0f;
    float mx = fmaxf(0.0f, gs);
    mx = fmaxf(mx, __shfl_xor(mx, 8));
    mx = fmaxf(mx, __shfl_xor(mx, 16));
    const float inv = mx > 0.0f ? 1.0f / mx : 0.0f;
    uint32_t rp = 0;
    if (valid) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float vv = rad_e4m3_decode((packed >> (8 * j)) & 0xFFu) * scale;
            rp |= (uint32_t) rad_f32_to_e4m3(vv * inv) << (8 * j);
        }
    }
    reinterpret_cast<uint32_t *>(rq + (size_t) row * (size_t) Kp)[kb * 32 + lane] = rp;
    if (lane == 0) {
        rs[(size_t) row * (size_t) (Kp / 128) + kb] = mx > 0.0f ? mx : 1.0f;
    }
}

// Declared again here (ml8fp8_radiance.h is included further down): the producer for the radiance plane.
extern "C" bool ml8fp8_radiance_act_plane_begin(const void * key, int M, int K, cudaStream_t stream,
                                                uint8_t ** a_fp8, float ** a_scl);

// The G=32 pack launch of GGML_OP_FP8_QUANT_ROT (kind NONE also writes the radiance plane of its output
// when the adapter takes it: WP_RAD_FUSED_LINEAR=2, M <= 64; see ml8fp8_radiance_act_plane_begin). A
// declined plane is the plain launch. Shared by the op and ml8_qrot_pack32_bench.
static void ml8_qrot_pack32_launch(const float * x, int8_t * y, int n_rows, int K, int n_groups, int kind,
                                   cudaStream_t stream) {
    uint8_t * rq = nullptr;
    float *   rs = nullptr;
    int       Kp = 0;
    unsigned  grid_y = (unsigned) ((n_groups + 31) / 32);
    if (kind == GGML_FP8_QUANT_ROT_KIND_NONE &&
#if defined(GGML_HIP_R4D_FP8A8)
        ml8fp8_radiance_act_plane_begin((const void *) y, n_rows, K, stream, &rq, &rs)) {
#else
        false) {
#endif
        Kp = ((K + 127) / 128) * 128;
        grid_y = (unsigned) ((Kp / 128 + 7) / 8);
    } else {
        rq = nullptr;
        rs = nullptr;
    }
    const dim3 grid32((unsigned) n_rows, grid_y, 1);
    fp8_quant_pack32_kernel<<<grid32, 256, 0, stream>>>(x, y, K, n_groups, rq, rs, Kp);
    CUDA_CHECK(cudaGetLastError());
}

// Test entry for the fuse harness (ggml/src/ggml-cuda/r4d-fp8a8 bench): the op's G=32 kind-NONE launch on
// x [M][K] f32 -> y [M][K + K/8] (qrot bytes), with the plane registered for y when the gate is 2.
extern "C" void ml8_qrot_pack32_bench(const float * x, int8_t * y, int M, int K, cudaStream_t stream) {
    ml8_qrot_pack32_launch(x, y, M, K, K / 32, GGML_FP8_QUANT_ROT_KIND_NONE, stream);
}

// G=32 fused decode path for GGML_OP_FP8_QUANT_ROT (kind KRONECKER / BLOCK_HADAMARD, n_rows <= 64).
// One block of 256 threads per row; the K-float row lives in dynamic LDS. It replaces the chain
// memcpy(z) -> mt_turbo_fp8_fwht -> [ml8_h_a_left_multiply_kernel] -> fp8_quant_pack32_kernel
// (3-4 launches per call) with one launch, and reproduces its arithmetic in the same order:
//  * FWHT: per b-length segment, strides 1,2,..,B/2 ascending; each butterfly writes
//    lower' = lower + upper and upper' = lower - upper (the reference's `a + b` / `b - a` with
//    b = the lower partner), then `v * rsqrtf((float) B)` -- rsqrtf of a template constant, the
//    same constant-folding situation as mt_turbo_fp8_fwht_kernel<D>.
//  * H_a^T (KRONECKER only): identical loop nest and `s += h_a[i*a+k] * z_col[i]` expression as
//    ml8_h_a_left_multiply_kernel, per column l (= b index). Column l is owned by one thread, so the
//    in-place write-back is race-free (all reads of the column precede its writes).
//  * quant: 8 lanes per 32-float group, float4-per-lane amax then xor 4/2/1 shuffles (as
//    fp8_quant_pack32_kernel), the same scale / inv_scale expressions, fp8_quant_rot_f32_to_e4m3,
//    and the same row layout [K e4m3 bytes][K/32 f32 scales].
// Input is the contiguous f32 x (the chain's memcpy assumes the same contiguity; the dispatcher asserts it).
// Optional per-row PROLOGUE, applied while the row is loaded into LDS (before the FWHT):
//  NORM      : rms_norm(x, eps) * w              (RMS_NORM -> MUL(w), f32 x)
//  ADD_NORM  : s = x + x2 (written to sum_out), rms_norm(s, eps) * w   (ADD -> RMS_NORM -> MUL(w))
//  GLU       : silu(x) * g, x / g with their own row strides            (SWIGLU split)
// The PLAIN kind is the original kernel, unchanged. Reduction for the rms sum: per-thread partials
// in ascending index order, warp_reduce_sum<32>, then the 8 wave partials summed in order (the
// G=0 fused V4 kernel uses the same shape of reduction with its own thread mapping, so the two are
// not bit-identical in general; the difference is fp32 last-bit rounding of the sum of squares).
constexpr int ML8_QROT_G32_PRO_PLAIN    = 0;
constexpr int ML8_QROT_G32_PRO_NORM     = 1;
constexpr int ML8_QROT_G32_PRO_ADD_NORM = 2;
constexpr int ML8_QROT_G32_PRO_GLU      = 3;
// MT_ML8_QROT_PROLOGUE_EXT producers (see ggml_cuda_op_fp8_quant_rot_fused_ext):
//  SILU        : silu(x)                                   (UNARY SILU -> quant)
//  MUL         : x * g                                     (MUL -> quant, attention gate / any f32 product)
//  MUL_SIGMOID : x * sigmoid(g)                            (SIGMOID -> MUL -> quant)
constexpr int ML8_QROT_G32_PRO_SILU        = 4;
constexpr int ML8_QROT_G32_PRO_MUL         = 5;
constexpr int ML8_QROT_G32_PRO_MUL_SIGMOID = 6;

struct ml8_qrot_g32_pro {
    const float * x2      = nullptr;  // ADD_NORM: second addend, [n_rows, K] contiguous
    float       * sum_out = nullptr;  // ADD_NORM: a + b, [n_rows, K] (the ADD's dst)
    const float * g       = nullptr;  // GLU / MUL / MUL_SIGMOID: second operand
    int64_t       g_rs    = 0;        // GLU / MUL / MUL_SIGMOID: g row stride (elements)
    const float * norm_w  = nullptr;  // NORM / ADD_NORM: [K]
    float         eps     = 0.0f;     // NORM / ADD_NORM
};

template <int B, int PRO>
static __global__ void __launch_bounds__(256)
fp8_quant_rot_g32_rows_kernel(
    const float * __restrict__ x,     // [n_rows, x_rs] row-major (x_rs = K except strided GLU operands)
    const float * __restrict__ h_a,   // [a, a] row-major; read only when kron
    int8_t      * __restrict__ y,     // [n_rows, K + 4*n_groups]
    int a_dim, int K, int n_groups, int kron, int64_t x_rs, ml8_qrot_g32_pro pro) {

    extern __shared__ float s_row[];  // K floats
    __shared__ float s_red[8];        // one partial per wave (256 threads)
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * xr = x + (size_t) row * (size_t) x_rs;
    if constexpr (PRO == ML8_QROT_G32_PRO_GLU) {
        const float * gr = pro.g + (size_t) row * (size_t) pro.g_rs;
        for (int i = tid; i < K; i += 256) {
            s_row[i] = ggml_cuda_op_silu_single(xr[i]) * gr[i];
        }
    } else if constexpr (PRO == ML8_QROT_G32_PRO_ADD_NORM) {
        const float * x2r = pro.x2 + (size_t) row * (size_t) K;
        float       * sr  = pro.sum_out + (size_t) row * (size_t) K;
        for (int i = tid; i < K; i += 256) {
            const float s = xr[i] + x2r[i];
            sr[i] = s;
            s_row[i] = s;
        }
    } else if constexpr (PRO == ML8_QROT_G32_PRO_SILU) {
        for (int i = tid; i < K; i += 256) {
            s_row[i] = ggml_cuda_op_silu_single(xr[i]);
        }
    } else if constexpr (PRO == ML8_QROT_G32_PRO_MUL) {
        const float * gr = pro.g + (size_t) row * (size_t) pro.g_rs;
        for (int i = tid; i < K; i += 256) {
            s_row[i] = xr[i] * gr[i];
        }
    } else if constexpr (PRO == ML8_QROT_G32_PRO_MUL_SIGMOID) {
        const float * gr = pro.g + (size_t) row * (size_t) pro.g_rs;
        for (int i = tid; i < K; i += 256) {
            // same expression as unary.cu op_sigmoid, so the product matches the separate SIGMOID then MUL
            s_row[i] = xr[i] * (1.0f / (1.0f + expf(-gr[i])));
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            s_row[i] = xr[i];
        }
    }
    __syncthreads();

    if constexpr (PRO == ML8_QROT_G32_PRO_NORM || PRO == ML8_QROT_G32_PRO_ADD_NORM) {
        float ss = 0.0f;
        for (int i = tid; i < K; i += 256) {
            const float t = s_row[i];
            ss += t * t;
        }
        ss = warp_reduce_sum<32>(ss);
        if ((tid & 31) == 0) {
            s_red[tid >> 5] = ss;
        }
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            tot += s_red[w];
        }
        const float rms = rsqrtf(tot / (float) K + pro.eps);
        for (int i = tid; i < K; i += 256) {
            s_row[i] = s_row[i] * rms * pro.norm_w[i];
        }
        __syncthreads();
    }

    // FWHT over each B-length segment (segments are B-aligned, so the global pair indexing below
    // never crosses a segment boundary). Pair p of stride s: lo = (p/s)*2s + p%s, up = lo + s.
    for (int stride = 1; stride < B; stride <<= 1) {
        for (int p = tid; p < (K >> 1); p += 256) {
            const int lo  = ((p & ~(stride - 1)) << 1) | (p & (stride - 1));
            const int up  = lo + stride;
            const float vlo = s_row[lo];
            const float vup = s_row[up];
            s_row[lo] = vlo + vup;
            s_row[up] = vlo - vup;
        }
        __syncthreads();
    }
    const float scale_fwht = rsqrtf((float) B);
    for (int i = tid; i < K; i += 256) {
        s_row[i] = s_row[i] * scale_fwht;
    }
    __syncthreads();

    // H_a^T left-multiply, column-by-column (see ml8_h_a_left_multiply_kernel): Y[k][l] = sum_i H_a[i,k] * Z[i][l].
    if (kron) {
        for (int l = tid; l < B; l += 256) {
            float z_col[16];
            for (int i = 0; i < a_dim; i++) {
                z_col[i] = s_row[i * B + l];
            }
            for (int k = 0; k < a_dim; k++) {
                float s = 0.0f;
                for (int i = 0; i < a_dim; i++) {
                    s += h_a[i * a_dim + k] * z_col[i];
                }
                s_row[k * B + l] = s;
            }
        }
        __syncthreads();
    }

    // Per-32-group quantize, 8 threads per group (one float4 each), 32 groups per pass.
    const int sub = tid >> 3;   // group within this pass
    const int q   = tid & 7;    // float4 within the 32-float group
    const int row_out = K + n_groups * (int) sizeof(float);
    uint8_t * row_base = (uint8_t *) (y + (size_t) row * (size_t) row_out);
    float   * scales   = (float *) (row_base + K);
    for (int g0 = 0; g0 < n_groups; g0 += 32) {
        const int  g     = g0 + sub;
        const bool valid = g < n_groups;
        float v[4] = { 0.f, 0.f, 0.f, 0.f };
        if (valid) {
            #pragma unroll
            for (int j = 0; j < 4; j++) {
                v[j] = s_row[g * 32 + q * 4 + j];
            }
        }
        float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        a = fmaxf(a, __shfl_xor(a, 4));
        a = fmaxf(a, __shfl_xor(a, 2));
        a = fmaxf(a, __shfl_xor(a, 1));
        const float scale     = fmaxf(a / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
        const float inv_scale = 1.0f / scale;
        if (!valid) {
            continue;
        }
        const uint32_t packed =
              (uint32_t) fp8_quant_rot_f32_to_e4m3(v[0] * inv_scale)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v[1] * inv_scale) << 8)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v[2] * inv_scale) << 16)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v[3] * inv_scale) << 24);
        reinterpret_cast<uint32_t *>(row_base)[g * 8 + q] = packed;
        if (q == 0) {
            scales[g] = scale;
        }
    }
}

template <int B, int PRO>
static void ml8_qrot_g32_rows_launch(
        cudaStream_t stream, const float * x, int64_t x_rs, const float * h_a, int8_t * y,
        int a_dim, int K, int n_rows, int kron, const ml8_qrot_g32_pro & pro) {
    const size_t lds_bytes = (size_t) K * sizeof(float);
    fp8_quant_rot_g32_rows_kernel<B, PRO><<<dim3((unsigned) n_rows, 1, 1), dim3(256, 1, 1), lds_bytes, stream>>>(
        x, h_a, y, a_dim, K, K / 32, kron, x_rs, pro);
}

// b_dim dispatch for the G=32 row kernel (the plain path and the fused prologue paths share it).
template <int PRO>
static void ml8_qrot_g32_rows_run(
        cudaStream_t stream, int b_dim, const float * x, int64_t x_rs, const float * h_a, int8_t * y,
        int a_dim, int K, int n_rows, int kron, const ml8_qrot_g32_pro & pro) {
    switch (b_dim) {
        case 16:   ml8_qrot_g32_rows_launch<16,   PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        case 32:   ml8_qrot_g32_rows_launch<32,   PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        case 64:   ml8_qrot_g32_rows_launch<64,   PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        case 128:  ml8_qrot_g32_rows_launch<128,  PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        case 256:  ml8_qrot_g32_rows_launch<256,  PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        case 512:  ml8_qrot_g32_rows_launch<512,  PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        case 1024: ml8_qrot_g32_rows_launch<1024, PRO>(stream, x, x_rs, h_a, y, a_dim, K, n_rows, kron, pro); break;
        default:   GGML_ABORT("fp8_quant_rot g32 fused: unsupported b_dim");
    }
}

// MT_ML8_QROT_G32_FUSED (default ON; "0" restores the chain). ggml_cuda_ml8_qrot_g32_fused_set()
// overrides the env for in-process A/B tests (test-ml8-qrot-g32-exact): 0 = chain, 1 = fused, -1 = env.
static int g_ml8_qrot_g32_fused_override = -1;

void ggml_cuda_ml8_qrot_g32_fused_set(int enable) {
    g_ml8_qrot_g32_fused_override = enable < 0 ? -1 : (enable != 0 ? 1 : 0);
}

static bool ml8_qrot_g32_fused_enabled() {
    if (g_ml8_qrot_g32_fused_override >= 0) {
        return g_ml8_qrot_g32_fused_override != 0;
    }
    static const bool env_on = [] {
        const char * e = std::getenv("MT_ML8_QROT_G32_FUSED");
        return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
    }();
    return env_on;
}

// MT_ML8_QROT_G32_PROLOGUE (default ON; "0" makes the RMS_NORM / ADD / GLU fusions decline G=32 again).
// Requires MT_ML8_QROT_G32_FUSED as well (the prologue is a variant of that single-launch kernel).
static bool ml8_qrot_g32_prologue_enabled() {
    static const bool env_on = [] {
        const char * e = std::getenv("MT_ML8_QROT_G32_PROLOGUE");
        return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
    }();
    return env_on;
}

// MT_ML8_QROT_PROLOGUE_EXT (default OFF; "1" enables): SILU / MUL / SIGMOID->MUL producers folded into the G=32
// quant prologue (ggml_cuda_op_fp8_quant_rot_fused_ext). ggml_cuda_ml8_qrot_prologue_ext_set() overrides the env
// for in-process A/B tests (test-ml8-qrot-g32-exact): 0 = off, 1 = on, -1 = env.
static int g_ml8_qrot_prologue_ext_override = -1;
// launches that absorbed a producer (test observability: the byte-exact harness checks this moved)
static std::atomic<int64_t> g_ml8_qrot_prologue_ext_count{0};

void ggml_cuda_ml8_qrot_prologue_ext_set(int enable) {
    g_ml8_qrot_prologue_ext_override = enable < 0 ? -1 : (enable != 0 ? 1 : 0);
}

int64_t ggml_cuda_ml8_qrot_prologue_ext_count() {
    return g_ml8_qrot_prologue_ext_count.load();
}

bool ggml_cuda_ml8_qrot_prologue_ext_enabled() {
    if (g_ml8_qrot_prologue_ext_override >= 0) {
        return g_ml8_qrot_prologue_ext_override != 0;
    }
    static const bool env_on = [] {
        const char * e = std::getenv("MT_ML8_QROT_PROLOGUE_EXT");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    return env_on;
}

static bool ml8_qrot_g32_overlaps(const ggml_tensor * p, const ggml_tensor * q) {
    const char * p0 = (const char *) p->data;
    const char * q0 = (const char *) q->data;
    return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
}

// Shape gate for the G=32 single-launch path with a prologue (fused RMS_NORM / ADD_NORM / GLU entry points).
// Mirrors the plain G=32 branch in ggml_cuda_op_fp8_quant_rot (decode-sized, K in LDS) and additionally
// declines anything the plain path would assert on instead of falling back. dst layout: [K + 4*K/32] per row.
static bool ml8_qrot_g32_prologue_applicable(const ggml_tensor * dst, int64_t K, int64_t n_rows) {
    if (!ml8_qrot_g32_fused_enabled() || !ml8_qrot_g32_prologue_enabled()) {
        return false;
    }
    const int32_t * pp    = (const int32_t *) dst->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G_raw = pp[3];
    if (G_raw != 32 || kind == GGML_FP8_QUANT_ROT_KIND_NONE || n_rows > 64 || K > 16384 || K % 32 != 0) {
        return false;
    }
    if (b_dim < 16 || b_dim > 1024 || (b_dim & (b_dim - 1)) != 0 || (int64_t) a_dim * b_dim != K ||
        dst->ne[0] != K + (K / 32) * (int64_t) sizeof(float)) {
        return false;
    }
    const ggml_tensor * h_a = dst->src[1];
    if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER) {
        return a_dim <= 16 && h_a != nullptr && h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a) &&
               h_a->ne[0] == a_dim && h_a->ne[1] == a_dim;
    }
    return h_a == nullptr;   // BLOCK_HADAMARD
}

// MAD-305 Phase 5 (round 3) — GGML_OP_FP8_QUANT_ROT "per-row" mode (G=0, no
// longer an alias of 128; this is the HIP side of the contract the CPU op
// already landed). Unlike fp8_quant_pack_kernel's per-(row,group) grid (whose
// output row stride K+4*n_groups interleaves each row's own scale right
// after its own qs), this mode's output is a GLOBAL split, NOT interleaved:
// `y`'s bytes [0, n_rows*K) are every row's e4m3 A bytes back-to-back (row m
// at byte m*K), then bytes [n_rows*K, n_rows*K + 4*n_rows) are fp32
// a_scale[m] at byte 4*m -- exactly what ggml_cuda_op_fp8_mul_mat's per-row
// dispatch branch above reads.
//
// One block of THREADS=256 threads per row, float4-vectorized: K%32==0
// guarantees K%4==0 so every row start is 16-byte aligned (row byte offset
// row*K*4 is always a multiple of 16), letting both the absmax pass and the
// quantize pass load 4 fp32 at a time instead of one (rocprof showed the
// scalar version at 0.22 ms/call for M=2048 K=5120 -- ~4x a memory-bound
// op's expected time). The quantize pass ALSO packs 4 e4m3 bytes into one
// uint32_t store instead of 4 separate byte stores. Same amax-then-quantize
// math as fp8_quant_pack_kernel (real division by 448, eps-clamp, inv_scale
// multiply, fp8_quant_rot_f32_to_e4m3 rounding, associative max) so it stays
// byte-exact vs the CPU reference -- float4 changes ONLY the memory access
// granularity, not the per-element arithmetic or its ordering-independent
// reduction.
template <int THREADS>
static __global__ void fp8_quant_pack_row_kernel(
    const float * __restrict__ x,   // [n_rows, K] row-major, post-rotation
    int8_t      * __restrict__ y,   // [0,n_rows*K) qs, then [n_rows*K,+4*n_rows) a_scale
    int K, int n_rows) {

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int K4  = K / 4;
    const float4 * __restrict__ xr4 = reinterpret_cast<const float4 *>(x + (size_t) row * (size_t) K);

    __shared__ float s_red[THREADS];
    float local_max = 0.f;
    for (int k4 = tid; k4 < K4; k4 += THREADS) {
        const float4 v = xr4[k4];
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    s_red[tid] = local_max;
    __syncthreads();
    #pragma unroll
    for (int off = THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }
    // Same real-division + eps-clamp as fp8_quant_pack_kernel (bit-identical
    // to the CPU reference's `amax / 448.0f`, not a reciprocal multiply).
    const float scale     = fmaxf(s_red[0] / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;

    if (tid == 0) {
        float * scale_ptr = (float *) (y + (size_t) n_rows * (size_t) K + (size_t) row * sizeof(float));
        *scale_ptr = scale;
    }
    uint32_t * __restrict__ qs4 = reinterpret_cast<uint32_t *>(y + (size_t) row * (size_t) K);
    for (int k4 = tid; k4 < K4; k4 += THREADS) {
        const float4 v = xr4[k4];
        const uint32_t packed =
              (uint32_t) fp8_quant_rot_f32_to_e4m3(v.x * inv_scale)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.y * inv_scale) << 8)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.z * inv_scale) << 16)
            | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.w * inv_scale) << 24);
        qs4[k4] = packed;
    }
}

// ─────────────────────────────────────────────────────────────────────
// MAD-3xx round 4 (V2) — single per-row (G=0) fused rotate+quantize family
// for BOTH kronecker and block_hadamard, replacing:
//   * ml8_fused_rot_quant_kernel      (kronecker, K-sized LDS)
//   * ml8_fused_blockhad_quant_kernel (block_hadamard, K-sized LDS)
//   * the generic memcpy + mt_turbo_fp8_fwht + fp8_quant_pack_row_kernel
//     three-launch chain (block_hadamard K too large for the old LDS gate)
//
// Root cause of the old kernels' 54-244 GB/s: LDS usage scales with K (the
// WHOLE row lives in shared memory), which (a) caps occupancy long before
// bandwidth saturates and (b) simply doesn't fit for K=17408 (17408*4 +
// 4096 > 64KB), forcing that shape onto the slow 3-launch generic path with
// a full extra D2D memcpy of the 42MB input.
//
// Fix: blockDim.x = b_dim * ROWS_PER_BLOCK (one thread == one (row-in-block,
// lane) pair, same lane-owns-column convention as the old fused kernels so
// the kronecker H_a^T stage stays register-local exactly as before), and
// the FWHT butterfly stages through a LDS scratch sized ONLY
// b_dim*ROWS_PER_BLOCK floats (<=1024 floats = 4KB), reused across all
// a_dim slice iterations instead of holding all a_dim slices simultaneously.
// LDS is therefore O(b_dim), NEVER O(K) -- the gate on K disappears entirely
// for this path. ROWS_PER_BLOCK = min(8, 1024/b_dim) packs multiple rows
// into one block for the b_dim=128 shapes (6144, 17408) to keep bytes/block
// (and therefore concurrent DRAM requests) high even though each row is
// "only" 24-70KB.
//
// Register footprint: each thread keeps a per-thread array of the row's
// a_dim values at its own lane (one float per slice) live across the whole
// kernel -- this is what lets quantization run without ever re-reading X or
// spilling the rotated row back to DRAM (the old generic path's second
// full-tensor round trip). MAX_A bounds this array at compile time; two
// instantiations are provided (16 and 160) so shapes with small a_dim (the
// kronecker path, and small block_hadamard a_dim) don't pay for registers
// they don't use. a_dim=136 (K=17408, the (c) shape from the problem
// statement) needs ~136 live floats/thread in the MAX_A=160 instantiation --
// a real amount of VGPR pressure that likely limits occupancy to very few
// waves/CU; this is a knowingly-untested trade (no GPU available to profile
// from this box) accepted because the alternative (spilling the row to DRAM
// between the absmax pass and the quantize pass) provably cannot hit the
// 600 GB/s effective target -- see the design-rationale comment in the
// dispatcher below for the traffic accounting.
//
// Quantize math: real division by 448 (not a reciprocal multiply) and
// fp8_quant_rot_f32_to_e4m3 (the FP8_QUANT_ROT-specific rounding function,
// NOT the shared ml8_fp32_to_e4m3 the OLD fused kernels used) -- matches
// fp8_quant_pack_row_kernel above exactly, which is the generic per-row
// path's own quantizer and therefore the thing this kernel must agree with
// for kind=NONE-adjacent behavior and for the CPU oracle's rounding rule.
// Reduction order (row-segment tree max, one slice at a time through LDS
// instead of the old kernels' whole-row-at-once butterfly) is a legitimate
// fp32 reordering vs. both the CPU reference and the old GPU kernels; the
// FP8_QUANT_ROT KRONECKER/BLOCK_HADAMARD test tolerance (1e-4 nmse on
// dequantized values, not raw bytes -- see test_fp8_quant_rot::err) exists
// exactly to absorb this.
template <int MAX_A, bool HAS_HA>
static __global__ void ml8_fp8_qrot_v2_kernel(
    const float * __restrict__ x,        // [n_rows, K] row-major, pre-rotation
    const float * __restrict__ h_a,      // [a_dim, a_dim] row-major, or nullptr when !HAS_HA
    uint8_t     * __restrict__ a_fp8,    // [n_rows, K] row-major
    float       * __restrict__ a_scale,  // [n_rows]
    int K, int a_dim, int b_dim, int n_rows, int rows_per_block) {

    // Dynamic shared mem: [0, blockDim) = per-slice butterfly scratch,
    // [blockDim, 2*blockDim) = absmax reduce scratch. Both sized to
    // blockDim.x (== b_dim*rows_per_block), never to K.
    extern __shared__ float smem[];
    float * s_slice = smem;
    float * s_red   = smem + blockDim.x;

    const int tid          = threadIdx.x;
    const int row_in_block = tid / b_dim;
    const int lane         = tid % b_dim;
    const int base         = row_in_block * b_dim;
    const int row          = blockIdx.x * rows_per_block + row_in_block;
    const bool row_valid   = row < n_rows;

    const float inv_sqrt_b = rsqrtf((float) b_dim);

    // Per-thread register-resident state: this thread's own lane across all
    // a_dim slices. Invalid (padding) rows still run the full butterfly
    // schedule (with a dummy zero input) so every thread in the block hits
    // the same sequence of __syncthreads() -- only the final write is guarded.
    float reg[MAX_A];
    for (int a = 0; a < a_dim; a++) {
        s_slice[tid] = row_valid ? x[(size_t) row * (size_t) K + (size_t) a * b_dim + lane] : 0.0f;
        __syncthreads();
        // In-place FWHT on this row's b_dim-wide segment [base, base+b_dim)
        // of s_slice -- same pairing/assignment/stage order as
        // mt_turbo_fp8_fwht_kernel (partner = lane ^ stride; lower gets
        // v+p, upper gets p-v), just done one slice at a time through a
        // b_dim-sized (not K-sized) scratch buffer.
        for (int stride = 1; stride < b_dim; stride <<= 1) {
            const int partner_tid = base + (lane ^ stride);
            const float v = s_slice[tid];
            const float p = s_slice[partner_tid];
            __syncthreads();
            s_slice[tid] = ((lane & stride) == 0) ? (v + p) : (p - v);
            __syncthreads();
        }
        reg[a] = s_slice[tid] * inv_sqrt_b;
        // No extra sync needed here: every cross-thread read of s_slice[*]
        // for this slice already happened before the last __syncthreads()
        // above, and the next iteration only ever writes s_slice[tid] (this
        // thread's own slot) before any thread reads it again.
    }

    // H_a^T left-multiply (kronecker only) or pass-through (block_hadamard):
    // same index convention as ml8_h_a_left_multiply_kernel /
    // ml8_fused_rot_quant_kernel (Y[k] = sum_i H_a[i,k] * Z[i]).
    float local_max = 0.0f;
    float y[HAS_HA ? MAX_A : 1];
    if constexpr (HAS_HA) {
        for (int k = 0; k < a_dim; k++) {
            float s = 0.0f;
            for (int i = 0; i < a_dim; i++) {
                s += h_a[i * a_dim + k] * reg[i];
            }
            y[k] = s;
            local_max = fmaxf(local_max, fabsf(s));
        }
    } else {
        for (int a = 0; a < a_dim; a++) {
            local_max = fmaxf(local_max, fabsf(reg[a]));
        }
    }

    // Per-row (per-segment) absmax tree reduction: rows are laid out as
    // contiguous, power-of-2-sized b_dim segments of tid-space, so a
    // strided tree reduction bounded by `lane < off` never crosses a row
    // boundary.
    s_red[tid] = local_max;
    __syncthreads();
    for (int off = b_dim / 2; off > 0; off >>= 1) {
        if (lane < off) {
            s_red[tid] = fmaxf(s_red[tid], s_red[tid + off]);
        }
        __syncthreads();
    }

    if (!row_valid) {
        return;
    }

    // Real division (not a reciprocal multiply) + eps-clamp, matching
    // fp8_quant_pack_row_kernel / the CPU reference's `amax / 448.0f`.
    const float scale     = fmaxf(s_red[base] / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (lane == 0) {
        a_scale[row] = scale;
    }

    uint8_t * row_out = a_fp8 + (size_t) row * (size_t) K;
    if constexpr (HAS_HA) {
        for (int k = 0; k < a_dim; k++) {
            row_out[k * b_dim + lane] = fp8_quant_rot_f32_to_e4m3(y[k] * inv_scale);
        }
    } else {
        for (int a = 0; a < a_dim; a++) {
            row_out[a * b_dim + lane] = fp8_quant_rot_f32_to_e4m3(reg[a] * inv_scale);
        }
    }
}

// Host launcher: picks ROWS_PER_BLOCK (packs multiple rows into one block
// when b_dim is small, so bytes-in-flight per block stays high even for
// small-K shapes) and the dynamic LDS size (always O(b_dim), never O(K)).
template <int MAX_A, bool HAS_HA>
static void ml8_launch_qrot_v2(
    cudaStream_t stream,
    const float * x, const float * h_a,
    uint8_t * a_fp8, float * a_scale,
    int K, int a_dim, int b_dim, int n_rows) {
    const int rows_per_block = std::max(1, std::min(8, 1024 / b_dim));
    const int block          = b_dim * rows_per_block;
    const int grid           = (n_rows + rows_per_block - 1) / rows_per_block;
    const size_t smem_bytes  = (size_t) 2 * block * sizeof(float);
    ml8_fp8_qrot_v2_kernel<MAX_A, HAS_HA><<<grid, block, smem_bytes, stream>>>(
        x, h_a, a_fp8, a_scale, K, a_dim, b_dim, n_rows, rows_per_block);
}



// LLAMA_ACT_BF16 (2026-09-18 phase 2): scalar element->float conversion used
// by the V3/V4 per-row kernels' input-type-templated load path below. float
// is the identity (existing behavior, unchanged); nv_bfloat16 lets those two
// kernels read a bf16 residual/activation row directly instead of requiring
// an f32 round-trip before FP8_QUANT_ROT. NOT a vectorized 16-byte bf16
// load (that would read 8 elements/instruction, matching the float4 float
// path's 4) -- this is a per-element scalar convert, simpler and correct,
// but leaves the bf16 input path's memory-bandwidth win on the table versus
// the float path at the same E. See the report for this tradeoff.
template <typename T> static __device__ __forceinline__ float ml8_qrot_elem_to_float(T v);
template <> __device__ __forceinline__ float ml8_qrot_elem_to_float<float>(float v) { return v; }
template <> __device__ __forceinline__ float ml8_qrot_elem_to_float<nv_bfloat16>(nv_bfloat16 v) { return __bfloat162float(v); }

// Packed hardware fp32 -> e4m3 (gfx12 v_cvt_pk_fp8_f32, RNE): validated bit-identical to
// fp8_quant_rot_f32_to_e4m3 over 4M values incl. +-448, zeros and the subnormal edges
// (2026-09-18, scratch probe cvt2.hip). Inputs are clamped to +-448 first (the row scale
// guarantees |v*inv_scale| <= 448 up to fp32 rounding; the clamp is 2 v_med3 per pair).
static __device__ __forceinline__ uint32_t fp8_quant_rot_pack4_hw(float a, float b, float c, float d) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    a = fminf(fmaxf(a, -448.0f), 448.0f); b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f); d = fminf(fmaxf(d, -448.0f), 448.0f);
    const uint32_t lo = (uint32_t) __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    const uint32_t hi = (uint32_t) __builtin_amdgcn_cvt_pk_fp8_f32(c, d, 0, false);
    return (lo & 0xFFFFu) | (hi << 16);
#else
    return (uint32_t) fp8_quant_rot_f32_to_e4m3(a) | ((uint32_t) fp8_quant_rot_f32_to_e4m3(b) << 8)
         | ((uint32_t) fp8_quant_rot_f32_to_e4m3(c) << 16) | ((uint32_t) fp8_quant_rot_f32_to_e4m3(d) << 24);
#endif
}
// ---------------------------------------------------------------------------
// FP8_QUANT_ROT per-row (G=0) V3 -- wave-shuffle FWHT, register-resident row.
//
// Why a third version (2026-09-18, rocprofv3 on the R9700, 2048-row ubatch):
// V2 (LDS-staged, one __syncthreads per butterfly stage per slice) measured
// 139 GB/s at K=17408 (136 slices x 7 stages x 2 barriers = 1904 barriers
// per row). The transform itself is trivial; the barriers are the cost.
//
// V3 layout: one WAVE owns one b_dim-wide Hadamard block. Lane l holds the
// E = b_dim/32 CONTIGUOUS elements [l*E, l*E+E) of that block, loaded as
// float4s (consecutive lanes -> consecutive 16E bytes -> fully coalesced).
// Butterfly stages with stride < E pair elements inside the lane's own
// register array; stages with stride >= E pair lane l with lane l^(stride/E)
// via __shfl_xor -- no LDS, no barriers. Same pairing/assignment as
// mt_turbo_fp8_fwht_kernel (lower partner gets v+p, upper gets p-v, ascending
// stride order, one 1/sqrt(b) normalize at the end), so the numerics differ
// from the LDS kernels only by fp32 reassociation.
//
//   BLOCK_HADAMARD: a workgroup of NW waves owns one row; wave w owns blocks
//     w, w+NW, ... (<= MAXAW of them) and keeps them in registers
//     (MAXAW*E floats/lane: K=17408 -> 34*4 = 136, K=6144 -> 12*4 = 48).
//     Row absmax = lane max -> wave reduce -> NW floats through LDS ->
//     quantize straight from registers. One read of x, one write of the
//     fp8 row. Zero barriers except the single absmax exchange.
//   KRONECKER: one wave per row (NW=1), all a_dim <= MAXAW blocks resident
//     (a=5, b=1024 -> 5*32 = 160 floats/lane), so the H_a^T mix across
//     blocks (Y[k] = sum_i H_a[i,k] Z[i], same index convention as
//     ml8_h_a_left_multiply_kernel) is register-local, then absmax + quant.
// Everything is compile-time bounded (b_dim, NW, MAXAW are template
// parameters) so the arrays stay in VGPRs; the dispatcher picks the
// instantiation and falls through to V2 for shapes without one.
// ---------------------------------------------------------------------------
// GLU (f32 only): the row is silu(x) * g elementwise (a SwiGLU split node fused in front, its own formula
// and operand order), x and g read with their own row strides x_rs / g_rs (elements).
template <int B, int NW, int MAXAW, bool HAS_HA, typename Tin = float, bool GLU = false>
__launch_bounds__(32 * NW)
static __global__ void ml8_fp8_qrot_v3_kernel(
    const Tin   * __restrict__ x,        // [n_rows, K]
    const float * __restrict__ h_a,      // [a_dim, a_dim] or nullptr
    const float * __restrict__ norm_w,   // [K] or nullptr — fused RMSNorm+weight
    float                      norm_eps,
    uint8_t     * __restrict__ a_fp8,    // [n_rows, K]
    float       * __restrict__ a_scale,  // [n_rows]
    int K, int a_dim, int n_rows,
    const float * __restrict__ g = nullptr, int64_t x_rs = 0, int64_t g_rs = 0) {

    constexpr int E = B / 32;            // elements per lane per block
    static_assert(E >= 1 && (E & (E - 1)) == 0, "b_dim must be a power of two >= 32");
    static_assert(!HAS_HA || NW == 1, "kronecker mixing needs the whole row in one wave");

    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    // BLOCK_HADAMARD: one row per workgroup, waves stride over its blocks.
    // KRONECKER: one row per wave (NW == 1 so wave == 0 and the workgroup
    // is one wave); grid.x indexes rows in both cases.
    const int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const Tin * xrow = x + (size_t) row * (size_t) (GLU ? x_rs : K);

    float v[MAXAW][E];
    float local_max = 0.0f;

    #pragma unroll
    for (int j = 0; j < MAXAW; j++) {
        const int a = wave + j * NW;     // block index within the row
        if (a < a_dim) {
            const Tin * blk = xrow + (size_t) a * B + lane * E;
            #pragma unroll
            for (int e = 0; e < E; e += 4) {
                if constexpr (GLU) {
                    static_assert(std::is_same<Tin, float>::value && E >= 4, "GLU qrot is f32 only");
                    const float * gblk = g + (size_t) row * (size_t) g_rs + (size_t) a * B + lane * E;
                    const float4 t = *reinterpret_cast<const float4 *>(blk + e);
                    const float4 u = *reinterpret_cast<const float4 *>(gblk + e);
                    v[j][e]     = ggml_cuda_op_silu_single(t.x) * u.x;
                    v[j][e + 1] = ggml_cuda_op_silu_single(t.y) * u.y;
                    v[j][e + 2] = ggml_cuda_op_silu_single(t.z) * u.z;
                    v[j][e + 3] = ggml_cuda_op_silu_single(t.w) * u.w;
                } else if constexpr (std::is_same<Tin, float>::value && E >= 4) {
                    const float4 t = *reinterpret_cast<const float4 *>(blk + e);
                    v[j][e] = t.x; v[j][e + 1] = t.y; v[j][e + 2] = t.z; v[j][e + 3] = t.w;
                } else {
                    // Tin != float (bf16): scalar per-element convert, no
                    // vectorized load (see ml8_qrot_elem_to_float's comment).
                    constexpr int qn = E >= 4 ? 4 : E;
                    #pragma unroll
                    for (int q = 0; q < qn; q++) { v[j][e + q] = ml8_qrot_elem_to_float(blk[e + q]); }
                }
            }
        }
    }
    if (norm_w != nullptr) {
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < MAXAW; j++) {
            const int a = wave + j * NW;
            if (a < a_dim) {
                #pragma unroll
                for (int e = 0; e < E; e++) { ss += v[j][e] * v[j][e]; }
            }
        }
        ss = warp_reduce_sum<32>(ss);
        float tot = ss;
        if constexpr (NW > 1) {
            __shared__ float s_ss[NW];
            if (lane == 0) { s_ss[wave] = ss; }
            __syncthreads();
            tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < NW; w++) { tot += s_ss[w]; }
            __syncthreads();
        }
        const float rms = rsqrtf(tot / (float) K + norm_eps);
        #pragma unroll
        for (int j = 0; j < MAXAW; j++) {
            const int a = wave + j * NW;
            if (a < a_dim) {
                const float * wb = norm_w + (size_t) a * B + lane * E;
                #pragma unroll
                for (int e = 0; e < E; e++) { v[j][e] = v[j][e] * rms * wb[e]; }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < MAXAW; j++) {
        const int a = wave + j * NW;
        if (a < a_dim) {
            // in-lane stages: stride < E
            #pragma unroll
            for (int stride = 1; stride < E; stride <<= 1) {
                #pragma unroll
                for (int e = 0; e < E; e++) {
                    if ((e & stride) == 0) {
                        const float lo = v[j][e];
                        const float hi = v[j][e + stride];
                        v[j][e]          = lo + hi;
                        v[j][e + stride] = lo - hi;
                    }
                }
            }
            // cross-lane stages: stride >= E -> partner lane l ^ (stride/E)
            #pragma unroll
            for (int ls = 1; ls < 32; ls <<= 1) {
                const bool upper = (lane & ls) != 0;
                #pragma unroll
                for (int e = 0; e < E; e++) {
                    const float mine = v[j][e];
                    const float p    = __shfl_xor_sync(0xffffffff, mine, ls, 32);
                    v[j][e] = upper ? (p - mine) : (mine + p);
                }
            }
            const float inv_sqrt_b = rsqrtf((float) B);
            #pragma unroll
            for (int e = 0; e < E; e++) {
                v[j][e] *= inv_sqrt_b;
                if constexpr (!HAS_HA) {
                    local_max = fmaxf(local_max, fabsf(v[j][e]));
                }
            }
        }
    }

    if constexpr (HAS_HA) {
        // Y[k] = sum_i H_a[i,k] * Z[i] per element; a_dim <= MAXAW, all
        // blocks of the row are in this wave (NW == 1).
        float y[MAXAW][E];
        #pragma unroll
        for (int k = 0; k < MAXAW; k++) {
            if (k < a_dim) {
                #pragma unroll
                for (int e = 0; e < E; e++) { y[k][e] = 0.0f; }
                #pragma unroll
                for (int i = 0; i < MAXAW; i++) {
                    if (i < a_dim) {
                        const float h = h_a[i * a_dim + k];
                        #pragma unroll
                        for (int e = 0; e < E; e++) { y[k][e] = fmaf(h, v[i][e], y[k][e]); }
                    }
                }
                #pragma unroll
                for (int e = 0; e < E; e++) { local_max = fmaxf(local_max, fabsf(y[k][e])); }
            }
        }
        #pragma unroll
        for (int k = 0; k < MAXAW; k++) {
            #pragma unroll
            for (int e = 0; e < E; e++) { v[k][e] = y[k][e]; }
        }
    }

    // row absmax: wave reduce, then across the NW waves through LDS.
    local_max = warp_reduce_max<32>(local_max);
    float row_max = local_max;
    if constexpr (NW > 1) {
        __shared__ float s_max[NW];
        if (lane == 0) { s_max[wave] = local_max; }
        __syncthreads();
        row_max = s_max[0];
        #pragma unroll
        for (int w = 1; w < NW; w++) { row_max = fmaxf(row_max, s_max[w]); }
    }
    // Real division + eps clamp, matching fp8_quant_pack_row_kernel / CPU ref.
    const float scale     = fmaxf(row_max / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        a_scale[row] = scale;
    }

    uint8_t * orow = a_fp8 + (size_t) row * (size_t) K;
    #pragma unroll
    for (int j = 0; j < MAXAW; j++) {
        const int a = wave + j * NW;
        if (a < a_dim) {
            uint8_t * ob = orow + (size_t) a * B + lane * E;
            #pragma unroll
            for (int e = 0; e < E; e += 4) {
                if constexpr (E >= 4) {
                    const uint32_t packed = fp8_quant_rot_pack4_hw(v[j][e] * inv_scale, v[j][e + 1] * inv_scale, v[j][e + 2] * inv_scale, v[j][e + 3] * inv_scale);
                    *reinterpret_cast<uint32_t *>(ob + e) = packed;
                } else {
                    #pragma unroll
                    for (int q = 0; q < E; q++) { ob[e + q] = fp8_quant_rot_f32_to_e4m3(v[j][e + q] * inv_scale); }
                }
            }
        }
    }
}


// ---------------------------------------------------------------------------
// FP8_QUANT_ROT per-row KRONECKER V4 (2026-09-18): the V3 one-wave-per-row
// kronecker instantiation measured 0.373 ms/call at K=5120 (a=5, b=1024,
// 2048 rows) on the router chain -- SLOWER than the old LDS kernel (0.215):
// one wave holding 160 floats/lane is latency-bound with only 2048 waves.
// V4 uses a 4-wave workgroup per row: lane L (0..127) owns the E = b/128
// contiguous elements [E*L, E*L+E) of EVERY a-slice (E = 8 at b = 1024, two
// float4 loads per slice), so the H_a^T mix across slices stays lane-local.
// FWHT-b: strides < E in registers, strides E..16E across lanes of the wave
// via __shfl_xor (5 stages), and the last two stages (32E, 64E = partner
// lanes L^32, L^64, L^96 in the other waves) as ONE LDS exchange + a 4-point
// butterfly in registers. Optional fused RMSNorm (norm_w != nullptr): the
// row's sum of squares is reduced first from the same registers, so the
// kernel reads the RESIDUAL row and the norm weight instead of the normed
// tensor (x_norm = x * rsqrt(mean(x^2) + eps) * w), same math as
// rms_norm_f32 + the MUL it fuses.
// ---------------------------------------------------------------------------
// ADD_RES (f32 only): the row is x + x2 (an ADD fused in front, ADD's own operand order), and that sum
// is also written to sum_out (the ADD's dst, read later as the residual) before the norm.
template <int B, int MAXA, bool HAS_HA, bool FUSE_NORM, typename Tin = float, bool ADD_RES = false>
__launch_bounds__(128)
static __global__ void ml8_fp8_qrot_v4_kernel(
    const Tin   * __restrict__ x, const float * __restrict__ h_a,
    const float * __restrict__ norm_w, float norm_eps,
    uint8_t * __restrict__ a_fp8, float * __restrict__ a_scale,
    int K, int a_dim, int n_rows,
    const float * __restrict__ x2 = nullptr, float * __restrict__ sum_out = nullptr) {
    constexpr int NT = 128;              // threads per row
    constexpr int E  = B / NT;           // contiguous elements per lane per slice
    static_assert(E >= 4 && (E & (E - 1)) == 0, "b_dim must be 512 or 1024 here");
    __shared__ float s_x[MAXA * B];      // whole row for the cross-wave exchange
    __shared__ float s_red[4];
    __shared__ float s_ha[MAXA * MAXA];  // H_a staged once (global loads inside the mix loop
                                         // serialized on latency: 0.30 ms/call before this)

    const int row  = blockIdx.x;
    const int L    = threadIdx.x;
    const int lane = L & 31;
    const int wave = L >> 5;
    if (row >= n_rows) { return; }
    const Tin * xrow = x + (size_t) row * (size_t) K;
    if constexpr (HAS_HA) {
        if (L < a_dim * a_dim) { s_ha[L] = h_a[L] * rsqrtf((float) B); }
    }

    float v[MAXA][E];
    // ---- load (+ fused RMSNorm) ----
    float ss = 0.0f;
    #pragma unroll
    for (int a = 0; a < MAXA; a++) {
        if (a < a_dim) {
            const Tin * blk = xrow + (size_t) a * B + L * E;
            if constexpr (std::is_same<Tin, float>::value) {
                #pragma unroll
                for (int e = 0; e < E; e += 4) {
                    const float4 t = *reinterpret_cast<const float4 *>(blk + e);
                    v[a][e] = t.x; v[a][e + 1] = t.y; v[a][e + 2] = t.z; v[a][e + 3] = t.w;
                }
                if constexpr (ADD_RES) {
                    const size_t off = (size_t) row * (size_t) K + (size_t) a * B + L * E;
                    #pragma unroll
                    for (int e = 0; e < E; e += 4) {
                        const float4 u = *reinterpret_cast<const float4 *>(x2 + off + e);
                        float4 r;
                        r.x = v[a][e] + u.x; r.y = v[a][e + 1] + u.y; r.z = v[a][e + 2] + u.z; r.w = v[a][e + 3] + u.w;
                        v[a][e] = r.x; v[a][e + 1] = r.y; v[a][e + 2] = r.z; v[a][e + 3] = r.w;
                        *reinterpret_cast<float4 *>(sum_out + off + e) = r;
                    }
                }
            } else {
                // Tin != float (bf16): scalar per-element convert -- see
                // ml8_qrot_elem_to_float's comment on the V3 kernel above.
                #pragma unroll
                for (int e = 0; e < E; e++) { v[a][e] = ml8_qrot_elem_to_float(blk[e]); }
            }
            if constexpr (FUSE_NORM) {
                #pragma unroll
                for (int e = 0; e < E; e++) { ss += v[a][e] * v[a][e]; }
            }
        }
    }
    if constexpr (FUSE_NORM) {
        ss = warp_reduce_sum<32>(ss);
        if (lane == 0) { s_red[wave] = ss; }
        __syncthreads();
        const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        const float rms = rsqrtf(tot / (float) K + norm_eps);
        __syncthreads();   // s_red reused below
        #pragma unroll
        for (int a = 0; a < MAXA; a++) {
            if (a < a_dim) {
                const float * wb = norm_w + (size_t) a * B + L * E;
                #pragma unroll
                for (int e = 0; e < E; e++) { v[a][e] = v[a][e] * rms * wb[e]; }
            }
        }
    }
    // ---- FWHT-B per slice ----
    #pragma unroll
    for (int a = 0; a < MAXA; a++) {
        if (a < a_dim) {
            #pragma unroll
            for (int stride = 1; stride < E; stride <<= 1) {       // in-lane
                #pragma unroll
                for (int e = 0; e < E; e++) {
                    if ((e & stride) == 0) {
                        const float lo = v[a][e], hi = v[a][e + stride];
                        v[a][e] = lo + hi; v[a][e + stride] = lo - hi;
                    }
                }
            }
            #pragma unroll
            for (int ls = 1; ls < 32; ls <<= 1) {                  // in-wave: strides E..16E
                const bool upper = (lane & ls) != 0;
                #pragma unroll
                for (int e = 0; e < E; e++) {
                    const float mine = v[a][e];
                    const float p    = __shfl_xor_sync(0xffffffff, mine, ls, 32);
                    v[a][e] = upper ? (p - mine) : (mine + p);
                }
            }
            // cross-wave: strides 32E and 64E -> lanes L^32 (wave^1) and L^64 (wave^2).
            // float4 LDS traffic (scalar 32 B-strided accesses were 8-way bank conflicted).
            #pragma unroll
            for (int e = 0; e < E; e += 4) {
                *reinterpret_cast<float4 *>(s_x + a * B + L * E + e) = make_float4(v[a][e], v[a][e + 1], v[a][e + 2], v[a][e + 3]);
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int a = 0; a < MAXA; a++) {
        if (a < a_dim) {
            const float * r1 = s_x + a * B + (L ^ 32) * E;
            const float * r2 = s_x + a * B + (L ^ 64) * E;
            const float * r3 = s_x + a * B + (L ^ 96) * E;
            const bool up1 = (wave & 1) != 0;   // stage 32E: upper partner gets p - v
            const bool up2 = (wave & 2) != 0;   // stage 64E
            #pragma unroll
            for (int e = 0; e < E; e += 4) {
                const float4 p1 = *reinterpret_cast<const float4 *>(r1 + e);
                const float4 p2 = *reinterpret_cast<const float4 *>(r2 + e);
                const float4 p3 = *reinterpret_cast<const float4 *>(r3 + e);
                const float a1[4] = { p1.x, p1.y, p1.z, p1.w };
                const float a2[4] = { p2.x, p2.y, p2.z, p2.w };
                const float a3[4] = { p3.x, p3.y, p3.z, p3.w };
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    // stage 32E on (v, p1) and on (p2, p3); then stage 64E on the two results
                    const float t0  = up1 ? (a1[q] - v[a][e + q]) : (v[a][e + q] + a1[q]);
                    const float t0p = up1 ? (a3[q] - a2[q])       : (a2[q] + a3[q]);
                    v[a][e + q] = up2 ? (t0p - t0) : (t0 + t0p);
                }
            }
        }
    }
    const float inv_sqrt_b = rsqrtf((float) B);
    float local_max = 0.0f;
    if constexpr (HAS_HA) {
        float y[MAXA][E];
        #pragma unroll
        for (int k = 0; k < MAXA; k++) {
            if (k < a_dim) {
                #pragma unroll
                for (int e = 0; e < E; e++) { y[k][e] = 0.0f; }
                #pragma unroll
                for (int i = 0; i < MAXA; i++) {
                    if (i < a_dim) {
                        const float h = s_ha[i * a_dim + k];
                        #pragma unroll
                        for (int e = 0; e < E; e++) { y[k][e] = fmaf(h, v[i][e], y[k][e]); }
                    }
                }
                #pragma unroll
                for (int e = 0; e < E; e++) { local_max = fmaxf(local_max, fabsf(y[k][e])); }
            }
        }
        #pragma unroll
        for (int k = 0; k < MAXA; k++) {
            #pragma unroll
            for (int e = 0; e < E; e++) { v[k][e] = y[k][e]; }
        }
    } else {
        #pragma unroll
        for (int a = 0; a < MAXA; a++) {
            if (a < a_dim) {
                #pragma unroll
                for (int e = 0; e < E; e++) { v[a][e] *= inv_sqrt_b; local_max = fmaxf(local_max, fabsf(v[a][e])); }
            }
        }
    }
    local_max = warp_reduce_max<32>(local_max);
    if (lane == 0) { s_red[wave] = local_max; }
    __syncthreads();
    const float row_max = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    const float scale     = fmaxf(row_max / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    if (L == 0) { a_scale[row] = scale; }
    uint8_t * orow = a_fp8 + (size_t) row * (size_t) K;
    #pragma unroll
    for (int a = 0; a < MAXA; a++) {
        if (a < a_dim) {
            uint8_t * ob = orow + (size_t) a * B + L * E;
            #pragma unroll
            for (int e = 0; e < E; e += 4) {
                const uint32_t packed = fp8_quant_rot_pack4_hw(v[a][e] * inv_scale, v[a][e + 1] * inv_scale, v[a][e + 2] * inv_scale, v[a][e + 3] * inv_scale);
                *reinterpret_cast<uint32_t *>(ob + e) = packed;
            }
        }
    }
}

// V4 launcher: kronecker (b in {512, 1024}, a <= 8) and block_hadamard with the same b.
// LLAMA_ACT_BF16 (2026-09-18 phase 2): templated on the input element type
// (Tin=float, unchanged default, or Tin=nv_bfloat16 for a bf16
// residual/activation row -- see ml8_fp8_qrot_v4_kernel's Tin-templated load
// above). Only the non-fused (norm_w==nullptr) call path is exercised with
// Tin=nv_bfloat16 today (ggml_cuda_op_fp8_quant_rot's bf16 branch); the fused
// RMSNorm entry point (ggml_cuda_op_fp8_quant_rot_fused_norm) still requires
// an f32 residual (see its own GGML_ASSERT).
template <typename Tin = float>
static bool ml8_launch_qrot_v4(
    cudaStream_t stream, bool kronecker,
    const Tin * x, const float * h_a, const float * norm_w, float norm_eps,
    uint8_t * a_fp8, float * a_scale, int K, int a_dim, int b_dim, int n_rows) {
    const dim3 grid((unsigned) n_rows);
    const bool fuse = norm_w != nullptr;
#define ML8_QROT_V4(B_, MAXA_, HA_) \
    if (fuse) { ml8_fp8_qrot_v4_kernel<B_, MAXA_, HA_, true, Tin ><<<grid, 128, 0, stream>>>(x, h_a, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); } \
    else      { ml8_fp8_qrot_v4_kernel<B_, MAXA_, HA_, false, Tin><<<grid, 128, 0, stream>>>(x, h_a, nullptr, 0.0f,    a_fp8, a_scale, K, a_dim, n_rows); } \
    return true;
    if (b_dim == 1024) {
        if (kronecker  && a_dim <= 5) { ML8_QROT_V4(1024, 5, true)  }
        if (kronecker  && a_dim <= 8) { ML8_QROT_V4(1024, 8, true)  }
        if (!kronecker && a_dim <= 8) { ML8_QROT_V4(1024, 8, false) }
    }
    if (b_dim == 512) {
        if (kronecker  && a_dim <= 8)  { ML8_QROT_V4(512, 8, true)   }
        if (!kronecker && a_dim <= 16) { ML8_QROT_V4(512, 16, false) }
    }
#undef ML8_QROT_V4
    return false;
}

// ADD -> RMS_NORM -> MUL -> FP8_QUANT_ROT (f32 residual): see ml8_fp8_qrot_v4_kernel's ADD_RES
static bool ml8_launch_qrot_v4_add(
    cudaStream_t stream, bool kronecker,
    const float * x, const float * x2, float * sum_out, const float * h_a, const float * norm_w, float norm_eps,
    uint8_t * a_fp8, float * a_scale, int K, int a_dim, int b_dim, int n_rows) {
    const dim3 grid((unsigned) n_rows);
#define ML8_QROT_V4_ADD(B_, MAXA_, HA_) \
    { ml8_fp8_qrot_v4_kernel<B_, MAXA_, HA_, true, float, true><<<grid, 128, 0, stream>>>(x, h_a, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows, x2, sum_out); \
      return true; }
    if (b_dim == 1024) {
        if (kronecker  && a_dim <= 5) { ML8_QROT_V4_ADD(1024, 5, true)  }
        if (kronecker  && a_dim <= 8) { ML8_QROT_V4_ADD(1024, 8, true)  }
        if (!kronecker && a_dim <= 8) { ML8_QROT_V4_ADD(1024, 8, false) }
    }
    if (b_dim == 512) {
        if (kronecker  && a_dim <= 8)  { ML8_QROT_V4_ADD(512, 8, true)   }
        if (!kronecker && a_dim <= 16) { ML8_QROT_V4_ADD(512, 16, false) }
    }
#undef ML8_QROT_V4_ADD
    return false;
}

// Returns true if a V3 instantiation covers (kind, a_dim, b_dim) and launched it.
// LLAMA_ACT_BF16 (2026-09-18 phase 2): templated on the input element type,
// same rationale as ml8_launch_qrot_v4 above.
template <typename Tin = float>
static bool ml8_launch_qrot_v3(
    cudaStream_t stream, bool kronecker,
    const Tin * x, const float * h_a, uint8_t * a_fp8, float * a_scale,
    int K, int a_dim, int b_dim, int n_rows,
    const float * norm_w = nullptr, float norm_eps = 0.0f) {
    const dim3 grid((unsigned) n_rows);
    if (kronecker) {
        // one wave per row; a_dim*E floats/lane resident
        if (b_dim == 1024 && a_dim <= 5) {
            ml8_fp8_qrot_v3_kernel<1024, 1, 5, true, Tin><<<grid, 32, 0, stream>>>(x, h_a, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows);
            return true;
        }
        if (b_dim == 1024 && a_dim <= 8) {
            ml8_fp8_qrot_v3_kernel<1024, 1, 8, true, Tin><<<grid, 32, 0, stream>>>(x, h_a, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows);
            return true;
        }
        if (b_dim == 512 && a_dim <= 16) {
            ml8_fp8_qrot_v3_kernel<512, 1, 16, true, Tin><<<grid, 32, 0, stream>>>(x, h_a, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows);
            return true;
        }
        if (b_dim == 256 && a_dim <= 16) {
            ml8_fp8_qrot_v3_kernel<256, 1, 16, true, Tin><<<grid, 32, 0, stream>>>(x, h_a, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows);
            return true;
        }
        return false;
    }
    if (b_dim == 128) {
        // Keep <= ~12 blocks (48 floats) per lane resident: more waves per
        // row, shorter per-wave dependency chains, more bytes in flight.
        static const int nw_env = [] { const char * e = std::getenv("MT_FP8_QROT_V3_NW"); return e ? std::atoi(e) : 0; }();
        if (a_dim <= 16 && nw_env == 0) {
            ml8_fp8_qrot_v3_kernel<128, 4, 4, false, Tin><<<grid, 32 * 4, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true;
        }
        const int nw = nw_env ? nw_env : 16;   // measured 2026-09-18 K=17408: NW=4 0.744 ms, 8 0.832, 16 0.463 (359 GB/s)
        #define ML8_QROT_V3_B128(NW_) \
            if (nw == NW_) { \
                const int per_wave = (a_dim + NW_ - 1) / NW_; \
                if (per_wave <= 4)  { ml8_fp8_qrot_v3_kernel<128, NW_,  4, false, Tin><<<grid, 32 * NW_, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; } \
                if (per_wave <= 12) { ml8_fp8_qrot_v3_kernel<128, NW_, 12, false, Tin><<<grid, 32 * NW_, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; } \
                if (per_wave <= 34) { ml8_fp8_qrot_v3_kernel<128, NW_, 34, false, Tin><<<grid, 32 * NW_, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; } \
                return false; \
            }
        ML8_QROT_V3_B128(4)
        ML8_QROT_V3_B128(8)
        ML8_QROT_V3_B128(16)
        #undef ML8_QROT_V3_B128
        return false;
    }
    if (b_dim == 64) {
        constexpr int NW = 4;
        const int per_wave = (a_dim + NW - 1) / NW;
        if (per_wave <= 8)  { ml8_fp8_qrot_v3_kernel<64, NW,  8, false, Tin><<<grid, 32 * NW, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; }
        if (per_wave <= 32) { ml8_fp8_qrot_v3_kernel<64, NW, 32, false, Tin><<<grid, 32 * NW, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; }
        return false;
    }
    if (b_dim == 32) {
        constexpr int NW = 4;
        const int per_wave = (a_dim + NW - 1) / NW;
        if (per_wave <= 16) { ml8_fp8_qrot_v3_kernel<32, NW, 16, false, Tin><<<grid, 32 * NW, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; }
        if (per_wave <= 64) { ml8_fp8_qrot_v3_kernel<32, NW, 64, false, Tin><<<grid, 32 * NW, 0, stream>>>(x, nullptr, norm_w, norm_eps, a_fp8, a_scale, K, a_dim, n_rows); return true; }
        return false;
    }
    return false;
}

// SwiGLU-split -> FP8_QUANT_ROT (block Hadamard, b_dim 128): see ml8_fp8_qrot_v3_kernel's GLU
static bool ml8_launch_qrot_v3_glu(cudaStream_t stream, const float * x, int64_t x_rs, const float * g, int64_t g_rs,
                                   uint8_t * a_fp8, float * a_scale, int K, int a_dim, int b_dim, int n_rows) {
    if (b_dim != 128) {
        return false;
    }
    const dim3 grid((unsigned) n_rows);
#define ML8_QROT_V3_GLU(NW_, MAXAW_) \
    { ml8_fp8_qrot_v3_kernel<128, NW_, MAXAW_, false, float, true><<<grid, 32 * NW_, 0, stream>>>( \
          x, nullptr, nullptr, 0.0f, a_fp8, a_scale, K, a_dim, n_rows, g, x_rs, g_rs); \
      return true; }
    // same tile choice as ml8_launch_qrot_v3's b_dim 128 path (default MT_FP8_QROT_V3_NW)
    if (a_dim <= 16) { ML8_QROT_V3_GLU(4, 4) }
    const int per_wave = (a_dim + 15) / 16;
    if (per_wave <= 4)  { ML8_QROT_V3_GLU(16, 4) }
    if (per_wave <= 12) { ML8_QROT_V3_GLU(16, 12) }
    if (per_wave <= 34) { ML8_QROT_V3_GLU(16, 34) }
#undef ML8_QROT_V3_GLU
    return false;
}

// MT_FP8_QROT_V3=0 forces V2 (then V2's own switch applies) for A/B.
static bool ggml_cuda_fp8_qrot_v3_disabled() {
    static const bool off = [] {
        const char * e = std::getenv("MT_FP8_QROT_V3");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    return off;
}

// Largest a_dim the block_hadamard V2 path's "big" register-array
// instantiation supports before falling back to the old paths. Chosen to
// comfortably cover the production TP K-split shard widths seen elsewhere
// in this file (a_dim=98 for 12544, a_dim=136 for 17408) with headroom;
// above this the register footprint of a MAX_A-sized per-thread array is
// judged not worth it vs. just falling through to the generic path.
static constexpr int ML8_QROT_V2_BLOCKHAD_MAX_A = 160;

// MT_FP8_QROT_V2=0 forces the old (round-3) per-row paths for A/B testing
// against this round-4 kernel; unset or any other value keeps V2 on (the
// default).
static bool ggml_cuda_fp8_qrot_v2_disabled() {
    static const bool off = [] {
        const char * e = std::getenv("MT_FP8_QROT_V2");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    return off;
}

// Try radiance_quant.h's rdna4_ml8_qrot_tiled (see radiance_quant.hip's
// header comment: this file's OWN ml8_fp8_qrot_v3_kernel restructured for
// bandwidth, storing straight into radiance's fragment-TILED A layout)
// before falling back to the v3/v4 launchers below. `norm_w`/`norm_eps`
// let both call sites (the plain op and the RMS_NORM-fusion entry point)
// share this — rdna4_ml8_qrot_tiled already supports an optional per-row
// RMSNorm*w prologue, so the norm-fusion caller gets the same fast path.
//
// Returns true iff it launched (dst fully written; the caller must not run
// ANY fallback for this call). On true, sets ML8_QROT_FLAG_TILED on
// dst->op_params[ML8_QROT_OP_PARAM_FLAGS] (ml8.cuh has the full doc
// comment) so ml8_mul_mat_core's x_prequant consumer knows dst->data holds
// the TILED layout instead of row-major, and can skip
// rdna4_gemm_ml84_radiance_retile_a.
//
// Gating (all required): MT_ML8_4_PREFILL_RADIANCE!=0 (same env var/cached
// value ml8_mul_mat_core's own prefill-radiance branch reads, via
// ggml_cuda_ml8_4_prefill_radiance_mode -- so the qrot and its consumer
// can never disagree about whether radiance routing is on); M>32 (TRFEED
// decode is M_pad==32 i.e. M<=32 and still expects row-major A; the
// radiance GEMM that consumes tiled A is the M_pad>32 prefill branch);
// M%16==0 and K%16==0 (see the M%16==0 note in ML8_QROT_FLAG_TILED's doc
// comment -- radiance's TILED layout pads every 16-row tile regardless, so
// this is the only M for which the tiled A fits in the SAME M*(K+4)-byte
// budget ggml already allocated for dst); rot_kind != NONE
// (rdna4_ml8_qrot_tiled requires a rotation, same as ml8_fp8_qrot_v3_kernel
// always did for this per-row path); and rdna4_ml8_qrot_tiled itself
// accepting the (a_dim,b_dim) shape (its own dispatch-table coverage,
// radiance_quant.h).
static bool ggml_cuda_ml8_qrot_try_tiled(
    cudaStream_t stream, ggml_tensor * dst,
    const float * x, const void * h_a, int rot_kind, int a_dim, int b_dim,
    const float * norm_w, float norm_eps, int64_t K, int64_t n_rows) {
    if (ggml_cuda_ml8_4_prefill_radiance_mode() == 0) {
        ml8_qrot_tiled_log_decline("MT_ML8_4_PREFILL_RADIANCE=0");
        return false;
    }
    {
        static const int tiled_env = [] {
            const char * e = std::getenv("MT_ML8_4_QROT_TILED");
            // Default OFF. Chain 232 (skip-retile consumer) was coherent
            // Kiss You text but not greedy-equal to chain 221 ("album's" vs
            // "record's") at 2396 vs 2374 pp. Enable with =1 only if a later
            // run matches chain 221 AND raises pp.
            return e ? std::atoi(e) : 0;
        }();
        if (tiled_env == 0) {
            ml8_qrot_tiled_log_decline("MT_ML8_4_QROT_TILED=0");
            return false;
        }
    }
    if (n_rows <= ggml_cuda_ml8_4_decode_band_max_m()) {
        ml8_qrot_tiled_log_decline("decode path (M<=decode band)");
        return false;
    }
    if ((K % 16) != 0) {
        ml8_qrot_tiled_log_decline("K % 16 != 0");
        return false;
    }
    if (rot_kind == GGML_FP8_QUANT_ROT_KIND_NONE) {
        ml8_qrot_tiled_log_decline("kind == NONE (no rotation)");
        return false;
    }
    uint8_t * a_tiled = (uint8_t *) dst->data;
    float   * a_scale = (float *) ((uint8_t *) dst->data + ml8_qrot_tiled_scale_offset(n_rows, K));
    if (!rdna4_ml8_qrot_tiled(x, h_a, rot_kind, a_dim, b_dim, norm_w, norm_eps,
                              (int) n_rows, (int) K, a_tiled, a_scale, stream)) {
        ml8_qrot_tiled_log_decline("rdna4_ml8_qrot_tiled declined the shape (its own dispatch coverage)");
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
    ml8_qrot_tiled_log_active((int) K, a_dim, b_dim);
    return true;
}

// RMS_NORM -> MUL(w) -> FP8_QUANT_ROT fusion (2026-09-18): the V4 quant kernel reads the
// residual row, normalizes it in registers and quantizes -- the normed f32 tensor is never
// written or re-read (42 MB each way per call at 2048x5120) and the rms_norm launch goes
// away. Only when the normed tensor has no other consumer (ggml_can_fuse guarantees that
// at the call site) and the shape has a V4 instantiation. Returns false to let the caller
// fall back to the separate ops. MT_FP8_QROT_NORM_FUSE=0 disables.
bool ggml_cuda_op_fp8_quant_rot_fused_norm(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * rms_norm, const ggml_tensor * mul, ggml_tensor * dst) {
    static const bool off = [] {
        const char * e = std::getenv("MT_FP8_QROT_NORM_FUSE");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    if (off || ggml_cuda_fp8_qrot_v3_disabled()) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    if (dst->src[0] != mul || mul->src[0] != rms_norm) {
        return false;                       // only the (norm, w) operand order
    }
    // LLAMA_ACT_BF16 (2026-09-18 phase 2): x/rms_norm/mul may ALL be bf16
    // together (the residual stream running in bf16 -- see qwen35.cpp), but
    // the norm weight `w` stays f32 (the task's "keep the norm weight f32"
    // requirement) -- ml8_fp8_qrot_v4_kernel's norm_w parameter is
    // unconditionally `const float *`, unaffected by the Tin (x) template
    // parameter, so this needs no kernel change.
    const bool act_bf16 = x->type == GGML_TYPE_BF16 && rms_norm->type == GGML_TYPE_BF16 && mul->type == GGML_TYPE_BF16;
    const bool act_f32  = x->type == GGML_TYPE_F32  && rms_norm->type == GGML_TYPE_F32  && mul->type == GGML_TYPE_F32;
    if (!(act_bf16 || act_f32) || w->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(w) ||
        w->ne[0] != x->ne[0] || ggml_nelements(w) != w->ne[0]) {
        return false;                       // weight must be a plain [K] broadcast row
    }
    const ggml_tensor * h_a = dst->src[1];
    const int32_t * pp    = (const int32_t *) dst->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G_raw = pp[3];
    if (G_raw == 32) {
        // G=32 decode: RMS_NORM*w as the LDS prologue of the single-launch row kernel (f32 row only)
        const int64_t K      = x->ne[0];
        const int64_t n_rows = x->ne[1] * x->ne[2] * x->ne[3];
        if (!act_f32 || !ml8_qrot_g32_prologue_applicable(dst, K, n_rows) ||
            (n_rows > 1 && ml8_qrot_g32_overlaps(dst, x))) {
            return false;
        }
        const bool kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
        ml8_qrot_g32_pro pro;
        pro.norm_w = (const float *) w->data;
        memcpy(&pro.eps, rms_norm->op_params, sizeof(float));
        ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_NORM>(ctx.stream(), b_dim, (const float *) x->data, K,
            kron ? (const float *) dst->src[1]->data : nullptr, (int8_t *) dst->data,
            a_dim, (int) K, (int) n_rows, kron, pro);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (G_raw != 0 || kind == GGML_FP8_QUANT_ROT_KIND_NONE) {
        return false;
    }
    const int64_t K      = x->ne[0];
    const int64_t n_rows = x->ne[1] * x->ne[2] * x->ne[3];
    if ((int64_t) a_dim * b_dim != K || dst->ne[0] != K + (int64_t) sizeof(float)) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    uint8_t * out_qs    = (uint8_t *) dst->data;
    float   * out_scale = (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K);
    const bool kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
    if (kron && (h_a == nullptr || h_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(h_a))) {
        return false;
    }
    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);
    // TILED fast path (act_f32 only -- rdna4_ml8_qrot_tiled is fp32-input
    // only, same restriction the plain op below applies). Passes this
    // fusion's own norm_w/eps straight through, per the task's "keep the
    // norm fusion semantics identical" -- rdna4_ml8_qrot_tiled's norm_w
    // prologue is the same per-row RMSNorm*w math ml8_fp8_qrot_v4/v3's
    // norm_w argument already does.
    if (act_f32 && ggml_cuda_ml8_qrot_try_tiled(ctx.stream(), dst, (const float *) x->data,
                                                 kron ? (const void *) h_a->data : nullptr, kind,
                                                 a_dim, b_dim, (const float *) w->data, eps, K, n_rows)) {
        return true;
    }
    const bool ok = act_bf16
        ? (ml8_launch_qrot_v4<nv_bfloat16>(ctx.stream(), kron,
              (const nv_bfloat16 *) x->data, h_a ? (const float *) h_a->data : nullptr,
              (const float *) w->data, eps, out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)
           || ml8_launch_qrot_v3<nv_bfloat16>(ctx.stream(), kron,
              (const nv_bfloat16 *) x->data, h_a ? (const float *) h_a->data : nullptr,
              out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows,
              (const float *) w->data, eps))
        : (ml8_launch_qrot_v4<float>(ctx.stream(), kron,
              (const float *) x->data, h_a ? (const float *) h_a->data : nullptr,
              (const float *) w->data, eps, out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)
           || ml8_launch_qrot_v3<float>(ctx.stream(), kron,
              (const float *) x->data, h_a ? (const float *) h_a->data : nullptr,
              out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows,
              (const float *) w->data, eps));
    if (ok) {
        CUDA_CHECK(cudaGetLastError());
    }
    return ok;
}

// ADD -> RMS_NORM -> MUL(w) -> FP8_QUANT_ROT: the residual ADD folded into the fused-norm V4 kernel, which
// writes the sum to the ADD's dst (its other readers) and normalizes + quantizes it. f32 residual, plain
// same-shape ADD, decode-sized row counts only (prefill keeps the tiled path). MT_FP8_QROT_ADD_FUSE=0 disables.
bool ggml_cuda_op_fp8_quant_rot_fused_add_norm(
    ggml_backend_cuda_context & ctx,
    ggml_tensor * add, const ggml_tensor * rms_norm, const ggml_tensor * mul, ggml_tensor * dst) {
    static const bool off = [] {
        const char * e = std::getenv("MT_FP8_QROT_ADD_FUSE");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    if (off || ggml_cuda_fp8_qrot_v3_disabled() || rms_norm->src[0] != add || dst->src[0] != mul || mul->src[0] != rms_norm) {
        return false;
    }
    const ggml_tensor * a = add->src[0];
    const ggml_tensor * b = add->src[1];
    const ggml_tensor * w = mul->src[1];
    if (add->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        rms_norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add) ||
        !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(add) || !ggml_is_contiguous(w) ||
        w->ne[0] != add->ne[0] || ggml_nelements(w) != w->ne[0]) {
        return false;
    }
    const int32_t * pp    = (const int32_t *) dst->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G_raw = pp[3];
    const int64_t   K      = add->ne[0];
    const int64_t   n_rows = add->ne[1] * add->ne[2] * add->ne[3];
    if (G_raw == 32) {
        // G=32 decode: ADD + RMS_NORM*w as the LDS prologue (sum written to the ADD's dst, as the G=0 path does)
        if (!ml8_qrot_g32_prologue_applicable(dst, K, n_rows) || ml8_qrot_g32_overlaps(dst, a) ||
            ml8_qrot_g32_overlaps(dst, b) || ml8_qrot_g32_overlaps(dst, add)) {
            return false;
        }
        const bool kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
        ml8_qrot_g32_pro pro;
        pro.x2      = (const float *) b->data;
        pro.sum_out = (float *) add->data;
        pro.norm_w  = (const float *) w->data;
        memcpy(&pro.eps, rms_norm->op_params, sizeof(float));
        ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_ADD_NORM>(ctx.stream(), b_dim, (const float *) a->data, K,
            kron ? (const float *) dst->src[1]->data : nullptr, (int8_t *) dst->data,
            a_dim, (int) K, (int) n_rows, kron, pro);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (G_raw != 0 || kind == GGML_FP8_QUANT_ROT_KIND_NONE || (int64_t) a_dim * b_dim != K ||
        dst->ne[0] != K + (int64_t) sizeof(float) || n_rows > ggml_cuda_ml8_4_decode_band_max_m()) {
        return false;
    }
    const ggml_tensor * h_a  = dst->src[1];
    const bool          kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
    if (kron && (h_a == nullptr || h_a->type != GGML_TYPE_F32 || !ggml_is_contiguous(h_a))) {
        return false;
    }
    // other rows' blocks still read a/b while this row's block writes dst: they may not share memory
    // (the sum itself is written in place per element, so add's dst may alias a or b)
    auto overlaps = [](const ggml_tensor * p, const ggml_tensor * q) {
        const char * p0 = (const char *) p->data;
        const char * q0 = (const char *) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    if (overlaps(dst, a) || overlaps(dst, b) || overlaps(dst, add)) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    uint8_t * out_qs    = (uint8_t *) dst->data;
    float   * out_scale = (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K);
    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);
    if (!ml8_launch_qrot_v4_add(ctx.stream(), kron, (const float *) a->data, (const float *) b->data, (float *) add->data,
                                h_a ? (const float *) h_a->data : nullptr, (const float *) w->data, eps,
                                out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)) {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// GLU(SwiGLU split) -> FP8_QUANT_ROT: the GLU folded into the block-Hadamard V3 quant (f32, b_dim 128), which
// computes silu(x) * g per element exactly as the GLU kernel does. The GLU output must have no other reader
// (checked by the caller). Declines if the quant output overlaps the GLU inputs. MT_FP8_QROT_GLU_FUSE=0 disables.
bool ggml_cuda_op_fp8_quant_rot_fused_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, ggml_tensor * dst) {
    static const bool off = [] {
        const char * e = std::getenv("MT_FP8_QROT_GLU_FUSE");
        return e != nullptr && std::strcmp(e, "0") == 0;
    }();
    const ggml_tensor * x0 = dst->src[0];
    const bool via_view = x0 != glu && (x0->op == GGML_OP_RESHAPE || x0->op == GGML_OP_VIEW) && x0->view_src == glu &&
                          ggml_is_contiguous(x0) && x0->view_offs == 0;
    if (off || ggml_cuda_fp8_qrot_v3_disabled() || (x0 != glu && !via_view) || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr) {
        return false;
    }
    const bool          swapped = ggml_get_op_params_i32(glu, 1) != 0;
    const ggml_tensor * xa      = swapped ? glu->src[1] : glu->src[0]; // silu operand
    const ggml_tensor * xg      = swapped ? glu->src[0] : glu->src[1]; // multiplier
    const int64_t       K       = x0->ne[0];   // the quant's row (a reshape may merge the GLU's head rows)
    const int64_t       n_rows  = ggml_nrows(x0);
    // each operand as n_rows rows of K floats: either its own rows (possibly strided) or contiguous
    auto row_stride = [&](const ggml_tensor * t, int64_t & rs) -> bool {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || ggml_nelements(t) != K * n_rows ||
            ((uintptr_t) t->data) % 16 != 0) {
            return false;
        }
        if (t->ne[0] == K) {
            if ((t->ne[2] > 1 && t->nb[2] != t->nb[1] * t->ne[1]) || (t->ne[3] > 1 && t->nb[3] != t->nb[2] * t->ne[2]) ||
                t->nb[1] % 16 != 0) {
                return false;
            }
            rs = (int64_t) (t->nb[1] / sizeof(float));
            return true;
        }
        if (ggml_is_contiguous(t)) {
            rs = K;
            return true;
        }
        // [head, n_head, rows...] with the heads of a row contiguous and rows strided (a view into a wider
        // projection output, e.g. the GDN output gate z)
        if (t->ne[0] * t->ne[1] == K && t->nb[1] == t->ne[0] * sizeof(float) &&
            (t->ne[3] == 1 || t->nb[3] == t->nb[2] * t->ne[2]) && t->nb[2] % 16 == 0) {
            rs = (int64_t) (t->nb[2] / sizeof(float));
            return true;
        }
        return false;
    };
    int64_t xa_rs = 0, xg_rs = 0;
    const int32_t * pp    = (const int32_t *) dst->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G_raw = pp[3];
    const bool      g32   = G_raw == 32;   // G=32 decode: silu*g as the LDS prologue of the row kernel
    if (glu->type != GGML_TYPE_F32 || !ggml_are_same_shape(xa, xg) || !row_stride(xa, xa_rs) || !row_stride(xg, xg_rs) ||
        K % 4 != 0 || (!g32 && n_rows > ggml_cuda_ml8_4_decode_band_max_m())) {
        return false;
    }
    if (g32 ? !ml8_qrot_g32_prologue_applicable(dst, K, n_rows)
            : (G_raw != 0 || kind != GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD || (int64_t) a_dim * b_dim != K ||
               dst->ne[0] != K + (int64_t) sizeof(float))) {
        return false;
    }
    auto overlaps = [](const ggml_tensor * p, const ggml_tensor * q) {
        const char * p0 = (const char *) p->data;
        const char * q0 = (const char *) q->data;
        return p0 < q0 + ggml_nbytes(q) && q0 < p0 + ggml_nbytes(p);
    };
    // a single row is one block that loads everything before its row-max barrier and stores after it, so
    // the output may alias the inputs; with more rows another row's block could still be reading them
    if (n_rows > 1 && (overlaps(dst, xa) || overlaps(dst, xg))) {
        return false;
    }
    uint8_t * out_qs    = (uint8_t *) dst->data;
    float   * out_scale = (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K);
    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);
    if (g32) {
        const bool kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
        ml8_qrot_g32_pro pro;
        pro.g    = (const float *) xg->data;
        pro.g_rs = xg_rs;
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_GLU>(ctx.stream(), b_dim, (const float *) xa->data, xa_rs,
            kron ? (const float *) dst->src[1]->data : nullptr, (int8_t *) out_qs,
            a_dim, (int) K, (int) n_rows, kron, pro);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (!ml8_launch_qrot_v3_glu(ctx.stream(), (const float *) xa->data, xa_rs, (const float *) xg->data, xg_rs,
                                out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)) {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// [n_rows, K] f32 operand readable as n_rows rows of K floats: contiguous, or a 2-D view with ne[0] == K and a
// row stride (the hc SILU input is a view of the w_down matmul output). rs = row stride in elements.
static bool ml8_qrot_g32_row_src(const ggml_tensor * t, int64_t K, int64_t n_rows, int64_t & rs) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || ggml_nelements(t) != K * n_rows) {
        return false;
    }
    if (ggml_is_contiguous(t)) {
        rs = K;
        return true;
    }
    if (t->ne[0] == K && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[1] % sizeof(float) == 0) {
        rs = (int64_t) (t->nb[1] / sizeof(float));
        return true;
    }
    return false;
}

// MT_ML8_QROT_PROLOGUE_EXT: fold a single-reader elementwise producer into the G=32 FP8_QUANT_ROT launch as its LDS
// prologue, so the producer's own launch disappears. dst is the FP8_QUANT_ROT whose src[0] is the producer output
// p = [K, n_rows] f32; the caller guarantees p is the only reader of the producer and that no node between the producer
// and dst touches dst's memory (ggml_cuda_try_fuse). Per element the fp32 math is the producer's own expression, in the
// same order, so the quantized bytes equal producer-then-quant:
//   ML8_QROT_EXT_SILU        : p = silu(a)          (a: producer's src[0], strided rows allowed)
//   ML8_QROT_EXT_MUL         : p = a * b            (a, b: same shape as p)
//   ML8_QROT_EXT_MUL_SIGMOID : p = a * sigmoid(b)   (b: the SIGMOID's src[0]; sigmoid as unary.cu op_sigmoid)
// b is ignored for SILU. Declines (returns false) for anything the G=32 prologue path does not cover.
bool ggml_cuda_op_fp8_quant_rot_fused_ext(ggml_backend_cuda_context & ctx, int mode,
        const ggml_tensor * a, const ggml_tensor * b, ggml_tensor * dst) {
    if (!ggml_cuda_ml8_qrot_prologue_ext_enabled() || dst == nullptr || dst->op != GGML_OP_FP8_QUANT_ROT) {
        return false;
    }
    const ggml_tensor * p = dst->src[0];
    if (p == nullptr || a == nullptr || p->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K      = p->ne[0];
    const int64_t n_rows = ggml_nrows(p);
    if (!ml8_qrot_g32_prologue_applicable(dst, K, n_rows) || !ggml_are_same_shape(a, p)) {
        return false;
    }
    if (mode != ML8_QROT_EXT_SILU && (b == nullptr || !ggml_are_same_shape(b, p))) {
        return false;
    }
    int64_t a_rs = 0, b_rs = 0;
    if (!ml8_qrot_g32_row_src(a, K, n_rows, a_rs)) {
        return false;
    }
    if (mode != ML8_QROT_EXT_SILU && !ml8_qrot_g32_row_src(b, K, n_rows, b_rs)) {
        return false;
    }
    // a row's block loads all of its inputs before storing, but other rows may still read a/b: no aliasing with dst
    if (ml8_qrot_g32_overlaps(dst, a) || (mode != ML8_QROT_EXT_SILU && ml8_qrot_g32_overlaps(dst, b))) {
        return false;
    }
    const int32_t * pp    = (const int32_t *) dst->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2];
    const bool      kron  = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
    const float *   h_a   = kron ? (const float *) dst->src[1]->data : nullptr;
    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);
    ml8_qrot_g32_pro pro;
    if (mode == ML8_QROT_EXT_SILU) {
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_SILU>(ctx.stream(), b_dim, (const float *) a->data, a_rs, h_a,
            (int8_t *) dst->data, a_dim, (int) K, (int) n_rows, kron, pro);
    } else if (mode == ML8_QROT_EXT_MUL) {
        pro.g    = (const float *) b->data;
        pro.g_rs = b_rs;
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_MUL>(ctx.stream(), b_dim, (const float *) a->data, a_rs, h_a,
            (int8_t *) dst->data, a_dim, (int) K, (int) n_rows, kron, pro);
    } else {
        pro.g    = (const float *) b->data;
        pro.g_rs = b_rs;
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_MUL_SIGMOID>(ctx.stream(), b_dim, (const float *) a->data, a_rs, h_a,
            (int8_t *) dst->data, a_dim, (int) K, (int) n_rows, kron, pro);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ml8_qrot_prologue_ext_count.fetch_add(1);
    return true;
}

// ═════════════════════════════════════════════════════════════════════════
// GGML_CUDA_HC_NORM_QROT_FUSE / GGML_CUDA_QROT_SILU_FUSE (both default off): decode-path launch-count cuts for the
// qwen4exp hyper-connection (HC) chain. The hc_down / hc_inject / hc_up ML8_FP8 weights carry no rotation sidecar, so
// their FP8_QUANT_ROT is a plain G=32, kind NONE per-group quantize (fp8_quant_pack32_kernel), which folds into the
// producer's epilogue with no LDS row buffer.
// ═════════════════════════════════════════════════════════════════════════

static std::atomic<int64_t> g_hc_norm_qrot_count{0};
static std::atomic<int64_t> g_qrot_silu_count{0};

bool ggml_cuda_hc_norm_qrot_fuse_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_HC_NORM_QROT_FUSE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

bool ggml_cuda_qrot_silu_fuse_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_QROT_SILU_FUSE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

int64_t ggml_cuda_hc_norm_qrot_count() { return g_hc_norm_qrot_count.load(); }
int64_t ggml_cuda_qrot_silu_count()    { return g_qrot_silu_count.load(); }

// G=32 quantize of the 4 consecutive floats a lane holds, lanes 8g..8g+7 of a wave forming one 32-float group:
// the fp8_quant_pack32_kernel expressions (amax over |v| with xor 4/2/1 shuffles, real division by 448, eps clamp,
// reciprocal multiply, fp8_quant_rot_f32_to_e4m3). Every lane of the wave must call it (shuffles); lanes without
// data pass zeros. Returns the packed 4 e4m3 bytes; *scale_out gets the group scale.
static __device__ __forceinline__ uint32_t ml8_g32_quant4(const float4 v, float * scale_out) {
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    a = fmaxf(a, __shfl_xor(a, 4));
    a = fmaxf(a, __shfl_xor(a, 2));
    a = fmaxf(a, __shfl_xor(a, 1));
    const float scale     = fmaxf(a / ML8_FP8_E4M3_MAX, ML8_ACT_SCALE_EPS);
    const float inv_scale = 1.0f / scale;
    *scale_out = scale;
    return  (uint32_t) fp8_quant_rot_f32_to_e4m3(v.x * inv_scale)
         | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.y * inv_scale) << 8)
         | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.z * inv_scale) << 16)
         | ((uint32_t) fp8_quant_rot_f32_to_e4m3(v.w * inv_scale) << 24);
}

// One block of BS threads per (stream idst, token it); thread t owns floats [4t, 4t+4) of the n_embd row (t < n_embd/4).
//   w   = gate_out * sigmoid(gate_in * logits[idst, it])           (dsv4_hc_post_f32<false, true>'s expression)
//   res = x[:, it] * w + residual[:, idst, it]                      -> res_dst  (DSV4_HC_POST)
//   xn  = (res * rsqrt(mean(res^2) + eps)) * norm_w[:, idst]        -> xn_dst   (RMS_NORM -> MUL)
//   q   = G=32 e4m3 quant of xn, row it, K offset idst*n_embd       -> q_dst    (FP8_QUANT_ROT, kind NONE)
// The sum of squares uses rms_norm_f32<BS, vpt=1, vec=true>'s per-thread expression and block_reduce<SUM, BS>, with
// the same BS the rms_norm dispatcher picks for this row width, so xn matches the unfused RMS_NORM+MUL bit for bit
// (when that took its vector path), and q matches FP8_QUANT_ROT of that xn.
template <int BS>
static __global__ void __launch_bounds__(BS)
ml8_hc_post_norm_qrot_kernel(
        const float * x, const float * residual, const float * logits, const float * __restrict__ norm_w,
        float * res_dst, float * xn_dst, int8_t * q_dst,
        const int n_embd, const int hc,
        const int64_t sx1, const int64_t sr1, const int64_t sr2, const int64_t sl0, const int64_t sl1,
        const int64_t sw1, const int64_t sd1, const int64_t sd2, const int64_t sn1, const int64_t sn2,
        const int64_t q_row_bytes, const int K,
        const float gate_in, const float gate_out, const float eps) {
    __shared__ float s_sum[32];

    const int  idst  = blockIdx.x % hc;
    const int  it    = blockIdx.x / hc;
    const int  tid   = threadIdx.x;
    const bool valid = tid < n_embd / 4;

    float p = logits[idst*sl0 + it*sl1];
    p = gate_out * (1.0f / (1.0f + expf(-(gate_in * p))));

    float4 v   = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    if (valid) {
        const float4 xv = reinterpret_cast<const float4 *>(x + it*sx1)[tid];
        const float4 rv = reinterpret_cast<const float4 *>(residual + idst*sr1 + it*sr2)[tid];
        float s;
        s = xv.x * p; s += rv.x; v.x = s;
        s = xv.y * p; s += rv.y; v.y = s;
        s = xv.z * p; s += rv.z; v.z = s;
        s = xv.w * p; s += rv.w; v.w = s;
        reinterpret_cast<float4 *>(res_dst + idst*sd1 + it*sd2)[tid] = v;
        tmp += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_sum);
    const float scale = rsqrtf(tmp / n_embd + eps);

    float4 r = make_float4(scale*v.x, scale*v.y, scale*v.z, scale*v.w);
    if (valid) {
        const float4 m = reinterpret_cast<const float4 *>(norm_w + idst*sw1)[tid];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        reinterpret_cast<float4 *>(xn_dst + idst*sn1 + it*sn2)[tid] = r;
    } else {
        r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float qscale;
    const uint32_t packed = ml8_g32_quant4(r, &qscale);
    if (valid) {
        uint8_t * row = (uint8_t *) q_dst + (int64_t) it * q_row_bytes;
        const int e0  = idst * n_embd + 4 * tid;   // element index within the K-wide quant row
        reinterpret_cast<uint32_t *>(row)[e0 / 4] = packed;
        if ((tid & 7) == 0) {
            reinterpret_cast<float *>(row + K)[e0 / 32] = qscale;
        }
    }
}

static bool ml8_ptr_aligned16(const void * p) {
    return ((uintptr_t) p % 16) == 0;
}

static bool ml8_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// G=32, kind NONE FP8_QUANT_ROT reading a [K, n_rows] f32 row set: the quant op shape this file's fused epilogues emit
static bool ml8_qrot_g32_none_ok(const ggml_tensor * qrot, int64_t K, int64_t n_rows) {
    if (qrot == nullptr || qrot->op != GGML_OP_FP8_QUANT_ROT || qrot->type != GGML_TYPE_I8 || !ggml_is_contiguous(qrot)) {
        return false;
    }
    const int32_t * pp = (const int32_t *) qrot->op_params;
    if (pp[2] != GGML_FP8_QUANT_ROT_KIND_NONE || pp[3] != 32 || qrot->src[1] != nullptr || qrot->src[2] != nullptr) {
        return false;
    }
    const ggml_tensor * x = qrot->src[0];
    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != K || ggml_nrows(x) != n_rows) {
        return false;
    }
    return K % 32 == 0 && qrot->ne[0] == K + (K / 32) * (int64_t) sizeof(float) && ggml_nrows(qrot) == n_rows;
}

bool ggml_cuda_op_hc_post_norm_qrot(ggml_backend_cuda_context & ctx,
        const ggml_tensor * scale_in, const ggml_tensor * sigmoid, const ggml_tensor * scale_out,
        ggml_tensor * hc_post, const ggml_tensor * rms, ggml_tensor * mul, ggml_tensor * qrot) {
    if (sigmoid == nullptr || scale_out == nullptr || hc_post == nullptr || rms == nullptr || mul == nullptr ||
        qrot == nullptr || hc_post->src[3] != nullptr) {
        return false;
    }
    if (scale_in != nullptr && ggml_get_op_params_f32(scale_in, 1) != 0.0f) {
        return false;
    }
    if (ggml_get_op_params_f32(scale_out, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];
    const ggml_tensor * logits   = scale_in ? scale_in->src[0] : sigmoid->src[0];
    if (mul->src[0] != rms && mul->src[1] != rms) {
        return false;
    }
    const ggml_tensor * norm_w = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];
    const int64_t K        = n_embd * hc;

    // types and shapes: weights [hc, nt], residual/res/xn [n_embd, hc, nt], x [n_embd, nt], norm_w [n_embd, hc]
    for (const ggml_tensor * t : { x, residual, logits, norm_w, (const ggml_tensor *) hc_post, rms,
                                   (const ggml_tensor *) mul, sigmoid, scale_out }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return false;
        }
    }
    if (scale_in != nullptr && (scale_in->type != GGML_TYPE_F32 || !ggml_are_same_shape(scale_in, sigmoid))) {
        return false;
    }
    if (logits->ne[0] != hc || logits->ne[1] != n_tokens || logits->ne[2] != 1 || logits->ne[3] != 1 ||
        !ggml_are_same_shape(sigmoid, scale_out) || sigmoid->ne[0] != hc || sigmoid->ne[1] != n_tokens) {
        return false;
    }
    if (x->ne[2] != 1 || x->ne[3] != 1 || residual->ne[0] != n_embd || residual->ne[2] != n_tokens || residual->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(hc_post) || !ggml_are_same_shape(hc_post, residual) || !ggml_are_same_shape(rms, hc_post) ||
        !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, rms)) {
        return false;
    }
    if (norm_w->ne[0] != n_embd || norm_w->ne[1] != hc || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }
    // decode band, whole 32-groups per stream, and the rms_norm vector-path block sizes (n_embd/4 <= 1024)
    const int64_t n4 = n_embd / 4;
    if (n_tokens < 1 || n_tokens > 64 || hc < 1 || hc > 16 || n_embd % 32 != 0 || n4 > 1024) {
        return false;
    }
    if (!ml8_qrot_g32_none_ok(qrot, K, n_tokens)) {
        return false;
    }
    // the quant input must be the mul's bytes in row-major [K, nt] order
    if (qrot->src[0]->data != mul->data) {
        return false;
    }
    // float4 access: 16-byte bases and row strides
    const int64_t sx1 = x->nb[1] / sizeof(float);
    const int64_t sr1 = residual->nb[1] / sizeof(float), sr2 = residual->nb[2] / sizeof(float);
    const int64_t sw1 = norm_w->nb[1] / sizeof(float);
    const int64_t sd1 = hc_post->nb[1] / sizeof(float), sd2 = hc_post->nb[2] / sizeof(float);
    const int64_t sn1 = mul->nb[1] / sizeof(float), sn2 = mul->nb[2] / sizeof(float);
    if (!ml8_ptr_aligned16(x->data) || !ml8_ptr_aligned16(residual->data) || !ml8_ptr_aligned16(norm_w->data) ||
        !ml8_ptr_aligned16(hc_post->data) || !ml8_ptr_aligned16(mul->data) || !ml8_ptr_aligned16(qrot->data) ||
        x->nb[1] % 16 != 0 || residual->nb[1] % 16 != 0 || residual->nb[2] % 16 != 0 || norm_w->nb[1] % 16 != 0 ||
        hc_post->nb[1] % 16 != 0 || hc_post->nb[2] % 16 != 0 || mul->nb[1] % 16 != 0 || mul->nb[2] % 16 != 0) {
        return false;
    }
    // other blocks may still read x/residual/logits/norm_w while one block writes: no aliasing with any output
    // (hc_post and mul against the inputs are checked by the caller's fusion memory-range check)
    for (const ggml_tensor * t : { x, residual, logits, norm_w, (const ggml_tensor *) hc_post, (const ggml_tensor *) mul }) {
        if (ml8_tensors_overlap(qrot, t)) {
            return false;
        }
    }

    const float gate_in  = scale_in ? ggml_get_op_params_f32(scale_in, 0) : 1.0f;
    const float gate_out = ggml_get_op_params_f32(scale_out, 0);
    const float eps      = ggml_get_op_params_f32(rms, 0);

    ggml_set_op_params_i32(qrot, ML8_QROT_OP_PARAM_FLAGS, 0);

    const dim3 grid((unsigned) (hc * n_tokens), 1, 1);
    cudaStream_t stream = ctx.stream();
#define ML8_HC_NQ_LAUNCH(BS)                                                                                      \
    ml8_hc_post_norm_qrot_kernel<BS><<<grid, BS, 0, stream>>>(                                                    \
        (const float *) x->data, (const float *) residual->data, (const float *) logits->data,                   \
        (const float *) norm_w->data, (float *) hc_post->data, (float *) mul->data, (int8_t *) qrot->data,        \
        (int) n_embd, (int) hc, sx1, sr1, sr2,                                                                    \
        (int64_t) (logits->nb[0] / sizeof(float)), (int64_t) (logits->nb[1] / sizeof(float)),                   \
        sw1, sd1, sd2, sn1, sn2, (int64_t) qrot->nb[1], (int) K, gate_in, gate_out, eps)
    // same block-size table as rms_norm_f32_dispatch's vector path (vpt = 1)
    if (n4 <= 32) {
        ML8_HC_NQ_LAUNCH(32);
    } else if (n4 <= 128) {
        ML8_HC_NQ_LAUNCH(128);
    } else if (n4 <= 256) {
        ML8_HC_NQ_LAUNCH(256);
    } else if (n4 <= 512) {
        ML8_HC_NQ_LAUNCH(512);
    } else {
        ML8_HC_NQ_LAUNCH(1024);
    }
#undef ML8_HC_NQ_LAUNCH
    CUDA_CHECK(cudaGetLastError());

    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "[hc-norm-qrot] fused hc_post+rms_norm*w+fp8 quant: n_embd=%lld hc=%lld rows=%lld pre_scale=%d\n",
                (long long) n_embd, (long long) hc, (long long) n_tokens, scale_in != nullptr ? 1 : 0);
    }
    g_hc_norm_qrot_count.fetch_add(1);
    return true;
}

// [SCALE ->] SILU -> G=32 quant. Grid (rows, ceil(n_groups/32)), 8 waves x 4 groups per block, lane layout of
// fp8_quant_pack32_kernel; the producer is evaluated per element with scale_unary_scale_f32's / op_silu's expression.
template <bool has_scale>
static __global__ void __launch_bounds__(256)
ml8_qrot_g32_silu_kernel(const float * __restrict__ x, const int64_t x_rs, const float s0, const float b0,
                         int8_t * __restrict__ y, const int K, const int n_groups) {
    const int  row   = blockIdx.x;
    const int  warp  = threadIdx.x >> 5;
    const int  lane  = threadIdx.x & 31;
    const int  sub   = lane >> 3;
    const int  q     = lane & 7;
    const int  g     = blockIdx.y * 32 + warp * 4 + sub;
    const bool valid = g < n_groups;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (valid) {
        const float * src = x + (int64_t) row * x_rs + (int64_t) g * 32 + 4 * q;
        float u[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (has_scale) {
                const float t = s0 * src[k] + b0;
                u[k] = ggml_cuda_op_silu_single(t);
            } else {
                u[k] = ggml_cuda_op_silu_single(src[k]);
            }
        }
        v = make_float4(u[0], u[1], u[2], u[3]);
    }
    float scale;
    const uint32_t packed = ml8_g32_quant4(v, &scale);
    if (!valid) {
        return;
    }
    const int row_out = K + n_groups * (int) sizeof(float);
    uint8_t * row_base = (uint8_t *) (y + (size_t) row * (size_t) row_out);
    reinterpret_cast<uint32_t *>(row_base)[g * 8 + q] = packed;
    if (q == 0) {
        reinterpret_cast<float *>(row_base + K)[g] = scale;
    }
}

bool ggml_cuda_op_qrot_g32_scale_silu(ggml_backend_cuda_context & ctx,
        const ggml_tensor * scale, const ggml_tensor * silu, ggml_tensor * qrot) {
    if (silu == nullptr || qrot == nullptr || qrot->src[0] != silu || silu->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * src = scale ? scale->src[0] : silu->src[0];
    if (src == nullptr || (scale != nullptr && (scale->type != GGML_TYPE_F32 || silu->src[0] != scale))) {
        return false;
    }
    const int64_t K      = silu->ne[0];
    const int64_t n_rows = ggml_nrows(silu);
    if (!ml8_qrot_g32_none_ok(qrot, K, n_rows) || !ggml_are_same_shape(src, silu) || n_rows > 65535) {
        return false;
    }
    int64_t rs = 0;
    if (!ml8_qrot_g32_row_src(src, K, n_rows, rs)) {
        return false;
    }
    // one block reads only its own row's groups, but other blocks may still read src
    if (ml8_tensors_overlap(qrot, src)) {
        return false;
    }
    const float s0 = scale ? ggml_get_op_params_f32(scale, 0) : 1.0f;
    const float b0 = scale ? ggml_get_op_params_f32(scale, 1) : 0.0f;

    ggml_set_op_params_i32(qrot, ML8_QROT_OP_PARAM_FLAGS, 0);

    const int  n_groups = (int) (K / 32);
    const dim3 grid((unsigned) n_rows, (unsigned) ((n_groups + 31) / 32), 1);
    if (scale) {
        ml8_qrot_g32_silu_kernel<true><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) src->data, rs, s0, b0, (int8_t *) qrot->data, (int) K, n_groups);
    } else {
        ml8_qrot_g32_silu_kernel<false><<<grid, 256, 0, ctx.stream()>>>(
            (const float *) src->data, rs, s0, b0, (int8_t *) qrot->data, (int) K, n_groups);
    }
    CUDA_CHECK(cudaGetLastError());

    static bool logged = false;
    if (!logged) {
        logged = true;
        fprintf(stderr, "[qrot-silu] fused %ssilu+fp8 quant: K=%lld rows=%lld\n", scale ? "scale+" : "",
                (long long) K, (long long) n_rows);
    }
    g_qrot_silu_count.fetch_add(1);
    return true;
}

// ggml_fp8_quant_rot_gated fallback: y[row, h*hd+d] = x * sigmoid(gate[row*nb2 + h*nb1 + d*4])
// into a scratch f32 buffer, used when the tiled gated kernel declines the shape.
static __global__ void ml8_qrot_apply_sigmoid_gate_kernel(
        const float * __restrict__ x, const char * __restrict__ gate, float * __restrict__ y,
        const int K, const int head_dim, const size_t nb1, const size_t nb2, const int64_t n_rows) {
    const int64_t row = blockIdx.y;
    if (row >= n_rows) return;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < K; k += gridDim.x * blockDim.x) {
        const int h = k / head_dim, d = k - h * head_dim;
        const float g = *(const float *) (gate + row * nb2 + (size_t) h * nb1 + (size_t) d * sizeof(float));
        y[row * K + k] = x[row * K + k] * (1.0f / (1.0f + expf(-g)));
    }
}

void ggml_cuda_op_fp8_quant_rot(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {

    const ggml_tensor * x   = dst->src[0];
    const ggml_tensor * h_a = dst->src[1];

    GGML_ASSERT(x != nullptr);
    // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 input, handled by a dedicated
    // branch below (V3/V4 kernels only -- see ml8_qrot_elem_to_float).
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == GGML_TYPE_I8);
    GGML_ASSERT(ggml_is_contiguous(x));

    const int32_t * pp     = (const int32_t *) dst->op_params;
    const int32_t   a_dim  = pp[0];
    const int32_t   b_dim  = pp[1];
    const int32_t   kind   = pp[2];
    const int32_t   G_raw  = pp[3];   // 0 = per-row (this mode), else the block width (32/128)
    GGML_ASSERT(G_raw == 0 || G_raw == 32 || G_raw == 128);

    const int64_t K = x->ne[0];
    const bool per_row = (G_raw == 0);
    // Per-row mode only needs K%32==0 (no scale-group alignment requirement);
    // the block-packing modes need K%G==0 for a whole number of groups.
    GGML_ASSERT(per_row ? (K % 32 == 0) : (K % G_raw == 0));
    const int64_t n_groups = per_row ? 0 : (K / G_raw);
    const int64_t row_out  = per_row ? (K + (int64_t) sizeof(float))
                                      : (K + n_groups * (int64_t) sizeof(float));
    GGML_ASSERT(dst->ne[0] == row_out);

    const int64_t n_rows = x->ne[1] * x->ne[2] * x->ne[3];
    GGML_ASSERT(dst->ne[1] == x->ne[1] && dst->ne[2] == x->ne[2] && dst->ne[3] == x->ne[3]);

    cudaStream_t stream = ctx.stream();

    // FLAG_TILED is a runtime marker on this tensor object. Clear it so a
    // reused graph node from a previous prefill cannot make a later
    // row-major (decode) write look tiled to the GEMM.
    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, 0);

    // ggml_fp8_quant_rot_gated (src[2] = strided gate view, op_params[5] = mode):
    // fold x * sigmoid(gate) into the load stage of the tiled kernel; otherwise
    // materialize the gated row into a pool scratch and continue on the plain paths.
    ggml_cuda_pool_alloc<float> gated_scratch(ctx.pool());
    ggml_tensor x_shadow; // must outlive the gate block below: x points at it for the rest of this function
    if (dst->src[2] != nullptr) {
        const ggml_tensor * gate = dst->src[2];
        GGML_ASSERT(x->type == GGML_TYPE_F32 && gate->type == GGML_TYPE_F32 && per_row);
        GGML_ASSERT(((const int32_t *) dst->op_params)[5] == GGML_FP8_QUANT_ROT_GATE_SIGMOID);
        const int head_dim = (int) gate->ne[0];
        const int n_heads  = (int) gate->ne[1];
        GGML_ASSERT((int64_t) head_dim * n_heads == K);
        bool tiled_ok = false;
        if (ggml_cuda_ml8_4_prefill_radiance_mode() != 0 && n_rows > ggml_cuda_ml8_4_decode_band_max_m() && (K % 16) == 0 &&
            kind != GGML_FP8_QUANT_ROT_KIND_NONE) {
            static const int tiled_env = [] { const char * e = std::getenv("MT_ML8_4_QROT_TILED"); return e ? std::atoi(e) : 0; }();
            if (tiled_env != 0) {
                uint8_t * a_tiled = (uint8_t *) dst->data;
                float   * a_scale = (float *) ((uint8_t *) dst->data + ml8_qrot_tiled_scale_offset(n_rows, K));
                tiled_ok = rdna4_ml8_qrot_gate_sigmoid_tiled(
                    (const float *) x->data, (const float *) gate->data, gate->nb[1], gate->nb[2], head_dim, n_heads,
                    (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER && h_a) ? (const void *) h_a->data : nullptr,
                    kind, a_dim, b_dim, (int) n_rows, a_tiled, a_scale, stream);
                if (tiled_ok) {
                    CUDA_CHECK(cudaGetLastError());
                    ggml_set_op_params_i32(dst, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
                    static bool logged = false;
                    if (!logged) { logged = true; fprintf(stderr, "[ml8-4][qrot-gate] fused sigmoid gate (tiled) K=%lld M=%lld\n", (long long) K, (long long) n_rows); }
                    return;
                }
            }
        }
        // fallback: gate into scratch, then the regular paths below read the scratch as x
        float * y = gated_scratch.alloc((size_t) n_rows * (size_t) K);
        const dim3 grid((unsigned) std::min<int64_t>((K + 255) / 256, 64), (unsigned) n_rows, 1);
        ml8_qrot_apply_sigmoid_gate_kernel<<<grid, 256, 0, stream>>>(
            (const float *) x->data, (const char *) gate->data, y, (int) K, head_dim, gate->nb[1], gate->nb[2], n_rows);
        CUDA_CHECK(cudaGetLastError());
        static bool logged_fb = false;
        if (!logged_fb) { logged_fb = true; fprintf(stderr, "[ml8-4][qrot-gate] sigmoid gate via scratch fallback K=%lld M=%lld\n", (long long) K, (long long) n_rows); }
        // shadow x with a scratch-backed view for the rest of this function
        x_shadow = *x;
        x_shadow.data = y;
        x = &x_shadow;
    }

    // TILED fast path (plain op, no norm fusion here -- norm_w=nullptr,
    // matching this op's own contract of never carrying a norm). f32/
    // per-row only; see ggml_cuda_ml8_qrot_try_tiled's own doc comment for
    // the full gating list (MT_ML8_4_PREFILL_RADIANCE, M>32 && M%16==0,
    // K%16==0, kind!=NONE, plus rdna4_ml8_qrot_tiled's own shape coverage).
    if (x->type == GGML_TYPE_F32 && per_row &&
        ggml_cuda_ml8_qrot_try_tiled(stream, dst, (const float *) x->data,
                                      (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER && h_a) ? (const void *) h_a->data : nullptr,
                                      kind, a_dim, b_dim, /*norm_w=*/nullptr, /*norm_eps=*/0.0f, K, n_rows)) {
        return;
    }

    // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 input only goes through the
    // Tin-templated V4/V3 per-row kernels -- V2 and the fused-fast-path
    // kernels below are float-only (out of scope for this phase; see the
    // report). supports_op (ggml-cuda.cu) restricts the bf16 dst-eligible
    // shapes it advertises to exactly what V4/V3 cover, so the GGML_ABORT
    // below is a defensive check, not an expected runtime path.
    if (x->type == GGML_TYPE_BF16) {
        GGML_ASSERT(per_row && "LLAMA_ACT_BF16 FP8_QUANT_ROT only supports per-row (G=0) mode");
        GGML_ASSERT(kind != GGML_FP8_QUANT_ROT_KIND_NONE && "LLAMA_ACT_BF16 FP8_QUANT_ROT requires a rotation kind");
        GGML_ASSERT((int64_t) a_dim * (int64_t) b_dim == K);
        uint8_t * out_qs    = (uint8_t *) dst->data;
        float   * out_scale = (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K);
        const bool kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
        if (kron) {
            GGML_ASSERT(h_a != nullptr && h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
            GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
        } else {
            GGML_ASSERT(kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD && h_a == nullptr);
        }
        const nv_bfloat16 * xb = (const nv_bfloat16 *) x->data;
        const float * h_ap = kron ? (const float *) h_a->data : nullptr;
        if (ml8_launch_qrot_v4<nv_bfloat16>(stream, kron, xb, h_ap, nullptr, 0.0f,
                                             out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (ml8_launch_qrot_v3<nv_bfloat16>(stream, kron, xb, h_ap,
                                             out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        GGML_ABORT("LLAMA_ACT_BF16 FP8_QUANT_ROT: no V3/V4 instantiation covers a_dim=%d b_dim=%d kind=%d "
                    "(supports_op should have kept this shape on the CPU backend)", a_dim, b_dim, kind);
    }

    // MAD-3xx round 4 (V2) — single fused kernel family for BOTH per-row
    // kinds, replacing all three round-3 paths below (kronecker fused,
    // block_hadamard fused, and the generic 3-launch chain block_hadamard's
    // large-K shapes fell back to). See ml8_fp8_qrot_v2_kernel's comment for
    // why its LDS is O(b_dim) instead of O(K) -- that's what lets it cover
    // the K=17408 shape the round-3 fused block_hadamard kernel couldn't.
    //
    // Traffic accounting for why this MUST stay a single launch with the
    // rotated row held on-chip (registers), not round-tripped through DRAM:
    // a K=17408, n_rows=2048 row is 42MB in / 10.5MB out (52.5MB "useful").
    // At the 600 GB/s effective floor that's an 87.5us budget. Any design
    // that re-reads X a second time (to avoid holding the rotated row
    // on-chip between the absmax pass and the quantize pass) already moves
    // >=84MB of physical traffic before even writing the output, which caps
    // effective throughput at <350 GB/s regardless of how fast the reads
    // are -- provably short of the target. So the row's rotated values must
    // survive on-chip (in per-thread registers here) from the absmax pass
    // straight into the quantize pass.
    //
    // Gate: KRONECKER needs a_dim<=16 (H_a register array, same bound the
    // round-3 kernel already had); BLOCK_HADAMARD needs a_dim<=160 (the V2
    // kernel's own register-array bound -- see ML8_QROT_V2_BLOCKHAD_MAX_A).
    // b_dim must be the power-of-two 16..1024 the FWHT butterfly requires.
    // Anything outside this (plus kind==NONE, which never rotates) falls
    // through to the round-3 paths below unchanged. MT_FP8_QROT_V2=0 forces
    // that fallback unconditionally, for A/B comparison against this kernel.
    if (per_row && !ggml_cuda_fp8_qrot_v2_disabled() &&
        b_dim >= 16 && b_dim <= 1024 && (b_dim & (b_dim - 1)) == 0 &&
        ((kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER && a_dim > 0 && a_dim <= 16) ||
         (kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD && a_dim > 0 && a_dim <= ML8_QROT_V2_BLOCKHAD_MAX_A))) {
        GGML_ASSERT((int64_t) a_dim * (int64_t) b_dim == K);
        uint8_t * out_qs    = (uint8_t *) dst->data;
        float   * out_scale = (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K);

        if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER) {
            GGML_ASSERT(h_a != nullptr && h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
            GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
        }
        if (!ggml_cuda_fp8_qrot_v3_disabled() &&
            ml8_launch_qrot_v4(stream, kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER,
                               (const float *) x->data, h_a ? (const float *) h_a->data : nullptr,
                               nullptr, 0.0f, out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (!ggml_cuda_fp8_qrot_v3_disabled() &&
            ml8_launch_qrot_v3(stream, kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER,
                               (const float *) x->data, h_a ? (const float *) h_a->data : nullptr,
                               out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows)) {
            CUDA_CHECK(cudaGetLastError());
            return;
        }

        if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER) {
            ml8_launch_qrot_v2<16, true>(
                stream, (const float *) x->data, (const float *) h_a->data,
                out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows);
        } else {
            GGML_ASSERT(h_a == nullptr);
            if (a_dim <= 16) {
                ml8_launch_qrot_v2<16, false>(
                    stream, (const float *) x->data, nullptr,
                    out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows);
            } else {
                ml8_launch_qrot_v2<ML8_QROT_V2_BLOCKHAD_MAX_A, false>(
                    stream, (const float *) x->data, nullptr,
                    out_qs, out_scale, (int) K, a_dim, b_dim, (int) n_rows);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // MAD-305 Phase 5 (round 3) — per-row (G=0) + KRONECKER fusion: skip the
    // separate FWHT + H_a^T launches (mt_turbo_fp8_fwht_kernel measured
    // 1.5s / 14427 calls on the router chain) entirely by reusing the
    // EXISTING ml8_fused_rot_quant_kernel (already the fused prologue for
    // ml8_mul_mat_core's h_a!=nullptr path): it does FWHT-over-a_dim-slices
    // + H_a^T-left-multiply + per-row absmax + e4m3 quantize in ONE launch,
    // and already produces the exact two outputs this contract needs
    // (uint8_t a_fp8[M,K] + separate float a_scale[M]) -- just point them at
    // dst->data and dst->data + n_rows*K instead of two ml8_mul_mat_core
    // scratch buffers. Gated identically to ggml_cuda_ml8_can_fuse_rot_mm's
    // existing LDS check (K fp32 dynamic + the kernel's 1024-fp32 static
    // reduce array must fit 64KB) and a_dim<=16 (its register array size);
    // kind==NONE has no rotation at all (this fused kernel unconditionally
    // rotates, so it cannot serve that case) and falls through to the
    // generic path below, which dispatches the vectorized
    // fp8_quant_pack_row_kernel above for per_row instead of a second
    // separate quantize launch. BLOCK_HADAMARD gets its OWN fused fast path
    // (ml8_fused_blockhad_quant_kernel) right below this one -- only an
    // over-large K (LDS budget) falls all the way through to generic.
    if (per_row && kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER && a_dim > 0 && a_dim <= 16 &&
        (size_t) K * sizeof(float) + 1024 * sizeof(float) <= 64 * 1024) {
        GGML_ASSERT(h_a != nullptr && h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
        GGML_ASSERT(b_dim >= 16 && b_dim <= 1024 && (b_dim & (b_dim - 1)) == 0);
        GGML_ASSERT((int64_t) a_dim * (int64_t) b_dim == K);
        GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);

        const dim3   grid((unsigned) n_rows, 1, 1);
        const dim3   block((unsigned) b_dim, 1, 1);
        const size_t lds_bytes = (size_t) K * sizeof(float);
        ml8_fused_rot_quant_kernel<<<grid, block, lds_bytes, stream>>>(
            (const float *) x->data,
            (const float *) h_a->data,
            (uint8_t *) dst->data,                                                  // a_fp8 [n_rows, K]
            (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K),        // a_scale [n_rows]
            (int) K, a_dim, b_dim, (int) n_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // MAD-3xx — per-row (G=0) + BLOCK_HADAMARD fusion, sibling of the
    // KRONECKER fast path above: reuses ml8_fused_blockhad_quant_kernel
    // (FWHT-per-a-slice + per-row absmax + e4m3 quantize in ONE launch, no
    // H_a leg) instead of the generic path's memcpy + mt_turbo_fp8_fwht +
    // fp8_quant_pack_row_kernel three-launch chain. No a_dim<=16 bound here
    // (see the kernel's own comment) — only the LDS budget gates it, same
    // check as the KRONECKER branch. An over-large K falls through to the
    // generic path below.
    if (per_row && kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD &&
        (size_t) K * sizeof(float) + 1024 * sizeof(float) <= 64 * 1024) {
        GGML_ASSERT(h_a == nullptr);
        GGML_ASSERT(b_dim >= 16 && b_dim <= 1024 && (b_dim & (b_dim - 1)) == 0);
        GGML_ASSERT(a_dim > 0 && (int64_t) a_dim * (int64_t) b_dim == K);

        const dim3   grid((unsigned) n_rows, 1, 1);
        const dim3   block((unsigned) b_dim, 1, 1);
        const size_t lds_bytes = (size_t) K * sizeof(float);
        ml8_fused_blockhad_quant_kernel<<<grid, block, lds_bytes, stream>>>(
            (const float *) x->data,
            (uint8_t *) dst->data,                                                  // a_fp8 [n_rows, K]
            (float *) ((uint8_t *) dst->data + (size_t) n_rows * (size_t) K),        // a_scale [n_rows]
            (int) K, a_dim, b_dim, (int) n_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // G=32 fused decode path (MT_ML8_QROT_G32_FUSED): one launch instead of the chain below
    // (memcpy + mt_turbo_fp8_fwht + [ml8_h_a_left_multiply_kernel] + fp8_quant_pack32_kernel).
    // Limited to small n_rows (decode) and K that fits the LDS row buffer. Same contiguity
    // requirement as the chain (ggml_is_contiguous(x) asserted above).
    if (G_raw == 32 && kind != GGML_FP8_QUANT_ROT_KIND_NONE && x->type == GGML_TYPE_F32 &&
        n_rows <= 64 && K <= 16384 && ml8_qrot_g32_fused_enabled()) {
        GGML_ASSERT(b_dim >= 16 && b_dim <= 1024 && (b_dim & (b_dim - 1)) == 0);
        GGML_ASSERT(a_dim > 0 && (int64_t) a_dim * (int64_t) b_dim == K);
        const bool kron = kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER;
        if (kron) {
            GGML_ASSERT(h_a != nullptr && h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
            GGML_ASSERT(a_dim <= 16 && "a_dim must fit the H_a^T register array");
            GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
        } else {
            GGML_ASSERT(kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD && h_a == nullptr);
        }
        const float * xf  = (const float *) x->data;
        const float * haf = kron ? (const float *) h_a->data : nullptr;
        int8_t *      out = (int8_t *) dst->data;
        const int     nr  = (int) n_rows;
        const int     Ki  = (int) K;
        ml8_qrot_g32_rows_run<ML8_QROT_G32_PRO_PLAIN>(stream, b_dim, xf, Ki, haf, out, a_dim, Ki, nr, kron,
                                                      ml8_qrot_g32_pro{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const float * rotated_src = (const float *) x->data;
    ggml_cuda_pool_alloc<float> z_buf(ctx.pool());

    if (kind != GGML_FP8_QUANT_ROT_KIND_NONE) {
        GGML_ASSERT(b_dim >= 16 && b_dim <= 1024 && (b_dim & (b_dim - 1)) == 0);
        GGML_ASSERT(a_dim > 0 && (int64_t) a_dim * (int64_t) b_dim == K);

        z_buf.alloc((size_t) n_rows * (size_t) K);
        CUDA_CHECK(cudaMemcpyAsync(z_buf.get(), x->data,
            (size_t) n_rows * (size_t) K * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        // Same FWHT primitive ggml_cuda_op_ml8_apply_rotation uses for both
        // the kronecker and block_hadamard H_b legs.
        CUDA_CHECK(mt_turbo_fp8_fwht(stream, z_buf.get(),
            (int) (n_rows * a_dim), b_dim, b_dim));

        if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER) {
            GGML_ASSERT(h_a != nullptr && h_a->type == GGML_TYPE_F32 && ggml_is_contiguous(h_a));
            GGML_ASSERT(a_dim <= 16 && "a_dim must fit ml8_h_a_left_multiply_kernel's register array");
            GGML_ASSERT(h_a->ne[0] == a_dim && h_a->ne[1] == a_dim);
            // In-place: ml8_h_a_left_multiply_kernel only reads/writes the
            // column its own thread owns (l = threadIdx.x), so z and y may
            // alias — see ggml_cuda_op_ml8_apply_rotation's out-of-place use
            // for the same kernel; aliasing here just skips one buffer.
            const dim3 grid((unsigned) n_rows, 1, 1);
            const dim3 block((unsigned) b_dim, 1, 1);
            ml8_h_a_left_multiply_kernel<<<grid, block, 0, stream>>>(
                z_buf.get(), (const float *) h_a->data, z_buf.get(), a_dim, b_dim);
            CUDA_CHECK(cudaGetLastError());
        } else {
            GGML_ASSERT(kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD);
            GGML_ASSERT(h_a == nullptr);
        }
        rotated_src = z_buf.get();
    } else {
        GGML_ASSERT(h_a == nullptr);
    }

    static const bool log_shapes = (std::getenv("FP8_B128_LOG") != nullptr);
    if (log_shapes) {
        static std::mutex log_mtx;
        static std::unordered_map<std::string, int> seen;
        char buf[96];
        std::snprintf(buf, sizeof(buf), "qrot/%d/%d/%d/%d", (int) n_rows, (int) K, (int) a_dim, kind);
        std::lock_guard<std::mutex> lk(log_mtx);
        if (seen.emplace(buf, 1).second) {
            fprintf(stderr, "[fp8_b128] FP8_QUANT_ROT rows=%d K=%d a_dim=%d b_dim=%d kind=%d\n",
                    (int) n_rows, (int) K, a_dim, b_dim, kind);
        }
    }

    if (per_row) {
        constexpr int THREADS = 256;
        const dim3 grid((unsigned) n_rows, 1, 1);
        const dim3 block(THREADS, 1, 1);
        fp8_quant_pack_row_kernel<THREADS><<<grid, block, 0, stream>>>(
            rotated_src, (int8_t *) dst->data, (int) K, (int) n_rows);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (G_raw == 32) {
        // 8 warps x 4 groups per block (see fp8_quant_pack32_kernel).
        ml8_qrot_pack32_launch(rotated_src, (int8_t *) dst->data, (int) n_rows, (int) K, (int) n_groups,
                               (int) kind, stream);
    } else {
        const dim3 grid((unsigned) n_rows, (unsigned) n_groups, 1);
        const dim3 block((unsigned) G_raw, 1, 1);
        fp8_quant_pack_kernel<128><<<grid, block, 0, stream>>>(
            rotated_src, (int8_t *) dst->data, (int) K, (int) n_groups);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ═════════════════════════════════════════════════════════════════════════
// FP8_B128 phase 2 — GGML_OP_FP8_MUL_MAT (design 4(b)).
// ═════════════════════════════════════════════════════════════════════════

// ML8_FP8 weight with few output rows (N <= 16, N % 16 != 0: the hc_*_inject [10240 -> 4] projections), which the
// rdna4 trfeed GEMM cannot tile. Same math as the CPU reference ggml_compute_forward_fp8_mul_mat (grouped activation
// contract): per 32-group, sum_i (e4m3(w)*w_scale) * e4m3(a) in i order, times the group's activation scale, summed
// over groups. One block per activation row; threads stride the groups and every thread accumulates all N outputs, so
// the row's activation bytes are read once. Only the cross-group summation order differs from the CPU.
template <int NMAX>
static __global__ void ml8_fp8_mul_mat_small_n_kernel(
        const block_ml8_fp8 * __restrict__ w, const int8_t * __restrict__ a, float * __restrict__ y,
        const int N, const int n_groups, const int64_t a_row_bytes) {
    const int64_t m = blockIdx.x;
    const uint8_t * a_qs    = (const uint8_t *) (a + m * a_row_bytes);
    const float   * a_scale = (const float *) (a + m * a_row_bytes + (int64_t) n_groups * QK_ML8_FP8);

    float acc[NMAX];
#pragma unroll
    for (int n = 0; n < NMAX; ++n) {
        acc[n] = 0.0f;
    }

    for (int g = threadIdx.x; g < n_groups; g += blockDim.x) {
        float av[QK_ML8_FP8];
#pragma unroll
        for (int i = 0; i < QK_ML8_FP8; ++i) {
            av[i] = ggml_cuda_e4m3fn_to_fp32(a_qs[(int64_t) g * QK_ML8_FP8 + i]);
        }
        const float as = a_scale[g];
#pragma unroll
        for (int n = 0; n < NMAX; ++n) {
            if (n < N) {
                const block_ml8_fp8 & b = w[(int64_t) n * n_groups + g];
                const float ws = __half2float(b.scale);
                float gsum = 0.0f;
#pragma unroll
                for (int i = 0; i < QK_ML8_FP8; ++i) {
                    gsum += (ggml_cuda_e4m3fn_to_fp32(b.qs[i]) * ws) * av[i];
                }
                acc[n] += gsum * as;
            }
        }
    }

    __shared__ float red[NMAX][32];
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
#pragma unroll
    for (int n = 0; n < NMAX; ++n) {
        const float v = warp_reduce_sum(acc[n]);
        if (lane == 0) {
            red[n][warp] = v;
        }
    }
    __syncthreads();
    const int n_warps = blockDim.x / WARP_SIZE;
    if (threadIdx.x < N) {
        float sum = 0.0f;
        for (int w_i = 0; w_i < n_warps; ++w_i) {
            sum += red[threadIdx.x][w_i];
        }
        y[m * N + threadIdx.x] = sum;
    }
}

// MT_ML8_FP8_SMALL_N_V1=1 selects the v1 kernel above; default is v2. Read once.
static bool ml8_fp8_small_n_use_v1() {
    static const bool use_v1 = [] {
        const char * e = std::getenv("MT_ML8_FP8_SMALL_N_V1");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return use_v1;
}

// v2: same math and output contract as v1, different work mapping. One block per activation row (256 threads = 8
// warps). Warp w walks groups g = w, w+8, ...; lane i owns element i of each 32-element group, so the activation bytes
// and each weight block's qs bytes are read coalesced across the warp, and the block's fp16 scale is a broadcast.
// Each lane accumulates its products in f32; the warp then reduces across lanes and the warps via shared memory.
template <int NMAX>
static __global__ void ml8_fp8_mul_mat_small_n_v2_kernel(
        const block_ml8_fp8 * __restrict__ w, const int8_t * __restrict__ a, float * __restrict__ y,
        const int N, const int n_groups, const int64_t a_row_bytes) { XGATE_SCOPE();  // GGML_HIP_XGATE
    const int64_t m = blockIdx.x;
    const uint8_t * a_qs    = (const uint8_t *) (a + m * a_row_bytes);
    const float   * a_scale = (const float *) (a + m * a_row_bytes + (int64_t) n_groups * QK_ML8_FP8);

    const int lane    = threadIdx.x % WARP_SIZE;
    const int warp    = threadIdx.x / WARP_SIZE;
    const int n_warps = blockDim.x / WARP_SIZE;

    float acc[NMAX];
#pragma unroll
    for (int n = 0; n < NMAX; ++n) {
        acc[n] = 0.0f;
    }

    // warp-uniform loop: all 32 lanes of a warp share g, so the shuffle reduction below is well-defined
    for (int g = warp; g < n_groups; g += n_warps) {
        const float av = ggml_cuda_e4m3fn_to_fp32(a_qs[(int64_t) g * QK_ML8_FP8 + lane]);
        const float as = a_scale[g];
#pragma unroll
        for (int n = 0; n < NMAX; ++n) {
            if (n < N) {
                const block_ml8_fp8 & b = w[(int64_t) n * n_groups + g];
                const float ws = __half2float(b.scale);
                acc[n] += (ggml_cuda_e4m3fn_to_fp32(b.qs[lane]) * ws) * av * as;
            }
        }
    }

    __shared__ float red[NMAX][32];
#pragma unroll
    for (int n = 0; n < NMAX; ++n) {
        const float v = warp_reduce_sum(acc[n]);
        if (lane == 0) {
            red[n][warp] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < N) {
        float sum = 0.0f;
        for (int w_i = 0; w_i < n_warps; ++w_i) {
            sum += red[threadIdx.x][w_i];
        }
        y[m * N + threadIdx.x] = sum;
    }
}

#if defined(GGML_HIP_R4D_FP8A8)
#include <cmath>
#include <memory>
#include <unordered_set>
// MT_ML8_FP8_RADIANCE=1 (default 0). A dense ML8_FP8 weight is converted IN PLACE to
// radiance's fp8a8 layout on its first matching call (see g_ml8_fp8_conv). Every later call
// of that weight runs radiance, for any M (nt_m16 for M <= 64, the 128x128 tile above).
// The converted layout fits the weight's own storage, so no second copy is kept; the trfeed
// repack copy (cache-copy path) is freed after conversion.
static int ml8_fp8_radiance_mode() {
    static const int mode = [] {
        const char * e = std::getenv("MT_ML8_FP8_RADIANCE");
        return e ? std::atoi(e) : 0;
    }();
    return mode;
}

// MT_ML8_FP8_RADIANCE_VRAM_RESERVE_MB (default 2048): free VRAM that must remain after any
// allocation this path makes (conversion temporaries, GEMM scratch).
static size_t ml8_fp8_rad_reserve_bytes() {
    static const size_t bytes = [] {
        const char * e = std::getenv("MT_ML8_FP8_RADIANCE_VRAM_RESERVE_MB");
        const long long mb = e ? std::atoll(e) : 2048;
        return (size_t) (mb < 0 ? 0 : mb) << 20;
    }();
    return bytes;
}

// MT_ML8_FP8_RADIANCE_PAD (default 1): convert weights whose K or N is not a multiple of 128
// (padded radiance layout). 0 keeps them on trfeed.
static bool ml8_fp8_radiance_pad_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_FP8_RADIANCE_PAD");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

// MT_ML8_FP8_RADIANCE_SKIP: '|'-separated weight-name substrings kept on trfeed (e.g.
// "attn_output|ssm_out": weights whose activations carry outliers that the per-128 activation
// requant loses). Unset = convert everything else the shape rules allow.
// WP_HC_FUSE_IMPL=radiance: the hc_{attn,ffn}_* mixing weights feed only the bf16 radiance HC read
// (hc-fuse/radiance/), so they skip the fp8a8 plane conversion (VRAM).
static bool ml8_fp8_hc_radiance_impl() {
#if defined(GGML_HIP_R4D_HC)
    const char * e = std::getenv("WP_HC_FUSE_IMPL");
    return e != nullptr && std::strcmp(e, "radiance") == 0;
#else
    return false;
#endif
}

static bool ml8_fp8_radiance_skipped(const char * name) {
    // WP_HC_DOWN_RADIANCE=1 (opt-in, read once): hc_{attn,ffn}_down weights are exempt from the
    // hc radiance-impl skip, so their unfused-chain GEMM can use radiance in decode. They are
    // always converted into their own buffer (never in place), see ml8_fp8_radiance_try.
    static const bool hc_down_radiance = [] {
        const char * e = std::getenv("WP_HC_DOWN_RADIANCE");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    if (ml8_fp8_hc_radiance_impl() && (std::strstr(name, "hc_attn_") != nullptr || std::strstr(name, "hc_ffn_") != nullptr)) {
        const bool is_hc_down = std::strstr(name, "hc_attn_down") != nullptr || std::strstr(name, "hc_ffn_down") != nullptr;
        if (!(hc_down_radiance && is_hc_down)) {
            return true;
        }
    }
    static const std::vector<std::string> pats = [] {
        std::vector<std::string> v;
        const char * e = std::getenv("MT_ML8_FP8_RADIANCE_SKIP");
        std::string s = e ? e : "";
        size_t p = 0;
        while (p <= s.size()) {
            const size_t q = s.find('|', p);
            std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
            if (!t.empty()) v.push_back(t);
            if (q == std::string::npos) break;
            p = q + 1;
        }
        return v;
    }();
    for (const std::string & t : pats) {
        if (std::strstr(name, t.c_str()) != nullptr) return true;
    }
    return false;
}

// WARN once per distinct reason that radiance declines.
static void ml8_fp8_rad_decline(const std::string & shape, const char * why) {
    static std::mutex mu;
    static std::unordered_set<std::string> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (!seen.insert(why).second) {
        return;
    }
    fprintf(stderr, "[ml8-fp8-radiance] WARN: declined %s: %s; using trfeed path (further declines for this reason are not logged)\n", shape.c_str(), why);
    fflush(stderr);
}

// Device-memory guard: true iff `need` more bytes fit with the reserve still free. Never
// allocates host or managed memory; a failed query is a decline.
static bool ml8_fp8_rad_vram_ok(size_t need, const std::string & shape) {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
        (void) cudaGetLastError();
        ml8_fp8_rad_decline(shape, "cudaMemGetInfo failed");
        return false;
    }
    if (fr >= need + ml8_fp8_rad_reserve_bytes()) {
        return true;
    }
    ml8_fp8_rad_decline(shape, "VRAM guard: not enough free device memory for conversion temporaries "
                               "above MT_ML8_FP8_RADIANCE_VRAM_RESERVE_MB (weight stays on trfeed)");
    return false;
}

static float ml8_fp8_rad_f16(uint16_t h) {
    const int s = h >> 15, ex = (h >> 10) & 31, m = h & 1023;
    float v = ex ? std::ldexp(1.0f + m / 1024.0f, ex - 15) : std::ldexp(m / 1024.0f, -14);
    return s ? -v : v;
}

// Host-side view of a weight's fp16 [K/32][N] scales: how far the 32-wide scales sit below
// their 128x128 block max (the requant's precision budget), and non-finite counts.
static std::string ml8_fp8_rad_scale_stats(const std::vector<uint16_t> & hs, int32_t N, int32_t K) {
    size_t n_ent = 0, below16 = 0, below256 = 0, nonfin = 0;
    const int nkb = K / 128, nrb = N / 128;
    for (uint16_t h : hs) nonfin += ((h >> 10) & 31) == 31;
    for (int rb = 0; rb < nrb; ++rb) {
        for (int kb = 0; kb < nkb; ++kb) {
            float bmax = 0.0f;
            for (int g = kb * 4; g < kb * 4 + 4; ++g)
                for (int n = rb * 128; n < rb * 128 + 128; ++n) {
                    const float s = ml8_fp8_rad_f16(hs[(size_t) g * N + n]);
                    if (std::isfinite(s)) bmax = std::max(bmax, s);
                }
            for (int g = kb * 4; g < kb * 4 + 4; ++g)
                for (int n = rb * 128; n < rb * 128 + 128; ++n) {
                    const float s = ml8_fp8_rad_f16(hs[(size_t) g * N + n]);
                    ++n_ent;
                    below16 += bmax > 0.0f && s < bmax / 16.0f;
                    below256 += bmax > 0.0f && s < bmax / 256.0f;
                }
        }
    }
    char buf[256];
    std::snprintf(buf, sizeof(buf), "32-scales below blockmax/16 %.2f%%, /256 %.2f%%, nonfinite %zu",
                  100.0 * (double) below16 / (double) (n_ent ? n_ent : 1),
                  100.0 * (double) below256 / (double) (n_ent ? n_ent : 1), nonfin);
    return buf;
}

// MT_ML8_FP8_RADIANCE_CHECK=1 (debug): on the conversion call of each weight, run today's
// trfeed GEMM on the same qrot output first (the weight's trfeed bytes are gone afterwards),
// then compare radiance's output with it and log one WARN per weight.
static bool ml8_fp8_radiance_check_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_FP8_RADIANCE_CHECK");
        return e != nullptr && std::atoi(e) == 1;
    }();
    return on;
}

struct ml8_fp8_rad_check_t {
    std::unique_ptr<ggml_cuda_pool_alloc<float>> ref;   // trfeed output, device
    std::vector<float> yt;                               // trfeed output, host
    std::string        scales;
    std::string        facts;
};

static void ml8_fp8_rad_check_before(ggml_backend_cuda_context & ctx, cudaStream_t stream,
                                     const ggml_tensor * w, const ggml_tensor * a,
                                     const ml8_weight_repack_t * repack, int32_t M, int32_t K, int32_t N,
                                     bool in_place, ml8_fp8_rad_check_t & st) {
    const int32_t n_groups = K / QK_ML8_FP8;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "weight=%s %s b_packed_is_w_data=%d repack_layout=%d (RDNA4=%d) | qrot op=%s kind=%d G=%d gate=%d "
        "out_dense=%d out_nb1=%zu out_ne0=%lld",
        in_place ? "in-place-registry" : "cache-copy-repack", w->name, (int) (repack->b_packed == w->data),
        (int) repack->layout, (int) ML8_FP8_GEMM_LAYOUT_RDNA4, ggml_op_name(a->op),
        (int) ggml_get_op_params_i32(a, 2), (int) ggml_get_op_params_i32(a, 3), (int) (a->src[2] != nullptr),
        (int) ggml_is_contiguous(a), (size_t) a->nb[1], (long long) a->ne[0]);
    st.facts = buf;

    st.ref = std::make_unique<ggml_cuda_pool_alloc<float>>(ctx.pool(), (size_t) M * (size_t) N);
    const hipError_t rc = rdna4_gemm_ml8fp8_blockscale(a->data, (int) a->nb[1], repack->b_packed,
                                                       repack->b_scale, st.ref->get(), M, N, K, stream);
    GGML_ASSERT(rc == hipSuccess && "ml8-fp8-radiance-check: trfeed reference GEMM failed");

    const size_t ny = (size_t) M * (size_t) N;
    st.yt.resize(ny);
    std::vector<uint16_t> hs((size_t) n_groups * (size_t) N);
    std::vector<uint8_t>  ha(ggml_nbytes(a));
    CUDA_CHECK(cudaMemcpyAsync(st.yt.data(), st.ref->get(), ny * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(hs.data(), repack->b_scale, hs.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ha.data(), a->data, ha.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    size_t nf_act = 0;
    const int ng = (int) n_groups;
    for (int64_t m = 0; m < M; ++m) {
        for (int g = 0; g < ng; ++g) {
            float s;
            std::memcpy(&s, ha.data() + (size_t) m * a->nb[1] + (size_t) K + (size_t) g * 4, 4);
            nf_act += !std::isfinite(s);
        }
    }
    st.scales = ml8_fp8_rad_scale_stats(hs, N, K);
    char abuf[128];
    std::snprintf(abuf, sizeof(abuf), " | qrot output 32-scales nonfinite %zu", nf_act);
    st.scales += abuf;
}

static void ml8_fp8_rad_check_after(cudaStream_t stream, const ggml_tensor * dst, const ggml_tensor * w,
                                    int32_t M, int32_t K, int32_t N, ml8_fp8_rad_check_t & st) {
    const size_t ny = (size_t) M * (size_t) N;
    std::vector<float> yr(ny);
    CUDA_CHECK(cudaMemcpyAsync(yr.data(), dst->data, ny * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    size_t nf_rad = 0, nf_ref = 0;
    double maxref = 0.0, maxdiff = 0.0, sse = 0.0, ssr = 0.0;
    size_t worst = 0;
    for (size_t i = 0; i < ny; ++i) {
        nf_rad += !std::isfinite(yr[i]);
        nf_ref += !std::isfinite(st.yt[i]);
        const double r = st.yt[i];
        const double d = std::isfinite(yr[i]) ? std::fabs((double) yr[i] - r) : INFINITY;
        if (std::isfinite(r)) maxref = std::max(maxref, std::fabs(r));
        if (!(d <= maxdiff)) { maxdiff = d; worst = i; }
        sse += d * d;
        ssr += r * r;
    }
    const size_t wr = worst / (size_t) N, wc = worst % (size_t) N;
    fprintf(stderr, "[ml8-fp8-radiance-check] facts %s N=%d K=%d M=%d: %s\n",
            w->name, N, K, M, st.facts.c_str());
    fprintf(stderr,
        "[ml8-fp8-radiance-check] WARN %s N=%d K=%d M=%d: max|rad-ref|/max|ref|=%.3e rms=%.3e "
        "worst=(row %zu, col %zu) rad=%g ref=%g | nonfinite rad=%zu ref=%zu | %s\n",
        w->name, N, K, M, maxdiff / (maxref > 0.0 ? maxref : 1.0),
        std::sqrt(sse / (ssr > 0.0 ? ssr : 1.0)), wr, wc, (double) yr[worst], (double) st.yt[worst],
        nf_rad, nf_ref, st.scales.c_str());
    fflush(stderr);
}

// Returns true iff radiance computed dst (caller must return). false = the existing trfeed
// path runs (only for a weight that has not been converted; a converted weight never falls back).
static bool ml8_fp8_radiance_try_impl(ggml_backend_cuda_context & ctx, cudaStream_t stream,
                                 ggml_tensor * dst, const ggml_tensor * w, const ggml_tensor * a,
                                 int32_t M, int32_t K, int32_t N) {
    if (ml8_fp8_radiance_mode() == 0) {
        return false;
    }
    const std::string shape = std::string(w->name) + " N=" + std::to_string(N) +
                              " K=" + std::to_string(K) + " M=" + std::to_string(M);
    const bool converted = ml8_fp8_is_converted(w->data);

    // The conversion allocates and synchronizes, which a capturing stream (HIP graph capture) forbids:
    // an unconverted weight stays on trfeed for a captured call and converts on its next eager call.
    if (!converted) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
            return false;
        }
    }

    // Activation preconditions: the qrot's own output, the per-32 e4m3 + f32-scale rows.
    const char * why = nullptr;
    // A scheduler input copy of the qrot feeding this weight (name "<backend>#<w'>.qrot#<n>", op NONE, same bytes;
    // w' may be a sibling weight, e.g. ffn_gate/ffn_up share one memoized qrot named after whichever built it). The
    // memo shares a qrot only between identical recipes (kind, rotation, G), and a converted weight was converted only
    // by a KIND_NONE, G=32, ungated qrot, so the copy on this weight's input edge carries exactly the activation
    // radiance takes. Happens when the qrot runs on another device than its consumer (multi-device split graphs, e.g.
    // seq lanes with the spine on one GPU and experts on another). The layout checks below still apply.
    bool qrot_copy = false;
    if (converted && a->op == GGML_OP_NONE && a->type == GGML_TYPE_I8) {
        const char * q = strstr(a->name, ".qrot#");
        qrot_copy = q != nullptr && strchr(a->name, '#') != nullptr && strchr(a->name, '#') < q;
    }
    if (qrot_copy) {
        // fall through to the layout checks below
    } else if (a->op != GGML_OP_FP8_QUANT_ROT) {
        why = "activation is not a GGML_OP_FP8_QUANT_ROT node";
    } else if (ggml_get_op_params_i32(a, 2) != GGML_FP8_QUANT_ROT_KIND_NONE || ggml_get_op_params_i32(a, 3) != 32) {
        why = "qrot is not kind NONE with G=32 (rotated activation)";
    } else if (a->src[2] != nullptr) {
        why = "gated qrot";
    }
    if (why != nullptr) {
        // reported below
    } else if (!ggml_is_contiguous(a) || a->ne[0] != K + (K / 32) * 4 ||
               (int64_t) a->ne[1] * a->ne[2] * a->ne[3] != (int64_t) M) {
        why = "qrot output is not dense [K + K/8, M]";
    } else if (!ml8fp8_radiance_accepts(M, K, N)) {
        why = "K is not a multiple of 32 or N is not a multiple of 16";
    } else if ((K % 128 != 0 || N % 128 != 0) && !ml8_fp8_radiance_pad_enabled()) {
        why = "padded shape and MT_ML8_FP8_RADIANCE_PAD=0";
    } else if (!converted && ml8_fp8_radiance_skipped(w->name)) {
        why = "name matches MT_ML8_FP8_RADIANCE_SKIP";
    }
    if (why != nullptr) {
        if (converted) {
            GGML_ABORT("ml8-fp8-radiance: converted weight %s called with an activation radiance cannot take (%s); "
                       "its trfeed bytes are gone, so there is no fallback [activation op=%s name='%s' type=%s ne0=%lld]",
                       w->name, why, ggml_op_desc(a), a->name, ggml_type_name(a->type), (long long) a->ne[0]);
        }
        ml8_fp8_rad_decline(shape, why);
        return false;
    }

    // Radiance layout sizes, padded to 128 (K, N not multiples of 128 are padded with zeros).
    const size_t wq_bytes = ml8fp8_radiance_wq_bytes(N, K);
    const size_t ws_bytes = ml8fp8_radiance_ws_bytes(N, K);
    const size_t sbytes   = ml8fp8_radiance_scratch_bytes(M, K, N);
    // The trfeed weight's own storage: K*N e4m3 bytes + (K/32)*N fp16 scales. The radiance layout
    // is written over it only when it fits; otherwise it lives in its own device buffer.
    const size_t trfeed_bytes = (size_t) K * (size_t) N + (size_t) (K / 32) * (size_t) N * sizeof(uint16_t);
    const bool   fits_in_place = wq_bytes + ws_bytes <= trfeed_bytes;

    if (!converted) {
        // An hc weight feeding the HC radiance read needs its original bytes: it may only be
        // converted into its own buffer. Declined before any allocation or write.
        if (ml8_fp8_hc_radiance_impl() &&
            (std::strstr(w->name, "hc_attn_") != nullptr || std::strstr(w->name, "hc_ffn_") != nullptr) &&
            fits_in_place) {
            ml8_fp8_rad_decline(shape, "hc weight would be converted in place (the HC radiance read needs its original bytes)");
            return false;
        }
        // Conversion temporaries: the radiance repack target (wq + ws) and, for a cache-copy
        // weight, the trfeed cache copy built by get_or_repack below. Checked before any allocation.
        if (!ml8_fp8_rad_vram_ok(2 * wq_bytes + ws_bytes + sbytes, shape)) {
            return false;
        }
        const ml8_weight_repack_t * repack = ggml_cuda_ml8_fp8_get_or_repack(stream, w);
        if (repack == nullptr || repack->layout != ML8_FP8_GEMM_LAYOUT_RDNA4) {
            ml8_fp8_rad_decline(shape, "no RDNA4 trfeed repack to convert from");
            return false;
        }
        const bool in_place = ggml_cuda_ml8_inplace_is_packed(w->data);
        const bool check = ml8_fp8_radiance_check_enabled();
        ml8_fp8_rad_check_t chk;
        if (check) {
            ml8_fp8_rad_check_before(ctx, stream, w, a, repack, M, K, N, in_place, chk);
        }

        void * rad_buf = nullptr;
        if (fits_in_place) {
            ggml_cuda_pool_alloc<uint8_t> wq_tmp(ctx.pool(), wq_bytes);
            ggml_cuda_pool_alloc<uint8_t> ws_tmp(ctx.pool(), ws_bytes);
            if (!ml8fp8_radiance_repack(repack->b_packed, repack->b_scale, N, K, wq_tmp.get(), ws_tmp.get(), stream)) {
                ml8_fp8_rad_decline(shape, "radiance weight repack declined");
                return false;
            }
            // The repack has read the trfeed bytes (stream-ordered); now overwrite them. The radiance
            // layout is wq then ws; ws lands on the trfeed fp16 scale plane, which is smaller than
            // it is (K*N/16 bytes vs ws_bytes), and an in-place weight's own packed bytes end there.
            CUDA_CHECK(cudaMemcpyAsync(w->data, wq_tmp.get(), wq_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync((uint8_t *) w->data + wq_bytes, ws_tmp.get(), ws_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            // Padded layout (K or N not a multiple of 128): larger than the trfeed bytes, so it gets
            // its own device buffer, kept until the weight's range is forgotten. The repack writes it
            // directly (its sources are the trfeed bytes, a different allocation).
            if (cudaMalloc(&rad_buf, wq_bytes + ws_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                ml8_fp8_rad_decline(shape, "cudaMalloc for the padded radiance weight failed");
                return false;
            }
            if (!ml8fp8_radiance_repack(repack->b_packed, repack->b_scale, N, K, rad_buf,
                                        (uint8_t *) rad_buf + wq_bytes, stream)) {
                cudaFree(rad_buf);
                ml8_fp8_rad_decline(shape, "radiance weight repack declined");
                return false;
            }
        }

        if (!in_place) {
            // Cache-copy weight: its trfeed copy is no longer needed.
            std::lock_guard<std::mutex> lock(g_ml8_fp8_cache_mu);
            auto it = g_ml8_fp8_cache.find(w->data);
            if (it != g_ml8_fp8_cache.end()) {
                cudaFree(it->second.info.b_packed);
                cudaFree(it->second.info.b_scale);
                g_ml8_fp8_cache.erase(it);
            }
        }
        {
            std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
            g_ml8_fp8_conv[w->data] = ml8_fp8_conv_t{ N, K, false, rad_buf };
        }

        const uint8_t * wq_p = rad_buf != nullptr ? (const uint8_t *) rad_buf : (const uint8_t *) w->data;
        ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), sbytes);
        const bool ok = ml8fp8_radiance_gemm(M, K, N, (const uint8_t *) a->data, (int) a->nb[1],
                                             wq_p, wq_p + wq_bytes, (float *) dst->data,
                                             scratch.get(), sbytes, stream);
        GGML_ASSERT(ok && "ml8fp8_radiance_gemm declined after its shape check");
        if (check) {
            ml8_fp8_rad_check_after(stream, dst, w, M, K, N, chk);
            std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
            g_ml8_fp8_conv[w->data].checked = true;
        }
        static bool engaged = false;   // read and written under g_ml8_fp8_conv_mu
        {
            std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
            if (!engaged) {
                engaged = true;
                fprintf(stderr, "[ml8-fp8-radiance] WARN: engaged: first weight converted in place (%s); "
                                "radiance fp8a8 GEMM active for all M\n", shape.c_str());
                fflush(stderr);
            }
        }
        return true;
    }

    // Converted weight: radiance only. Its wq is at data[0, wq_bytes) and ws right after it, or,
    // for a padded layout, in the registry's own buffer.
    void * rad_buf = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
        auto it = g_ml8_fp8_conv.find(w->data);
        if (it != g_ml8_fp8_conv.end()) {
            rad_buf = it->second.rad;
        }
    }
    const uint8_t * wq_p = rad_buf != nullptr ? (const uint8_t *) rad_buf : (const uint8_t *) w->data;
    // No VRAM guard here: the scratch comes from the backend pool, which usually already holds it
    // cached (cudaMemGetInfo does not see pool-cached memory as free), and a converted weight has
    // no trfeed fallback. The guard protects conversions only.
    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), sbytes);
    const bool ok = ml8fp8_radiance_gemm(M, K, N, (const uint8_t *) a->data, (int) a->nb[1], wq_p,
                                         wq_p + wq_bytes, (float *) dst->data,
                                         scratch.get(), sbytes, stream);
    GGML_ASSERT(ok && "ml8fp8_radiance_gemm declined after its shape check");
    return true;
}

// WP_HIP_GRAPH_RADIANCE_EAGER_FIRST=1 (default off): a HIP graph is never captured over an
// ML8_FP8 weight that radiance could still convert (it would bake the trfeed kernel, and a later
// eager conversion in place would make the replayed graph read radiance bytes as trfeed). Weights
// whose eager attempt declined are recorded here and are then capturable (trfeed forever).
static std::mutex g_ml8_fp8_rad_declined_mu;
static std::unordered_set<const void *> g_ml8_fp8_rad_declined;

static bool ml8_fp8_radiance_try(ggml_backend_cuda_context & ctx, cudaStream_t stream,
                                 ggml_tensor * dst, const ggml_tensor * w, const ggml_tensor * a,
                                 int32_t M, int32_t K, int32_t N) {
    const bool r = ml8_fp8_radiance_try_impl(ctx, stream, dst, w, a, M, K, N);
    if (!r && ml8_fp8_radiance_mode() != 0 && !ml8_fp8_is_converted(w->data)) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &capture) == cudaSuccess && capture == cudaStreamCaptureStatusNone) {
            std::lock_guard<std::mutex> lock(g_ml8_fp8_rad_declined_mu);
            g_ml8_fp8_rad_declined.insert(w->data);
        }
    }
    return r;
}

// Conversion only (no GEMM): the converter body of ml8_fp8_radiance_try for a weight that is not
// converted yet. Used by the hc-fuse entry points (ggml-cuda/hc-fuse), which never run a mul_mat
// on their weights. Allocates and syncs: eager only.
static bool ml8_fp8_radiance_convert_only(ggml_backend_cuda_context & ctx, cudaStream_t stream,
                                          const ggml_tensor * w) {
    const int32_t N = (int32_t) w->ne[1];
    const int32_t K = (int32_t) w->ne[0];
    const std::string shape = std::string(w->name) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
    const size_t wq_bytes = ml8fp8_radiance_wq_bytes(N, K);
    const size_t ws_bytes = ml8fp8_radiance_ws_bytes(N, K);
    const size_t trfeed_bytes = (size_t) K * (size_t) N + (size_t) (K / 32) * (size_t) N * sizeof(uint16_t);
    const bool   fits_in_place = wq_bytes + ws_bytes <= trfeed_bytes;

    if (!ml8_fp8_rad_vram_ok(2 * wq_bytes + ws_bytes, shape)) {
        return false;
    }
    const ml8_weight_repack_t * repack = ggml_cuda_ml8_fp8_get_or_repack(stream, w);
    if (repack == nullptr || repack->layout != ML8_FP8_GEMM_LAYOUT_RDNA4) {
        ml8_fp8_rad_decline(shape, "no RDNA4 trfeed repack to convert from");
        return false;
    }
    const bool in_place = ggml_cuda_ml8_inplace_is_packed(w->data);

    void * rad_buf = nullptr;
    if (fits_in_place) {
        ggml_cuda_pool_alloc<uint8_t> wq_tmp(ctx.pool(), wq_bytes);
        ggml_cuda_pool_alloc<uint8_t> ws_tmp(ctx.pool(), ws_bytes);
        if (!ml8fp8_radiance_repack(repack->b_packed, repack->b_scale, N, K, wq_tmp.get(), ws_tmp.get(), stream)) {
            ml8_fp8_rad_decline(shape, "radiance weight repack declined");
            return false;
        }
        CUDA_CHECK(cudaMemcpyAsync(w->data, wq_tmp.get(), wq_bytes, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync((uint8_t *) w->data + wq_bytes, ws_tmp.get(), ws_bytes, cudaMemcpyDeviceToDevice, stream));
    } else {
        if (cudaMalloc(&rad_buf, wq_bytes + ws_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            ml8_fp8_rad_decline(shape, "cudaMalloc for the padded radiance weight failed");
            return false;
        }
        if (!ml8fp8_radiance_repack(repack->b_packed, repack->b_scale, N, K, rad_buf,
                                    (uint8_t *) rad_buf + wq_bytes, stream)) {
            cudaFree(rad_buf);
            ml8_fp8_rad_decline(shape, "radiance weight repack declined");
            return false;
        }
    }

    if (!in_place) {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_cache_mu);
        auto it = g_ml8_fp8_cache.find(w->data);
        if (it != g_ml8_fp8_cache.end()) {
            cudaFree(it->second.info.b_packed);
            cudaFree(it->second.info.b_scale);
            g_ml8_fp8_cache.erase(it);
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
        g_ml8_fp8_conv[w->data] = ml8_fp8_conv_t{ N, K, false, rad_buf };
    }
    return true;
}
#endif // GGML_HIP_R4D_FP8A8

// ---- hc-fuse entry points (ggml-cuda/hc-fuse/hc-fuse.cu) -----------------------------------
// The fused HC read ops (GGML_OP_HC_READ_DOWN / _MIX) read their ML8_FP8 weights in radiance's
// fp8a8 layout (N >= 16), converted by the same code as the mul_mat path. Four entry points:
//   enabled():  MT_ML8_FP8_RADIANCE is set (deterministic, env only).
//   eligible(): deterministic (env, type, shape, name rules); the same gate the conversion applies.
//   lookup():   converted pointers if the weight is already converted. No side effects.
//   ensure():   lookup, converting on first use. Eager only (allocates, syncs).
bool ggml_cuda_ml8_fp8_radiance_enabled(void) {
#if defined(GGML_HIP_R4D_FP8A8)
    return ml8_fp8_radiance_mode() != 0;
#else
    return false;
#endif
}

bool ggml_cuda_ml8_fp8_radiance_eligible(const ggml_tensor * w);
// True iff a graph may be captured over this FP8_MUL_MAT node (see g_ml8_fp8_rad_declined).
// Opt-in via WP_HIP_GRAPH_RADIANCE_EAGER_FIRST=1; otherwise always true (old behaviour).
bool ggml_cuda_ml8_fp8_radiance_capture_ok(const ggml_tensor * node) {
#if defined(GGML_HIP_R4D_FP8A8)
    static const bool on = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_RADIANCE_EAGER_FIRST");
        return e != nullptr && e[0] == '1';
    }();
    if (!on || ml8_fp8_radiance_mode() == 0 || node->op != GGML_OP_FP8_MUL_MAT) {
        return true;
    }
    const ggml_tensor * w = node->src[0];
    if (w == nullptr || w->type != GGML_TYPE_ML8_FP8 || !ggml_cuda_ml8_fp8_radiance_eligible(w)) {
        return true;
    }
    if (ml8_fp8_is_converted(w->data)) {
        return true;
    }
    std::lock_guard<std::mutex> lock(g_ml8_fp8_rad_declined_mu);
    return g_ml8_fp8_rad_declined.count(w->data) != 0;
#else
    GGML_UNUSED(node);
    return true;
#endif
}

bool ggml_cuda_ml8_fp8_radiance_eligible(const ggml_tensor * w) {
#if defined(GGML_HIP_R4D_FP8A8)
    if (w->type != GGML_TYPE_ML8_FP8 || ml8_fp8_radiance_mode() == 0) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1];
    if (K % 32 != 0 || N % 16 != 0) {
        return false;
    }
    if ((K % 128 != 0 || N % 128 != 0) && !ml8_fp8_radiance_pad_enabled()) {
        return false;
    }
    if (ml8_fp8_radiance_skipped(w->name)) {
        return false;
    }
    return ml8fp8_radiance_accepts(1, (int) K, (int) N);
#else
    GGML_UNUSED(w);
    return false;
#endif
}

bool ggml_cuda_ml8_fp8_radiance_lookup(const ggml_tensor * w, const uint8_t ** wq, const uint8_t ** ws) {
#if defined(GGML_HIP_R4D_FP8A8)
    std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
    auto it = g_ml8_fp8_conv.find(w->data);
    if (it == g_ml8_fp8_conv.end()) {
        return false;
    }
    const size_t wq_bytes = ml8fp8_radiance_wq_bytes(it->second.N, it->second.K);
    const uint8_t * base = it->second.rad != nullptr ? (const uint8_t *) it->second.rad : (const uint8_t *) w->data;
    *wq = base;
    *ws = base + wq_bytes;
    return true;
#else
    GGML_UNUSED(w); GGML_UNUSED(wq); GGML_UNUSED(ws);
    return false;
#endif
}

bool ggml_cuda_ml8_fp8_radiance_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                                       const uint8_t ** wq, const uint8_t ** ws) {
#if defined(GGML_HIP_R4D_FP8A8)
    if (ggml_cuda_ml8_fp8_radiance_lookup(w, wq, ws)) {
        return true;
    }
    if (!ggml_cuda_ml8_fp8_radiance_eligible(w)) {
        return false;
    }
    if (!ml8_fp8_radiance_convert_only(ctx, ctx.stream(), w)) {
        return false;
    }
    return ggml_cuda_ml8_fp8_radiance_lookup(w, wq, ws);
#else
    GGML_UNUSED(ctx); GGML_UNUSED(w); GGML_UNUSED(wq); GGML_UNUSED(ws);
    return false;
#endif
}

// ---- offline converter / pre-converted load (tools/ml8-radiance-convert) ----------------------
// A weight converted in place (wq + ws fit the trfeed storage K*N + (K/32)*N*2) keeps its own GGUF
// payload: radiance bytes at data[0, wq+ws), zero-filled to the tensor size. A padded weight
// (K or N not a multiple of 128) needs more bytes: its radiance bytes ship as an auxiliary GGUF
// tensor (the loader hands them to ggml_cuda_ml8_fp8_radiance_aux_provide by weight name) and
// its own payload stays the original ML8 bytes.
bool ggml_cuda_ml8_fp8_radiance_offline_plan(const ggml_tensor * w, size_t * wq_bytes, size_t * ws_bytes, bool * in_place) {
#if defined(GGML_HIP_R4D_FP8A8)
    if (!ggml_cuda_ml8_fp8_radiance_eligible(w) || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    const size_t wq = ml8fp8_radiance_wq_bytes(N, K);
    const size_t ws = ml8fp8_radiance_ws_bytes(N, K);
    const size_t trfeed = (size_t) K * (size_t) N + (size_t) (K / 32) * (size_t) N * sizeof(uint16_t);
    if (wq_bytes) *wq_bytes = wq;
    if (ws_bytes) *ws_bytes = ws;
    if (in_place) *in_place = wq + ws <= trfeed;
    return true;
#else
    GGML_UNUSED(w); GGML_UNUSED(wq_bytes); GGML_UNUSED(ws_bytes); GGML_UNUSED(in_place);
    return false;
#endif
}

// Converts one raw GGUF ML8_FP8 weight (host bytes, ggml_nbytes(w)) to radiance layout on `device`.
// Uses the loader's own upload (ggml_cuda_ml8_inplace_set, the trfeed pack) and the runtime's
// converter body (ml8_fp8_radiance_convert_only), so the bytes are the runtime's bytes.
// out receives wq then ws (plan's sizes). For in-place weights out may alias raw.
bool ggml_cuda_ml8_fp8_radiance_offline_convert(int device, const ggml_tensor * w, const void * raw, void * out) {
#if defined(GGML_HIP_R4D_FP8A8)
    size_t wq_bytes = 0, ws_bytes = 0;
    if (!ggml_cuda_ml8_fp8_radiance_offline_plan(w, &wq_bytes, &ws_bytes, nullptr)) {
        return false;
    }
    static std::unique_ptr<ggml_backend_cuda_context> ctx;
    if (!ctx) {
        ctx = std::make_unique<ggml_backend_cuda_context>(device);
    }
    GGML_ASSERT(ctx->device == device && "ggml_cuda_ml8_fp8_radiance_offline_convert: one device per process");
    ggml_cuda_set_device(device);
    const size_t nbytes = ggml_nbytes(w);
    void * dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, nbytes));
    ggml_tensor t = *w;
    t.data = dev;
    t.buffer = nullptr;
    t.view_src = nullptr;
    t.view_offs = 0;
    t.flags &= ~GGML_TENSOR_FLAG_ML8_RADIANCE_PRE;
    cudaStream_t st = ctx->stream();
    if (ggml_cuda_ml8_inplace_eligible(&t)) {
        ggml_cuda_ml8_inplace_set(st, &t, raw, 0, nbytes, 1, nbytes, nbytes);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dev, raw, nbytes, cudaMemcpyHostToDevice, st));
    }
    bool ok = ml8_fp8_radiance_convert_only(*ctx, st, &t);
    if (ok) {
        const uint8_t * wq = nullptr;
        const uint8_t * ws = nullptr;
        ok = ggml_cuda_ml8_fp8_radiance_lookup(&t, &wq, &ws) && ws == wq + wq_bytes;
        if (ok) {
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(out, wq, wq_bytes + ws_bytes, cudaMemcpyDeviceToHost));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    ggml_cuda_ml8_inplace_forget_range(dev, nbytes);   // also drops the registry entry (and a padded rad buffer) and staging
    (void) cudaFree(dev);
    return ok;
#else
    GGML_UNUSED(device); GGML_UNUSED(w); GGML_UNUSED(raw); GGML_UNUSED(out);
    return false;
#endif
}

// Aux radiance bytes of padded pre-converted weights, by weight name. Provided by the loader before
// upload; consumed (erased) by preconverted_note when the weight is first set.
static std::mutex g_ml8_rad_aux_mu;
static std::unordered_map<std::string, std::pair<const void *, size_t>> g_ml8_rad_aux;

void ggml_cuda_ml8_fp8_radiance_aux_provide(const char * name, const void * host, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_ml8_rad_aux_mu);
    g_ml8_rad_aux[name] = { host, bytes };
}

// Called by the CUDA buffer's set_tensor paths after a plain copy. A tensor flagged
// GGML_TENSOR_FLAG_ML8_RADIANCE_PRE is registered as converted so ml8_fp8_radiance_try runs it
// directly: in place (its payload holds wq then ws) or from its provided aux bytes (padded).
// Called on the tensor's device (the set paths set it).
void ggml_cuda_ml8_fp8_radiance_preconverted_note(const ggml_tensor * w) {
#if defined(GGML_HIP_R4D_FP8A8)
    if (!(w->flags & GGML_TENSOR_FLAG_ML8_RADIANCE_PRE)) {
        return;
    }
    GGML_ASSERT(w->type == GGML_TYPE_ML8_FP8 && ml8_fp8_radiance_mode() != 0 &&
                "pre-converted ML8_FP8 weight needs MT_ML8_FP8_RADIANCE=1");
    const int32_t N = (int32_t) w->ne[1];
    const int32_t K = (int32_t) w->ne[0];
    const size_t  wq = ml8fp8_radiance_wq_bytes(N, K);
    const size_t  ws = ml8fp8_radiance_ws_bytes(N, K);

    const void * aux_host = nullptr;
    size_t       aux_bytes = 0;
    bool         has_aux = false;
    {
        std::lock_guard<std::mutex> lock(g_ml8_rad_aux_mu);
        auto it = g_ml8_rad_aux.find(w->name);
        if (it != g_ml8_rad_aux.end()) {
            aux_host = it->second.first;
            aux_bytes = it->second.second;
            has_aux = true;
            g_ml8_rad_aux.erase(it);
        }
    }
    std::lock_guard<std::mutex> lock(g_ml8_fp8_conv_mu);
    if (has_aux) {
        GGML_ASSERT(aux_bytes == wq + ws && "ml8 radiance aux size does not match the weight's shape");
        void * rad = nullptr;
        CUDA_CHECK(cudaMalloc(&rad, aux_bytes));
        CUDA_CHECK(cudaMemcpy(rad, aux_host, aux_bytes, cudaMemcpyHostToDevice));
        g_ml8_fp8_conv[w->data] = ml8_fp8_conv_t{ N, K, false, rad };
        return;
    }
    if (g_ml8_fp8_conv.find(w->data) != g_ml8_fp8_conv.end()) {
        return;   // already registered by an earlier chunk of this upload
    }
    const size_t trfeed = (size_t) K * (size_t) N + (size_t) (K / 32) * (size_t) N * sizeof(uint16_t);
    GGML_ASSERT(wq + ws <= trfeed && "pre-converted padded ML8_FP8 weight has no aux radiance bytes");
    g_ml8_fp8_conv[w->data] = ml8_fp8_conv_t{ N, K, false, nullptr };
#else
    GGML_UNUSED(w);
#endif
}

void ggml_cuda_op_fp8_mul_mat(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("fp8_b128 mul_mat inference requires ggml-hip built with -DGGML_HIP_AITER=ON");
#else
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * a = dst->src[1];

    GGML_ASSERT(w != nullptr && a != nullptr);
    GGML_ASSERT(w->type   == GGML_TYPE_FP8_B128 || w->type == GGML_TYPE_ML8_FP8);
    GGML_ASSERT(a->type   == GGML_TYPE_I8);
    // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 dst is only wired for the
    // FP8_B128 per-row (G=0) RDNA4_TRFEED prefill branch below (M>32) — every
    // other branch (blockscale, generic/preshuffle/rdna4-tile) asserts F32
    // itself where it returns.
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(dst));

    // MAD-305 Phase 5 — GGML_TYPE_ML8_FP8 weight: dispatch to the hand-written
    // gfx1201 "trfeed" block-scale WMMA kernel (rdna4_fp8_gemm/gemm_blockscale.hip)
    // instead of the AITER Triton FP8_B128 path below.
    if (w->type == GGML_TYPE_ML8_FP8) {
        // LLAMA_ACT_BF16 does not extend to this weight type/path — bf16 dst
        // is only wired for the FP8_B128 per-row RDNA4_TRFEED branch below.
        GGML_ASSERT(dst->type == GGML_TYPE_F32);
        const int32_t K = (int32_t) w->ne[0];
        const int32_t N = (int32_t) w->ne[1];
        const int32_t M = (int32_t) (a->ne[1] * a->ne[2] * a->ne[3]);

        GGML_ASSERT(K % QK_ML8_FP8 == 0);            // scale group width == 32
        const int32_t n_groups = K / QK_ML8_FP8;
        GGML_ASSERT(a->ne[0] == K + n_groups * (int32_t) sizeof(float));
        GGML_ASSERT(dst->ne[0] == N);
        GGML_ASSERT((int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] == (int64_t) M);

        cudaStream_t stream = ctx.stream();

        if (N % 16 != 0) {
            // few output rows, see ml8_fp8_mul_mat_small_n_kernel; such weights are never packed in place
            GGML_ASSERT(N <= 16);
            GGML_ASSERT(!ggml_cuda_ml8_inplace_is_packed(w->data));
            if (ml8_fp8_small_n_use_v1()) {
                ml8_fp8_mul_mat_small_n_kernel<16><<<M, 256, 0, stream>>>(
                    (const block_ml8_fp8 *) w->data, (const int8_t *) a->data, (float *) dst->data,
                    N, n_groups, (int64_t) a->nb[1]);
            } else {
                ml8_fp8_mul_mat_small_n_v2_kernel<16><<<M, 1024, 0, stream>>>(
                    (const block_ml8_fp8 *) w->data, (const int8_t *) a->data, (float *) dst->data,
                    N, n_groups, (int64_t) a->nb[1]);
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        GGML_ASSERT(N % 16 == 0);

#if defined(GGML_HIP_R4D_FP8A8)
        // MT_ML8_FP8_RADIANCE=1: radiance for this weight, converting it in place on first use.
        // Must run before get_or_repack: a converted weight's bytes are radiance's layout.
        if (ml8_fp8_radiance_try(ctx, stream, dst, w, a, M, K, N)) {
            return;
        }
#endif

        // ggml_cuda_ml8_fp8_get_or_repack checks the in-place registry first
        // (the common case: a converter-produced weight already packed at
        // load time by ggml_cuda_ml8_inplace_set) and falls back to a
        // cache-copy repack otherwise (WP_ML8_INPLACE=0). Either way the
        // returned entry's `layout` says which packed byte layout b_packed
        // is actually in (MT_ML8_FP8_GEMM=rdna4|triton, decided once at pack
        // time — see ml8_fp8_gemm_current_layout()).
        const ml8_weight_repack_t * repack = ggml_cuda_ml8_fp8_get_or_repack(stream, w);
        GGML_ASSERT(repack != nullptr && "ml8_fp8 weight repack failed (bad shape or OOM)");
        GGML_ASSERT(repack->layout == ML8_FP8_GEMM_LAYOUT_RDNA4 &&
            "GGML_OP_FP8_MUL_MAT on a GGML_TYPE_ML8_FP8 weight requires the RDNA4 trfeed "
            "packed layout (MT_ML8_FP8_GEMM=triton weights only run through GGML_OP_MUL_MAT / "
            "ggml_cuda_op_ml8_fp8_mul_mat, the mt_ml8_gemm Triton path)");

        // src1 (a) row m: K raw e4m3 bytes, then n_groups fp32 per-32-group
        // activation scales — exactly rdna4_gemm_ml8fp8_blockscale's `a_packed`
        // contract. stride_am_bytes is a->ne[0] in bytes (I8, 1 byte/elem).
        const int stride_am_bytes = (int) a->nb[1];
        GGML_ASSERT(stride_am_bytes == (int) a->ne[0]);

        // Optional split-K scratch for the M<=32 decode path (0 bytes = no split).
        // Graph-safe: a HIP graph captured with this call bakes the scratch pointer in. A pool block can be freed and
        // reallocated (a later, larger request grows the pool) before an older graph replays, which then writes through a
        // freed pointer (page fault, 2026-11-29 DFlash2 ML8 drafter). So the scratch is a per-(device, stream) buffer that
        // only grows and never frees a block a captured graph may still reference.
        const size_t sk = rdna4_gemm_ml8fp8_blockscale_scratch_bytes(M, N, K);
        struct ml8_bs_scratch { std::vector<void *> blocks; size_t cap = 0; };
        static std::mutex ml8_bs_scratch_mu;
        static std::unordered_map<const void *, ml8_bs_scratch> ml8_bs_scratch_map;
        void * sk_ptr = nullptr;
        if (sk) {
            std::lock_guard<std::mutex> lk(ml8_bs_scratch_mu);
            ml8_bs_scratch & bs = ml8_bs_scratch_map[(const void *) stream];
            if (bs.cap < sk) {
                hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
                (void) hipStreamIsCapturing(stream, &cs);
                void * p = nullptr;
                const size_t want = std::max(sk, (size_t) 4 << 20);   // 4 MiB covers every decode split-K plan seen
                if (cs == hipStreamCaptureStatusNone && cudaMalloc(&p, want) == cudaSuccess) {
                    bs.blocks.push_back(p);   // older blocks stay allocated: graphs captured earlier may reference them
                    bs.cap = want;
                }
            }
            if (bs.cap >= sk) {
                sk_ptr = bs.blocks.back();
            }
        }
        struct { void * get() const { return p; } void * p; } sk_buf{ sk_ptr };
        const size_t sk_use = sk_ptr ? sk : 0;   // no scratch (e.g. first need hit inside a capture): unsplit path

        // ML8_BS_TRACE=1 (debug, default off): log every blockscale call (weight, shape, pointers, the weight buffer's
        // range, in-place vs cache-copy) and sync after it outside stream capture, so an async fault names its call.
        static const bool bs_trace = [] { const char * e = std::getenv("ML8_BS_TRACE"); return e && e[0] == '1'; }();
        if (bs_trace) {
            const char * bb = w->buffer ? (const char *) ggml_backend_buffer_get_base(w->buffer) : nullptr;
            const size_t bsz = w->buffer ? ggml_backend_buffer_get_size(w->buffer) : 0;
            fprintf(stderr, "ML8_BS_TRACE w=%s M=%d N=%d K=%d inplace=%d b_packed=%p b_scale=%p w.data=%p w.nbytes=%zu "
                    "buf=[%p,+%zu] a=%p a.nbytes=%zu dst=%p dst.nbytes=%zu scratch=%p sk=%zu\n",
                    w->name, M, N, K, (int) (repack->b_packed == w->data), repack->b_packed, repack->b_scale, w->data,
                    ggml_nbytes(w), (const void *) bb, bsz, a->data, ggml_nbytes(a), dst->data, ggml_nbytes(dst),
                    (void *) sk_buf.get(), sk);
        }
        const hipError_t rc = rdna4_gemm_ml8fp8_blockscale_ex(
            a->data, stride_am_bytes, repack->b_packed, repack->b_scale,
            (float *) dst->data, M, N, K, sk_buf.get(), sk_use, stream);
        GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_ml8fp8_blockscale_ex dispatch failed");
        if (bs_trace) {
            hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
            (void) hipStreamIsCapturing(stream, &cs);
            if (cs == hipStreamCaptureStatusNone) {
                const hipError_t se = hipStreamSynchronize(stream);
                if (se != hipSuccess) {
                    fprintf(stderr, "ML8_BS_TRACE FAULT after w=%s M=%d N=%d K=%d: %s\n", w->name, M, N, K, hipGetErrorString(se));
                    fflush(stderr);
                    GGML_ABORT("ML8_BS_TRACE: blockscale fault");
                }
            }
        }
        return;
    }

    GGML_ASSERT(w->type   == GGML_TYPE_FP8_B128);

    // MAD-305 Phase 5 (round 3, DEFAULT) — GGML_OP_FP8_QUANT_ROT "per-row"
    // (G=0) activation contract: a->ne[0] == K + 4 (a SINGLE fp32 a_scale per
    // row, not one per K-group -- see ml8.cuh/gemm_capi.h). Distinct from the
    // K + K/32 "block packing" contract the GENERIC/PRESHUFFLE/RDNA4 (round 2)
    // branches below keep serving unchanged. Dispatches to the FROZEN Phase-1
    // "trfeed" kernel (rdna4_gemm_fp8_trfeed): it applies a_scale[m]*b_scale[n]
    // ONLY in the epilogue (no in-loop fold), measured 131 TF at production
    // shapes vs the abandoned in-loop-fold kernels' 7-35 TF (gemm_capi.h).
    if (a->ne[0] == w->ne[0] + (int64_t) sizeof(float)) {
        const int32_t K = (int32_t) w->ne[0];
        const int32_t N = (int32_t) w->ne[1];
        const int32_t M = (int32_t) (a->ne[1] * a->ne[2] * a->ne[3]);

        GGML_ASSERT(K % 32 == 0);
        GGML_ASSERT(N % 128 == 0);
        GGML_ASSERT(dst->ne[0] == N);
        GGML_ASSERT((int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] == (int64_t) M);

        cudaStream_t stream = ctx.stream();
        const ml8_weight_repack_t * repack = ggml_cuda_fp8_b128_get_or_repack(stream, w);
        GGML_ASSERT(repack != nullptr && "fp8_b128 weight repack failed (bad shape or OOM)");
        GGML_ASSERT(repack->layout == FP8_B128_LAYOUT_RDNA4_TRFEED &&
            "GGML_OP_FP8_MUL_MAT per-row (G=0) activation packing requires the "
            "FP8_B128_LAYOUT_RDNA4_TRFEED weight layout (MT_FP8_B128_LAYOUT default); "
            "the K+K/32 block-packing activation contract routes through the "
            "generic/preshuffle/rdna4-tile branches below instead");

        // Per-row (G=0) contract is a GLOBAL split, not a per-row interleave:
        // ggml's own nb[1] for a [K+4, M] I8 tensor is K+4 (standard
        // contiguous stride) but that is NOT how the bytes are actually laid
        // out -- ne[0]=K+4 only communicates total size. The real layout
        // (ggml_cuda_op_fp8_quant_rot's per-row kernel below, matching the
        // CPU op) is: bytes [0, M_total*K) = all rows' e4m3 A bytes
        // back-to-back (row m at byte m*K, M_total = ne1*ne2*ne3 -- M here,
        // since a is 2-D per this dispatch), then bytes [M_total*K,
        // M_total*K + 4*M_total) = fp32 a_scale[m] at byte 4*m. So address
        // both segments directly off a->data; never read a->nb[1] for this
        // layout.
        const float * a_scale_src =
            (const float *) ((const uint8_t *) a->data + (size_t) M * (size_t) K);

        // Pad M up to a multiple of BM=128: the frozen kernel's A-tile LDS
        // fill is UNGUARDED against M (only the C-store epilogue masks), so
        // M_pad must be an exact multiple of the kernel's M tile, not merely
        // of 16 (see gemm_capi.h). Covers M=1 decode through ragged prefill
        // ubatches identically.
        // Decode/verify tile (gemm_fp8_trfeed<32,1>) for M<=32 -- round_up(M,32)
        // is always exactly 32 in that range, which is how gemm_trfeed_prod.hip
        // tells the two tile instantiations apart; M>32 keeps the prefill
        // tile (gemm_fp8_trfeed<128,2>), M_pad = round_up(M,128).
        constexpr int32_t BM_TRFEED_DECODE  = 32;
        constexpr int32_t BM_TRFEED_PREFILL = 128;
        const int32_t M_pad = (M <= BM_TRFEED_DECODE)
            ? BM_TRFEED_DECODE
            : ((M + BM_TRFEED_PREFILL - 1) / BM_TRFEED_PREFILL) * BM_TRFEED_PREFILL;

        ggml_cuda_pool_alloc<uint8_t> a_pad(ctx.pool());
        ggml_cuda_pool_alloc<float>   a_scale_pad(ctx.pool());
        const void  * a_ptr;
        const float * a_scale_ptr;
        if (M_pad == M) {
            a_ptr       = a->data;
            a_scale_ptr = a_scale_src;
        } else {
            a_pad.alloc((size_t) M_pad * (size_t) K);
            a_scale_pad.alloc((size_t) M_pad);
            CUDA_CHECK(cudaMemsetAsync(a_pad.get(), 0, (size_t) M_pad * (size_t) K, stream));
            CUDA_CHECK(cudaMemsetAsync(a_scale_pad.get(), 0, (size_t) M_pad * sizeof(float), stream));
            CUDA_CHECK(cudaMemcpyAsync(a_pad.get(), a->data, (size_t) M * (size_t) K,
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(a_scale_pad.get(), a_scale_src, (size_t) M * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
            a_ptr       = a_pad.get();
            a_scale_ptr = a_scale_pad.get();
        }

        // MAD-305 decode split-K (2026-09-17): for WORKGROUP-STARVED decode
        // shapes only. The M_pad==32 frozen tile launches N/128 workgroups
        // walking the whole K serially. bench/gemm_trfeed_prod_bench on the
        // 9070 XT: at N=17408/K=5120 (136 WGs) that path already streams B at
        // ~506 GB/s (~80% of peak) and every split count is slower (atomic
        // fp32 epilogue + memset cost more than the parallelism buys); at
        // N=5120/K=17408 (40 WGs, ffn_down/attn_output/ssm_out K-slices)
        // it does 0.478 ms and rdna4_gemm_fp8_trfeed_splitk with 4 splits
        // does 0.224 ms (2.1x). rdna4_trfeed_splitk_default_splits encodes
        // that rule and returns 1 when the base launch is not starved, in
        // which case the bf16 frozen path below is used unchanged. Split-K
        // writes fp32 directly (no bf16 intermediate / convert kernel).
        // MT_FP8_TRFEED_SPLITK=0 disables; MT_FP8_TRFEED_SPLITS=<n> forces a
        // split count (A/B only).
        static const bool splitk_enabled = [] {
            const char * e = std::getenv("MT_FP8_TRFEED_SPLITK");
            return e == nullptr || std::strcmp(e, "0") != 0;
        }();
        static const int splitk_env_override = [] {
            const char * e = std::getenv("MT_FP8_TRFEED_SPLITS");
            return e ? std::atoi(e) : 0;
        }();
        const int n_splits = !splitk_enabled || M_pad != BM_TRFEED_DECODE ? 1
            : (splitk_env_override > 0 ? splitk_env_override : rdna4_trfeed_splitk_default_splits(N, K));

        if (n_splits > 1) {
            // Split-K decode path (M<=32) writes fp32 only -- LLAMA_ACT_BF16's
            // bf16 dst is gated to M>32 (see the M>32 assert on the bf16
            // branch below, which this path never reaches: n_splits>1 only
            // when M_pad==BM_TRFEED_DECODE).
            GGML_ASSERT(dst->type == GGML_TYPE_F32);
            // dst is fp32 [N, M] with only the true M rows, but the kernel
            // writes a full M_pad(==32)-row tile: go through a pooled fp32
            // scratch unless M == M_pad, then copy the first M*N floats
            // (dst's rows are a prefix, row-major).
            ggml_cuda_pool_alloc<float> c_f32_pad(ctx.pool());
            float * c_ptr;
            if (M == M_pad) {
                c_ptr = (float *) dst->data;
            } else {
                c_f32_pad.alloc((size_t) M_pad * (size_t) N);
                c_ptr = c_f32_pad.get();
            }
            const hipError_t rc = rdna4_gemm_fp8_trfeed_splitk(
                a_ptr, repack->b_packed, c_ptr, a_scale_ptr, (const float *) repack->b_scale,
                M_pad, N, K, n_splits, stream);
            GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_fp8_trfeed_splitk dispatch failed");
            if (c_ptr != (float *) dst->data) {
                CUDA_CHECK(cudaMemcpyAsync((float *) dst->data, c_ptr, (size_t) M * (size_t) N * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
            }
            return;
        }

        // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 dst straight from the
        // trfeed epilogue, only reachable via supports_op's M>32 gate (n_splits
        // == 1 is guaranteed there — see the n_splits formula above, which
        // forces 1 whenever M_pad != BM_TRFEED_DECODE i.e. M > 32).
        if (dst->type == GGML_TYPE_BF16) {
            GGML_ASSERT(M > BM_TRFEED_DECODE && "FP8_MUL_MAT bf16 dst only wired for M>32 (prefill)");
            const hipError_t rc = rdna4_gemm_fp8_trfeed_bf16(
                (const uint8_t *) a_ptr, (const uint8_t *) repack->b_packed, dst->data,
                a_scale_ptr, (const float *) repack->b_scale, M_pad, M, N, K, stream);
            GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_fp8_trfeed_bf16 dispatch failed");
            return;
        }

        // fp32 epilogue into dst (see the ML8_4 prefill call site above).
        if (!ml8_trfeed_f32out_disabled()) {
            const hipError_t rc = rdna4_gemm_fp8_trfeed_f32(
                (const uint8_t *) a_ptr, (const uint8_t *) repack->b_packed, (float *) dst->data,
                a_scale_ptr, (const float *) repack->b_scale, M_pad, M, N, K, stream);
            GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_fp8_trfeed_f32 dispatch failed");
            return;
        }
        ggml_cuda_pool_alloc<nv_bfloat16> c_bf16(ctx.pool(), (size_t) M_pad * (size_t) N);
        const hipError_t rc = rdna4_gemm_fp8_trfeed(
            a_ptr, repack->b_packed, c_bf16.get(), a_scale_ptr, (const float *) repack->b_scale,
            M_pad, N, K, stream);
        GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_fp8_trfeed dispatch failed");

        // Convert the first M rows of bf16 [M_pad, N] -> fp32 [M, N] into
        // dst->data; row-major layout means those are the first M*N
        // contiguous bf16 elements (same idiom as ml8_mul_mat_core above).
        const to_fp32_cuda_t bf16_to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
        GGML_ASSERT(bf16_to_fp32 != nullptr);
        bf16_to_fp32(c_bf16.get(), (float *) dst->data, (size_t) M * (size_t) N, stream);
        return;
    }

    // LLAMA_ACT_BF16 does not extend to the K+K/32 block-packing contract's
    // generic/preshuffle/rdna4-tile branches below — bf16 dst is only wired
    // for the per-row (G=0) RDNA4_TRFEED branch above.
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int32_t K = (int32_t) w->ne[0];
    const int32_t N = (int32_t) w->ne[1];
    const int32_t M = (int32_t) (a->ne[1] * a->ne[2] * a->ne[3]);

    GGML_ASSERT(K % 128 == 0);
    const int32_t n_groups = K / 128;
    GGML_ASSERT(a->ne[0] == K + n_groups * (int32_t) sizeof(float));
    GGML_ASSERT(dst->ne[0] == N);
    GGML_ASSERT((int64_t) dst->ne[1] * dst->ne[2] * dst->ne[3] == (int64_t) M);
    // N%128==0 (not just %16): the [K/128,N/128] scale table (shared by all
    // three packed layouts) is indexed by n/128 -- already the supports_op
    // gate for FP8_B128 (ggml-cuda.cu), asserted again here for defense in
    // depth against a caller that skipped it.
    GGML_ASSERT(N % 128 == 0);

    cudaStream_t stream = ctx.stream();

    // ── 1. Look up the packed weight. ggml_cuda_fp8_b128_get_or_repack checks
    // the in-place registry first (the common case for a converter-produced
    // model weight) and falls back to a cache-copy repack otherwise
    // (WP_ML8_INPLACE=0, or N not a multiple of 128 — some test-backend-ops
    // shapes).
    const ml8_weight_repack_t * repack = ggml_cuda_fp8_b128_get_or_repack(stream, w);
    GGML_ASSERT(repack != nullptr && "fp8_b128 weight repack failed (bad shape or OOM)");

    static const bool log_shapes = (std::getenv("FP8_B128_LOG") != nullptr);
    if (log_shapes) {
        static std::mutex log_mtx;
        static std::unordered_map<std::string, int> seen;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "mm/%d/%d/%d/%d", M, N, K, repack->layout);
        std::lock_guard<std::mutex> lk(log_mtx);
        if (seen.emplace(buf, 1).second) {
            fprintf(stderr, "[fp8_b128] FP8_MUL_MAT M=%d N=%d K=%d layout=%s\n", M, N, K,
                    repack->layout == FP8_B128_LAYOUT_RDNA4      ? "rdna4"
                    : repack->layout == FP8_B128_LAYOUT_PRESHUFFLE ? "preshuffle" : "generic");
        }
    }

    // ── 2. Launch the GEMM matching how the weight was packed.
    //   rdna4:       our own hand-written gfx1201 WMMA "trfeed" kernel
    //                (gemm_blockscale.hip), G=128 scale-group fold. Default.
    //   generic:     offs_cm < M, offs_cn < N (see gemm_ml8.py
    //                _gemm_a8w8_blockscale_kernel's c_mask)
    //   preshuffle:  offs_cm < M, offs_cn < N (design 4(b)) plus %M-wrapped
    //                loads
    // All three mask their C store (no M padding needed).
    if (repack->layout == FP8_B128_LAYOUT_RDNA4) {
        // src1 (a) row m: K raw e4m3 bytes, then n_groups fp32 per-128-group
        // activation scales -- exactly rdna4_gemm_fp8b128_blockscale's
        // `a_packed` contract. stride_am_bytes is a->ne[0] in bytes.
        const int stride_am_bytes = (int) a->nb[1];
        GGML_ASSERT(stride_am_bytes == (int) a->ne[0]);
        const hipError_t rc = rdna4_gemm_fp8b128_blockscale(
            a->data, stride_am_bytes, repack->b_packed, (const float *) repack->b_scale,
            (float *) dst->data, M, N, K, stream);
        GGML_ASSERT(rc == hipSuccess && "rdna4_gemm_fp8b128_blockscale dispatch failed");
    } else if (repack->layout == FP8_B128_LAYOUT_PRESHUFFLE) {
        mt_fp8_b128_gemm_args_t args{};
        args.N = N;
        args.K = K;
        args.M = M;
        args.a_packed   = a->data;
        args.b_preshuffled = repack->b_packed;
        args.b_scale    = repack->b_scale;
        args.c          = dst->data;

        args.stride_am = K + K / 32;            // (K + K/32) elements, matches a->ne[0]
        args.stride_ak = 1;
        args.stride_bn = K * 16;
        args.stride_bk = 1;
        args.stride_cm = N;
        args.stride_cn = 1;
        args.stride_ascale_m = (K + K / 32) / 4;  // a_scale is embedded at byte offset K
        args.stride_ascale_k = 1;
        args.stride_bscale_k = N / 128;
        args.stride_bscale_n = 1;

        const hipError_t rc = mt_fp8_b128_gemm(stream, &args);
        GGML_ASSERT(rc == hipSuccess && "mt_fp8_b128_gemm dispatch failed");
    } else {
        mt_fp8_b128_gemm_generic_args_t args{};
        args.N = N;
        args.K = K;
        args.M = M;
        args.a_packed     = a->data;
        args.b_transposed = repack->b_packed;   // e4m3 [K, N] row-major
        args.b_scale      = repack->b_scale;
        args.c            = dst->data;

        args.stride_am = K + K / 32;            // (K + K/32) elements, matches a->ne[0]
        args.stride_ak = 1;
        args.stride_bk = N;                     // B is [K, N] row-major
        args.stride_bn = 1;
        args.stride_cm = N;
        args.stride_cn = 1;
        args.stride_ascale_m = (K + K / 32) / 4;  // a_scale is embedded at byte offset K
        args.stride_ascale_k = 1;                 // real per-128-K-group scale stride
        args.stride_bscale_k = N / 128;
        args.stride_bscale_n = 1;

        const hipError_t rc = mt_fp8_b128_gemm_generic(stream, &args);
        GGML_ASSERT(rc == hipSuccess && "mt_fp8_b128_gemm_generic dispatch failed");
    }
#endif // GGML_HIP_AITER
}

// ═════════════════════════════════════════════════════════════════════════
// MAD-223 G.7 — MoE path.
// ═════════════════════════════════════════════════════════════════════════

// ─── Per-expert weight repack ──────────────────────────────────────────

void ggml_cuda_ml8_repack_blocks_moe(
    cudaStream_t stream,
    const void * src_blocks,
    void *       dst_b_packed,
    float *      dst_b_scale,
    int32_t      N,
    int32_t      K,
    int32_t      group_size,
    int32_t      n_experts) {

    GGML_ASSERT(group_size == QK_ML8);
    GGML_ASSERT(N > 0 && K > 0 && n_experts > 0);
    GGML_ASSERT(K % group_size == 0);

    const int32_t n_groups_k = K / group_size;
    const size_t src_bytes_per_expert      = (size_t) N * (size_t) n_groups_k * (size_t) ML8_BLOCK_BYTES;
    const size_t b_packed_bytes_per_expert = (size_t) (K / 2) * (size_t) N;
    const size_t b_scale_elems_per_expert  = (size_t) n_groups_k * (size_t) N;

    for (int32_t e = 0; e < n_experts; ++e) {
        const uint8_t * src_e = (const uint8_t *) src_blocks + (size_t) e * src_bytes_per_expert;
        uint8_t       * pkd_e = (uint8_t *)       dst_b_packed + (size_t) e * b_packed_bytes_per_expert;
        float         * scl_e = dst_b_scale + (size_t) e * b_scale_elems_per_expert;
        ggml_cuda_ml8_repack_blocks(stream, src_e, pkd_e, scl_e, N, K, group_size);
    }
}

namespace {

struct moe_cache_entry_t {
    ml8_weight_repack_moe_t info;
};

std::mutex                                              g_ml8_moe_cache_mu;
std::unordered_map<const void *, moe_cache_entry_t>     g_ml8_moe_cache;

} // namespace

const ml8_weight_repack_moe_t * ggml_cuda_ml8_get_or_repack_moe(
    cudaStream_t        stream,
    const ggml_tensor * w) {

    if (w == nullptr || w->data == nullptr || w->type != GGML_TYPE_ML8_4) {
        return nullptr;
    }
    const int32_t K         = (int32_t) w->ne[0];
    const int32_t N         = (int32_t) w->ne[1];
    const int32_t n_experts = (int32_t) w->ne[2];
    if (K <= 0 || N <= 0 || n_experts <= 0 || K % QK_ML8 != 0) {
        return nullptr;
    }
    const int32_t group_size = QK_ML8;
    const int32_t n_groups_k = K / group_size;

    // MAD-244: streaming (no per-weight cache) repack. The unbounded cache
    // version eats ~150 MB per MoE-expert tensor and OOMs at 35B+ scale
    // (40 layers × 3 = ~18 GB total). For the AOS legacy path we use ONE
    // shared b_packed/b_scale buffer pair sized to the largest weight seen
    // so far and re-repack on every call. This makes the path A/B-comparable
    // with ML8_4_SOA without exhausting VRAM. Slower than caching for
    // inference, fine for PPL validation.
    static std::mutex g_buf_mu;
    static void *      g_buf_packed         = nullptr;
    static float *     g_buf_scale          = nullptr;
    static size_t      g_buf_packed_cap     = 0;
    static size_t      g_buf_scale_cap      = 0;
    static ml8_weight_repack_moe_t g_buf_info{};

    const size_t b_packed_bytes = (size_t) n_experts * (size_t) (K / 2) * (size_t) N;
    const size_t b_scale_bytes  = (size_t) n_experts * (size_t) n_groups_k * (size_t) N * sizeof(float);

    std::lock_guard<std::mutex> lock(g_buf_mu);
    if ((b_packed_bytes > g_buf_packed_cap || b_scale_bytes > g_buf_scale_cap) && ggml_cuda_wp_vram_log_enabled()) {
        size_t fb = 0, tot = 0; int dev = -1; (void) cudaGetDevice(&dev); (void) cudaMemGetInfo(&fb, &tot);
        fprintf(stderr, "wp vram-budget: ml8_moe_regrow %.1f MiB on device %d (free before %.1f MiB, old cap %.1f MiB)\n",
                (b_packed_bytes + b_scale_bytes) / 1048576.0, dev, fb / 1048576.0, (g_buf_packed_cap + g_buf_scale_cap) / 1048576.0); fflush(stderr);
    }
    if (b_packed_bytes > g_buf_packed_cap) {
        if (g_buf_packed) cudaFree(g_buf_packed);
        g_buf_packed = nullptr;
        cudaError_t err = cudaMalloc(&g_buf_packed, b_packed_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "[ml8-moe] cudaMalloc(b_packed=%zu) failed: %s\n",
                    b_packed_bytes, cudaGetErrorString(err));
            g_buf_packed_cap = 0;
            return nullptr;
        }
        g_buf_packed_cap = b_packed_bytes;
    }
    if (b_scale_bytes > g_buf_scale_cap) {
        if (g_buf_scale) cudaFree(g_buf_scale);
        g_buf_scale = nullptr;
        cudaError_t err = cudaMalloc((void **) &g_buf_scale, b_scale_bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "[ml8-moe] cudaMalloc(b_scale=%zu) failed: %s\n",
                    b_scale_bytes, cudaGetErrorString(err));
            g_buf_scale_cap = 0;
            return nullptr;
        }
        g_buf_scale_cap = b_scale_bytes;
    }

    ggml_cuda_ml8_repack_blocks_moe(
        stream, w->data, g_buf_packed, g_buf_scale, N, K, group_size, n_experts);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[ml8-moe] repack kernel launch failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }

    g_buf_info.b_packed   = g_buf_packed;
    g_buf_info.b_scale    = g_buf_scale;
    g_buf_info.N          = N;
    g_buf_info.K          = K;
    g_buf_info.n_groups_k = n_groups_k;
    g_buf_info.group_size = group_size;
    g_buf_info.n_experts  = n_experts;
    (void) g_ml8_moe_cache_mu;
    (void) g_ml8_moe_cache;
    return &g_buf_info;
}

// ─── Output scatter kernel (sorted bf16 → dst fp32 via InvGather) ──────
//
// Y_sorted [n_total, N] bf16, dst [N, n_used, n_tokens] fp32.
// One thread per (n, pair) pair; pair = t*n_used + s.
static __global__ void ml8_moe_scatter_kernel(
    const nv_bfloat16 * __restrict__ y_sorted,
    const int32_t     * __restrict__ inv_gather,   // [n_pairs] sorted_pos
    float             * __restrict__ dst,
    int32_t N,
    int32_t n_pairs) {

    const int32_t n    = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t pair = blockIdx.y;
    if (n >= N || pair >= n_pairs) return;

    const int32_t sorted_pos = inv_gather[pair];
    const nv_bfloat16 v = y_sorted[(size_t) sorted_pos * (size_t) N + (size_t) n];
    dst[(size_t) pair * (size_t) N + (size_t) n] = (float) v;
}

// ─── GGML_OP_ML8_MUL_MAT_ID dispatch ────────────────────────────────────

void ggml_cuda_op_ml8_mul_mat_id(
    ggml_backend_cuda_context & ctx,
    ggml_tensor *               dst) {
#ifndef GGML_HIP_AITER
    // ml8 MoE inference dispatches through the AITER Triton-AOT MoE GEMM, only built
    // with -DGGML_HIP_AITER=ON. Unavailable on builds without that toolchain.
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    GGML_ABORT("ml8 mul_mat_id (MoE) inference requires ggml-hip built with -DGGML_HIP_AITER=ON");
#else
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    const ggml_tensor * x    = dst->src[2];
    const ggml_tensor * ids  = dst->src[3];

    GGML_ASSERT(w && cent && x && ids);
    GGML_ASSERT(w->type == GGML_TYPE_ML8_4 || w->type == GGML_TYPE_ML8_4_SOA);
    GGML_ASSERT(cent->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(x->type    == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x));
    GGML_ASSERT(ggml_is_contiguous(ids));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int32_t K         = (int32_t) w->ne[0];
    const int32_t N         = (int32_t) w->ne[1];
    const int32_t n_experts = (int32_t) w->ne[2];
    const int32_t n_used    = (int32_t) x->ne[1];
    const int32_t n_tokens  = (int32_t) x->ne[2];
    const int32_t n_pairs   = n_used * n_tokens;

    GGML_ASSERT(K % QK_ML8 == 0);
    const int32_t group_size  = QK_ML8;
    const int32_t n_groups_k  = K / group_size;
    const int32_t n_centroids = 16;
    GGML_ASSERT(cent->ne[0] == n_centroids);
    GGML_ASSERT(cent->ne[1] == n_groups_k);
    GGML_ASSERT(cent->ne[2] == n_experts);
    GGML_ASSERT(ids->ne[0] == n_used);
    GGML_ASSERT(ids->ne[1] == n_tokens);
    GGML_ASSERT(dst->ne[0] == N);
    GGML_ASSERT(dst->ne[1] == n_used);
    GGML_ASSERT(dst->ne[2] == n_tokens);
    GGML_ASSERT(N % MT_ML8_MOE_BLOCK_N == 0);

    cudaStream_t stream = ctx.stream();

    // ── 1. Per-expert weight access. Two paths:
    //
    //   * GGML_TYPE_ML8_4_SOA — the GGUF stores the kernel-native SOA layout
    //     directly (per expert: K/2 × N bytes of b_packed followed by
    //     n_groups_k × N × 4 bytes of b_scale). We just compute the two
    //     pointers and the per-expert byte stride, no runtime repack, no
    //     cache, no extra VRAM. This is the only path used by GGUFs written
    //     after MAD-244.
    //
    //   * GGML_TYPE_ML8_4 (legacy AOS blocks) — fall back to the
    //     runtime repack cache. Kept for compatibility with pre-MAD-244
    //     MoE GGUFs; preferred for tests/dense models that already use the
    //     block layout. Note: at full 35B+ MoE scale this path can exhaust
    //     VRAM (cache grows to 18+ GB) — see the SOA design doc.
    const void *  w_packed_ptr     = nullptr;
    const float * w_scale_ptr      = nullptr;
    int32_t       stride_w_e_runtime    = 0;
    int32_t       stride_w_bs_e_runtime = 0;

    if (w->type == GGML_TYPE_ML8_4_SOA) {
        const size_t b_packed_bytes_e = (size_t)(K / 2) * (size_t) N;
        const size_t b_scale_bytes_e  = (size_t) n_groups_k * (size_t) N * sizeof(float);
        const size_t per_expert_bytes = b_packed_bytes_e + b_scale_bytes_e;
        GGML_ASSERT(per_expert_bytes % sizeof(float) == 0
                    && "ML8_4_SOA per-expert payload must be float-aligned");

        const uint8_t * base = (const uint8_t *) w->data;
        w_packed_ptr           = base;                                       // expert 0's b_packed
        w_scale_ptr            = (const float *)(base + b_packed_bytes_e);   // expert 0's b_scale
        stride_w_e_runtime     = (int32_t) per_expert_bytes;                 // bytes between experts in b_packed
        stride_w_bs_e_runtime  = (int32_t)(per_expert_bytes / sizeof(float)); // fp32 elements between experts in b_scale
    } else {
        const ml8_weight_repack_moe_t * repack = ggml_cuda_ml8_get_or_repack_moe(stream, w);
        GGML_ASSERT(repack != nullptr);
        w_packed_ptr          = repack->b_packed;
        w_scale_ptr           = repack->b_scale;
        stride_w_e_runtime    = (K / 2) * N;
        stride_w_bs_e_runtime = n_groups_k * N;
    }

    // ── 2. Build routing tensors host-side from ids.
    // Mirrors the ggml-cuda mmq.cu pattern: download ids, bin by expert,
    // upload routing tensors. Cheap because n_pairs is small (≤ ctx × top_k).
    constexpr int32_t BM = MT_ML8_MOE_BLOCK_M;
    std::vector<int32_t> h_ids(n_pairs);
    CUDA_CHECK(cudaMemcpyAsync(h_ids.data(), ids->data,
        (size_t) n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<int32_t> h_hist(n_experts, 0);
    for (int32_t i = 0; i < n_pairs; ++i) {
        const int32_t e = h_ids[i];
        GGML_ASSERT(e >= 0 && e < n_experts);
        h_hist[e] += 1;
    }
    // Pad each expert's chunk to BM, build offsets (chunk starts).
    std::vector<int32_t> h_hist_padded(n_experts, 0);
    std::vector<int32_t> h_offs(n_experts, 0);
    int32_t cumulative = 0;
    for (int32_t e = 0; e < n_experts; ++e) {
        h_offs[e] = cumulative;
        h_hist_padded[e] = ((h_hist[e] + BM - 1) / BM) * BM;
        cumulative += h_hist_padded[e];
    }
    const int32_t n_total = cumulative;
    const int32_t grid_m  = n_total / BM;
    const int32_t grid_n  = N / MT_ML8_MOE_BLOCK_N;

    // Bin-sort (s, t) flat indices by expert. The kernel does
    //   X_row = GatherIndx[sorted_pos] / N_EXPTS_ACT
    // (see kernels/moe_op_gemm_ml8.py line ~375) — designed for the case
    // where X stores ONE row per token and pair_idx = token * N_EXPTS_ACT + s.
    // Our X is quantized per-pair (because the post-swiglu down input is
    // genuinely per-pair, not per-token replicated), so we want the kernel
    // to recover the literal pair index. Multiplying the stored gather value
    // by n_used makes the kernel's division a no-op and gives pair_idx back.
    std::vector<int32_t> h_gather(n_total, 0);   // padding slots get safe value (kernel masks via hist)
    std::vector<int32_t> h_inv   (n_pairs, 0);
    std::vector<int32_t> counter (n_experts, 0);
    for (int32_t i = 0; i < n_pairs; ++i) {
        const int32_t e = h_ids[i];
        const int32_t pos = h_offs[e] + counter[e];
        h_gather[pos] = i * n_used;   // see N_EXPTS_ACT division above
        h_inv[i]      = pos;
        counter[e]    += 1;
    }
    // ExptData entries: one per grid_m block. (block_within_expert << 16) | expt_id
    std::vector<int32_t> h_edata(grid_m, 0);
    int32_t block_cursor = 0;
    for (int32_t e = 0; e < n_experts; ++e) {
        const int32_t n_blocks_e = h_hist_padded[e] / BM;
        for (int32_t b = 0; b < n_blocks_e; ++b) {
            h_edata[block_cursor++] = (b << 16) | e;
        }
    }
    GGML_ASSERT(block_cursor == grid_m);

    // Upload routing buffers via pool.
    ggml_cuda_pool_alloc<int32_t> d_hist  (ctx.pool(), (size_t) n_experts);
    ggml_cuda_pool_alloc<int32_t> d_offs  (ctx.pool(), (size_t) n_experts);
    ggml_cuda_pool_alloc<int32_t> d_edata (ctx.pool(), (size_t) grid_m);
    ggml_cuda_pool_alloc<int32_t> d_gather(ctx.pool(), (size_t) n_total);
    ggml_cuda_pool_alloc<int32_t> d_inv   (ctx.pool(), (size_t) n_pairs);
    CUDA_CHECK(cudaMemcpyAsync(d_hist.get(),   h_hist.data(),
        n_experts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_offs.get(),   h_offs.data(),
        n_experts * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_edata.get(),  h_edata.data(),
        grid_m * sizeof(int32_t),    cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gather.get(), h_gather.data(),
        n_total * sizeof(int32_t),   cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inv.get(),    h_inv.data(),
        n_pairs * sizeof(int32_t),   cudaMemcpyHostToDevice, stream));

    // ── 3. Quantize x [n_pairs, K] → fp8 + per-row scale.
    ggml_cuda_pool_alloc<uint8_t> a_fp8  (ctx.pool(), (size_t) n_pairs * (size_t) K);
    ggml_cuda_pool_alloc<float>   a_scale(ctx.pool(), (size_t) n_pairs);
    ggml_cuda_ml8_quantize_activations(
        stream, (const float *) x->data, a_fp8.get(), a_scale.get(), n_pairs, K, /*M_valid=*/n_pairs);

    // ── 4. Allocate sorted bf16 output [n_total, N] and launch wrapper.
    ggml_cuda_pool_alloc<nv_bfloat16> y_sorted(ctx.pool(), (size_t) n_total * (size_t) N);

    mt_ml8_moe_gemm_args_t args{};
    args.shape.N                      = N;
    args.shape.K                      = K;
    args.shape.group_size             = group_size;
    args.shape.n_centroids            = n_centroids;
    args.shape.n_experts              = n_experts;
    args.shape.n_expts_act            = n_used;
    args.shape.apply_swiglu           = 0;
    args.shape.activation_reduction_n = 1;
    args.shape.add_residual           = 0;
    args.shape.per_row_x_scale        = 1;
    args.shape.even_k                 = 1;
    args.shape.mask_k_limit           = K;
    args.shape.upcast_indices         = 0;
    args.shape.has_bias               = 0;
    args.shape.has_gammas             = 0;
    args.shape.has_x_static_scale     = 0;
    args.shape.has_w_static_scale     = 0;
    args.shape.has_quant_static_scale = 0;

    args.y                  = y_sorted.get();
    args.x_fp8              = a_fp8.get();
    args.w_packed           = const_cast<void *>(w_packed_ptr);
    args.x_scale_fp32       = a_scale.get();
    args.w_scale_fp32       = const_cast<float *>(w_scale_ptr);
    // No lut_group_off here: MoE (mul_mat_id) weights are not K-split under
    // tensor parallelism in this scheme, only dense ML8_MUL_MAT weights are —
    // see ml8_mul_mat_core above.
    args.centroid_lut_fp8   = cent->data;
    args.bias               = nullptr;
    args.gammas             = nullptr;
    args.x_static_scale     = nullptr;
    args.w_static_scale     = nullptr;
    args.quant_static_scale = nullptr;
    args.alpha              = 0.0f;
    args.limit              = 0.0f;
    args.gather_indx        = d_gather.get();
    args.expt_hist          = d_hist.get();
    args.expt_offs          = d_offs.get();
    args.expt_offs_sum      = nullptr;
    args.expt_data          = d_edata.get();
    args.M                  = n_total;
    args.grid_m             = grid_m;
    args.grid_n             = grid_n;

    // Strides (mirrors the test's layout):
    args.stride_y_k        = 0;
    args.stride_y_m        = N;
    args.stride_y_n        = 1;
    args.stride_x_m        = K;
    args.stride_x_k        = 1;
    args.stride_x_bs_m     = 1;
    args.stride_x_bs_k     = 0;
    args.stride_w_e        = stride_w_e_runtime;
    args.stride_w_k        = N;
    args.stride_w_n        = 1;
    args.stride_w_bs_e     = stride_w_bs_e_runtime;
    args.stride_w_bs_k     = N;
    args.stride_w_bs_n     = 1;
    args.stride_b_e        = 0;
    args.stride_lut_expert = n_groups_k * n_centroids;
    args.stride_lut_k      = n_centroids;

    const hipError_t rc = mt_ml8_moe_gemm(stream, &args);
    GGML_ASSERT(rc == hipSuccess && "mt_ml8_moe_gemm dispatch failed");

    // ── 5. Scatter sorted bf16 output → dst fp32 [N, n_used, n_tokens].
    constexpr int BLOCK_NX = 64;
    const dim3 sgrid((N + BLOCK_NX - 1) / BLOCK_NX, (unsigned) n_pairs, 1);
    const dim3 sblock(BLOCK_NX, 1, 1);
    ml8_moe_scatter_kernel<<<sgrid, sblock, 0, stream>>>(
        y_sorted.get(), d_inv.get(), (float *) dst->data, N, n_pairs);
    CUDA_CHECK(cudaGetLastError());
#endif // GGML_HIP_AITER
}

// WP_ML8_GROUP_FUSE (ggml-cuda.cu): DS4.1's split wo_a runs G per-group
// CONT -> FP8_QUANT_ROT -> ML8_MUL_MAT -> RESHAPE (-> CONCAT) chains per layer,
// ~6 runtime launches per group before the GEMM itself. This runs the whole
// chain as one FP8_QUANT_ROT over all G*M rows of x3d ([K, G, M], rows ordered
// (token, group)) into a pool scratch plus one grouped decode-v2 GEMM that
// writes each group straight into its column slice of dst ([N, G, M]). All
// groups must share qrot0's rotation params (the caller checks the op_params).
// Returns false with no side effects when a shape/layout is not handled; the
// caller then runs the original nodes.
bool ggml_cuda_ml8_4_grouped_decode(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         qrot0,
    const ggml_tensor *         x3d,
    const ggml_tensor * const * mm,
    int                         G,
    ggml_tensor *               dst) {
#if !defined(GGML_HIP_AITER) || !ML8_4_DECODE_V2_AVAILABLE
    GGML_UNUSED(ctx); GGML_UNUSED(qrot0); GGML_UNUSED(x3d); GGML_UNUSED(mm); GGML_UNUSED(G); GGML_UNUSED(dst);
    return false;
#else
    if (G < 2 || G > 8 || qrot0 == nullptr || x3d == nullptr || dst == nullptr) {
        return false;
    }
    const ggml_tensor * w0 = mm[0]->src[0];
    if (w0 == nullptr || w0->type != GGML_TYPE_ML8_4) {
        return false;
    }
    const int32_t K = (int32_t) w0->ne[0];
    const int32_t N = (int32_t) w0->ne[1];
    const int32_t M = (int32_t) x3d->ne[2];
    if (M < 1 || M > 16 || x3d->type != GGML_TYPE_F32 || !ggml_is_contiguous(x3d) ||
        x3d->ne[0] != K || x3d->ne[1] != G || x3d->ne[3] != 1) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
        dst->ne[0] != N || dst->ne[1] != G || dst->ne[2] != M || dst->ne[3] != 1) {
        return false;
    }
    const int32_t * qp = (const int32_t *) qrot0->op_params;
    if (qrot0->type != GGML_TYPE_I8 || qp[3] != 0 || qrot0->src[2] != nullptr) {
        return false;   // per-row, ungated quantize only
    }
    cudaStream_t stream = ctx.stream();
    const uint8_t * B[8];
    const uint8_t * L[8];
    const float   * S[8];
    for (int g = 0; g < G; ++g) {
        const ggml_tensor * w    = mm[g]->src[0];
        const ggml_tensor * cent = mm[g]->src[1];
        if (w == nullptr || cent == nullptr || w->type != GGML_TYPE_ML8_4 || cent->type != GGML_TYPE_F8_E4M3 ||
            w->ne[0] != K || w->ne[1] != N || !ggml_is_contiguous(w) || !ggml_is_contiguous(cent) ||
            cent->ne[0] != 16) {
            return false;
        }
        const int32_t lut_group_off = ggml_get_op_params_i32(mm[g], 0);
        if (lut_group_off < 0 || (int64_t) lut_group_off + K / QK_ML8 > cent->ne[1]) {
            return false;
        }
        const ml8_weight_repack_t * repack = ggml_cuda_ml8_get_or_repack(stream, w);
        if (repack == nullptr || repack->layout != ML8_4_LAYOUT_RDNA4_TRFEED) {
            return false;
        }
        B[g] = (const uint8_t *) repack->b_packed;
        L[g] = (const uint8_t *) cent->data + (size_t) lut_group_off * 16;
        S[g] = (const float *) repack->b_scale;
    }

    // Scratch: the quantize writes G*M rows of K fp8 then G*M fp32 scales; the
    // GEMM's 16-row tile reads up to 16*G rows at stride G*K, so size for that.
    const size_t rows_alloc = (size_t) 16 * (size_t) G;
    ggml_cuda_pool_alloc<uint8_t> scratch(ctx.pool(), rows_alloc * ((size_t) K + sizeof(float)));

    // Row-major per-row quantize of all G*M rows, same v4 -> v3 -> v2 cascade
    // as ggml_cuda_op_fp8_quant_rot's block-hadamard branch. Called directly:
    // the op itself takes a TILED layout for >32 rows (%16) under
    // MT_ML8_4_PREFILL_RADIANCE, which this GEMM cannot read.
    const int32_t a_dim = qp[0];
    const int32_t b_dim = qp[1];
    const int32_t kind  = qp[2];
    if (kind != GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD || qrot0->src[1] != nullptr ||
        a_dim <= 0 || a_dim > ML8_QROT_V2_BLOCKHAD_MAX_A || b_dim < 16 || b_dim > 1024 ||
        (b_dim & (b_dim - 1)) != 0 || (int64_t) a_dim * b_dim != K) {
        return false;
    }
    const int n_rows = G * M;
    uint8_t * out_qs    = scratch.get();
    float   * out_scale = (float *) (scratch.get() + (size_t) n_rows * (size_t) K);
    const float * xin   = (const float *) x3d->data;
    if (ggml_cuda_fp8_qrot_v3_disabled() ||
        !(ml8_launch_qrot_v4(stream, false, xin, nullptr, nullptr, 0.0f, out_qs, out_scale, K, a_dim, b_dim, n_rows) ||
          ml8_launch_qrot_v3(stream, false, xin, nullptr, out_qs, out_scale, K, a_dim, b_dim, n_rows))) {
        if (a_dim <= 16) {
            ml8_launch_qrot_v2<16, false>(stream, xin, nullptr, out_qs, out_scale, K, a_dim, b_dim, n_rows);
        } else {
            ml8_launch_qrot_v2<ML8_QROT_V2_BLOCKHAD_MAX_A, false>(stream, xin, nullptr, out_qs, out_scale, K, a_dim, b_dim, n_rows);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    const uint8_t * A       = scratch.get();
    const float   * a_scale = (const float *) (scratch.get() + (size_t) G * (size_t) M * (size_t) K);
    const bool ok = rdna4_gemm_ml84_decode_v2_grouped(
        G, M, A, B, L, S, (float *) dst->data, a_scale,
        /*M_pad=*/16, N, K, /*lda=*/G * K, /*sa=*/G, /*ldc=*/G * N, stream);
    if (!ok) {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    ml8_gemm_log_once("decode-v2-grouped", M, N, K, G);
    return true;
#endif
}

// ─────────────────────────────────────────────────────────────────────
// Generic (non-RDNA4) ML8_4 mul_mat: dequantize the native block_ml8_4 weight
// to f16, the caller (ggml-cuda.cu) runs the regular f16 mul_mat on it. The
// gfx1201 kernels in the AITER dispatch are compiled to empty bodies for every
// other arch and a non-AITER build has no ML8_4 GEMM at all, so this is the
// only ML8_4 path for e.g. the RX 6900 XT (gfx1030). Same math as
// ml8_get_rows_kernel (lo-nibble first, LUT row g + lut_group_off).
// ─────────────────────────────────────────────────────────────────────
static __global__ void ml8_4_dequant_f16_kernel(
    const block_ml8_4 * __restrict__ w,    // [N rows][n_groups_k blocks]
    const uint8_t     * __restrict__ lut,  // [n_groups_lut, 16] fp8 e4m3
    half              * __restrict__ y,    // [N, K] row-major
    int n_groups_k, int lut_group_off, int64_t n_bytes) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;  // one qs byte
    if (t >= n_bytes) {
        return;
    }
    const int64_t b = t / (QK_ML8 / 2);
    const int     p = (int) (t % (QK_ML8 / 2));
    const int     g = (int) (b % n_groups_k);
    const float   scale = w[b].scale;
    const uint8_t byte  = w[b].qs[p];
    const uint8_t * lut_g = lut + (int64_t) (g + lut_group_off) * 16;
    y[b * QK_ML8 + 2 * p]     = __float2half(ml8_fp8_e4m3_to_fp32(lut_g[byte & 0x0F]) * scale);
    y[b * QK_ML8 + 2 * p + 1] = __float2half(ml8_fp8_e4m3_to_fp32(lut_g[(byte >> 4) & 0x0F]) * scale);
}

bool ggml_cuda_ml8_4_use_generic(int device) {
#ifndef GGML_HIP_AITER
    GGML_UNUSED(device);
    return true;
#else
    static const bool force = [] {
        const char * e = getenv("MT_ML8_4_GENERIC");
        return e != nullptr && atoi(e) != 0;
    }();
    return force || !GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc);
#endif
}

void ggml_cuda_ml8_4_dequant_f16(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor *         w,
    const ggml_tensor *         cent,
    int32_t                     lut_group_off,
    half *                      y) {
    GGML_ASSERT(w->type == GGML_TYPE_ML8_4 && cent->type == GGML_TYPE_F8_E4M3);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(cent));
    cudaStream_t  stream     = ctx.stream();
    const int32_t K          = (int32_t) w->ne[0];
    const int32_t N          = (int32_t) (ggml_nelements(w) / K);
    const int     n_groups_k = (int) (K / QK_ML8);
    const int64_t n_blocks   = ggml_nelements(w) / QK_ML8;
    const int64_t n_bytes    = n_blocks * (QK_ML8 / 2);

    // a weight uploaded through set_tensor was packed in place into the
    // kernel layout (g_ml8_inplace); get the on-disk block layout back first
    const block_ml8_4 * w_blocks = (const block_ml8_4 *) w->data;
    ggml_cuda_pool_alloc<uint8_t> unpacked(ctx.pool());
    {
        ml8_weight_repack_t info;
        bool packed = false;
        {
            std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
            auto it = g_ml8_inplace.find(w->data);
            if (it != g_ml8_inplace.end() && it->second.packed) {
                info = it->second.info; packed = true;
            }
        }
        if (!packed && (w->flags & GGML_TENSOR_FLAG_ML8_PACKED)) {
            info.b_packed = w->data;
            info.b_scale  = (char *) w->data + (size_t) (K / 2) * (size_t) N;
            info.layout   = ml8_4_layout_for_tensor((int32_t) N);
            packed = true;
        }
        if (packed) {
            unpacked.alloc((size_t) n_blocks * sizeof(block_ml8_4));
            ml8_4_unpack_for_layout(stream, (const uint8_t *) info.b_packed, (const float *) info.b_scale,
                unpacked.get(), N, K, n_groups_k, info.layout);
            w_blocks = (const block_ml8_4 *) unpacked.get();
        }
    }

    const int     threads = 256;
    const int64_t grid    = (n_bytes + threads - 1) / threads;
    ml8_4_dequant_f16_kernel<<<(unsigned) grid, threads, 0, stream>>>(
        w_blocks, (const uint8_t *) cent->data, y, n_groups_k, lut_group_off, n_bytes);
    CUDA_CHECK(cudaGetLastError());
}

// ─────────────────────────────────────────────────────────────────────
// ML8_4 on non-RDNA4 devices through MXFP4's own mmvq/mmq kernels: the weight
// blocks are read in place, the per-K-group e4m3 codebook is turned into int8
// tables (16 lanes per group) in the same launch that quantizes the activations,
// and the dot products are the MXFP4 dp4a pipeline.
// ─────────────────────────────────────────────────────────────────────
// x [M][K] f32 -> q8_1 blocks [M][K/32] with every 8-chunk even-elements-first
// (what vec_dot_ml8_4_q8_1 / the ML8_4 mmvq branch expect); grid.y == M carries
// the centroid LUT conversion so the prologue is one launch, like MXFP4's
// quantize_q8_1. Same thread shape as quantize_q8_1: 4 floats per thread, 8 lanes
// per 32-value block; thread pairs swap halves so each writes one even/odd int.
#define ML8_Q8_1_THREADS 256
static __global__ void ml8_4_quant_x_q8_1_kernel(const float * __restrict__ x, block_q8_1 * __restrict__ yq,
        int64_t K, int64_t x_stride, int64_t M,
        const uint8_t * __restrict__ lut, int8_t * __restrict__ lut_q, float * __restrict__ lut_d,
        int n_groups_k, int lut_group_off) {
    if ((int64_t) blockIdx.y == M) {
        // codebook: 16 lanes per group, one centroid each
        const int t = blockIdx.x * blockDim.x + threadIdx.x;
        const int g = t >> 4;
        const int j = t & 15;
        const float v = g < n_groups_k ? ml8_fp8_e4m3_to_fp32(lut[(int64_t) (g + lut_group_off) * 16 + j]) : 0.0f;
        float amx = fabsf(v);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amx = fmaxf(amx, __shfl_xor_sync(0xFFFFFFFF, amx, off, WARP_SIZE));
        }
        if (g < n_groups_k) {
            lut_q[g * 16 + j] = (int8_t) (amx == 0.0f ? 0 : __float2int_rn(v * (127.0f / amx)));
            if (j == 0) {
                lut_d[g] = amx / 127.0f;
            }
        }
        return;
    }
    const int64_t i0 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i0 >= K) {
        return;
    }
    const int64_t c  = blockIdx.y;
    const float4  xi = *(const float4 *) (x + c * x_stride + i0);
    float amx = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        amx = fmaxf(amx, __shfl_xor_sync(0xFFFFFFFF, amx, off, WARP_SIZE));
    }
    const float d  = amx / 127.0f;
    const float id = amx == 0.0f ? 0.0f : 127.0f / amx;
    const int q0 = __float2int_rn(xi.x * id), q1 = __float2int_rn(xi.y * id);
    const int q2 = __float2int_rn(xi.z * id), q3 = __float2int_rn(xi.w * id);
    // lower thread of a pair holds x0..x3 of an 8-chunk, upper holds x4..x7:
    // even int = (x0 x2 x4 x6), odd int = (x1 x3 x5 x7)
    const int evn = (q0 & 0xFF) | ((q2 & 0xFF) << 8);
    const int odd = (q1 & 0xFF) | ((q3 & 0xFF) << 8);
    const bool hi = (threadIdx.x & 1) != 0;
    const int  send  = hi ? evn : odd;                     // what the partner needs
    const int  recv  = __shfl_xor_sync(0xFFFFFFFF, send, 1, WARP_SIZE);
    const int  mine  = hi ? odd : evn;
    const int  word  = hi ? (recv | (mine << 16)) : (mine | (recv << 16));
    block_q8_1 * b = yq + c * (K / 32) + i0 / 32;
    ((int *) b->qs)[(i0 % 32) / 4] = word;                 // lo thread -> even int, hi thread -> odd int
    if (i0 % 32 == 0) {
        b->ds = make_half2(d, 0.0f);                       // partial sum unused by ML8_4
    }
}

bool ggml_cuda_ml8_4_gemv_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    const ggml_tensor * x    = dst->src[2];
    const int64_t K = w->ne[0];
    const int64_t N = w->ne[1];
    const int64_t M = x->ne[1];
    if (w->type != GGML_TYPE_ML8_4 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        w->ne[2] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        !ggml_is_contiguous(w) || x->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        K % QK_ML8 != 0 || x->nb[1] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    cudaStream_t  stream        = ctx.stream();
    const int     n_groups_k    = (int) (K / QK_ML8);
    const int32_t lut_group_off = ggml_get_op_params_i32(dst, 0);

    // weight packed in place by set_tensor (resident weights / tests): back to block layout
    const block_ml8_4 * w_blocks = (const block_ml8_4 *) w->data;
    ggml_cuda_pool_alloc<uint8_t> unpacked(ctx.pool());
    {
        ml8_weight_repack_t info;
        bool packed = false;
        {
            std::lock_guard<std::mutex> lock(g_ml8_inplace_mu);
            auto it = g_ml8_inplace.find(w->data);
            if (it != g_ml8_inplace.end() && it->second.packed) {
                info = it->second.info; packed = true;
            }
        }
        if (!packed && (w->flags & GGML_TENSOR_FLAG_ML8_PACKED)) {
            info.b_packed = w->data;
            info.b_scale  = (char *) w->data + (size_t) (K / 2) * (size_t) N;
            info.layout   = ml8_4_layout_for_tensor((int32_t) N);
            packed = true;
        }
        if (packed) {
            unpacked.alloc((size_t) N * n_groups_k * sizeof(block_ml8_4));
            ml8_4_unpack_for_layout(stream, (const uint8_t *) info.b_packed, (const float *) info.b_scale,
                unpacked.get(), (int32_t) N, (int32_t) K, n_groups_k, info.layout);
            w_blocks = (const block_ml8_4 *) unpacked.get();
        }
    }

    const uint8_t * lut      = (const uint8_t *) cent->data;
    const int64_t   x_stride = x->nb[1] / sizeof(float);
    const int64_t   y_stride = dst->nb[1] / sizeof(float);

    if (M <= MMVQ_MAX_BATCH_SIZE) {
        // decode widths: MXFP4's mmvq kernel with the ML8_4 dot product
        ggml_cuda_pool_alloc<block_q8_1> yq(ctx.pool(), (size_t) (K / 32) * M);
        ggml_cuda_pool_alloc<int8_t>     lut_q(ctx.pool(), (size_t) n_groups_k * 16);
        ggml_cuda_pool_alloc<float>      lut_d(ctx.pool(), (size_t) n_groups_k);
        const int  bx    = (int) std::max<int64_t>((K / 4 + ML8_Q8_1_THREADS - 1) / ML8_Q8_1_THREADS, (n_groups_k * 16 + ML8_Q8_1_THREADS - 1) / ML8_Q8_1_THREADS);
        const dim3 grid((unsigned) bx, (unsigned) (M + 1), 1);
        ml8_4_quant_x_q8_1_kernel<<<grid, ML8_Q8_1_THREADS, 0, stream>>>(
            (const float *) x->data, yq.get(), K, x_stride, M, lut, lut_q.get(), lut_d.get(), n_groups_k, lut_group_off);
        ggml_cuda_ml8_4_mul_mat_vec_q(w_blocks, lut_q.get(), lut_d.get(), yq.get(), (float *) dst->data,
            (int) K, (int) N, (int) M, n_groups_k, (int) (K / 32), (int) y_stride, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // wider batches: MXFP4's mmq kernel with the ML8_4 tile loader (same launch count as MXFP4)
    ggml_cuda_ml8_4_mul_mat_q(ctx, w_blocks, lut + (int64_t) lut_group_off * 16, (const float *) x->data, x_stride,
        (float *) dst->data, y_stride, K, N, M);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// Offline pre-packing of ML8_4 weights (e.g. expert pages for an RDNA4 worker):
// src = native block_ml8_4 [N][K/64] in device memory, dst = the device GEMM
// layout the in-place load repack would produce (packed nibbles, then fp32
// scales; same byte count). Returns false when this device's layout for N is not
// a packed one (then the weight should stay native).
extern "C" GGML_BACKEND_API bool ggml_cuda_ml8_4_pack_device(const void * src, void * dst, int64_t N, int64_t K, void * stream) {
    if (N <= 0 || K <= 0 || K % QK_ML8 != 0) {
        return false;
    }
    const int32_t layout = ml8_4_layout_for_tensor((int32_t) N);
    if (layout != ML8_4_LAYOUT_RDNA4_TRFEED) {
        return false;
    }
    const int32_t n_groups_k = (int32_t) (K / QK_ML8);
    uint8_t * dst_packed = (uint8_t *) dst;
    float   * dst_scale  = (float *) (dst_packed + (size_t) (K / 2) * (size_t) N);
    ml8_4_pack_for_layout((cudaStream_t) stream, (const uint8_t *) src, dst_packed, dst_scale,
        (int32_t) N, (int32_t) K, n_groups_k, layout);
    return true;
}
#else  // !defined(GGML_USE_HIP)
// ml8.cu uses HIP-specific kernels and functions: CUDA stubs return false (not handled).
// Call sites in ggml-cuda.cu and other backends should have fallbacks for when ml8 is unavailable.

void ggml_cuda_ml8_repack_blocks(cudaStream_t, const void *, void *, float *, int32_t, int32_t, int32_t) { GGML_ABORT("ggml_cuda_ml8_repack_blocks: HIP only (unreachable on CUDA: ml8 inplace/quant paths are gated off)"); }
const ml8_weight_repack_t * ggml_cuda_ml8_get_or_repack(ggml_backend_cuda_context &, const ggml_tensor *) { return nullptr; }
void ggml_cuda_ml8_clear_cache(void) {}
bool ggml_cuda_ml8_cache_has_key_in_range(const void *, size_t) { return true; }
void ggml_cuda_ml8_prewarm_for_capture(int, cudaStream_t) {}
bool ggml_cuda_ml8_inplace_eligible(const ggml_tensor *) { return false; }
size_t ggml_cuda_ml8_inplace_alloc_size(const ggml_tensor *) { return 0; }
void ggml_cuda_ml8_inplace_set(cudaStream_t, ggml_tensor *, const void *, size_t, size_t, size_t, size_t, size_t) { GGML_ABORT("ggml_cuda_ml8_inplace_set: HIP only (unreachable on CUDA: ml8 inplace/quant paths are gated off)"); }
void ggml_cuda_ml8_inplace_get(cudaStream_t, const ggml_tensor *, void *, size_t, size_t) { GGML_ABORT("ggml_cuda_ml8_inplace_get: HIP only (unreachable on CUDA: ml8 inplace/quant paths are gated off)"); }
bool ggml_cuda_ml8_inplace_is_packed(const void *) { return false; }
bool ggml_cuda_ml8_inplace_get_rows(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
void ggml_cuda_ml8_inplace_alias(const void *, const void *) {}
void ggml_cuda_ml8_inplace_forget_range(const void *, size_t) {}
bool ggml_cuda_ml8_fp8_radiance_offline_plan(const ggml_tensor *, size_t *, size_t *, bool *) { return false; }
bool ggml_cuda_ml8_fp8_radiance_offline_convert(int, const ggml_tensor *, const void *, void *) { return false; }
void ggml_cuda_ml8_fp8_radiance_aux_provide(const char *, const void *, size_t) {}
void ggml_cuda_ml8_fp8_radiance_preconverted_note(const ggml_tensor *) {}
void ggml_cuda_ml8_quantize_activations(ggml_backend_cuda_context &, ggml_tensor *, bool) { GGML_ABORT("ggml_cuda_ml8_quantize_activations: HIP only (unreachable on CUDA: ml8 inplace/quant paths are gated off)"); }
void ggml_cuda_ml8_quantize_activations_generic(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("ggml_cuda_ml8_quantize_activations_generic: HIP only (unreachable on CUDA: ml8 inplace/quant paths are gated off)"); }
void ggml_cuda_op_ml8_mul_mat(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("ml8_mul_mat: HIP only"); }
bool ggml_cuda_ml8_4_use_generic(int) { return false; }
bool ggml_cuda_ml8_4_gemv_generic(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
void ggml_cuda_ml8_4_dequant_f16(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, int, __half *) { GGML_ABORT("ml8_4_dequant_f16: HIP only"); }
bool ggml_cuda_ml8_4_mul_mat_supports_bf16_out(int64_t, int64_t) { return false; }
bool ggml_cuda_ml8_4_mul_mat_prequant(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
bool ggml_cuda_ml8_4_grouped_decode(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor * const *, int, ggml_tensor *) { return false; }
void ggml_cuda_op_ml8_get_rows(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("ml8_get_rows: HIP only"); }
void ggml_cuda_op_ml8_fp8_mul_mat(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("ml8_fp8_mul_mat: HIP only"); }
void ggml_cuda_ml8_repack_blocks_moe(cudaStream_t, const void *, void *, float *, int32_t, int32_t, int32_t, const int32_t *, int32_t, int32_t) { GGML_ABORT("ggml_cuda_ml8_repack_blocks_moe: HIP only (unreachable on CUDA: ml8 inplace/quant paths are gated off)"); }
const ml8_weight_repack_moe_t * ggml_cuda_ml8_get_or_repack_moe(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return nullptr; }
void ggml_cuda_op_ml8_mul_mat_id(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("ml8_mul_mat_id: HIP only"); }
void ggml_cuda_op_ml8_apply_rotation(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("ml8_apply_rotation: HIP only"); }
bool ggml_cuda_ml8_can_fuse_rot_mm(const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_op_ml8_mul_mat_fused(ggml_backend_cuda_context &, const ggml_tensor *, ggml_tensor *) { GGML_ABORT("ml8_mul_mat_fused: HIP only"); }
bool ggml_cuda_ml8_can_fuse_ffn_swiglu(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *) { return false; }
void ggml_cuda_op_ml8_ffn_gate_up_swiglu(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { GGML_ABORT("ml8_ffn_gate_up_swiglu: HIP only"); }
bool ggml_cuda_op_fp8_quant_rot_fused_norm(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
void ggml_cuda_op_fp8_quant_rot(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("fp8_quant_rot: HIP only"); }
void ggml_cuda_op_fp8_mul_mat(ggml_backend_cuda_context &, ggml_tensor *) { GGML_ABORT("fp8_mul_mat: HIP only"); }
void * ggml_cuda_ml8_inplace_fp8_b128_unpack_to_device(cudaStream_t, const ggml_tensor *) { return nullptr; }
void * ggml_cuda_ml8_inplace_ml8fp8_unpack_to_device(cudaStream_t, const ggml_tensor *) { return nullptr; }
bool ggml_cuda_fp8_b128_layout_is_per_row(void) { return false; }
bool ggml_cuda_ml8_4_mul_mat_q(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
bool ggml_cuda_ml8_4_mul_mat_vec_q(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
#endif  // defined(GGML_USE_HIP)
