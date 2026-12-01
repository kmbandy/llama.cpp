#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-wp-gate.h"
#include <chrono>
#include <thread>

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/wp-tp-trace.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/mxfp4-radiance.cuh"
#include "ggml-cuda/nvfp4-radiance.cuh"
#include "ggml-cuda/ml8fp8-moe.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-copy.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/mt_pagedattn.cuh"
#include "ggml-cuda/mt_sparse_attn_dsv4.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/inkling2.cuh"  // upstream Inkling 2 fused ops (D9)
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/ml8.cuh"
#include "ggml-cuda/hc-fuse/hc-fuse.cuh"  // GGML_OP_HC_READ_DOWN / _MIX
#include "ggml-cuda/ml8_3.cuh"
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
#include "ggml-cuda/ml8-moe/ml8-moe-op.cuh"  // GGML_OP_ML8_MOE_FFN (HIP, gfx12 builds only)
#include "ggml-cuda/wp-wallclock.cuh"        // wp_wall_clock_khz (physical ordinal)
#include "ggml-cuda/wp-ml8-phased.cuh"     // WP_LOCAL_PHASED (definitions; included only here)
#endif
#include "ggml-ml8.h"  // FP8_B128 phase 2: GGML_FP8_QUANT_ROT_KIND_* constants

// ML8_FP8 weights flagged GGML_TENSOR_FLAG_ML8_FP8_MOE hold the radiance MoE blob, not block_ml8_fp8: only the
// ml8fp8-moe.cu path may read them. Inplace/repack ML8 paths below must skip them (they are 3-D, so the in-place
// registry would decline anyway; the guard makes that explicit).
static inline bool ggml_cuda_is_ml8_fp8_moe(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_ML8_FP8 && (t->flags & GGML_TENSOR_FLAG_ML8_FP8_MOE);
}
static inline bool ggml_cuda_ml8_inplace_ok(const ggml_tensor * t) {
    return !ggml_cuda_is_ml8_fp8_moe(t) && ggml_cuda_ml8_inplace_eligible(t);
}
#if defined(GGML_HIP_R4D_MOE)
#include "ggml-cuda/r4d-moe/ggml-r4d-moe.h"

// MT_ML8_MOE_R4D=1 tries radiance's ml8_4 MoE GEMM before the default ML8_MUL_MAT_ID path.
static bool ggml_cuda_ml8_moe_r4d_enabled() {
    static const bool on = [] {
        const char * e = getenv("MT_ML8_MOE_R4D");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}
#endif

// MT_ML8_4_RADIANCE_FUSE: ml8-4 activation-pipeline fusion straight into
// radiance's tiled fp8 A layout (radiance_quant.h -- another agent's file
// under ggml-cuda/ml8.cu's aiter-integration/rdna4_fp8_gemm/ directory, not
// this file's to create/edit). Same __has_include guard pattern ml8.cu uses
// for gemm_ml84_decode_v2.h/gemm_ml84_radiance.h: stubs below always
// decline (return false) so MT_ML8_4_RADIANCE_FUSE is a no-op if this file
// is ever built against a tree where radiance_quant.h hasn't landed yet.
// Real contract (radiance_quant.h's own header comment has the full detail
// -- rot_kind/a_dim/b_dim/norm_w mirror GGML_OP_FP8_QUANT_ROT's own
// op_params/src[1] exactly, see ggml.h and ggml_cuda_op_fp8_quant_rot_fused_norm
// in ml8.cu):
//   rdna4_ml8_qrot_tiled(x, h_a, rot_kind, a_dim, b_dim, norm_w, norm_eps,
//                        M, K, A_tiled, a_scale, stream, y_out=nullptr)
//     -- norm(optional)+rotate+per-row-e4m3-quant straight into radiance's
//        TILED A layout (ceil(M/16)*16*K bytes) + a_scale[M]. `y_out`
//        (nullable, trailing, defaulted) additionally writes the fp32
//        normalized (unrotated) row -- what the RMS_NORM*w MUL node would
//        have produced -- so a second, non-fused consumer of that same MUL
//        output (pattern A's multi-use case below) still sees correct
//        data even though the MUL node itself is skipped.
//   rdna4_ml8_qrot_add_tiled(x, residual, residual_out, h_a, rot_kind,
//                            a_dim, b_dim, norm_w, norm_eps, M, K, A_tiled,
//                            a_scale, stream, y_out=nullptr)
//     -- same, with a fused residual add at the load (r = x + residual,
//        residual may be null); if residual_out != null, r is also written
//        there in fp32 for the next residual add in the chain. `y_out` as
//        above.
//   rdna4_ml8_qrot_silu_mul_tiled(gate_up, gate_first, h_a, rot_kind, a_dim,
//                                 b_dim, M, N, A_tiled, a_scale, stream)
//     -- silu(gate)*up (ggml's fused-GLU [M,2*N] layout, gate_first per
//        ggml_glu's `swapped` op_param) + rotate + per-row-e4m3-quant into
//        the tiled A layout (N plays K's role) + a_scale[M]. No norm_w (the
//        GLU output is never renormalized in these models).
//   rdna4_ml8_qrot_silu_mul_split_tiled(gate, up, h_a, rot_kind, a_dim,
//                                       b_dim, M, N, A_tiled, a_scale,
//                                       stream)
//     -- same as rdna4_ml8_qrot_silu_mul_tiled but for ggml_glu_split's
//        SEPARATE gate/up tensors (two independent ML8_MUL_MAT outputs,
//        not one concatenated [M,2*N] tensor) -- see pattern B's split
//        variant below. gate/up are each fp32 [M,N]; no gate_first (the
//        split form's operand order is unambiguous: gate is always the
//        SiLU-activated operand -- ggml_glu_split() hardcodes swapped=false
//        and unary.cu's split-form kernel ignores op_params[1] whenever
//        src[1] is non-null, see ggml.c:3181-3187 and
//        ggml_cuda_op_unary_gated in unary.cu).
//   rdna4_ml8_qrot_gated_norm_tiled(o, z, z_nb1, z_nb2, norm_w, norm_eps,
//                                   head_dim, n_heads, h_a, rot_kind, a_dim,
//                                   b_dim, M, A_tiled, a_scale, stream,
//                                   y_out=nullptr)
//     -- pattern C (the GDN OUTPUT gated RMSNorm feeding ssm_out,
//        src/models/qwen35.cpp's build_norm_gated): normalized =
//        rmsnorm_per_head(o, head_dim, n_heads, eps) * norm_w[head_dim];
//        gated = normalized * silu(z) (z read via its own nb1/nb2 -- may be
//        a genuinely strided view of a larger fused projection, only
//        head_dim's own per-element stride is required contiguous); rotate
//        + per-row-e4m3-quant into the tiled A layout (K = head_dim*n_heads
//        plays the other entry points' K) + a_scale[M]. `y_out` as above.
//   rdna4_ml8_qrot_gated_norm_tiled_r4d(o_bf16, o_nb_head, o_nb_tok, head_src,
//                                       z, z_nb1, z_nb2, norm_w, norm_eps,
//                                       head_dim, n_heads, h_a, rot_kind,
//                                       a_dim, b_dim, M, A_tiled, a_scale,
//                                       stream, y_out=nullptr)
//     -- same math as rdna4_ml8_qrot_gated_norm_tiled, but reads `o` bf16
//        straight out of libr4d's own chunk_scan output (mt_gdn_r4d.cu's
//        GDN adapter, MAD_USE_R4D_GDN_RAW_OUT=1) instead of ggml's
//        unpermuted fp32 tensor: o_bf16[row, head_src[h], d] (head_src NULL
//        = identity) in place of o[row, h, d], skipping that adapter's own
//        fp32 un-permute-cast pass for sites this fuses. See ggml-cuda.cu's
//        pattern C / mt_gdn_r4d.cuh's r4d_gdn_raw_out for the handshake.
// All six return false ("not handled", A_tiled/a_scale untouched) when
// they decline a shape; a `true` return means a kernel was launched.
#if defined(GGML_USE_HIP) && __has_include("ggml-cuda/aiter-integration/rdna4_fp8_gemm/radiance_quant.h")
#include "ggml-cuda/aiter-integration/rdna4_fp8_gemm/radiance_quant.h"
#define ML8_4_RADIANCE_QUANT_AVAILABLE 1
#else
#define ML8_4_RADIANCE_QUANT_AVAILABLE 0
#define RDNA4_ML8_QROT_KIND_KRONECKER      1
#define RDNA4_ML8_QROT_KIND_BLOCK_HADAMARD 2
static inline bool rdna4_ml8_qrot_tiled(
    const float * /*x*/, const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/,
    const float * /*norm_w*/, float /*norm_eps*/, int /*M*/, int /*K*/, uint8_t * /*A_tiled*/,
    float * /*a_scale*/, cudaStream_t /*stream*/, float * /*y_out*/ = nullptr) {
    return false;
}
static inline bool rdna4_ml8_qrot_add_tiled(
    const float * /*x*/, const float * /*residual*/, float * /*residual_out*/,
    const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/,
    const float * /*norm_w*/, float /*norm_eps*/, int /*M*/, int /*K*/,
    uint8_t * /*A_tiled*/, float * /*a_scale*/, cudaStream_t /*stream*/, float * /*y_out*/ = nullptr) {
    return false;
}
static inline bool rdna4_ml8_qrot_silu_mul_tiled(
    const float * /*gate_up*/, int /*gate_first*/, const void * /*h_a*/,
    int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/, int /*M*/, int /*N*/,
    uint8_t * /*A_tiled*/, float * /*a_scale*/, cudaStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_ml8_qrot_silu_mul_split_tiled(
    const float * /*gate*/, const float * /*up*/, const void * /*h_a*/,
    int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/, int /*M*/, int /*N*/,
    uint8_t * /*A_tiled*/, float * /*a_scale*/, cudaStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_ml8_qrot_silu_mul_split_tiled_bf16(
    const void * /*gate*/, const void * /*up*/, const void * /*h_a*/,
    int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/, int /*M*/, int /*N*/,
    uint8_t * /*A_tiled*/, float * /*a_scale*/, cudaStream_t /*stream*/) {
    return false;
}
static inline bool rdna4_ml8_qrot_tiled_bf16(
    const void * /*x_bf16*/, const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/,
    const float * /*norm_w*/, float /*norm_eps*/, int /*M*/, int /*K*/, uint8_t * /*A_tiled*/,
    float * /*a_scale*/, cudaStream_t /*stream*/, float * /*y_out*/ = nullptr, bool /*y_out_bf16*/ = false) {
    return false;
}
static inline bool rdna4_ml8_qrot_add_tiled_bf16res(
    const void * /*x_bf16*/, const void * /*residual_bf16*/, void * /*residual_out_bf16*/,
    const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/, const float * /*norm_w*/,
    float /*norm_eps*/, int /*M*/, int /*K*/, uint8_t * /*A_tiled*/, float * /*a_scale*/,
    cudaStream_t /*stream*/, float * /*y_out*/ = nullptr, bool /*y_out_bf16*/ = false) {
    return false;
}
static inline bool rdna4_ml8_qrot_gated_norm_tiled(
    const float * /*o*/, const float * /*z*/, size_t /*z_nb1*/, size_t /*z_nb2*/,
    const float * /*norm_w*/, float /*norm_eps*/, int /*head_dim*/, int /*n_heads*/,
    const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/, int /*M*/,
    uint8_t * /*A_tiled*/, float * /*a_scale*/, cudaStream_t /*stream*/, float * /*y_out*/ = nullptr) {
    return false;
}
static inline bool rdna4_ml8_qrot_gated_norm_tiled_r4d(
    const void * /*o_bf16*/, size_t /*o_nb_head*/, size_t /*o_nb_tok*/, const int32_t * /*head_src*/,
    const float * /*z*/, size_t /*z_nb1*/, size_t /*z_nb2*/,
    const float * /*norm_w*/, float /*norm_eps*/, int /*head_dim*/, int /*n_heads*/,
    const void * /*h_a*/, int /*rot_kind*/, int /*a_dim*/, int /*b_dim*/, int /*M*/,
    uint8_t * /*A_tiled*/, float * /*a_scale*/, cudaStream_t /*stream*/, float * /*y_out*/ = nullptr) {
    return false;
}
#endif
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmv-smallm.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/sinkhorn.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/sleep.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"

// BEGIN GDN-GLUE-FUSE
#include "ggml-cuda/gdn-glue.cuh"   // WP_GDN_GLUE_FUSE=1: exact batching of heterogeneous F32 state copies (gdn-glue.cu)
// END GDN-GLUE-FUSE
// gdn_mix.cu: fused qwen4exp GatedDeltaNet token mixer (GGML_OP_GDN_MIX)
void ggml_cuda_op_gdn_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_gdn_mix_supported(const ggml_tensor * dst);
// moe-route-fused.cu: fused qwen4exp MoE routing (GGML_OP_MOE_ROUTE_POST) and tail (GGML_OP_MOE_TAIL)
void ggml_cuda_op_moe_route_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_moe_route_post_supported(const ggml_tensor * dst);
void ggml_cuda_op_moe_tail(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_moe_tail_supported(const ggml_tensor * dst);
// qsa-fused-op.cu: fused qwen4exp QSA k-pool indexer and attention prologue/epilogue (GGML_OP_QSA_*)
void ggml_cuda_op_qsa_pool_qprep(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_qsa_score(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_qsa_select_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_qsa_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_qsa_epilogue(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_qsa_supported(const ggml_tensor * dst);
#include "ggml-cuda/dflash_conv.cuh"
#include "ggml-cuda/tp-allreduce.cuh"
#include "ggml-cuda/mt_gdn_r4d.cuh"  // ggml_cuda_try_gdn_conv_prep_fusion (MAD-406 follow-up; no-op unless MAD_USE_R4D_GDN_CONV=1)
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/turbo-wht.cuh"
#include "ggml-cuda/wp-node-trace.cuh"
#include "ggml-cuda/wp-op-profile.cuh"
#include "ggml-cuda/wp-flag-gate.cuh"  // GGML_OP_WP_FLAG_GATE (HIP only)
#include "ggml-cuda/wp-issue-publish.cuh"  // GGML_OP_WP_ISSUE_PUBLISH (HIP only)
#include "ggml-cuda/mmvq-tq.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/wait-add.cuh"
#include "ggml-cuda/xdev-p2p.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <deque>
#include <memory>
#include <mutex>
#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif
#include <set>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ggml-backend-dl.h"
#include <nvml.h>
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// NOTE(fork): upstream early-returns here when the physical device already matches
// the current one ("faster on Windows"). That optimization is unsafe on ROCm
// multi-GPU with uninitialized thread contexts (ggml-org/llama.cpp#21140), so we
// keep upstream's virtual->physical translation but always call cudaSetDevice.
void ggml_cuda_set_device(int device) {
    const int physical_device = ggml_cuda_get_physical_device(device);
    CUDA_CHECK(cudaSetDevice(physical_device));
}

// Makes `device` (a ggml id, mapped to its physical ordinal) the current device for the lifetime of the scope and
// restores the previous one. Copies issued on a stream/per-thread default stream run on the CURRENT device, so every
// copy that has an initiator (the source device of a peer copy) takes its scope here instead of relying on the caller.
struct ggml_cuda_device_scope {
    int prev   = -1;
    int target = -1;
    explicit ggml_cuda_device_scope(int device) {
        CUDA_CHECK(cudaGetDevice(&prev));
        target = ggml_cuda_get_physical_device(device);
        // always select (see ggml_cuda_set_device: skipping when it already matches is unsafe on ROCm multi-GPU
        // with uninitialized thread contexts)
        CUDA_CHECK(cudaSetDevice(target));
    }
    ~ggml_cuda_device_scope() {
        if (prev >= 0 && prev != target) {
            (void) cudaSetDevice(prev);
        }
    }
    ggml_cuda_device_scope(const ggml_cuda_device_scope &) = delete;
    ggml_cuda_device_scope & operator=(const ggml_cuda_device_scope &) = delete;
};

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

// WP_ALLOC_LOG=1: log every device allocation (size, device, wall clock) to
// stderr so a VRAM->GTT eviction spike on a nearly-full card can be attributed
// to the allocation that triggered it. Off unless set; one getenv at first use.
static bool wp_alloc_log_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("WP_ALLOC_LOG");
        return e != nullptr && e[0] == '1';
    }();
    return enabled;
}
static void wp_alloc_log(const char * what, int device, size_t size, size_t extra) {
    if (!wp_alloc_log_enabled()) {
        return;
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tmv;
    localtime_r(&ts.tv_sec, &tmv);
    fprintf(stderr, "wp alloc-log %02d:%02d:%02d.%03ld %s device=%d size=%.1fMiB extra=%.1fMiB\n",
            tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ts.tv_nsec / 1000000, what, device,
            size / 1048576.0, extra / 1048576.0);
}

// MAD-LAB 2026-09-13 (VRAM->GTT eviction incident): amdgpu/KFD does not fail an
// over-budget device allocation -- it evicts the WHOLE process's resident VRAM
// into GTT (host RAM) to satisfy it. On a 16 GB host that took the box down twice
// (18.7 GB evicted in one second on the display GPU). So the runtime must never
// ask the driver for memory the device does not have: every device allocation
// after model load goes through ggml_cuda_device_malloc (pool misses, backend
// buffers, gallocr regrowth) or the VMM pool's cuMemCreate, and both now check
// live free VRAM against GGML_CUDA_VRAM_RESERVE_MB (default 512 MiB) first. A
// refused allocation fails the request (ggml_cuda_pool_oom below ->
// GGML_STATUS_ALLOC_FAILED), it does not abort and it never reaches the driver.
// Every post-load device allocation is also logged at INFO with its size and
// the free VRAM before it, so the server log attributes growth to a call site.
struct ggml_cuda_pool_oom : public std::runtime_error {
    int    device;
    size_t requested;
    size_t free_before;
    ggml_cuda_pool_oom(int device, size_t requested, size_t free_before)
        : std::runtime_error("ggml_cuda: device allocation refused (VRAM reserve)"),
          device(device), requested(requested), free_before(free_before) {}
};

static size_t ggml_cuda_vram_reserve_bytes() {
    static const size_t reserve = [] {
        // Default 0 = LOG ONLY, never refuse: behaviour identical to before this
        // change except that every post-load device allocation is attributed in
        // the log. Set GGML_CUDA_VRAM_RESERVE_MB>0 to turn on refusal.
        const char * e = getenv("GGML_CUDA_VRAM_RESERVE_MB");
        const long long mb = e ? atoll(e) : 0;
        return (size_t) (mb < 0 ? 0 : mb) * 1024ull * 1024ull;
    }();
    return reserve;
}

// returns true if `size` bytes may be allocated on `device` without dipping under
// the reserve; logs the allocation either way. `what` names the call site.
static bool ggml_cuda_vram_budget_check(const char * what, int device, size_t size, size_t * free_out) {
    ggml_cuda_set_device(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        if (free_out) { *free_out = 0; }
        return true; // cannot measure: keep the old behaviour rather than block loading
    }
    if (free_out) { *free_out = free_b; }
    const size_t reserve = ggml_cuda_vram_reserve_bytes();
    if (reserve > 0 && size + reserve > free_b) {
        GGML_LOG_ERROR(GGML_CUDA_NAME " vram-budget: REFUSING %s of %.1f MiB on device %d: free %.1f MiB of %.1f MiB, reserve %.1f MiB (GGML_CUDA_VRAM_RESERVE_MB) -- the driver would have evicted this process to GTT\n",
                       what, size / 1048576.0, device, free_b / 1048576.0, total_b / 1048576.0, reserve / 1048576.0);
        return false;
    }
    // raw stderr like the "wp hip-graphs" prints: common_log demotes GGML_LOG_INFO to trace (verbosity 4)
    // WP_VRAM_LOG=1 to enable; silent by default (fires on every allocation).
    if (ggml_cuda_wp_vram_log_enabled()) {
        fprintf(stderr, GGML_CUDA_NAME " vram-budget: %s %.1f MiB on device %d (free before %.1f MiB of %.1f MiB)\n",
                what, size / 1048576.0, device, free_b / 1048576.0, total_b / 1048576.0);
        fflush(stderr);
    }
    return true;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    wp_alloc_log("device_malloc", device, size, 0);
    if (!ggml_cuda_vram_budget_check("device_malloc", device, size, nullptr)) {
        *ptr = nullptr;
        return cudaErrorMemoryAllocation;
    }
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

#if defined(GGML_USE_HIP)
// MAD-LAB 2026-09-17: the HIP runtime's default hardware-queue pool is 4 per
// device and KFD reports num_cp_queues=4 for gfx12 (R9700, 9070 XT). A process
// that lands streams on all four queues takes the device's whole HQD budget
// and the HWS starts time-slicing them (wave save/restore on every switch):
// every kernel on that device pays a fixed latency, small kernels most. On
// qwen38-27b-q8-tp (-sm tensor, R9700 + 9070 XT) prefill @8k measured
// 660 t/s with 4 queues, 1225 with 3, 1318 with 2, 1034 with 1; decode was
// unchanged. The runtime reads GPU_MAX_HW_QUEUES once, lazily, on the first
// HIP API call, so this must run at library load: cap the pool at 2 when any
// GPU node's num_cp_queues is 4 or fewer. An explicit GPU_MAX_HW_QUEUES in
// the environment always wins (the same knob also fixes the RDNA2 wedge).
static int ggml_hip_kfd_min_cp_queues() {
    int min_q = -1;
    for (int node = 0; node < 64; ++node) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%d/properties", node);
        FILE * f = fopen(path, "r");
        if (f == nullptr) {
            break;
        }
        int  cp_queues = -1;
        long simd      = 0;
        char line[256];
        while (fgets(line, sizeof(line), f)) {
            if (strncmp(line, "num_cp_queues ", 14) == 0) {
                cp_queues = atoi(line + 14);
            } else if (strncmp(line, "simd_count ", 11) == 0) {
                simd = atol(line + 11);
            }
        }
        fclose(f);
        if (simd > 0 && cp_queues >= 0 && (min_q < 0 || cp_queues < min_q)) {
            min_q = cp_queues;
        }
    }
    return min_q;
}

static bool g_ggml_hip_hw_queues_capped = false;
static int  g_ggml_hip_kfd_cp_queues    = -1;

__attribute__((constructor)) static void ggml_hip_cap_hw_queues() {
    if (getenv("GPU_MAX_HW_QUEUES") != nullptr) {
        return;
    }
    g_ggml_hip_kfd_cp_queues = ggml_hip_kfd_min_cp_queues();
    if (g_ggml_hip_kfd_cp_queues > 0 && g_ggml_hip_kfd_cp_queues <= 4) {
        setenv("GPU_MAX_HW_QUEUES", "2", 0);
        g_ggml_hip_hw_queues_capped = true;
    }
}
#endif

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#if defined(_WIN32)
    // NVML is installed by the driver; its NVSMI directory is not added to PATH on Windows.
    dl_handle_ptr library(LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
    if (!library) {
        const DWORD size = GetEnvironmentVariableW(L"ProgramW6432", nullptr, 0);
        if (size > 0) {
            std::wstring path(size, L'\0');
            const DWORD length = GetEnvironmentVariableW(L"ProgramW6432", &path[0], size);
            if (length > 0 && length < size) {
                path.resize(length);
                path += L"\\NVIDIA Corporation\\NVSMI\\nvml.dll";
                if (fs::path(path).is_absolute()) {
                    library.reset(LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS));
                }
            }
        }
    }
#else
    dl_handle_ptr library(dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL));
#endif // defined(_WIN32)
    const auto get_symbol = [&](const char * name) {
#if defined(_WIN32)
        return library ? GetProcAddress(library.get(), name) : nullptr;
#else
        return library ? dlsym(library.get(), name) : nullptr;
#endif // defined(_WIN32)
    };
    const auto init = reinterpret_cast<decltype(&nvmlInit_v2)>(get_symbol("nvmlInit_v2"));
    const auto shutdown = reinterpret_cast<decltype(&nvmlShutdown)>(get_symbol("nvmlShutdown"));
    const auto get_device = reinterpret_cast<decltype(&nvmlDeviceGetHandleByPciBusId_v2)>(get_symbol("nvmlDeviceGetHandleByPciBusId_v2"));
    const auto get_brand = reinterpret_cast<decltype(&nvmlDeviceGetBrand)>(get_symbol("nvmlDeviceGetBrand"));
    const bool nvml_initialized = init && shutdown && get_device && get_brand && init() == NVML_SUCCESS;

    const auto should_use_fp32_acc = [&](const cudaDeviceProp & prop, const int cc) {
        if (cc == GGML_CUDA_CC_GB10) {
            return true;
        }
        if (!fast_bf16_hardware_available(cc) || !nvml_initialized) {
            return false;
        }

        // CUDA and NVML device indices can differ, e.g. with CUDA_VISIBLE_DEVICES.
        char pci_bus_id[32];
        snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0",
                 (unsigned int) prop.pciDomainID, (unsigned int) prop.pciBusID, (unsigned int) prop.pciDeviceID);
        nvmlDevice_t device = nullptr;
        nvmlBrandType_t brand = NVML_BRAND_UNKNOWN;
        bool prefer_fp32_acc = false;
        if (get_device(pci_bus_id, &device) == NVML_SUCCESS && get_brand(device, &brand) == NVML_SUCCESS) {
            prefer_fp32_acc = brand == NVML_BRAND_QUADRO ||
                              brand == NVML_BRAND_QUADRO_RTX ||
                              brand == NVML_BRAND_NVIDIA_RTX;
        }
        return prefer_fp32_acc;
    };
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].type       = prop.integrated ? GGML_BACKEND_DEVICE_TYPE_IGPU : GGML_BACKEND_DEVICE_TYPE_GPU;
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        if (info.devices[id].virtual_index == 0) {
            info.devices[id].prefer_fp32_acc = should_use_fp32_acc(prop, info.devices[id].cc);
        } else {
            info.devices[id].prefer_fp32_acc = info.devices[physical_id].prefer_fp32_acc;
        }
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (nvml_initialized) {
        (void) shutdown();
    }
    library.reset();
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
        // CUDA 13 dropped compute_61, so the Pascal code can only be compiled with an older toolkit
        GGML_LOG_INFO(
            "Consider compiling with CUDA 12, -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing (CUDA 13 cannot compile for compute_61).\n");
#else
        GGML_LOG_INFO(
            "Consider compiling with -DCMAKE_CUDA_ARCHITECTURES=\"61-virtual;80-virtual\" and -DGGML_CUDA_FORCE_MMQ=ON to force the use of the Pascal code for Turing.\n");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 13000
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

#if defined(GGML_USE_HIP)
    // MAD-LAB 2026-09-16: an RDNA2 card in a multi-GPU process stops draining
    // a stream while another of its HIP hardware queues holds a barrier on a
    // cross-device signal (the internal AllReduce), with every dependency of
    // the stalled stream satisfied -- the "16k wedge". GPU_MAX_HW_QUEUES=2
    // (read by the HIP runtime at init, so it must be in the environment
    // before the first HIP call) is what makes it drain; =8 hangs earlier.
    // This cannot be set from here (the runtime is already initialised), so
    // say so loudly instead.
    if (g_ggml_hip_hw_queues_capped) {
        GGML_LOG_INFO("%s: GPU_MAX_HW_QUEUES=2 (KFD num_cp_queues=%d; 4 queues time-slice, see ggml_hip_cap_hw_queues)\n",
                      __func__, g_ggml_hip_kfd_cp_queues);
    }
    if (info.device_count > 1) {
        // key on the observed hardware-queue pool: the explicit GPU_MAX_HW_QUEUES if set, else the
        // KFD num_cp_queues the runtime will default to (-1 = unknown, nothing observed, no warning)
        const char * hwq = getenv("GPU_MAX_HW_QUEUES");
        const int hw_queue_pool = hwq != nullptr ? atoi(hwq) : g_ggml_hip_kfd_cp_queues;
        if (hw_queue_pool > 2) {
            GGML_LOG_WARN("%s: %d-GPU process with a hardware-queue pool of %d (GPU_MAX_HW_QUEUES>2 or "
                          "KFD num_cp_queues=%d) -- tensor-parallel AllReduce can wedge an RDNA2 card with "
                          "more than 2 queues (set GPU_MAX_HW_QUEUES=2 in the process environment)\n",
                          __func__, info.device_count, hw_queue_pool, g_ggml_hip_kfd_cp_queues);
        }
    }
#endif

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    ggml_backend_cuda_context & ctx;
    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    ggml_cuda_pool_leg(ggml_backend_cuda_context & ctx, int device) :
        ctx(ctx),
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        // MAD-XXX diag (2026-09-10): PHYSICAL free of pooled memory. A HIP graph
        // captured earlier may still hold these pointers and replay against them
        // later -- cudaDeviceSynchronize() before this only drains IN-FLIGHT work,
        // not a FUTURE replay. This path fires only under memory pressure, so the
        // print costs nothing on the hot path and cannot mask a timing-sensitive
        // fault the way per-call instrumentation did.
        if (std::getenv("MAD_POOL_FREE_TRACE")) {
            int n = 0; size_t tot = 0;
            for (int i = 0; i < MAX_BUFFERS; ++i) {
                if (buffer_pool[i].ptr) { ++n; tot += buffer_pool[i].size; }
            }
            std::fprintf(stderr, "[pool-free] dev=%d CLEAR_POOL freeing %d buffers, %.2f MiB (alloc failure)\n",
                         device, n, tot/1048576.0);
            for (int i = 0; i < MAX_BUFFERS; ++i) {
                if (buffer_pool[i].ptr) {
                    std::fprintf(stderr, "[pool-free] dev=%d   cudaFree %p +%zu\n",
                                 device, buffer_pool[i].ptr, buffer_pool[i].size);
                }
            }
        }
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    // captured CUDA graphs can still use freed buffers, so they must be captured again
    void invalidate_cuda_graphs() {
#ifdef USE_CUDA_GRAPH
        int n_captured = 0;
        for (const auto & [key, graph] : ctx.cuda_graphs) {
            n_captured += graph->instances.size();
        }
        if (n_captured > 0) {
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: memory freed, %d captured CUDA graphs must be captured again\n", device, n_captured);
        }
        ctx.cuda_graphs.clear();
#endif // USE_CUDA_GRAPH
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        wp_alloc_log("pool_miss", device, look_ahead_size, pool_size);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            invalidate_cuda_graphs();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        if (err == cudaErrorMemoryAllocation) {
            // MAD-LAB: refused by the VRAM budget (or a genuine driver OOM) even after
            // flushing the pool. Fail this graph compute, do not abort the process.
            (void)cudaGetLastError();
            size_t free_b = 0, total_b = 0;
            (void)cudaMemGetInfo(&free_b, &total_b);
            GGML_LOG_ERROR(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB refused after flush (pool cached %.2f MiB, device free %.2f MiB) -- failing the request\n",
                           device, look_ahead_size/1024.0/1024.0, pool_size/1024.0/1024.0, free_b/1024.0/1024.0);
            throw ggml_cuda_pool_oom(device, look_ahead_size, free_b);
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        // MAD-XXX diag: second physical-free path. Same hazard as clear_pool().
        if (std::getenv("MAD_POOL_FREE_TRACE")) {
            std::fprintf(stderr, "[pool-free] dev=%d POOL_FULL cudaFree %p +%zu\n", device, ptr, size);
        }
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
        invalidate_cuda_graphs();
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // MAD-LAB: same VRAM reserve as ggml_cuda_device_malloc; see ggml_cuda_pool_oom.
            {
                size_t free_b = 0;
                if (!ggml_cuda_vram_budget_check("pool_vmm_grow", device, reserve_size, &free_b)) {
                    throw ggml_cuda_pool_oom(device, reserve_size, free_b);
                }
                // MAD-LAB 2026-09-20 diag: this is the VMM pool's cuMemCreate/cuMemMap
                // growth path -- the active pool on any device with VMM support
                // (GGML_USE_VMM, ggml_cuda_info().devices[device].vmm), which on
                // gfx1201 is virtually always. It bypasses ggml_cuda_device_malloc
                // entirely, so WP_ALLOC_LOG=1 runs before this line saw NONE of this
                // pool's growth -- only ggml_cuda_vram_budget_check's separate
                // WP_VRAM_LOG=1 gate did, under a different journal key
                // ("vram-budget: pool_vmm_grow ..."). This pool is also
                // monotonic/never-shrinking (freed only in the pool's destructor at
                // context teardown, see ~ggml_cuda_pool_vmm above), so any per-round
                // growth here is permanent for the process's lifetime. Log it under
                // the same "wp alloc-log" format/journal key as device_malloc/
                // pool_miss/graph_capture/graph_instantiate so one grep finds all
                // growing allocators.
                wp_alloc_log("pool_vmm_grow", device, reserve_size, free_b);
            }

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context & ctx,
                                                                               int                         device,
                                                                               [[maybe_unused]] int        stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(ctx, device));
}

ggml_backend_cuda_context::ggml_backend_cuda_context(int device) :
    device(device),
    name(GGML_CUDA_NAME + std::to_string(device)),
    concurrent_stream_context(std::make_unique<ggml_cuda_stream_context>()) {
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_event_done(cudaEvent_t ev) {
    if (ev == nullptr) {
        return true;
    }
    const cudaError_t st = cudaEventQuery(ev);
    if (st == cudaSuccess) {
        return true;
    }
    if (st == cudaErrorNotReady) {
        return false;
    }
    (void) cudaGetLastError(); // clear sticky error; be conservative, retry later
    return false;
}

// Move an evicted graph to the retired list rather than destroying it in
// place. If its last launch has already completed (the common case for a
// genuinely idle TTL victim), free it immediately -- same cost as before.
void ggml_backend_cuda_context::ggml_cuda_graph_retire(std::unique_ptr<ggml_cuda_graph> g) {
    if (g == nullptr) {
        return;
    }
    // live_graphs is cache-membership accounting (in cuda_graphs or not),
    // not VRAM accounting -- decrement it here, once per erase, regardless
    // of whether the exec's memory comes back now or later via the
    // retired list. retire_fn (this function) is invoked exactly once per
    // erase()'d entry from every eviction path (TTL, LRU, and the
    // vram-budget eviction below), so one call site is enough.
    ggml_cuda_graph_wp_live_dec(device);
    // vram-budget: charge the eviction now, not at destruction. A deferred
    // entry (replay still in flight) would otherwise keep its bytes in
    // exec_bytes_live and the budget loop would evict the whole cache
    // chasing a total that cannot drop until the event fires.
    if (g->exec_bytes != 0) {
        ggml_cuda_graph_wp_exec_bytes_sub(device, g->exec_bytes);
        g->exec_bytes = 0;
    }
    if (ggml_cuda_graph_event_done(g->last_launch_event)) {
        ++retired_freed; // g destructs here, replay already finished
        return;
    }
    retired_graphs.push_back(std::move(g));
    // Bound: rather than let this grow unbounded if replays keep lagging,
    // force-sync and free the oldest entries. Rare path, logged only via
    // the retired_synced counter in the existing hip-graphs stats line.
    while (retired_graphs.size() > GGML_CUDA_GRAPH_RETIRED_BOUND) {
        std::unique_ptr<ggml_cuda_graph> & oldest = retired_graphs.front();
        if (oldest->last_launch_event != nullptr) {
            CUDA_CHECK(cudaEventSynchronize(oldest->last_launch_event));
        }
        retired_graphs.erase(retired_graphs.begin());
        ++retired_freed;
        ++retired_synced;
    }
}

// Free whatever retired graphs have finished replaying. `force_sync` is
// only for context teardown, where a sync is acceptable (and necessary --
// nothing will drive the event to completion after this point otherwise).
void ggml_backend_cuda_context::ggml_cuda_graph_drain_retired(bool force_sync) {
    for (size_t i = 0; i < retired_graphs.size(); ) {
        ggml_cuda_graph * g = retired_graphs[i].get();
        bool done = ggml_cuda_graph_event_done(g->last_launch_event);
        if (!done && force_sync) {
            if (g->last_launch_event != nullptr) {
                CUDA_CHECK(cudaEventSynchronize(g->last_launch_event));
            }
            done = true;
        }
        if (done) {
            retired_graphs.erase(retired_graphs.begin() + i);
            ++retired_freed;
        } else {
            ++i;
        }
    }
}

ggml_cuda_graph * ggml_backend_cuda_context::cuda_graph(const void * first_node_ptr, int64_t time_now) {
    static const ggml_cuda_graph_cache_policy cache_pol = [] {
        ggml_cuda_graph_cache_policy p;
        p.cap = 256;
        const char * wp_graphs = getenv("WP_HIP_GRAPHS");
        const char * persistent_graphs = getenv("WP_PERSISTENT_CUDA_GRAPHS");
        const bool wp_hip_graphs = wp_graphs != nullptr && strcmp(wp_graphs, "1") == 0;
        p.track_ttl = wp_hip_graphs ||
                      (persistent_graphs != nullptr && strcmp(persistent_graphs, "1") == 0);
        if (wp_hip_graphs) {
            // Four decode token counts x about 196 GPU fragments need 784 entries; keep the opt-in HIP working set resident.
            p.cap = 1024;
        }
        if (p.track_ttl) {
            // WP_HIP_GRAPH_TTL_S and WP_HIP_GRAPH_SWEEP_S are seconds.
            if (const char * e = getenv("WP_HIP_GRAPH_TTL_S")) {
                const int64_t seconds = atoll(e);
                if (seconds > 0) {
                    p.ttl_us = seconds * 1'000'000;
                }
            }
            if (const char * e = getenv("WP_HIP_GRAPH_SWEEP_S")) {
                const int64_t seconds = atoll(e);
                if (seconds > 0) {
                    p.sweep_us = seconds * 1'000'000;
                }
            }
        }
        if (const char * e = getenv("GGML_CUDA_GRAPH_MAX")) {
            const int n = atoi(e);
            p.cap = n > 0 ? (size_t) n : 0;
        }
        return p;
    }();

    // TTL sweep every 5s by default: drop graphs unused for >=60s. Drain
    // point 1/3 -- pick up anything retired since the last sweep whose
    // replay has since finished, before this sweep retires more.
    if (time_now - last_graph_eviction_sweep >= cache_pol.sweep_us) {
        last_graph_eviction_sweep = time_now;
        ggml_cuda_graph_drain_retired(false);
        auto retire_fn = [this](std::unique_ptr<ggml_cuda_graph> g) { ggml_cuda_graph_retire(std::move(g)); };
        ggml_cuda_graph_cache_evict_ttl(cuda_graphs, time_now, cache_pol.ttl_us, retire_fn,
                                         cache_pol.track_ttl ? &ttl_evicted_graph_keys : nullptr);
    }

    auto it = cuda_graphs.find(first_node_ptr);
    if (it == cuda_graphs.end()) {
        const bool ttl_evicted = cache_pol.track_ttl &&
            ttl_evicted_graph_keys.erase(first_node_ptr) != 0;
        // Drain point 2/3 -- before capture of a new graph, in case the
        // LRU pass below is about to retire more.
        ggml_cuda_graph_drain_retired(false);
        // Optional cap (GGML_CUDA_GRAPH_MAX). Default is unlimited so a
        // split decode working set (~40-90 segments x a few shapes) can
        // stay resident long enough for warmup. LRU, not LFU.
        auto retire_fn = [this](std::unique_ptr<ggml_cuda_graph> g) { ggml_cuda_graph_retire(std::move(g)); };
        const size_t n_lru = ggml_cuda_graph_cache_evict_lru(cuda_graphs, cache_pol.cap, first_node_ptr, retire_fn);
        it = cuda_graphs.emplace(first_node_ptr, std::make_unique<ggml_cuda_graph>()).first;
        it->second->device = device; // vram-budget: needed by ~ggml_cuda_graph() / retire()
        ggml_cuda_graph_wp_live_inc(device);
        it->second->capture_reason = ttl_evicted ? ggml_cuda_graph::CAPTURE_TTL :
            n_lru != 0 ? ggml_cuda_graph::CAPTURE_LRU : ggml_cuda_graph::CAPTURE_NEWKEY;
    } else if (cache_pol.track_ttl) {
        // DO NOT reset capture_reason here. cuda_graph() is called at SIX
        // sites per graph evaluation, so clearing the reason on a plain
        // lookup wipes it before the capture site can count it -- which
        // made every capture look like an in-place re-capture and hid a
        // real eviction problem. The reason is consumed (and only then
        // cleared) at the capture site instead.
        ttl_evicted_graph_keys.erase(first_node_ptr);
    }
    it->second->last_used_time = time_now;
    return it->second.get();
}

bool ggml_backend_cuda_context::any_cuda_graph_enabled() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && graph->is_enabled()) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_cuda_context::any_cuda_graph_has_instance() const {
    for (const auto & [key, graph] : cuda_graphs) {
        if (graph && !graph->instances.empty()) {
            return true;
        }
    }
    return false;
}
#endif // USE_CUDA_GRAPH

#if defined(GGML_CUDA_USE_PDL)
bool ggml_cuda_kernel_can_use_pdl(const void * kernel) {
    static const bool env_pdl_enabled = []() {
        const char * env = getenv("GGML_CUDA_PDL");
        return env == nullptr || std::atoi(env) != 0;
    }();
    if (!env_pdl_enabled) {
        return false;
    }

    const int device = ggml_cuda_get_device();

    struct cache_key {
        int          device;
        const void * kernel;

        bool operator==(const cache_key & other) const { return device == other.device && kernel == other.kernel; }
    };

    struct cache_key_hash {
        // MurmurHash3 mixing function for better hash distribution (vs. just std::hash which in some implementations simply returns the identity)
        static size_t hash_mix(size_t x) {
            std::uint64_t       y = x;
            const std::uint64_t m = 0xe9846af9b1a615d;

            y ^= y >> 32;
            y *= m;
            y ^= y >> 32;
            y *= m;
            y ^= y >> 28;

            return static_cast<size_t>(y);
        }

        size_t operator()(const cache_key & key) const {
            // Use a nonzero seed to avoid mapping all-zero keys to zero
            size_t h = 42;
            h        = hash_mix(h + key.device);
            h        = hash_mix(h + reinterpret_cast<size_t>(key.kernel));
            return h;
        }
    };

    static std::mutex                                          cache_mutex;
    static std::unordered_map<cache_key, bool, cache_key_hash> cache;

    const cache_key             key = { device, kernel };
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto                  it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }

    cudaFuncAttributes attr = {};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    // PDL device-side primitives are emitted only for PTX versions >= 90.
    // We have to guard on a loaded kernel's PTX version so a kernel forward-JIT'ed
    // from pre-Hopper PTX to a Hopper-or-newer GPU does not opt into PDL.
    const bool can_use_pdl = attr.ptxVersion >= 90;
    cache.emplace(key, can_use_pdl);
    return can_use_pdl;
}
#endif // defined(GGML_CUDA_USE_PDL)

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

// In-process expert engine gate. An external job (the expert engine's dispatch,
// which runs on its own thread and its own backends, in this process) brackets
// itself with enter/exit. Enter waits while a graph capture is open; capture
// begin on a non-exempt context waits while an external job is in flight. Both
// sides use ggml_cuda_lock, so a capture and an external job never overlap and
// the engine never issues on a stream while the spine is capturing.
// Guarded by ggml_cuda_lock.
static int ggml_cuda_external_work = 0;

void ggml_backend_cuda_external_work_enter(void) {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
    ++ggml_cuda_external_work;
}

void ggml_backend_cuda_external_work_exit(void) {
    std::lock_guard<std::mutex> lock(ggml_cuda_lock);
    if (--ggml_cuda_external_work == 0) {
        ggml_cuda_lock_cv.notify_all();
    }
}

void ggml_backend_cuda_set_capture_exempt(ggml_backend_t backend, bool exempt) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return;
    }
    static_cast<ggml_backend_cuda_context *>(backend->context)->capture_exempt = exempt;
}

bool ggml_backend_cuda_capture_open(void) {
    return ggml_cuda_lock_counter.load(std::memory_order_relaxed) > 0;
}

#ifdef USE_CUDA_GRAPH
// vram-budget (2026-09-20 regression): contexts sharing a device -- main
// model + DFlash draft context, or one context per GGML_META_OVERLAP_SPLIT
// rolling slot -- each keep their OWN cuda_graphs map, but
// ggml_cuda_wp_graph_counters::exec_bytes_live (below) is a per-DEVICE
// total. The 2026-09-14 budget fix evicted only the instantiating context's
// own LRU entries; verified working that day because only one context lived
// on a device then. With tensor-parallel + GGML_META_OVERLAP_SPLIT=2 +
// DFlash now putting several contexts on one device, a context whose own map
// is small (or already down to its one just-captured entry) simply runs out
// of things to evict -- ggml_cuda_graph_enforce_vram_budget's old
// `cuda_ctx->cuda_graphs.size() > 1` guard goes false -- while the device
// total, dominated by a SIBLING context's map, stays over budget forever.
// That is why free VRAM never recovered: the eviction loop kept exiting
// with n_evicted == 0 instead of ever reaching a graph_free/evict log line.
// Fix: track every live context per device so the budget can walk all of
// them and evict the globally-oldest entry, wherever it lives.
//
// No extra locking around the maps themselves: host-side access to a given
// ggml_backend_cuda_context is already single-threaded by design (only the
// GPU-side work overlaps -- see mt_pagedattn_aiter.cu, "the meta backend's
// single host thread" under GGML_META_OVERLAP=1, and DFlash draft/target
// evaluation runs on that same decode-loop thread), so walking several
// contexts' maps from that one thread is no new race. The registry itself
// (construction/destruction can race with an in-flight instantiate on
// another device's thread in principle) is mutex-protected.
static std::mutex                                     ggml_cuda_wp_ctx_registry_mtx;
static std::vector<ggml_backend_cuda_context *>       ggml_cuda_wp_ctx_registry[GGML_CUDA_MAX_DEVICES];

static void ggml_cuda_graph_register_ctx(ggml_backend_cuda_context * ctx) {
    if (ctx->device < 0 || ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_wp_ctx_registry_mtx);
    auto & v = ggml_cuda_wp_ctx_registry[ctx->device];
    if (std::find(v.begin(), v.end(), ctx) == v.end()) {
        v.push_back(ctx);
    }
}

static void ggml_cuda_graph_unregister_ctx(ggml_backend_cuda_context * ctx) {
    if (ctx->device < 0 || ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_wp_ctx_registry_mtx);
    auto & v = ggml_cuda_wp_ctx_registry[ctx->device];
    v.erase(std::remove(v.begin(), v.end(), ctx), v.end());
}
#endif // USE_CUDA_GRAPH

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

#ifdef USE_CUDA_GRAPH
    // Drain point 3/3: force-sync whatever's left in the retired list. A
    // stream sync is acceptable here (teardown), and necessary -- nothing
    // else will drive these events to completion after this point.
    ggml_cuda_graph_drain_retired(true);
    // vram-budget: stop being a target for cross-context budget eviction
    // before this context's cuda_graphs map goes away.
    ggml_cuda_graph_unregister_ctx(this);
#endif

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    if (wp_copy_latest_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(wp_copy_latest_event));
    }
    if (wp_copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(wp_copy_stream));
    }
    for (int l = 0; l < wp_lane_max; ++l) {   // WP_COPY_SPLIT lanes (lane 0 is wp_copy_stream itself)
        for (int e = 0; e < wp_lane_ev_ring; ++e) {
            if (wp_lane_ev[l][e] != nullptr) {
                (void) cudaEventDestroy(wp_lane_ev[l][e]);
            }
        }
        if (l > 0 && wp_copy_lane[l] != nullptr) {
            (void) cudaStreamDestroy(wp_copy_lane[l]);
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}

#if defined(GGML_USE_HIP) && defined(USE_CUDA_GRAPH)
static void ggml_cuda_hipblaslt_warmup(ggml_backend_cuda_context & ctx) {
    if (const char * env = std::getenv("WP_HIPBLASLT_WARMUP"); env != nullptr && std::strcmp(env, "0") == 0) {
        return;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!fp16_mma_hardware_available(cc)) {
        GGML_LOG_DEBUG("%s: skipping hipBLASLt warm-up on device %d (cc 0x%x)\n", __func__, ctx.device, cc & 0xffff);
        return;
    }

    // hipBLASLt may initialize through the legacy stream on its first GEMM.
    // Do that before any HIP graph capture can start.
    ggml_cuda_set_device(ctx.device);
    cublasHandle_t handle = ctx.cublas_handle();

    float * data = nullptr;
    CUDA_CHECK(cudaMalloc(&data, 3*sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(data, 0, 3*sizeof(float), ctx.stream()));

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
            1, 1, 1,
            &alpha, data, CUDA_R_32F, 1,
                    data + 1, CUDA_R_32F, 1,
            &beta,  data + 2, CUDA_R_32F, 1,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT);

    if (status != CUBLAS_STATUS_SUCCESS) {
        GGML_LOG_WARN("%s: hipBLASLt warm-up failed on device %d: %s\n",
                      __func__, ctx.device, cublas_get_error_str(status));
        (void) cudaFree(data);
        return;
    }

    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaFree(data));
}
#endif

static bool ggml_cuda_wp_copy_requested(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }
    // Default ON for real CUDA/HIP backends (opt OUT with WP_EXPERT_COPY_STREAM=0).
    // The dedicated copy stream hides the paged-in expert's H2D under the
    // compute-stream graph. The 2026-08-07 null that kept this opt-in was the
    // CLASSIC whole-expert rig (few page-ins); the SLICED rig pages ~0.95/req,
    // a regime where hiding the H2D should pay. Unreachable for Vulkan (the
    // caller gates on ggml_backend_is_cuda first); any stream/event/async-copy
    // failure self-disarms to the sync path for the process (ggml_cuda_wp_copy_disarm).
    const char * env = std::getenv("WP_EXPERT_COPY_STREAM");
    if (env != nullptr && std::strcmp(env, "0") == 0) {
        return false;
    }
    return true;
}

static cudaError_t ggml_cuda_wp_copy_stream_create(cudaStream_t * stream) {
#if defined(GGML_USE_HIP)
    // WP_COPY_STREAM_HIPRIO=1 (explicit opt-in only, default off): highest-priority stream -> its own priority hardware
    // queue. Default: normal priority. The priority in use is printed once.
    static const bool hiprio = [] { const char * e = getenv("WP_COPY_STREAM_HIPRIO"); return e != nullptr && e[0] == '1'; }();
    int  prio = 0;
    bool high = false;
    if (hiprio) {
        int least = 0, greatest = 0;
        if (hipDeviceGetStreamPriorityRange(&least, &greatest) == hipSuccess) {
            prio = greatest;
            high = true;
        }
    }
    static const bool logged = [prio, high] {
        fprintf(stderr, "wp copy stream priority: %s (%d)\n", high ? "highest" : "normal", prio);
        return true;
    }();
    (void) logged;
    if (high) {
        return hipStreamCreateWithPriority(stream, hipStreamNonBlocking, prio);
    }
    return hipStreamCreateWithFlags(stream, hipStreamNonBlocking);
#else
    return cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking);
#endif
}

static cudaError_t ggml_cuda_wp_copy_async(void * dst, const void * src, size_t size, cudaStream_t stream) {
#if defined(GGML_USE_HIP)
    return hipMemcpyAsync(dst, src, size, hipMemcpyHostToDevice, stream);
#else
    return cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
#endif
}

static uint64_t ggml_cuda_wp_copy_note(const char * kind, size_t bytes, const void * src, const char * site,
                                       const void * ev, int on_copy = 1);   // WP_ASYNC_GATE_DIAG ring, defined below

// Drains only the WP copy stream. A device-wide sync would also wait on the compute stream, which under async decode
// can be parked in a host-gate callback that is waiting for the very prepare that is disarming here.
static void ggml_cuda_wp_copy_disarm(ggml_backend_cuda_context * ctx) {
    if (ctx->wp_copy_enabled && ctx->wp_copy_stream != nullptr) {
        ggml_cuda_wp_copy_note("HOST_SYNC_COPYSTREAM", 0, nullptr, "disarm", nullptr, 0);
        cudaStreamSynchronize(ctx->wp_copy_stream);
    }
    ctx->wp_copy_enabled = false;
}

// WP_ASYNC_GATE_DIAG=1: ring of the last copy-stream enqueues, dumped by the provider on COPY_STREAM_STALL.
// Per entry: kind (destination tensor name, EVENT_RECORD, WAIT_EVENT), bytes, source pinned?, call site, the event
// involved, what this process knew about that event (never recorded / recorded on the copy stream / recorded on
// another stream), whether a waited event was already complete when the wait was enqueued, and a per-entry marker
// event recorded on the copy stream right after the entry (done_ev): at dump time the OLDEST entry whose marker is
// still pending is what the copy stream is stuck on (or directly behind).
struct ggml_cuda_wp_copy_rec {
    char         kind[40];
    size_t       bytes;
    int          src_pinned;   // 1 host-pinned/registered, 0 pageable, -1 unknown
    uint64_t     t_us;
    uint64_t     seq;
    const char * site;
    const void * ev;           // user event (record/wait entries)
    int          ev_state;     // at enqueue: -1 n/a, 0 never recorded, 1 recorded on copy stream, 2 recorded on another stream
    int          complete_at_enqueue;   // wait entries: cudaEventQuery at enqueue (1 done, 0 pending), -1 n/a
    cudaEvent_t  done_ev;
    unsigned     tid;          // issuing thread (gettid)
    int          marker_valid; // done_ev was recorded for THIS entry
    int          on_copy;      // 1 = enqueued on the WP copy stream; 0 = other stream / host-side event (informational)
};
static constexpr int k_wp_copy_ring_n = 64;
static ggml_cuda_wp_copy_rec g_wp_copy_ring[k_wp_copy_ring_n];
static uint64_t              g_wp_copy_ring_n = 0;
static std::mutex            g_wp_copy_ring_mu;
// cudaEvent_t -> 1 recorded on the WP copy stream, 2 recorded on another stream (diag only; erased when the event is freed).
static std::unordered_map<void *, int> g_wp_ev_state;

static bool ggml_cuda_wp_copy_diag() {
    static const bool on = [] { const char * e = getenv("WP_ASYNC_GATE_DIAG"); return e != nullptr && e[0] == '1'; }();
    return on;
}

static void ggml_cuda_wp_ev_mark(void * ev, int state) {
    if (!ggml_cuda_wp_copy_diag() || ev == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_wp_copy_ring_mu);
    g_wp_ev_state[ev] = state;
}

static void ggml_cuda_wp_ev_forget(void * ev) {
    if (!ggml_cuda_wp_copy_diag() || ev == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_wp_copy_ring_mu);
    g_wp_ev_state.erase(ev);
}

static uint64_t ggml_cuda_wp_copy_now_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int ggml_cuda_wp_src_is_pinned(const void * p) {
#if defined(GGML_USE_HIP)
    hipPointerAttribute_t a;
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void) hipGetLastError();
        return 0;   // unregistered (pageable) host memory is reported as an error
    }
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 6
    return a.type == hipMemoryTypeHost || a.type == hipMemoryTypeManaged ? 1 : 0;
#else
    return a.memoryType == hipMemoryTypeHost ? 1 : 0;
#endif
#else
    cudaPointerAttributes a;
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return a.type == cudaMemoryTypeHost ? 1 : 0;
#endif
}

static unsigned ggml_cuda_wp_tid() {
#if defined(__linux__)
    return (unsigned) syscall(SYS_gettid);
#else
    return (unsigned) (std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffffff);
#endif
}

// Called BEFORE the enqueue. Returns the entry's seq (pass to ggml_cuda_wp_copy_note_done), or UINT64_MAX when diag is off.
static uint64_t ggml_cuda_wp_copy_note(const char * kind, size_t bytes, const void * src, const char * site,
                                       const void * ev, int on_copy) {
    if (!ggml_cuda_wp_copy_diag()) {
        return UINT64_MAX;
    }
    const int pinned = src != nullptr ? ggml_cuda_wp_src_is_pinned(src) : -1;
    std::lock_guard<std::mutex> lk(g_wp_copy_ring_mu);
    const uint64_t seq = g_wp_copy_ring_n++;
    ggml_cuda_wp_copy_rec & r = g_wp_copy_ring[seq % k_wp_copy_ring_n];
    snprintf(r.kind, sizeof(r.kind), "%s", kind != nullptr ? kind : "?");
    r.bytes      = bytes;
    r.src_pinned = pinned;
    r.t_us       = ggml_cuda_wp_copy_now_us();
    r.seq        = seq;
    r.tid        = ggml_cuda_wp_tid();
    r.on_copy    = on_copy;
    r.site       = site != nullptr ? site : "?";
    r.ev         = ev;
    r.ev_state   = -1;
    r.complete_at_enqueue = -1;
    r.marker_valid = 0;
    if (ev != nullptr) {
        const auto it = g_wp_ev_state.find((void *) ev);
        r.ev_state = it == g_wp_ev_state.end() ? 0 : it->second;
    }
    return seq;
}

// Called AFTER the enqueue: records the entry's marker event on the copy stream. For a wait entry, `waited` is
// queried (non-blocking) for the complete-at-enqueue flag.
static void ggml_cuda_wp_copy_note_done(uint64_t seq, cudaStream_t stream, cudaEvent_t waited) {
    if (seq == UINT64_MAX) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_wp_copy_ring_mu);
    ggml_cuda_wp_copy_rec & r = g_wp_copy_ring[seq % k_wp_copy_ring_n];
    if (r.seq != seq) {
        return;   // overwritten by a concurrent enqueue
    }
    if (waited != nullptr) {
        const cudaError_t q = cudaEventQuery(waited);
        r.complete_at_enqueue = q == cudaSuccess ? 1 : 0;
        if (q != cudaSuccess && q != cudaErrorNotReady) {
            (void) cudaGetLastError();
        }
    }
    if (stream == nullptr) {
        return;   // host-side / compute-side entry: no marker
    }
    if (r.done_ev == nullptr) {
        if (cudaEventCreateWithFlags(&r.done_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            r.done_ev = nullptr;
            return;
        }
    }
    cudaEventRecord(r.done_ev, stream);
    r.marker_valid = 1;
}

// Non-static entry points for other ggml-cuda translation units (mxfp4-radiance.cu).
uint64_t ggml_cuda_wp_copy_note_ext(const char * kind, size_t bytes, const void * src, const char * site, const void * ev,
                                    int on_copy) {
    return ggml_cuda_wp_copy_note(kind, bytes, src, site, ev, on_copy);
}
void ggml_cuda_wp_copy_note_done_ext(uint64_t seq, cudaStream_t stream) {
    ggml_cuda_wp_copy_note_done(seq, stream, nullptr);
}

// WP_ASYNC_GATE_DIAG=1: async host<->device copies enqueued on a backend's COMPUTE stream (set/get_tensor_async), each
// with a marker event recorded on that stream after it. The copy-stream ring does not see these; a pending one that was
// enqueued behind a parked gate is the candidate for anything the WP copy stream is FIFO-ordered behind at the runtime
// level (shared copy engine / blit queue). Dumped with the stream registry on COPY_STREAM_STALL.
struct ggml_cuda_wp_xcopy_rec {
    char         kind[8];
    size_t       bytes;
    const void * owner;
    cudaStream_t stream;
    uint64_t     t_us;
    uint64_t     seq;
    unsigned     tid;
    cudaEvent_t  done_ev;
    int          marker_valid;
};
static constexpr int          k_wp_xcopy_n = 32;
static ggml_cuda_wp_xcopy_rec g_wp_xcopy[k_wp_xcopy_n];
static uint64_t               g_wp_xcopy_cnt = 0;
static std::mutex             g_wp_xcopy_mu;

static void ggml_cuda_wp_xcopy_note(const char * kind, size_t bytes, const void * owner, cudaStream_t stream) {
    if (!ggml_cuda_wp_copy_diag() || stream == nullptr) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return;   // no marker inside a capture
    }
    std::lock_guard<std::mutex> lk(g_wp_xcopy_mu);
    const uint64_t seq = g_wp_xcopy_cnt++;
    ggml_cuda_wp_xcopy_rec & r = g_wp_xcopy[seq % k_wp_xcopy_n];
    snprintf(r.kind, sizeof(r.kind), "%s", kind);
    r.bytes = bytes;
    r.owner = owner;
    r.stream = stream;
    r.t_us = ggml_cuda_wp_copy_now_us();
    r.seq = seq;
    r.tid = ggml_cuda_wp_tid();
    r.marker_valid = 0;
    if (r.done_ev == nullptr && cudaEventCreateWithFlags(&r.done_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        r.done_ev = nullptr;
        return;
    }
    if (cudaEventRecord(r.done_ev, stream) == cudaSuccess) {
        r.marker_valid = 1;
    } else {
        (void) cudaGetLastError();
    }
}

static size_t ggml_cuda_wp_xcopy_dump(char * out, size_t cap) {
    std::lock_guard<std::mutex> lk(g_wp_xcopy_mu);
    const uint64_t now   = ggml_cuda_wp_copy_now_us();
    const uint64_t total = g_wp_xcopy_cnt;
    const uint64_t first = total > (uint64_t) k_wp_xcopy_n ? total - k_wp_xcopy_n : 0;
    size_t off = 0;
    int w = snprintf(out, cap, "  compute-stream async copies: %llu total, last %llu (oldest first):\n",
                     (unsigned long long) total, (unsigned long long) (total - first));
    if (w < 0 || (size_t) w >= cap) {
        return 0;
    }
    off = (size_t) w;
    for (uint64_t q = first; q < total && off < cap; ++q) {
        const ggml_cuda_wp_xcopy_rec & r = g_wp_xcopy[q % k_wp_xcopy_n];
        int done = -1;
        if (r.marker_valid && r.done_ev != nullptr) {
            const cudaError_t st = cudaEventQuery(r.done_ev);
            done = st == cudaSuccess ? 1 : st == cudaErrorNotReady ? 0 : -2;
            if (st != cudaSuccess && st != cudaErrorNotReady) {
                (void) cudaGetLastError();
            }
        }
        w = snprintf(out + off, cap - off, "    %s#%llu %s bytes=%zu owner=%p stream=%p tid=%u age_ms=%.1f marker_done=%d\n",
                     done == 0 ? ">>" : "  ", (unsigned long long) r.seq, r.kind, r.bytes, r.owner, (void *) r.stream,
                     r.tid, (double) (now - r.t_us) / 1000.0, done);
        if (w < 0 || (size_t) w >= cap - off) {
            break;
        }
        off += (size_t) w;
    }
    return off;
}

// WP_ASYNC_GATE_DIAG=1: stream registry. Which hipStream_t is which (compute stream of which backend context, WP copy
// stream, D2H/reader streams, the stream the decode gate's host function parks, the self-test pair), with its priority.
// Logged once per (role, stream) as it is first seen, and dumped (with a non-blocking busy/idle query) on
// COPY_STREAM_STALL, so the production gate/copy pair can be compared with the self-test pair.
struct ggml_cuda_wp_stream_rec {
    const char * role;
    const void * owner;
    int          device;
    int          idx;
    cudaStream_t stream;
    int          prio;
    unsigned     tid;
    uint64_t     t_us;
    uint64_t     n_seen;
};
static constexpr int        k_wp_stream_reg_n = 128;
static ggml_cuda_wp_stream_rec g_wp_stream_reg[k_wp_stream_reg_n];
static int                  g_wp_stream_reg_cnt = 0;
static std::mutex           g_wp_stream_reg_mu;

void ggml_cuda_wp_stream_register(const char * role, const void * owner, int device, int idx, cudaStream_t stream) {
    if (!ggml_cuda_wp_copy_diag() || stream == nullptr) {
        return;
    }
    role = role != nullptr ? role : "?";
    int prio = INT32_MIN;
    {
        std::lock_guard<std::mutex> lk(g_wp_stream_reg_mu);
        for (int i = 0; i < g_wp_stream_reg_cnt; ++i) {
            ggml_cuda_wp_stream_rec & r = g_wp_stream_reg[i];
            if (r.stream == stream && std::strcmp(r.role, role) == 0) {
                r.n_seen++;
                return;   // already known in this role
            }
        }
    }
#if defined(GGML_USE_HIP)
    if (hipStreamGetPriority(stream, &prio) != hipSuccess) {
#else
    if (cudaStreamGetPriority(stream, &prio) != cudaSuccess) {
#endif
        (void) cudaGetLastError();
        prio = INT32_MIN;
    }
    int least = 0, greatest = 0;
    if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    const unsigned tid = ggml_cuda_wp_tid();
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(g_wp_stream_reg_mu);
        if (g_wp_stream_reg_cnt < k_wp_stream_reg_n) {
            slot = g_wp_stream_reg_cnt++;
            g_wp_stream_reg[slot] = ggml_cuda_wp_stream_rec{ role, owner, device, idx, stream, prio, tid,
                                                             ggml_cuda_wp_copy_now_us(), 1 };
        }
    }
    fprintf(stderr, "WP_STREAM register #%d role=%s owner=%p dev=%d idx=%d stream=%p prio=%d (range least=%d greatest=%d) tid=%u\n",
            slot, role, owner, device, idx, (void *) stream, prio, least, greatest, tid);
}

// Dump of the registry, one line per entry, with a non-blocking busy check (cudaStreamQuery: busy = work pending).
size_t ggml_backend_cuda_wp_stream_dump(char * out, size_t cap) {
    if (out == nullptr || cap == 0) {
        return 0;
    }
    out[0] = 0;
    if (!ggml_cuda_wp_copy_diag()) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_wp_stream_reg_mu);
    const uint64_t now = ggml_cuda_wp_copy_now_us();
    size_t off = 0;
    for (int i = 0; i < g_wp_stream_reg_cnt && off < cap; ++i) {
        const ggml_cuda_wp_stream_rec & r = g_wp_stream_reg[i];
        // Never query a capturing stream (it would invalidate the capture).
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(r.stream, &cs) != cudaSuccess) {
            (void) cudaGetLastError();
            cs = cudaStreamCaptureStatusNone;
        }
        const char * st = "capturing";
        if (cs == cudaStreamCaptureStatusNone) {
            const cudaError_t q = cudaStreamQuery(r.stream);
            st = q == cudaSuccess ? "idle" : q == cudaErrorNotReady ? "BUSY" : "err";
            if (q != cudaSuccess && q != cudaErrorNotReady) {
                (void) cudaGetLastError();
            }
        }
        const int w = snprintf(out + off, cap - off,
                               "  #%d role=%s owner=%p dev=%d idx=%d stream=%p prio=%d tid=%u seen=%llu age_s=%.1f %s\n",
                               i, r.role, r.owner, r.device, r.idx, (void *) r.stream, r.prio, r.tid,
                               (unsigned long long) r.n_seen, (double) (now - r.t_us) / 1e6, st);
        if (w < 0 || (size_t) w >= cap - off) {
            break;
        }
        off += (size_t) w;
    }
    if (off < cap) {
        off += ggml_cuda_wp_xcopy_dump(out + off, cap - off);
    }
    return off;
}

// Register a backend's current compute stream and its WP copy stream under `role` (e.g. the self-test's backend, the
// gate's backend). No-op for non-CUDA backends or with the diag off.
void ggml_backend_cuda_wp_stream_note_backend(ggml_backend_t backend, const char * role) {
    if (!ggml_cuda_wp_copy_diag() || !ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    char r1[64];
    snprintf(r1, sizeof(r1), "%s.compute", role != nullptr ? role : "?");
    // The registry keeps the role pointer: intern the composed names (few, process lifetime).
    static std::mutex                 names_mu;
    static std::vector<std::string *> names;
    const char * role_compute = nullptr;
    const char * role_copy    = nullptr;
    {
        std::lock_guard<std::mutex> lk(names_mu);
        for (const std::string * s : names) {
            if (*s == r1) { role_compute = s->c_str(); }
        }
        if (role_compute == nullptr) { names.push_back(new std::string(r1)); role_compute = names.back()->c_str(); }
        snprintf(r1, sizeof(r1), "%s.wp_copy", role != nullptr ? role : "?");
        for (const std::string * s : names) {
            if (*s == r1) { role_copy = s->c_str(); }
        }
        if (role_copy == nullptr) { names.push_back(new std::string(r1)); role_copy = names.back()->c_str(); }
    }
    ggml_cuda_wp_stream_register(role_compute, ctx, ctx->device, ctx->curr_stream_no, ctx->stream());
    if (ctx->wp_copy_stream != nullptr) {
        ggml_cuda_wp_stream_register(role_copy, ctx, ctx->device, -1, ctx->wp_copy_stream);
    }
}

// Dump for COPY_STREAM_STALL (WP_ASYNC_GATE_DIAG=1): every ring entry from 2 before the OLDEST copy-stream entry whose
// marker is still pending, to the newest, oldest first. That entry (or the op just before it) is what the copy stream
// cannot get past. Falls back to the last `n` entries when no marker is pending. Returns bytes written.
size_t ggml_backend_cuda_wp_copy_ring_dump(char * out, size_t cap, int n) {
    if (out == nullptr || cap == 0) {
        return 0;
    }
    out[0] = 0;
    if (!ggml_cuda_wp_copy_diag()) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(g_wp_copy_ring_mu);
    const uint64_t now   = ggml_cuda_wp_copy_now_us();
    const uint64_t total = g_wp_copy_ring_n;
    const uint64_t avail = total < (uint64_t) k_wp_copy_ring_n ? total : (uint64_t) k_wp_copy_ring_n;
    const uint64_t first = total - avail;   // oldest seq still in the ring
    // oldest copy-stream entry with a pending marker
    int64_t pending_seq = -1;
    for (uint64_t q = first; q < total; ++q) {
        const ggml_cuda_wp_copy_rec & r = g_wp_copy_ring[q % k_wp_copy_ring_n];
        if (r.on_copy && r.marker_valid && r.done_ev != nullptr) {
            const cudaError_t st = cudaEventQuery(r.done_ev);
            if (st == cudaErrorNotReady) {
                pending_seq = (int64_t) q;
                break;
            }
            if (st != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }
    uint64_t start;
    if (pending_seq >= 0) {
        start = (uint64_t) pending_seq >= first + 2 ? (uint64_t) pending_seq - 2 : first;
    } else {
        start = total > (uint64_t) n ? total - (uint64_t) n : first;
        if (start < first) {
            start = first;
        }
    }
    size_t off = 0;
    {
        const int w = snprintf(out + off, cap - off, "  ring: %llu entries total, showing seq %llu..%llu, %s\n",
                               (unsigned long long) total, (unsigned long long) start, (unsigned long long) (total ? total - 1 : 0),
                               pending_seq >= 0 ? "starting 2 before the OLDEST pending copy-stream marker (>>)" : "no copy-stream marker pending");
        if (w > 0 && (size_t) w < cap - off) {
            off += (size_t) w;
        }
    }
    for (uint64_t q = start; q < total && off < cap; ++q) {
        const ggml_cuda_wp_copy_rec & r = g_wp_copy_ring[q % k_wp_copy_ring_n];
        int done = -1;
        if (r.marker_valid && r.done_ev != nullptr) {
            done = cudaEventQuery(r.done_ev) == cudaSuccess ? 1 : 0;
            (void) cudaGetLastError();
        }
        char evtxt[192] = "";
        if (r.ev != nullptr) {
            // The tracked-state map doubles as a liveness check: an event the owner already freed is erased there
            // by the event_free hook, so it is never queried after destruction.
            const auto it = g_wp_ev_state.find((void *) r.ev);
            const char * st = r.ev_state == 0 ? "never-recorded" : r.ev_state == 1 ? "copy-stream" : "OTHER-STREAM";
            int now_pending = -1;
            if (it != g_wp_ev_state.end()) {
                now_pending = cudaEventQuery((cudaEvent_t) r.ev) == cudaErrorNotReady ? 1 : 0;
                (void) cudaGetLastError();
            }
            snprintf(evtxt, sizeof(evtxt), " ev=%p state_at_enqueue=%s complete_at_enqueue=%d incomplete_now=%d", r.ev, st,
                     r.complete_at_enqueue, now_pending);
        }
        const int w = snprintf(out + off, cap - off, "  %s#%llu tid=%u %s kind=%s bytes=%zu src_pinned=%d site=%s age_ms=%.1f marker_done=%d%s\n",
                               (int64_t) q == pending_seq ? ">>" : "  ", (unsigned long long) q, r.tid,
                               r.on_copy ? "copy" : "other", r.kind, r.bytes, r.src_pinned, r.site,
                               (double) (now - r.t_us) / 1000.0, done, evtxt);
        if (w < 0 || (size_t) w >= cap - off) {
            break;
        }
        off += (size_t) w;
    }
    return off;
}

bool ggml_backend_cuda_wp_copy_stream_enabled(ggml_backend_t backend) {
    // Check capability before reading backend->context; backend names are not type checks.
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (ctx->wp_copy_initialized) {
        return ctx->wp_copy_enabled;
    }
    ctx->wp_copy_initialized = true;
    if (!ggml_cuda_wp_copy_requested(backend)) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    const cudaError_t stream_status =
        ggml_cuda_wp_copy_stream_create(&ctx->wp_copy_stream);
    const cudaError_t event_status = stream_status == cudaSuccess
        ? cudaEventCreateWithFlags(&ctx->wp_copy_latest_event, cudaEventDisableTiming)
        : stream_status;
    if (stream_status != cudaSuccess || event_status != cudaSuccess) {
        if (ctx->wp_copy_latest_event != nullptr) {
            cudaEventDestroy(ctx->wp_copy_latest_event);
            ctx->wp_copy_latest_event = nullptr;
        }
        if (ctx->wp_copy_stream != nullptr) {
            cudaStreamDestroy(ctx->wp_copy_stream);
            ctx->wp_copy_stream = nullptr;
        }
        cudaDeviceSynchronize();
        return false;
    }
    ctx->wp_copy_enabled = true;
    ggml_cuda_wp_stream_register("wp_copy", ctx, ctx->device, -1, ctx->wp_copy_stream);
    return true;
}

// ---- WP_COPY_SPLIT (default off) ----
// WP_COPY_SPLIT=N (2..4): an H2D of at least WP_COPY_SPLIT_MIN bytes (default 1 MiB) on the wp copy stream is cut into N
// 4 KiB-aligned pieces. Piece 0 goes on the copy stream, piece i on helper lane i (a separate stream, so a separate HW
// queue / SDMA engine when the runtime has one). The lanes wait on an event recorded on the copy stream first (fork) and
// the copy stream waits on each lane's event after (join): every later op on the copy stream, every event recorded
// there and every hipStreamWriteValue64 is ordered after the whole copy, exactly as for the single copy. Bytes copied
// are identical. WP_COPY_SPLIT_KERNEL=1: lanes 1.. copy with a kernel reading the mapped host memory (zero-copy read
// over PCIe, does not need a second SDMA engine); pieces whose source is not device-mappable or 16-B aligned fall back
// to hipMemcpyAsync.
static int ggml_cuda_wp_copy_split_n() {
    static const int n = [] {
        const char * e = std::getenv("WP_COPY_SPLIT");
        int v = e != nullptr ? std::atoi(e) : 0;
        if (v < 2) {
            return 0;
        }
        v = std::min(v, ggml_backend_cuda_context::wp_lane_max);
        fprintf(stderr, "WP_COPY_SPLIT=%d: wp copy-stream H2Ds split over %d lanes\n", v, v);
        return v;
    }();
    return n;
}
static size_t ggml_cuda_wp_copy_split_min() {
    static const size_t n = [] {
        const char * e = std::getenv("WP_COPY_SPLIT_MIN");
        const long long v = e != nullptr ? std::atoll(e) : 0;
        return v > 0 ? (size_t) v : (size_t) (1u << 20);
    }();
    return n;
}
static bool ggml_cuda_wp_copy_split_kernel() {
    static const bool on = [] {
        const char * e = std::getenv("WP_COPY_SPLIT_KERNEL");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

static __global__ void wp_copy_split_kernel(uint4 * __restrict__ dst, const uint4 * __restrict__ src, size_t n16) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

// Lazily creates the helper lanes and their event rings. false: split unavailable (the caller does the single copy).
static bool ggml_cuda_wp_copy_lanes_ready(ggml_backend_cuda_context * ctx, int n) {
    if (ctx->wp_lanes == n) {
        return true;
    }
    if (ctx->wp_lanes < 0) {
        return false;
    }
    ctx->wp_copy_lane[0] = ctx->wp_copy_stream;
    for (int l = 0; l < n; ++l) {
        if (l > 0 && ctx->wp_copy_lane[l] == nullptr &&
            ggml_cuda_wp_copy_stream_create(&ctx->wp_copy_lane[l]) != cudaSuccess) {
            ctx->wp_copy_lane[l] = nullptr;
            ctx->wp_lanes = -1;
            return false;
        }
        for (int e = 0; e < ggml_backend_cuda_context::wp_lane_ev_ring; ++e) {
            if (ctx->wp_lane_ev[l][e] == nullptr &&
                cudaEventCreateWithFlags(&ctx->wp_lane_ev[l][e], cudaEventDisableTiming) != cudaSuccess) {
                ctx->wp_lane_ev[l][e] = nullptr;
                ctx->wp_lanes = -1;
                return false;
            }
        }
    }
    ctx->wp_lanes = n;
    return true;
}

// Returns cudaErrorNotReady (sentinel) when the copy is not split: the caller issues the single copy.
static cudaError_t ggml_cuda_wp_copy_split(ggml_backend_cuda_context * ctx, char * dst, const char * src, size_t size) {
    const int n = ggml_cuda_wp_copy_split_n();
    if (n < 2 || size < ggml_cuda_wp_copy_split_min() || !ggml_cuda_wp_copy_lanes_ready(ctx, n)) {
        return cudaErrorNotReady /* sentinel: not split */;
    }
    const int slot = ctx->wp_lane_ev_next;
    ctx->wp_lane_ev_next = (slot + 1) % ggml_backend_cuda_context::wp_lane_ev_ring;
    cudaStream_t s0 = ctx->wp_copy_stream;
    cudaEvent_t fork = ctx->wp_lane_ev[0][slot];
    cudaError_t st = cudaEventRecord(fork, s0);
    if (st != cudaSuccess) {
        return st;
    }
    size_t piece = (size / (size_t) n + 4095) & ~(size_t) 4095;
    size_t off = 0;
    for (int l = 0; l < n && off < size && st == cudaSuccess; ++l) {
        const size_t len = (l == n - 1) ? size - off : std::min(piece, size - off);
        if (l == 0) {
            st = ggml_cuda_wp_copy_async(dst + off, src + off, len, s0);
        } else {
            cudaStream_t sl = ctx->wp_copy_lane[l];
            st = cudaStreamWaitEvent(sl, fork, 0);
            bool done = false;
            if (st == cudaSuccess && ggml_cuda_wp_copy_split_kernel() && ((uintptr_t) (dst + off) & 15) == 0 &&
                ((uintptr_t) (src + off) & 15) == 0 && (len & 15) == 0) {
                void * dsrc = nullptr;
                if (cudaHostGetDevicePointer(&dsrc, const_cast<char *>(src + off), 0) == cudaSuccess && dsrc != nullptr &&
                    ((uintptr_t) dsrc & 15) == 0) {
                    const size_t n16 = len / 16;
                    const int blocks = (int) std::min<size_t>((n16 + 255) / 256, 64);
                    wp_copy_split_kernel<<<blocks, 256, 0, sl>>>((uint4 *) (dst + off), (const uint4 *) dsrc, n16);
                    st = cudaGetLastError();
                    done = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (st == cudaSuccess && !done) {
                st = ggml_cuda_wp_copy_async(dst + off, src + off, len, sl);
            }
            if (st == cudaSuccess) {
                st = cudaEventRecord(ctx->wp_lane_ev[l][slot], sl);
            }
            if (st == cudaSuccess) {
                st = cudaStreamWaitEvent(s0, ctx->wp_lane_ev[l][slot], 0);
            }
        }
        off += len;
    }
    return st;
}

bool ggml_backend_cuda_wp_copy_tensor_async(ggml_backend_t backend, ggml_tensor * tensor,
                                            const void * data, size_t offset, size_t size) {
    // Check capability before reading backend->context; backend names are not type checks.
    if (!ggml_backend_is_cuda(backend) || !ggml_backend_cuda_wp_copy_stream_enabled(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const uint64_t note = ggml_cuda_wp_copy_note(tensor->name, size, data, "copy_tensor_async", nullptr);
    cudaError_t copy_status = ggml_cuda_wp_copy_split(ctx, (char *) tensor->data + offset, (const char *) data, size);
    if (copy_status == cudaErrorNotReady /* sentinel: not split */) {
        copy_status = ggml_cuda_wp_copy_async((char *) tensor->data + offset, data, size, ctx->wp_copy_stream);
    }
    ggml_cuda_wp_copy_note_done(note, ctx->wp_copy_stream, nullptr);
    if (copy_status != cudaSuccess ||
        (ggml_cuda_wp_copy_note_done(ggml_cuda_wp_copy_note("LATEST_EVENT_RECORD", 0, nullptr, "copy_tensor_async", nullptr),
                                     ctx->wp_copy_stream, nullptr),
         cudaEventRecord(ctx->wp_copy_latest_event, ctx->wp_copy_stream)) != cudaSuccess) {
        GGML_LOG_WARN("wp copy stream: async H2D failed (%s), disabling\n", cudaGetErrorString(copy_status));
        ggml_cuda_wp_copy_disarm(ctx);
        return false;
    }
    ctx->wp_copy_pending = true;
    return true;
}

bool ggml_backend_cuda_wp_d2h(ggml_backend_t backend, const ggml_tensor * tensor,
                             void * dst, size_t offset, size_t size) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    // One stream per (thread, device): concurrent reader threads each wait only
    // on their own copy. Reader threads live for the worker's lifetime.
    thread_local cudaStream_t streams[GGML_CUDA_MAX_DEVICES] = {};
    ggml_cuda_set_device(ctx->device);
    cudaStream_t & stream = streams[ctx->device];
    if (stream == nullptr && ggml_cuda_wp_copy_stream_create(&stream) != cudaSuccess) {
        stream = nullptr;
        return false;
    }
    ggml_cuda_wp_stream_register("wp_d2h_thread", ctx, ctx->device, -1, stream);
    const uint64_t note = ggml_cuda_wp_copy_note("D2H_THREAD_STREAM", size, nullptr, "wp_d2h", nullptr, 0);
    if (cudaMemcpyAsync(dst, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    ggml_cuda_wp_copy_note_done(note, stream, nullptr);
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool ggml_backend_cuda_wp_reader_copy(ggml_backend_t backend, ggml_tensor * tensor,
                                      const void * data, size_t offset, size_t size) {
    // Defined here (it was declared and called by the expert worker but never
    // defined, so the weak reference stayed null and every page-in took the
    // synchronous spine-thread ggml_backend_tensor_set path). Per-thread
    // non-blocking stream: never the legacy stream, so it cannot collide with a
    // concurrent graph capture. Host-synchronized, so the bytes are visible to
    // any kernel launched after this returns.
    // Opt-in (WP_WORKER_READER_H2D=1): on the TB3 9070 XT the reader-stream copy failed at worker startup
    // ("wp reader H2D: reader-stream copy failed", 2026-11-15) and took the expert worker group down.
    static const bool enabled = [] { const char * e = getenv("WP_WORKER_READER_H2D"); return e != nullptr && e[0] == '1'; }();
    if (!enabled || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    // A small fixed pool of streams per device, NOT thread_local: the expert worker spawns fresh
    // reader threads per batch, and a per-thread stream leaked one HIP stream per thread
    // (thousands per prefill: host RAM grew into swap and page-in crawled, 2026-11-15).
    constexpr int n_streams = 4;
    static std::mutex      stream_mu[GGML_CUDA_MAX_DEVICES][n_streams];
    static cudaStream_t    streams[GGML_CUDA_MAX_DEVICES][n_streams] = {};
    static std::atomic<unsigned> next_stream{0};
    const int si = (int) (next_stream.fetch_add(1, std::memory_order_relaxed) % n_streams);
    std::lock_guard<std::mutex> lock(stream_mu[ctx->device][si]);
    ggml_cuda_set_device(ctx->device);
    cudaStream_t & stream = streams[ctx->device][si];
    if (stream == nullptr && ggml_cuda_wp_copy_stream_create(&stream) != cudaSuccess) {
        stream = nullptr;
        return false;
    }
    ggml_cuda_wp_stream_register("wp_reader", ctx, ctx->device, si, stream);
    const uint64_t note = ggml_cuda_wp_copy_note("H2D_READER_STREAM", size, data, "wp_reader_copy", nullptr, 0);
    cudaError_t err = cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, stream);
    if (err == cudaSuccess) {
        ggml_cuda_wp_copy_note_done(note, stream, nullptr);
        err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        GGML_LOG_WARN("%s: device %d copy of %zu bytes failed: %s\n", __func__, ctx->device, size, cudaGetErrorString(err));
        return false;
    }
    return true;
}

bool ggml_backend_cuda_wp_copy_stream_record_event_at(ggml_backend_t backend, ggml_backend_event_t event, const char * site) {
    // Check capability before reading backend->context; backend names are not type checks.
    if (!ggml_backend_is_cuda(backend) || !ggml_backend_cuda_wp_copy_stream_enabled(backend) || event == nullptr) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const uint64_t note = ggml_cuda_wp_copy_note("EVENT_RECORD", 0, nullptr, site, event->context);
    const bool ok = cudaEventRecord((cudaEvent_t) event->context, ctx->wp_copy_stream) == cudaSuccess;
    if (ok) {
        ggml_cuda_wp_ev_mark(event->context, 1);
    }
    ggml_cuda_wp_copy_note_done(note, ctx->wp_copy_stream, nullptr);
    return ok;
}

bool ggml_backend_cuda_wp_copy_stream_record_event(ggml_backend_t backend, ggml_backend_event_t event) {
    return ggml_backend_cuda_wp_copy_stream_record_event_at(backend, event, "record_event");
}

bool ggml_backend_cuda_wp_copy_stream_wait_event_at(ggml_backend_t backend, ggml_backend_event_t event, const char * site) {
    // Check capability before reading backend->context; backend names are not type checks.
    if (!ggml_backend_is_cuda(backend) || event == nullptr || event->context == nullptr ||
        !ggml_backend_cuda_wp_copy_stream_enabled(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    // GPU-side dependency only: the copy stream waits, the host does not block.
    const uint64_t note = ggml_cuda_wp_copy_note("WAIT_EVENT", 0, nullptr, site, event->context);
    const bool ok = cudaStreamWaitEvent(ctx->wp_copy_stream, (cudaEvent_t) event->context, 0) == cudaSuccess;
    ggml_cuda_wp_copy_note_done(note, ctx->wp_copy_stream, (cudaEvent_t) event->context);
    return ok;
}

bool ggml_backend_cuda_wp_copy_stream_wait_event(ggml_backend_t backend, ggml_backend_event_t event) {
    return ggml_backend_cuda_wp_copy_stream_wait_event_at(backend, event, "wait_event");
}

// Startup self-test (wp_local_provider): a host sleep on the compute stream only. Declared in ggml-wp-gate.h.
static void wp_selftest_blocker_fn(void * ud) {
    std::this_thread::sleep_for(std::chrono::milliseconds((intptr_t) ud));
}

bool ggml_wp_gate_compute_blocker(ggml_backend_t backend, int ms) {
#if defined(GGML_USE_HIP)
    if (ms <= 0 || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_wp_stream_register("selftest_blocker", ctx, ctx->device, ctx->curr_stream_no, ctx->stream());
    return cudaLaunchHostFunc(ctx->stream(), wp_selftest_blocker_fn, (void *) (intptr_t) ms) == cudaSuccess;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(ms);
    return false;
#endif
}

bool ggml_backend_cuda_wp_copy_stream_write_value(ggml_backend_t backend, uint64_t * flag, uint64_t value) {
#if defined(GGML_USE_HIP)
    if (!ggml_backend_is_cuda(backend) || flag == nullptr || !ggml_backend_cuda_wp_copy_stream_enabled(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    const uint64_t note = ggml_cuda_wp_copy_note("WRITE_VALUE", sizeof(uint64_t), nullptr, "copy_stream_write_value", nullptr);
    const bool ok = hipStreamWriteValue64(ctx->wp_copy_stream, flag, value, 0) == hipSuccess;
    ggml_cuda_wp_copy_note_done(note, ctx->wp_copy_stream, nullptr);
    return ok;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(flag);
    GGML_UNUSED(value);
    return false;
#endif
}

// Non-blocking: true once all work recorded before `event` has completed.
// Null or unrecorded event counts as done. Other errors are logged and
// reported as done, same as a completed event.
bool ggml_backend_cuda_wp_event_query(ggml_backend_event_t event) {
    if (event == nullptr || event->context == nullptr) {
        return true;
    }
    const cudaError_t st = cudaEventQuery((cudaEvent_t) event->context);
    if (st == cudaSuccess) {
        return true;
    }
    if (st == cudaErrorNotReady) {
        return false;
    }
    GGML_LOG_ERROR("%s: cudaEventQuery failed: %s\n", __func__, cudaGetErrorString(st));
    return true;
}


// WP_LOCAL_ZEROCOPY_MISS: device-visible address of a pinned host pointer (cudaMallocHost / hipHostMalloc memory),
// so a kernel can read it directly over PCIe. Under unified addressing this is the same value as `host`.
// False (and *dev untouched) if the runtime cannot map it; the caller must then not hand it to a kernel.
// The device must be current for `backend` (the call is per-context on CUDA; on HIP a mapped pinned
// allocation is visible to every device of the process).
bool ggml_backend_cuda_wp_host_dev_ptr(const void * host, void ** dev) {
    if (host == nullptr || dev == nullptr) {
        return false;
    }
#if defined(GGML_USE_MUSA)
    return false;
#else
    void * d = nullptr;
    const cudaError_t err = cudaHostGetDevicePointer(&d, const_cast<void *>(host), 0);
    if (err != cudaSuccess || d == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    *dev = d;
    return true;
#endif
}

// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    std::string name;
#if defined(GGML_USE_HIP)
    // Chunked VMM backing (ggml_backend_cuda_alloc_chunked_buffer): one reserved VA range
    // mapped onto several physical allocations. vmm_total == 0 means a plain cudaMalloc.
    size_t vmm_total = 0;
    std::vector<hipMemGenericAllocationHandle_t> vmm_handles;
#endif

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#if defined(GGML_USE_HIP)
        if (vmm_total != 0) {
            // hipMemUnmap does not wait for in-flight work the way cudaFree does.
            ggml_cuda_set_device(device);
            CUDA_CHECK(hipDeviceSynchronize());
            CUDA_CHECK(hipMemUnmap(dev_ptr, vmm_total));
            for (auto & h : vmm_handles) {
                CUDA_CHECK(hipMemRelease(h));
            }
            CUDA_CHECK(hipMemAddressFree(dev_ptr, vmm_total));
            return;
        }
#endif
        CUDA_CHECK(cudaFree(dev_ptr));
    }
};

// ggml_backend_cuda_device_context (defined later in this file, alongside the
// other device-management code) tracks how many buffers/backends are active
// per device so ggml_backend_cuda_device_get_memory can safely cudaDeviceReset
// a device nothing is using instead of leaking a lazily-created CUDA context.
// These sites run before that struct's definition, so use forward-declared
// helpers rather than accessing dev_ctx members directly here.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static void ggml_backend_cuda_device_active_count_inc(ggml_backend_dev_t dev);
static void ggml_backend_cuda_device_active_count_dec(ggml_backend_dev_t dev);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    // The ml8 / ml8-fp8 weight-repack caches key on a weight's device pointer.
    // If this buffer holds any cached key, its pointers become invalid on free, so
    // drop the repack entries (and their separately-allocated repack buffers) to
    // avoid serving a stale repack if the allocator later hands the same address to
    // a different weight. Buffers that hold no cached key leave the caches intact:
    // clearing them would force every ml8 weight to be re-packed (e.g. per-request
    // compute/KV buffer frees under RDNA4_INKLING_FAST).
    // WP_ML8_CLEAR_TRACE=1 (debug): one line per free showing whether the clear ran.
    static const bool ml8_clear_trace = [] {
        const char * e = getenv("WP_ML8_CLEAR_TRACE");
        return e != nullptr && atoi(e) != 0;
    }();
    const bool ml8_clear_ran = ggml_cuda_ml8_cache_has_key_in_range(ctx->dev_ptr, buffer->size);
    if (ml8_clear_ran) {
        ggml_cuda_ml8_clear_cache();
    }
    if (ml8_clear_trace) {
        fprintf(stderr, "[wp-ml8-clear] free dev_ptr=%p size=%zu clear=%d\n",
                ctx->dev_ptr, buffer->size, ml8_clear_ran ? 1 : 0);
    }
    // In-place ML8_FP8 weights live inside this buffer: drop their registry
    // entries (there is no separate allocation to free).
    ggml_cuda_ml8_inplace_forget_range(ctx->dev_ptr, buffer->size);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_device_active_count_dec(buffer->buft->device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// Opt-in (GGML_CUDA_NO_LEGACY_SYNC=1): synchronous copies run on a per-thread non-blocking stream
// instead of the legacy stream. The legacy stream implicitly waits on every blocking stream, which
// is illegal while another thread captures a blocking stream into a graph.
static bool ggml_cuda_no_legacy_sync() {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_NO_LEGACY_SYNC"); return e != nullptr && e[0] == '1'; }();
    return enabled;
}

// Caller must have set the device. Never destroyed (one stream per thread and device, like g_cuda_input_stream).
static cudaStream_t ggml_cuda_sync_copy_stream(int device) {
    thread_local cudaStream_t streams[GGML_CUDA_MAX_DEVICES] = {};
    if (streams[device] == nullptr) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device], cudaStreamNonBlocking));
    }
    return streams[device];
}

static cudaError_t ggml_cuda_sync_memcpy(void * dst, const void * src, size_t n, cudaMemcpyKind kind, int device) {
    if (!ggml_cuda_no_legacy_sync()) {
        return cudaMemcpy(dst, src, n, kind);
    }
    cudaStream_t st = ggml_cuda_sync_copy_stream(device);
    cudaError_t err = cudaMemcpyAsync(dst, src, n, kind, st);
    return err == cudaSuccess ? cudaStreamSynchronize(st) : err;
}

static cudaError_t ggml_cuda_sync_memcpy2d(void * dst, size_t dpitch, const void * src, size_t spitch,
        size_t width, size_t height, cudaMemcpyKind kind, int device) {
    if (!ggml_cuda_no_legacy_sync()) {
        return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
    }
    cudaStream_t st = ggml_cuda_sync_copy_stream(device);
    cudaError_t err = cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, st);
    return err == cudaSuccess ? cudaStreamSynchronize(st) : err;
}

// Graph-input upload stream (thread-local; see ggml_backend_cuda_set_input_backend). While set,
// host->device tensor sets on that device are queued on the consuming backend's own compute
// stream instead of the synchronous cudaMemcpy below, which orders against ALL in-flight work on
// the device: every per-ubatch input upload would otherwise stall the host until the previous
// graph (and any other context's graph on the device) finished. Same-stream ordering also avoids
// the cross-stream visibility issue MAD-114 describes. Pageable sources are staged before
// cudaMemcpyAsync returns, so the caller may reuse its buffer immediately.

static thread_local cudaStream_t g_cuda_input_stream = nullptr;
static thread_local int          g_cuda_input_device = -1;

// A cudaMemcpyAsync from PAGEABLE host memory still waits for the stream to drain before it
// stages the data, so the inputs are first copied into a pinned arena and uploaded from there.
// Two halves per stream, alternated per input scope; an event recorded at the end of a scope
// guards that half until its uploads have executed (normally long before it is reused).
struct ggml_cuda_input_stage {
    char *      buf[2]  = { nullptr, nullptr };
    size_t      cap[2]  = { 0, 0 };
    cudaEvent_t ev[2]   = { nullptr, nullptr };
    bool        rec[2]  = { false, false };
    int         cur     = 0;
    size_t      off     = 0;
    size_t      want    = 0;   // largest scope total seen, to size the next allocation
};
static thread_local ggml_cuda_input_stage * g_cuda_input_stage_cur = nullptr;

static ggml_cuda_input_stage & ggml_cuda_input_stage_for(cudaStream_t stream) {
    static std::mutex mu;
    static std::unordered_map<cudaStream_t, ggml_cuda_input_stage> stages;
    std::lock_guard<std::mutex> lock(mu);
    return stages[stream];
}

static void ggml_cuda_input_stage_begin(ggml_cuda_input_stage & st) {
    st.cur ^= 1;
    const int h = st.cur;
    if (st.rec[h]) {
        CUDA_CHECK(cudaEventSynchronize(st.ev[h]));
        st.rec[h] = false;
    }
    const size_t need = std::max<size_t>(st.want, 8u << 20);
    if (st.cap[h] < need) {
        if (st.buf[h] != nullptr) {
            CUDA_CHECK(cudaFreeHost(st.buf[h]));
        }
        st.cap[h] = need + need / 4;
        if (cudaMallocHost((void **) &st.buf[h], st.cap[h]) != cudaSuccess) {
            (void) cudaGetLastError();
            st.buf[h] = nullptr;
            st.cap[h] = 0;
        }
    }
    if (st.ev[h] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&st.ev[h], cudaEventDisableTiming));
    }
    st.off = 0;
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    // Bounded: the scope spans a whole decode(), so a prefill ubatch would otherwise stage every
    // scheduler split input (e.g. the DS4.1 spine's 160 MiB per-layer expert-dispatch outputs) and
    // grow two pinned halves to many GiB that are never freed. Uploads that do not fit take the
    // synchronous path below, exactly as before the staging existed.
    static constexpr size_t k_stage_max_tensor = 16u << 20;
    static constexpr size_t k_stage_max_half   = 64u << 20;
    const size_t stage_aligned = (size + 255) & ~(size_t) 255;
    const bool stage_fits = g_cuda_input_stage_cur != nullptr && stage_aligned <= k_stage_max_tensor &&
                            g_cuda_input_stage_cur->off + stage_aligned <= k_stage_max_half;
    const bool input_scope = g_cuda_input_stream != nullptr && g_cuda_input_device == ctx->device &&
                             !ggml_cuda_ml8_inplace_ok(tensor);
    if (input_scope && stage_fits) {
        ggml_cuda_input_stage * st = g_cuda_input_stage_cur;
        st->want = std::max(st->want, st->off + stage_aligned);
        if (st->buf[st->cur] != nullptr && st->off + stage_aligned <= st->cap[st->cur]) {
            char * src = st->buf[st->cur] + st->off;
            memcpy(src, data, size);
            st->off += stage_aligned;
            CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, src, size, cudaMemcpyHostToDevice, g_cuda_input_stream));
            // guard this half by its own copies only (an event at scope end would also cover the
            // graph enqueued inside a compute scope, and reusing the half would wait for it)
            CUDA_CHECK(cudaEventRecord(st->ev[st->cur], g_cuda_input_stream));
            st->rec[st->cur] = true;
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, g_cuda_input_stream));
        return;
    }
    if (input_scope) {
        // the host may be ahead of the GPU on this stream (staged uploads above): drain it so the
        // synchronous copy below cannot overwrite a tensor a still-queued graph reads
        CUDA_CHECK(cudaStreamSynchronize(g_cuda_input_stream));
    }

    // MAD-114: use synchronous cudaMemcpy instead of cudaMemcpyAsync+sync.
    // The previous code copied on cudaStreamPerThread and synced that stream,
    // but the graph's compute kernels run on cuda_ctx->stream() — a different
    // stream. On HIP/RDNA (gfx1201, ROCm 7.2.x) cross-stream visibility isn't
    // reliable even after host-side sync of the source stream, which lets
    // graph kernels read stale input data (see ROCm/hip#3882, #3887).
    // Synchronous cudaMemcpy provides device-wide ordering before returning
    // to the caller. Cost is not negligible for large transfers (e.g. 12.2 MB
    // expert pages) — that was true only for the KB-sized activations this
    // comment originally described.
    if (ggml_cuda_ml8_inplace_ok(tensor)) {
        ggml_cuda_ml8_inplace_set(cudaStreamPerThread, tensor, data, offset, size, 1, size, size);
        return;
    }
    CUDA_CHECK(ggml_cuda_sync_memcpy((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, ctx->device));
    ggml_cuda_ml8_fp8_radiance_preconverted_note(tensor);
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    static const bool trace = getenv("WP_GET_TENSOR_TRACE") != nullptr;
    if (trace) {
        fprintf(stderr, "wp get_tensor: dev=%d name=%s op=%s size=%zu offset=%zu ne=[%lld,%lld,%lld,%lld]\n",
                ctx->device, tensor->name, ggml_op_name(tensor->op), size, offset,
                (long long) tensor->ne[0], (long long) tensor->ne[1], (long long) tensor->ne[2], (long long) tensor->ne[3]);
    }
    if (ggml_cuda_ml8_inplace_ok(tensor)) {
        ggml_cuda_ml8_inplace_get(cudaStreamPerThread, tensor, data, offset, size);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_ml8_inplace_ok(tensor)) {
        ggml_cuda_ml8_inplace_set(cudaStreamPerThread, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    ggml_cuda_ml8_fp8_radiance_preconverted_note(tensor);
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ggml_cuda_ml8_inplace_ok(tensor)) {
        // Strided read of an in-place tensor: unpack per row (load-time / test only).
        for (size_t i = 0; i < n_copies; i++) {
            ggml_cuda_ml8_inplace_get(cudaStreamPerThread, tensor, (char *) data + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static cudaError_t ggml_cuda_Memcpy2DPeerAsync(
    void * dst, int dstDevice, size_t dpitch, void * src, int srcDevice, size_t spitch, size_t width, size_t height, cudaStream_t stream);
static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_set_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // initiator = source device: the copies below are issued on cudaStreamPerThread of the CURRENT device
        ggml_cuda_device_scope initiator_scope(src_ctx->device);
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            if (ggml_cuda_ml8_inplace_is_packed(src->data) && ggml_cuda_ml8_inplace_ok(dst)) {
                CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_cuda_ml8_inplace_alloc_size(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                ggml_cuda_ml8_inplace_alias(src->data, dst->data);
                return true;
            }
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#elif defined(GGML_USE_HIP)
            {
                const size_t nb = ggml_nbytes(src);
                CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(dst->data, dst_ctx->device, nb,
                    const_cast<void *>(src->data), src_ctx->device, nb, nb, 1, cudaStreamPerThread));
            }
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    // each copy is initiated by its source device (the current device while it is issued); the per-thread stream
    // of a device is synchronized on that device once the run of copies it initiated is done
    int sync_dev = -1;
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (sync_dev >= 0 && sync_dev != src_ctx->device) {
            ggml_cuda_device_scope s(sync_dev);
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
        sync_dev = src_ctx->device;
        ggml_cuda_device_scope initiator_scope(src_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    if (sync_dev >= 0) {
        ggml_cuda_device_scope s(sync_dev);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

// the default buffer type of device, or its _EXPS alias (ggml_backend_cuda_buffer_type_exps_alias): same device, same iface
static bool ggml_cuda_buft_on_device(ggml_backend_buffer_type_t buft, int device) {
    return ggml_backend_buft_is_cuda(buft) && ((ggml_backend_cuda_buffer_type_context *) buft->context)->device == device;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_device_active_count_inc(buft->device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// A device buffer of `size` bytes whose single contiguous VA range is backed by separate physical
// allocations of `chunk` bytes (the last one smaller). TTM can then evict one chunk at a time instead
// of the whole buffer: a 30 GB single cudaMalloc gets moved to system RAM wholesale when VRAM runs
// short (2026-11-21 OOMs). Every device that can access the owner as a peer is granted access, which
// is what hipDeviceEnablePeerAccess does for ordinary allocations. Returns nullptr on any failure
// (caller falls back to a plain allocation) and on non-HIP builds.
// NOTE: ROCm's hipMemcpyPeer / cross-context hipMemcpy on VMM ranges segfault (tested on ROCm 10,
// gfx1201); kernel access from peers, H2D/D2H and same-device D2D all work.
ggml_backend_buffer_t ggml_backend_cuda_alloc_chunked_buffer(ggml_backend_buffer_type_t buft, size_t size, size_t chunk) {
#if defined(GGML_USE_HIP)
    if (buft == nullptr || size == 0 || chunk == 0) {
        return nullptr;
    }
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;
    const int device = buft_ctx->device;
    ggml_cuda_set_device(device);

    hipMemAllocationProp prop = {};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = device;
    size_t gran = 0;
    if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityMinimum) != hipSuccess || gran == 0) {
        (void) hipGetLastError();
        return nullptr;
    }
    auto round_up = [gran](size_t x) { return (x + gran - 1) / gran * gran; };
    chunk = round_up(chunk);
    std::vector<size_t> sizes;
    for (size_t left = size; left > 0; ) {
        const size_t s = std::min(chunk, left);
        sizes.push_back(round_up(s));
        left -= s;
    }
    size_t total = 0;
    for (size_t s : sizes) {
        total += s;
    }

    void * base = nullptr;
    if (hipMemAddressReserve(&base, total, 0, nullptr, 0) != hipSuccess) {
        (void) hipGetLastError();
        GGML_LOG_WARN("%s: hipMemAddressReserve(%.2f MiB) failed on device %d\n", __func__, total / 1048576.0, device);
        return nullptr;
    }
    std::vector<hipMemGenericAllocationHandle_t> handles;
    size_t mapped = 0;
    auto fail = [&](const char * what) -> ggml_backend_buffer_t {
        (void) hipGetLastError();
        GGML_LOG_WARN("%s: %s failed at chunk %zu of %zu on device %d\n", __func__, what, handles.size(), sizes.size(), device);
        if (mapped != 0) {
            (void) hipMemUnmap(base, mapped);
        }
        for (auto & h : handles) {
            (void) hipMemRelease(h);
        }
        (void) hipMemAddressFree(base, total);
        (void) hipGetLastError();
        return nullptr;
    };
    for (size_t s : sizes) {
        hipMemGenericAllocationHandle_t h;
        if (hipMemCreate(&h, s, &prop, 0) != hipSuccess) {
            return fail("hipMemCreate");
        }
        if (hipMemMap((char *) base + mapped, s, 0, h, 0) != hipSuccess) {
            (void) hipMemRelease(h);
            return fail("hipMemMap");
        }
        handles.push_back(h);
        mapped += s;
    }

    std::vector<hipMemAccessDesc> access;
    int n_dev = 0;
    (void) hipGetDeviceCount(&n_dev);
    for (int d = 0; d < n_dev; ++d) {
        int can = d == device ? 1 : 0;
        if (d != device && hipDeviceCanAccessPeer(&can, d, device) != hipSuccess) {
            (void) hipGetLastError();
            can = 0;
        }
        if (can) {
            hipMemAccessDesc a = {};
            a.location.type = hipMemLocationTypeDevice;
            a.location.id   = d;
            a.flags         = hipMemAccessFlagsProtReadWrite;
            access.push_back(a);
        }
    }
    if (hipMemSetAccess(base, total, access.data(), access.size()) != hipSuccess) {
        return fail("hipMemSetAccess");
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, base);
    ctx->vmm_total   = total;
    ctx->vmm_handles = std::move(handles);
    GGML_LOG_INFO("%s: device %d: %.2f MiB as %zu chunks of <= %.0f MiB (one VA range, %zu devices granted access)\n",
                  __func__, device, size / 1048576.0, sizes.size(), chunk / 1048576.0, access.size());
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
#else
    GGML_UNUSED(buft);
    GGML_UNUSED(size);
    GGML_UNUSED(chunk);
    return nullptr;
#endif
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

// NVFP4 weights flagged GGML_TENSOR_FLAG_NVFP4_RADIANCE hold the radiance blob, not block_nvfp4: no stock NVFP4 path may read them.
static inline bool ggml_cuda_is_nvfp4_radiance(const ggml_tensor * t) {
    return t != nullptr && t->type == GGML_TYPE_NVFP4 && (t->flags & GGML_TENSOR_FLAG_NVFP4_RADIANCE);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // In-place ML8_FP8: allocate the FP8-WMMA kernel layout (e4m3 [K,N] +
    // fp32 scales) instead of the on-disk block layout. No mmvq row padding
    // is needed: these weights never touch the generic quantized kernels.
    if (ggml_cuda_ml8_inplace_ok(tensor)) {
        return std::max(size, ggml_cuda_ml8_inplace_alloc_size(tensor));
    }

    // MXFP4 / NVFP4 radiance (opt-in, gfx1201): experts are packed at the per-expert stride nb[2] (the packed footprint, which
    // is larger than the stock row layout ggml_nbytes() assumes). Reserve through the expert axis: nb[3] = n_expert*nb[2].
    // Falls through so the quantized row padding below still applies.
    if (tensor->flags & (GGML_TENSOR_FLAG_MXFP4_RADIANCE | GGML_TENSOR_FLAG_NVFP4_RADIANCE | GGML_TENSOR_FLAG_ML8_FP8_MOE)) {
        size = std::max(size, (size_t) tensor->ne[3] * tensor->nb[3]);
    }

    // per-row FP8_QUANT_ROT may be written in the TILED layout, which pads M to 16 rows
    if (tensor->op == GGML_OP_FP8_QUANT_ROT && tensor->type == GGML_TYPE_I8 &&
            ((const int32_t *) tensor->op_params)[3] == 0 && ne0 > (int64_t) sizeof(float)) {
        size = std::max(size, ml8_qrot_tiled_bytes(ggml_nrows(tensor), ne0 - (int64_t) sizeof(float)));
    }

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    // NOTE(fork): this used to take a function-local static std::mutex on EVERY
    // call, although the lock only ever guarded the one-time initialisation
    // below. That made a process-wide serialisation point out of a pure getter.
    // It is called from the hot path (ggml_backend_buft_get_alloc_size /
    // ggml_backend_buffer_get_type, ~18x per expert-dispatch request per
    // device), and because the mutex is a function-local static it is SHARED BY
    // EVERY DEVICE -- so two devices doing host-side work concurrently in one
    // process serialised on it. Profiled 2026-08-29 on the sliced expert rig:
    // 22% of dispatch-path samples in pthread_mutex_lock/unlock and 10% in this
    // function and its callers; two concurrent devices each inflated ~2.7x with
    // ns_submit (the GPU work) untouched. call_once keeps the init exactly as
    // safe and makes the steady state lock-free.
    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];
    static std::once_flag ggml_backend_cuda_buffer_type_once;

    std::call_once(ggml_backend_cuda_buffer_type_once, [] {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
    });

    // Bounds check AFTER init (device_count is stable once the runtime is up)
    // so the common path is a single compare plus a return.
    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    return &ggml_backend_cuda_buffer_types[device];
}

// IKF_TP=2 expert alias: a second buffer type on the same device with the same iface and device, named "<default>_EXPS"
// (ROCm0_EXPS). It is a real CUDA buffer type, so the device's supports_buft and the set/get paths accept its buffers.
ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type_exps_alias(int device) {
    static ggml_backend_buffer_type ggml_backend_cuda_exps_buffer_types[GGML_CUDA_MAX_DEVICES];
    static std::once_flag ggml_backend_cuda_exps_buffer_type_once;

    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    std::call_once(ggml_backend_cuda_exps_buffer_type_once, [] {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_buffer_type_t def = ggml_backend_cuda_buffer_type(i);
            const auto * def_ctx = (const ggml_backend_cuda_buffer_type_context *) def->context;
            ggml_backend_cuda_exps_buffer_types[i] = {
                /* .iface    = */ def->iface,
                /* .device   = */ def->device,
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, def_ctx->name + "_EXPS"},
            };
        }
    });
    return &ggml_backend_cuda_exps_buffer_types[device];
}

// IKF_VR_DENSEBUF: the "<device>_DENSE" alias of a device's default buffer type, the same as the _EXPS alias above (same iface,
// same device, its own name). The dense attention tensors of the TP2 device-0 shards are routed to it (llama-model-loader.cpp).
ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type_dense_alias(int device) {
    static ggml_backend_buffer_type ggml_backend_cuda_dense_buffer_types[GGML_CUDA_MAX_DEVICES];
    static std::once_flag ggml_backend_cuda_dense_buffer_type_once;

    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }
    std::call_once(ggml_backend_cuda_dense_buffer_type_once, [] {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_buffer_type_t def = ggml_backend_cuda_buffer_type(i);
            const auto * def_ctx = (const ggml_backend_cuda_buffer_type_context *) def->context;
            ggml_backend_cuda_dense_buffer_types[i] = {
                /* .iface    = */ def->iface,
                /* .device   = */ def->device,
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, def_ctx->name + "_DENSE"},
            };
        }
    });
    return &ggml_backend_cuda_dense_buffer_types[device];
}

// NOTE(fork): the CUDA split-buffer implementation (-sm row) that lived here was
// removed upstream in 74976e1ae "CUDA: remove -sm row, refactor cuBLAS" (#24216).
// It contained no fork-specific code, and ggml_backend_cuda_split_buffer_type is
// gone from ggml-cuda.h, so it is dropped here rather than carried forward.

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Split AllReduce op slots for the meta backend's two-ubatch overlap
    // (ggml_backend_comm_allreduce_begin / _end).  Internal transport only.
    ggml_cuda_ar_op             ar_ops[GGML_BACKEND_COMM_MAX_OPS];
    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
// Input validation shared by the blocking and the split (begin/end) internal
// paths.  Returns false for inputs the pipeline cannot take; the caller then
// falls back.  A zero-element reduce is accepted and the caller skips it.
static bool ggml_backend_cuda_comm_allreduce_internal_check(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends >= 2);   // the pipeline routes n > 2 to its n-party path
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return true;
}

static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    if (!ggml_backend_cuda_comm_allreduce_internal_check(comm_ctx, tensors)) {
        return false;
    }
    if (ggml_nelements(tensors[0]) == 0) {
        return true;
    }
    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    // The pipeline needs at least two devices (n == 2 uses the duplex protocols, n > 2 the synchronous n-party
    // path); it also fails on host-mapping, peer or allocation errors, so the message names those causes.
    GGML_LOG_WARN("internal AllReduce init failed (pipeline needs 2 or more devices, host-mapped memory, and "
                  "successful peer/alloc setup); falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// Split AllReduce (ggml_backend_comm_allreduce_begin_t / _end_t).  Only the
// internal transport has a split form; NCCL and the butterfly return false
// from begin() so the meta backend uses the blocking call for that reduce.
// The op slots and the two-in-flight limit are the ones of allreduce.cu
// (GGML_CUDA_AR_DX_SLOTS == GGML_BACKEND_COMM_MAX_OPS).
static bool ggml_backend_cuda_comm_allreduce_begin(void * comm_ctx_v, struct ggml_tensor ** tensors, int i_op) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(i_op >= 0 && i_op < GGML_BACKEND_COMM_MAX_OPS);
    ggml_cuda_ar_op & op = comm_ctx->ar_ops[i_op];
    GGML_ASSERT(!op.pending && "AllReduce op slot begun again before end()");
    // WP_TP_TRACE_FILE only: i_op IS the rolling-loop i_slot in this codebase
    // (every call site passes i_op == (int) slot.i_slot -- see
    // ggml_backend_meta_graph_runner::begin_reduce/end_reduce and their
    // callers). Stashed on the op so allreduce.cu's begin()/end(), which do
    // not otherwise see i_op, can tag AR_PACK_DONE/AR_SENT/AR_RECVD/
    // AR_UNPACK_DONE rows with the right slot (and, via
    // wp_tp_trace_current_ubatch/_subgraph, ubatch_idx/subgraph_idx).
    op.trace_slot = i_op;

    if (comm_ctx->try_allreduce != ggml_backend_cuda_comm_try_allreduce_internal) {
        return false;
    }
    if (!ggml_backend_cuda_comm_allreduce_internal_check(comm_ctx, tensors)) {
        return false;
    }
    if (ggml_nelements(tensors[0]) == 0) {
        return true;
    }
    const bool tracing = wp_tp_trace_enabled();
    if (tracing) {
        wp_tp_trace_log_host(WP_TPT_AR_BEGIN_HOST, wp_tp_trace_current_ubatch(i_op), i_op,
                              wp_tp_trace_current_subgraph(i_op), -1, "phase=enter");
    }
    const bool ok = ggml_cuda_ar_allreduce_begin(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors, &op);
    if (tracing) {
        char extra[64];
        snprintf(extra, sizeof(extra), "phase=exit;op_id=%llu;ok=%d;pending=%d",
                 (unsigned long long) op.op_id, (int) ok, (int) op.pending);
        wp_tp_trace_log_host(WP_TPT_AR_BEGIN_HOST, wp_tp_trace_current_ubatch(i_op), i_op,
                              wp_tp_trace_current_subgraph(i_op), -1, extra);
    }
    // WP_AR_TRACE=N: print the first N AllReduces (tensor, shape, bytes, path) so the
    // per-layer reduce structure can be read off the log.
    static const int trace_n = [] { const char * e = getenv("WP_AR_TRACE"); return e ? atoi(e) : 0; }();
    static int traced = 0;
    if (traced < trace_n) {
        traced++;
        const ggml_tensor * t = tensors[0];
        fprintf(stderr, "wp ar-trace: #%d name=%s op=%s type=%s ne=[%lld,%lld,%lld,%lld] bytes=%zu path=%s\n",
                traced, t->name, ggml_op_name(t->op), ggml_type_name(t->type),
                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                ggml_nbytes(t), ok ? (op.pending ? "duplex" : "sync/chunked") : "fallback");
    }
    return ok;
}

static bool ggml_backend_cuda_comm_allreduce_end(void * comm_ctx_v, int i_op) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    GGML_ASSERT(i_op >= 0 && i_op < GGML_BACKEND_COMM_MAX_OPS);
    ggml_cuda_ar_op & op = comm_ctx->ar_ops[i_op];
    if (!op.pending) {
        return true;
    }
    const bool tracing = wp_tp_trace_enabled();
    if (tracing) {
        wp_tp_trace_log_host(WP_TPT_AR_END_HOST, wp_tp_trace_current_ubatch(i_op), i_op,
                              wp_tp_trace_current_subgraph(i_op), -1, "phase=enter");
    }
    const bool ok = ggml_cuda_ar_allreduce_end(comm_ctx->ar_pipeline, comm_ctx->backends.data(), &op);
    if (tracing) {
        wp_tp_trace_log_host(WP_TPT_AR_END_HOST, wp_tp_trace_current_ubatch(i_op), i_op,
                              wp_tp_trace_current_subgraph(i_op), -1, "phase=exit");
    }
    return ok;
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_device_active_count_dec(buffer->buft->device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_device_active_count_inc(buft->device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    return buffer;
}

// Mapped + coherent host-pinned memory for the GGML_OP_WAIT_ADD slot/flag
// handshake (see wait-add.cu). HIP only; NULL elsewhere or on failure, in which
// case the caller must not build WAIT_ADD nodes.
void * ggml_backend_cuda_host_alloc_coherent(size_t size) {
#if defined(GGML_USE_HIP)
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }
    void * ptr = nullptr;
    if (hipHostMalloc(&ptr, size, hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    memset(ptr, 0, size);
    return ptr;
#else
    GGML_UNUSED(size);
    return nullptr;
#endif
}

void ggml_backend_cuda_host_free_coherent(void * ptr) {
#if defined(GGML_USE_HIP)
    if (ptr != nullptr) {
        (void) hipHostFree(ptr);
    }
#else
    GGML_UNUSED(ptr);
#endif
}

// WP_DISPATCH_DEVICE_PLANE helpers (see ggml-cuda.h). Plain allocations only: the IPC export
// requires hipMalloc memory, which the caller guarantees by refusing unified memory.
bool ggml_backend_cuda_devplane_ipc_get_handle(void * ptr, void * handle64) {
#if defined(GGML_USE_HIP)
    static_assert(sizeof(hipIpcMemHandle_t) == 64, "devplane handle must be 64 bytes");
    if (ptr == nullptr || handle64 == nullptr) {
        return false;
    }
    if (hipIpcGetMemHandle(static_cast<hipIpcMemHandle_t *>(handle64), ptr) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return true;
#else
    GGML_UNUSED(ptr);
    GGML_UNUSED(handle64);
    return false;
#endif
}

int ggml_backend_cuda_get_physical_device(int device) {
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return -1;
    }
    return ggml_cuda_get_physical_device(device);
}

bool ggml_backend_cuda_devplane_ipc_open(const void * handle64, int device, void ** ptr_out) {
#if defined(GGML_USE_HIP)
    if (handle64 == nullptr || ptr_out == nullptr) {
        return false;
    }
    *ptr_out = nullptr;
    // device is a ggml id (ggml_backend_cuda_devplane_backend_device); hipSetDevice takes the physical ordinal
    const int physical_device = ggml_backend_cuda_get_physical_device(device);
    if (physical_device < 0) {
        return false;
    }
    if (hipSetDevice(physical_device) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    hipIpcMemHandle_t handle;
    std::memcpy(&handle, handle64, sizeof(handle));
    void * ptr = nullptr;
    if (hipIpcOpenMemHandle(&ptr, handle, hipIpcMemLazyEnablePeerAccess) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    *ptr_out = ptr;
    return true;
#else
    GGML_UNUSED(handle64);
    GGML_UNUSED(device);
    GGML_UNUSED(ptr_out);
    return false;
#endif
}

bool ggml_backend_cuda_devplane_ipc_close(void * ptr) {
#if defined(GGML_USE_HIP)
    if (ptr == nullptr) {
        return true;
    }
    if (hipIpcCloseMemHandle(ptr) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return true;
#else
    GGML_UNUSED(ptr);
    return false;
#endif
}

bool ggml_backend_cuda_devplane_pci_bus_id(int device, char * out, size_t out_size) {
#if defined(GGML_USE_HIP)
    if (out == nullptr || out_size == 0) {
        return false;
    }
    out[0] = '\0';
    // device is a ggml id; hipDeviceGetPCIBusId takes the physical ordinal
    const int physical_device = ggml_backend_cuda_get_physical_device(device);
    if (physical_device < 0) {
        return false;
    }
    if (hipDeviceGetPCIBusId(out, (int) out_size, physical_device) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return out[0] != '\0';
#else
    GGML_UNUSED(device);
    GGML_UNUSED(out);
    GGML_UNUSED(out_size);
    return false;
#endif
}

bool ggml_backend_cuda_devplane_unified_memory(void) {
    return ggml_cuda_unified_memory_enabled();
}

int ggml_backend_cuda_devplane_backend_device(ggml_backend_t backend) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        return -1;
    }
    return ((ggml_backend_cuda_context *) backend->context)->device;
}

bool ggml_backend_cuda_devplane_copy_async(ggml_backend_t backend, void * dst, const void * src, size_t bytes) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || dst == nullptr || src == nullptr) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, cuda_ctx->stream()) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool ggml_backend_cuda_devplane_zero_async(ggml_backend_t backend, void * dst, size_t bytes) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend) || dst == nullptr) {
        return false;
    }
    if (bytes == 0) {
        return true;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    if (cudaMemsetAsync(dst, 0, bytes, cuda_ctx->stream()) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

#ifndef GGML_CUDA_PEER_MAX_BATCH_SIZE
#define GGML_CUDA_PEER_MAX_BATCH_SIZE 128
#endif // GGML_CUDA_PEER_MAX_BATCH_SIZE

#define MUL_MAT_SRC1_COL_STRIDE 128

#if defined(GGML_USE_HIP)
// Cross-device host staging for mixed-ISA / no-P2P pairs (e.g. gfx1201 + gfx1030 TB3).
//
// Env:
//   GGML_HIP_COPY_STATS=1       count + wall time + direction + atexit summary
//   GGML_HIP_COPY_STATS_EVERY=N also dump every N stage copies
//   GGML_HIP_COPY_STRATEGY=...  peer/stage (peer unsafe on mixed-ISA TB3)
//   GGML_HIP_STAGE_HOST=wc|default|mapped   host slab flags (default: wc)
//   GGML_HIP_STAGE_1D=1         opt-in contiguous 1D hipMemcpy (default off)
//   GGML_HIP_STAGE_BATCH=1      enable multi-input stage batching (default off)
//
// Peer (hipMemcpyPeer / cross-device D2D) segfaults on gfx1201+gfx1030 — always stage.
// Multi-input batch: cpy_tensor_async queues cross-device stages; flush before
// graph_compute does one sync + one setDevice(src) D2H wave + one setDevice(dst) H2D wave.

struct hip_xdev_copy_stats {
    std::atomic<uint64_t> n_stage{0};
    std::atomic<uint64_t> n_stage_2d{0};
    std::atomic<uint64_t> n_stage_1d{0};
    std::atomic<uint64_t> n_stage_fast1d{0}; // contiguous hipMemcpy path
    std::atomic<uint64_t> n_peer{0};
    std::atomic<uint64_t> bytes_stage{0};
    std::atomic<uint64_t> ns_stage{0};
    std::atomic<uint64_t> ns_sync{0};
    std::atomic<uint64_t> n_slab_grow{0};
    std::atomic<uint64_t> n_b_le_4k{0};
    std::atomic<uint64_t> n_b_le_64k{0};
    std::atomic<uint64_t> n_b_le_1m{0};
    std::atomic<uint64_t> n_b_gt_1m{0};
    std::atomic<uint64_t> max_bytes{0};
    // Direction counters keyed by (src_physical, dst_physical) ordinal pair: stage traffic can be asymmetric,
    // and no device index is assumed to be a particular role. Out-of-range ids fall into n_dir_other.
    std::atomic<uint64_t> n_pair[GGML_HIP_XDEV_MAX_DEVICES][GGML_HIP_XDEV_MAX_DEVICES]{};
    std::atomic<uint64_t> ns_pair[GGML_HIP_XDEV_MAX_DEVICES][GGML_HIP_XDEV_MAX_DEVICES]{};
    std::atomic<uint64_t> n_dir_other{0};
    // Multi-input stage batch (sched split inputs amortized)
    std::atomic<uint64_t> n_batch_flushes{0};
    std::atomic<uint64_t> n_batch_items{0};
    std::atomic<uint64_t> n_batch_groups{0}; // (src_dev,dst_dev) groups flushed
    // Call-site tags (where stage traffic comes from)
    std::atomic<uint64_t> n_from_sched{0};   // cpy_tensor_async (split inputs)
    std::atomic<uint64_t> n_from_mul_mat{0}; // ggml_cuda_op_mul_mat peer path
    std::atomic<uint64_t> n_from_cpy2d{0};   // ggml_cuda_cpy_tensor_2d
    std::atomic<uint64_t> n_from_other{0};
    std::atomic<uint64_t> bytes_from_sched{0};
    std::atomic<uint64_t> bytes_from_mul_mat{0};
    std::atomic<uint64_t> bytes_from_cpy2d{0};
    std::atomic<uint64_t> n_unnamed{0}; // sched stages with empty tensor name
    std::atomic<uint64_t> bytes_unnamed{0};
};

static hip_xdev_copy_stats g_hip_xdev_stats;

static bool hip_xdev_stats_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_COPY_STATS");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    return on;
}

// Coarse name buckets for "what is crossing" (Codex SAFE TRY #1).
struct hip_xdev_name_bucket {
    char     key[48];
    uint64_t n;
    uint64_t bytes;
};
static constexpr int kHipXdevNameBuckets = 96;
static hip_xdev_name_bucket g_hip_xdev_names[kHipXdevNameBuckets];
static std::mutex g_hip_xdev_names_mtx;

// Collapse layer indices and stream views: "hc_attn_post-12 (view)" -> "hc_attn_post* (view)"
static void hip_xdev_family_key(const char * name, char * out, size_t out_n) {
    if (strncmp(name, "blk.", 4) == 0) {
        const char * dot = strchr(name + 4, '.');
        if (dot && dot[1]) {
            name = dot + 1;
        }
    }
    size_t o = 0;
    for (size_t i = 0; name[i] && o + 1 < out_n; ) {
        if (name[i] >= '0' && name[i] <= '9') {
            if (o == 0 || out[o - 1] != '*') {
                out[o++] = '*';
            }
            while (name[i] >= '0' && name[i] <= '9') {
                i++;
            }
            continue;
        }
        out[o++] = name[i++];
    }
    out[o] = '\0';
}

static void hip_xdev_note_name(const char * name, size_t bytes) {
    if (!hip_xdev_stats_enabled()) {
        return;
    }
    if (name == nullptr || name[0] == '\0') {
        g_hip_xdev_stats.n_unnamed.fetch_add(1, std::memory_order_relaxed);
        g_hip_xdev_stats.bytes_unnamed.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
        return;
    }
    char key[48];
    hip_xdev_family_key(name, key, sizeof(key));
    std::lock_guard<std::mutex> lk(g_hip_xdev_names_mtx);
    int free_i = -1;
    for (int i = 0; i < kHipXdevNameBuckets; ++i) {
        if (g_hip_xdev_names[i].key[0] == '\0') {
            if (free_i < 0) {
                free_i = i;
            }
            continue;
        }
        if (strncmp(g_hip_xdev_names[i].key, key, sizeof(g_hip_xdev_names[i].key) - 1) == 0) {
            g_hip_xdev_names[i].n++;
            g_hip_xdev_names[i].bytes += (uint64_t) bytes;
            return;
        }
    }
    if (free_i >= 0) {
        strncpy(g_hip_xdev_names[free_i].key, key, sizeof(g_hip_xdev_names[free_i].key) - 1);
        g_hip_xdev_names[free_i].key[sizeof(g_hip_xdev_names[free_i].key) - 1] = '\0';
        g_hip_xdev_names[free_i].n = 1;
        g_hip_xdev_names[free_i].bytes = (uint64_t) bytes;
    }
}

static uint64_t hip_xdev_stats_every() {
    static const uint64_t every = []() -> uint64_t {
        const char * e = getenv("GGML_HIP_COPY_STATS_EVERY");
        if (e == nullptr || e[0] == '\0') {
            return 0;
        }
        return (uint64_t) strtoull(e, nullptr, 10);
    }();
    return every;
}

static void hip_xdev_stats_print(FILE * f) {
    const uint64_t n   = g_hip_xdev_stats.n_stage.load(std::memory_order_relaxed);
    const uint64_t n2  = g_hip_xdev_stats.n_stage_2d.load(std::memory_order_relaxed);
    const uint64_t n1  = g_hip_xdev_stats.n_stage_1d.load(std::memory_order_relaxed);
    const uint64_t nf  = g_hip_xdev_stats.n_stage_fast1d.load(std::memory_order_relaxed);
    const uint64_t np  = g_hip_xdev_stats.n_peer.load(std::memory_order_relaxed);
    const uint64_t by  = g_hip_xdev_stats.bytes_stage.load(std::memory_order_relaxed);
    const uint64_t ns  = g_hip_xdev_stats.ns_stage.load(std::memory_order_relaxed);
    const uint64_t nss = g_hip_xdev_stats.ns_sync.load(std::memory_order_relaxed);
    const uint64_t mb  = g_hip_xdev_stats.max_bytes.load(std::memory_order_relaxed);
    const uint64_t gr  = g_hip_xdev_stats.n_slab_grow.load(std::memory_order_relaxed);
    const uint64_t nbf = g_hip_xdev_stats.n_batch_flushes.load(std::memory_order_relaxed);
    const uint64_t nbi = g_hip_xdev_stats.n_batch_items.load(std::memory_order_relaxed);
    const uint64_t nbg = g_hip_xdev_stats.n_batch_groups.load(std::memory_order_relaxed);
    const double ms    = (double) ns / 1e6;
    const double sync_ms = (double) nss / 1e6;
    const double avg_us = n > 0 ? (double) ns / (double) n / 1e3 : 0.0;
    for (int s = 0; s < GGML_HIP_XDEV_MAX_DEVICES; ++s) {
        for (int d = 0; d < GGML_HIP_XDEV_MAX_DEVICES; ++d) {
            const uint64_t np_sd = g_hip_xdev_stats.n_pair[s][d].load(std::memory_order_relaxed);
            if (np_sd == 0) {
                continue;
            }
            const uint64_t ns_sd = g_hip_xdev_stats.ns_pair[s][d].load(std::memory_order_relaxed);
            fprintf(f, "ggml-hip xdev-copy dir %d->%d: n=%" PRIu64 " avg_us=%.1f\n",
                    s, d, np_sd, (double) ns_sd / (double) np_sd / 1e3);
        }
    }
    fprintf(f,
            "ggml-hip xdev-copy: stage=%" PRIu64 " (2d=%" PRIu64 " 1d=%" PRIu64 " fast1d=%" PRIu64 ") peer=%" PRIu64
            " bytes=%" PRIu64 " max_b=%" PRIu64
            " wall_ms=%.3f avg_us=%.1f sync_ms=%.3f slab_grow=%" PRIu64
            " buckets(<=4k/64k/1M/>1M)=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64
            " batch_flush=%" PRIu64 " batch_items=%" PRIu64 " batch_groups=%" PRIu64
            " from(sched/mm/cpy2d/other)=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "/%" PRIu64
            " bytes(sched/mm/cpy2d)=%" PRIu64 "/%" PRIu64 "/%" PRIu64 "\n",
            n, n2, n1, nf, np, by, mb, ms, avg_us, sync_ms, gr,
            g_hip_xdev_stats.n_b_le_4k.load(std::memory_order_relaxed),
            g_hip_xdev_stats.n_b_le_64k.load(std::memory_order_relaxed),
            g_hip_xdev_stats.n_b_le_1m.load(std::memory_order_relaxed),
            g_hip_xdev_stats.n_b_gt_1m.load(std::memory_order_relaxed),
            nbf, nbi, nbg,
            g_hip_xdev_stats.n_from_sched.load(std::memory_order_relaxed),
            g_hip_xdev_stats.n_from_mul_mat.load(std::memory_order_relaxed),
            g_hip_xdev_stats.n_from_cpy2d.load(std::memory_order_relaxed),
            g_hip_xdev_stats.n_from_other.load(std::memory_order_relaxed),
            g_hip_xdev_stats.bytes_from_sched.load(std::memory_order_relaxed),
            g_hip_xdev_stats.bytes_from_mul_mat.load(std::memory_order_relaxed),
            g_hip_xdev_stats.bytes_from_cpy2d.load(std::memory_order_relaxed));
    // Top name buckets by count
    {
        std::lock_guard<std::mutex> lk(g_hip_xdev_names_mtx);
        int order[kHipXdevNameBuckets];
        int n_ord = 0;
        for (int i = 0; i < kHipXdevNameBuckets; ++i) {
            if (g_hip_xdev_names[i].key[0]) {
                order[n_ord++] = i;
            }
        }
        std::sort(order, order + n_ord, [](int a, int b) {
            return g_hip_xdev_names[a].n > g_hip_xdev_names[b].n;
        });
        const int show = n_ord < 20 ? n_ord : 20;
        if (show > 0) {
            fprintf(f, "ggml-hip xdev-copy names (top %d by count):", show);
            for (int i = 0; i < show; ++i) {
                const auto & b = g_hip_xdev_names[order[i]];
                fprintf(f, " %s:n=%" PRIu64 "/b=%" PRIu64, b.key, b.n, b.bytes);
            }
            fprintf(f, "\n");
        }
        fprintf(f, "ggml-hip xdev-copy unnamed: n=%" PRIu64 " bytes=%" PRIu64 "\n",
                g_hip_xdev_stats.n_unnamed.load(std::memory_order_relaxed),
                g_hip_xdev_stats.bytes_unnamed.load(std::memory_order_relaxed));
    }
    fflush(f);
}

// Optional call-site tag for the next stage record (thread-local).
enum class hip_xdev_src_tag { other, sched, mul_mat, cpy2d };
static thread_local hip_xdev_src_tag g_hip_xdev_src_tag = hip_xdev_src_tag::other;

static void hip_xdev_stats_record(bool is_2d, bool fast1d, size_t bytes, uint64_t ns_total, uint64_t ns_sync,
                                  int src_dev, int dst_dev) {
    if (!hip_xdev_stats_enabled()) {
        return;
    }
    static std::once_flag atexit_once;
    std::call_once(atexit_once, []() {
        atexit([]() { hip_xdev_stats_print(stderr); });
    });

    switch (g_hip_xdev_src_tag) {
        case hip_xdev_src_tag::sched:
            g_hip_xdev_stats.n_from_sched.fetch_add(1, std::memory_order_relaxed);
            g_hip_xdev_stats.bytes_from_sched.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
            break;
        case hip_xdev_src_tag::mul_mat:
            g_hip_xdev_stats.n_from_mul_mat.fetch_add(1, std::memory_order_relaxed);
            g_hip_xdev_stats.bytes_from_mul_mat.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
            break;
        case hip_xdev_src_tag::cpy2d:
            g_hip_xdev_stats.n_from_cpy2d.fetch_add(1, std::memory_order_relaxed);
            g_hip_xdev_stats.bytes_from_cpy2d.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
            break;
        default:
            g_hip_xdev_stats.n_from_other.fetch_add(1, std::memory_order_relaxed);
            break;
    }

    g_hip_xdev_stats.n_stage.fetch_add(1, std::memory_order_relaxed);
    if (is_2d) {
        g_hip_xdev_stats.n_stage_2d.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_hip_xdev_stats.n_stage_1d.fetch_add(1, std::memory_order_relaxed);
    }
    if (fast1d) {
        g_hip_xdev_stats.n_stage_fast1d.fetch_add(1, std::memory_order_relaxed);
    }
    g_hip_xdev_stats.bytes_stage.fetch_add((uint64_t) bytes, std::memory_order_relaxed);
    g_hip_xdev_stats.ns_stage.fetch_add(ns_total, std::memory_order_relaxed);
    g_hip_xdev_stats.ns_sync.fetch_add(ns_sync, std::memory_order_relaxed);

    if (src_dev >= 0 && dst_dev >= 0 &&
        src_dev < GGML_HIP_XDEV_MAX_DEVICES && dst_dev < GGML_HIP_XDEV_MAX_DEVICES) {
        g_hip_xdev_stats.n_pair[src_dev][dst_dev].fetch_add(1, std::memory_order_relaxed);
        g_hip_xdev_stats.ns_pair[src_dev][dst_dev].fetch_add(ns_total, std::memory_order_relaxed);
    } else {
        g_hip_xdev_stats.n_dir_other.fetch_add(1, std::memory_order_relaxed);
    }

    if (bytes <= 4096) {
        g_hip_xdev_stats.n_b_le_4k.fetch_add(1, std::memory_order_relaxed);
    } else if (bytes <= 65536) {
        g_hip_xdev_stats.n_b_le_64k.fetch_add(1, std::memory_order_relaxed);
    } else if (bytes <= (1u << 20)) {
        g_hip_xdev_stats.n_b_le_1m.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_hip_xdev_stats.n_b_gt_1m.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t prev = g_hip_xdev_stats.max_bytes.load(std::memory_order_relaxed);
    while (bytes > prev &&
           !g_hip_xdev_stats.max_bytes.compare_exchange_weak(prev, (uint64_t) bytes,
                                                             std::memory_order_relaxed)) {
    }

    const uint64_t every = hip_xdev_stats_every();
    if (every > 0) {
        const uint64_t n = g_hip_xdev_stats.n_stage.load(std::memory_order_relaxed);
        if (n % every == 0) {
            hip_xdev_stats_print(stderr);
        }
    }
}

static void hip_xdev_stats_record_peer() {
    if (!hip_xdev_stats_enabled()) {
        return;
    }
    g_hip_xdev_stats.n_peer.fetch_add(1, std::memory_order_relaxed);
}

// Sticky pinned host slabs for residual-sized D2H+H2D (T1). Floor growth at
// 256 KiB so decode residuals do not thrash host malloc.
//
// Host flags (env GGML_HIP_STAGE_HOST):
//   wc      (default) - hipHostMallocWriteCombined; microbench ~best for pure DMA bounce
//   default           - hipHostMallocDefault
//   mapped            - hipHostMallocMapped
constexpr size_t kHipXdevStagingSlabs = 8;
constexpr size_t kHipXdevStagingFloor = 256 * 1024;

struct hip_xdev_staging_slab {
    std::mutex mtx;
    void *     buf = nullptr;
    size_t     cap = 0;
};

static hip_xdev_staging_slab g_hip_xdev_slabs[kHipXdevStagingSlabs];
static std::atomic<uint32_t> g_hip_xdev_next_slab{0};

static unsigned hip_xdev_host_malloc_flags() {
    static const unsigned flags = []() -> unsigned {
        const char * e = getenv("GGML_HIP_STAGE_HOST");
        if (e && !strcmp(e, "default")) {
            return hipHostMallocDefault;
        }
        if (e && !strcmp(e, "mapped")) {
            return hipHostMallocMapped;
        }
        // default: WriteCombined pure-DMA bounce (no CPU touch of payload)
        return hipHostMallocWriteCombined;
    }();
    return flags;
}

// Always hipSetDevice: ambient-device caching is unsafe on ROCm multi-GPU
// (uninitialized thread contexts; see ggml_cuda_set_device).
static void hip_xdev_set_device(int dev) {
    hipSetDevice(dev);
}

// Acquire a sticky slab (lock held until hip_xdev_slab_unlock). *out_buf is pinned host.
static hipError_t hip_xdev_slab_lock(size_t need, void ** out_buf, hip_xdev_staging_slab ** out_slab) {
    const uint32_t idx = g_hip_xdev_next_slab.fetch_add(1, std::memory_order_relaxed) % kHipXdevStagingSlabs;
    hip_xdev_staging_slab & slab = g_hip_xdev_slabs[idx];
    slab.mtx.lock();

    size_t want = need;
    if (want < kHipXdevStagingFloor) {
        want = kHipXdevStagingFloor;
    }
    // Round up to a power of two before comparing against capacity.
    //
    // Slabs are chosen ROUND-ROBIN, so without quantisation every distinct
    // staging size that lands on a slab smaller than it forces a
    // hipHostFree + hipHostMalloc. Pinned-host allocation costs 150-370 ms on
    // this stack, and a server submits many distinct shapes (a full prompt
    // chunk, a short tail, then 1-token decodes) where a benchmark submits one.
    // Measured on llama-server: ~3 reallocations INSIDE every prefill,
    // ~0.7-1.2 s of a ~9.7 s request; llama-bench never reallocated at all
    // because its ubatch shape is uniform.
    // Quantising collapses the size space so the 8 slabs converge after a few
    // requests and then stop allocating, at the cost of at most 2x slack.
    {
        size_t pow2 = kHipXdevStagingFloor;
        while (pow2 < want) {
            pow2 <<= 1;
        }
        want = pow2;
    }
    if (want > slab.cap) {
        if (slab.buf) {
            hipHostFree(slab.buf);
            slab.buf = nullptr;
            slab.cap = 0;
        }
        const unsigned flags = hip_xdev_host_malloc_flags();
        hipError_t err = hipHostMalloc(&slab.buf, want, flags);
        // WriteCombined/Mapped can fail on some drivers; fall back.
        if (err != hipSuccess && flags != hipHostMallocDefault) {
            err = hipHostMalloc(&slab.buf, want, hipHostMallocDefault);
        }
        if (err != hipSuccess) {
            slab.mtx.unlock();
            return hipErrorOutOfMemory;
        }
        slab.cap = want;
        if (hip_xdev_stats_enabled()) {
            g_hip_xdev_stats.n_slab_grow.fetch_add(1, std::memory_order_relaxed);
        }
    }
    *out_buf  = slab.buf;
    *out_slab = &slab;
    return hipSuccess;
}

static void hip_xdev_slab_unlock(hip_xdev_staging_slab * slab) {
    if (slab) {
        slab->mtx.unlock();
    }
}

// Core host-stage copy used by Memcpy2DPeerAsync / cpy_tensor_2d.
// Contiguous payloads use 1D hipMemcpy (faster); pitched use hipMemcpy2D.
static hipError_t hip_xdev_stage_impl(
        void * dst, int dst_dev, size_t dpitch,
        const void * src, int src_dev, size_t spitch,
        size_t width, size_t height,
        hipStream_t producer_stream,
        bool skip_producer_sync = false) {
    if (width == 0 || height == 0) {
        return hipSuccess;
    }
    if (src_dev == dst_dev) {
        hip_xdev_set_device(dst_dev);
        if (spitch == width && dpitch == width) {
            return hipMemcpyAsync(dst, src, width * height, hipMemcpyDeviceToDevice, producer_stream);
        }
        return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, hipMemcpyDeviceToDevice, producer_stream);
    }

    using clock = std::chrono::steady_clock;
    const bool stats = hip_xdev_stats_enabled();
    const auto t0 = stats ? clock::now() : clock::time_point{};

    const auto t_sync0 = stats ? clock::now() : clock::time_point{};
    // Always sync producer unless batch already did (null stream is valid).
    if (!skip_producer_sync) {
        hipStreamSynchronize(producer_stream);
    }
    const uint64_t ns_sync = stats && !skip_producer_sync
        ? (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t_sync0).count()
        : 0;

    int saved_dev = 0;
    hipGetDevice(&saved_dev);

    const size_t staging_size = width * height;
    // 1D only if env opt-in: previously faulted under hetero load without
    // stream-sync; still gated until more soak. WC host is the main win.
    static const bool allow_1d = []() {
        const char * e = getenv("GGML_HIP_STAGE_1D");
        return e != nullptr && e[0] != '\0' && strcmp(e, "0") != 0;
    }();
    const bool use_1d = allow_1d && (spitch == width && dpitch == width);

    void * host_buf = nullptr;
    hip_xdev_staging_slab * slab = nullptr;
    hipError_t err = hip_xdev_slab_lock(staging_size, &host_buf, &slab);
    if (err != hipSuccess) {
        hipSetDevice(saved_dev);
        return err;
    }

    hip_xdev_set_device(src_dev);
    if (use_1d) {
        err = ggml_cuda_sync_memcpy(host_buf, src, staging_size, cudaMemcpyDeviceToHost, src_dev);
    } else {
        err = ggml_cuda_sync_memcpy2d(host_buf, width, src, spitch, width, height, cudaMemcpyDeviceToHost, src_dev);
    }
    if (err == hipSuccess) {
        hip_xdev_set_device(dst_dev);
        if (use_1d) {
            err = ggml_cuda_sync_memcpy(dst, host_buf, staging_size, cudaMemcpyHostToDevice, dst_dev);
        } else {
            err = ggml_cuda_sync_memcpy2d(dst, dpitch, host_buf, width, width, height, cudaMemcpyHostToDevice, dst_dev);
        }
    }
    hip_xdev_slab_unlock(slab);
    hipSetDevice(saved_dev);

    if (stats) {
        const uint64_t ns_total =
            (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now() - t0).count();
        hip_xdev_stats_record(/*is_2d=*/true, /*fast1d=*/use_1d, staging_size, ns_total, ns_sync,
                              src_dev, dst_dev);
    }
    return err;
}

// ---- Multi-input stage batch (sched split inputs) ----
// cpy_tensor_async queues; graph_compute / synchronize flush with two-phase
// D2H-all / H2D-all per (src_dev,dst_dev) group.

static bool hip_xdev_batch_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_HIP_STAGE_BATCH");
        // default OFF: deferred queue proved fragile under WP eval_cb ordering
        // on mixed-ISA; set 1 to enable (flush after split inputs via sched hook).
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

struct hip_xdev_batch_item {
    void *       dst;
    const void * src;
    size_t       nbytes;
    int          src_dev;
    int          dst_dev;
    hipStream_t  src_stream;
};

static constexpr int kHipXdevBatchMax = 32;

struct hip_xdev_batch_state {
    int n = 0;
    hip_xdev_batch_item items[kHipXdevBatchMax];
};

static thread_local hip_xdev_batch_state g_hip_xdev_batch;

static void hip_xdev_batch_flush() {
    ggml_hip_p2p_batch_flush();   // GGML_HIP_P2P_BATCH queue (no-op when empty)
    hip_xdev_batch_state & b = g_hip_xdev_batch;
    if (b.n <= 0) {
        return;
    }

    const bool stats = hip_xdev_stats_enabled();

    // Sync each unique producer stream once, then stage each item with
    // skip_producer_sync. Safer than packing views into one host blob.
    hipStream_t seen_streams[kHipXdevBatchMax];
    int n_seen = 0;
    for (int i = 0; i < b.n; ++i) {
        hipStream_t s = b.items[i].src_stream;
        bool found = false;
        for (int j = 0; j < n_seen; ++j) {
            if (seen_streams[j] == s) {
                found = true;
                break;
            }
        }
        if (!found) {
            seen_streams[n_seen++] = s;
            hipStreamSynchronize(s);
        }
    }

    int n_groups = 0;
    bool seen_pair[kHipXdevBatchMax] = {};
    for (int i = 0; i < b.n; ++i) {
        if (seen_pair[i]) {
            continue;
        }
        n_groups++;
        for (int j = i; j < b.n; ++j) {
            if (b.items[j].src_dev == b.items[i].src_dev &&
                b.items[j].dst_dev == b.items[i].dst_dev) {
                seen_pair[j] = true;
            }
        }
    }

    for (int i = 0; i < b.n; ++i) {
        const auto & it = b.items[i];
        (void) hip_xdev_stage_impl(it.dst, it.dst_dev, it.nbytes,
                                   it.src, it.src_dev, it.nbytes,
                                   it.nbytes, 1, it.src_stream,
                                   /*skip_producer_sync=*/true);
    }

    if (stats) {
        g_hip_xdev_stats.n_batch_flushes.fetch_add(1, std::memory_order_relaxed);
        g_hip_xdev_stats.n_batch_items.fetch_add((uint64_t) b.n, std::memory_order_relaxed);
        g_hip_xdev_stats.n_batch_groups.fetch_add((uint64_t) n_groups, std::memory_order_relaxed);
    }

    b.n = 0;
}

// Public flush entry (also used from WP eval_cb before ensure).
void ggml_backend_cuda_xdev_batch_flush(void) {
#if defined(GGML_USE_HIP)
    hip_xdev_batch_flush();
#endif
}

// Queue a contiguous cross-device stage. Returns true if handled (possibly deferred).
// Items are flushed in hip_xdev_batch_flush() before graph_compute / synchronize / eval_cb.
static bool hip_xdev_batch_queue(
        void * dst, int dst_dev,
        const void * src, int src_dev,
        size_t nbytes,
        hipStream_t src_stream) {
    if (!hip_xdev_batch_enabled() || nbytes == 0 || dst == nullptr || src == nullptr) {
        return false;
    }
    hip_xdev_batch_state & b = g_hip_xdev_batch;
    // Flush if full
    if (b.n >= kHipXdevBatchMax) {
        hip_xdev_batch_flush();
    }
    b.items[b.n++] = hip_xdev_batch_item{ dst, src, nbytes, src_dev, dst_dev, src_stream };
    return true;
}

#endif // GGML_USE_HIP

// NOTE(fork): ggml_cuda_cpy_tensor_2d, cublas_force_compute_type,
// ggml_cuda_op_mul_mat_cublas and ggml_cuda_op_mul_mat used to follow here. All were
// removed upstream in 74976e1ae (-sm row removal + cuBLAS refactor) and replaced by
// ggml_cuda_mul_mat_cublas below; none of them were fork code.
//
// The hip_xdev cross-device staging above IS ours and is retained -- it is still
// reached via ggml_backend_cuda_cpy_tensor_async / hip_xdev_batch_flush. So is
// ggml_cuda_Memcpy2DPeerAsync below, which carries our no-P2P host-staging path and
// is still forward-declared and called by the buffer cpy_tensor helpers.

static cudaError_t ggml_cuda_Memcpy2DPeerAsync(
    void * dst, int dstDevice, size_t dpitch, void * src, int srcDevice, size_t spitch, size_t width, size_t height, cudaStream_t stream) {
    // the copy is issued on the current device, which is the initiator: the source device (see the P2P cache below),
    // regardless of what the caller has current
    ggml_cuda_device_scope initiator_scope(srcDevice);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // cudaMemcpy2DAsync may fail with copies between vmm pools of different devices
    cudaMemcpy3DPeerParms p = {};
    p.dstDevice = dstDevice;
    p.dstPtr = make_cudaPitchedPtr(dst, dpitch, dpitch, height);
    p.srcDevice = srcDevice;
    p.srcPtr = make_cudaPitchedPtr(src, spitch, spitch, height);
    p.extent = make_cudaExtent(width, height, 1);
    return cudaMemcpy3DPeerAsync(&p, stream);
#else
    // HIP does not support cudaMemcpy3DPeerAsync or vmm pools.
    // Callers pass ggml (possibly virtual, GGML_CUDA_DEVICES) ids; the HIP calls below take physical ordinals.
    dstDevice = ggml_cuda_get_physical_device(dstDevice);
    srcDevice = ggml_cuda_get_physical_device(srcDevice);
    if (dstDevice == srcDevice) {
        return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, hipMemcpyDeviceToDevice, stream);
    }

    // Strategy selection (env-overridable):
    //   GGML_HIP_COPY_STRATEGY=auto (default): P2P if GGML_CUDA_P2P set, else staging
    //   GGML_HIP_COPY_STRATEGY=peer:   force peer-async row-by-row (requires P2P-capable pair)
    //   GGML_HIP_COPY_STRATEGY=stage:  force staging-buffer path
    //
    // Only attempt P2P if GGML_CUDA_P2P is set, which also calls hipDeviceEnablePeerAccess
    // in ggml_cuda_init(). Without explicit enablement, hipMemcpyPeerAsync (and its internal
    // fallback path) uses a GPU copy kernel that may not be compiled for all ISAs in a
    // mixed-architecture build (e.g. gfx1201 + gfx1030), causing async GPU page faults.
    enum copy_strategy { COPY_AUTO, COPY_PEER, COPY_STAGE };
    static const copy_strategy s_strategy = []() {
        const char * env = getenv("GGML_HIP_COPY_STRATEGY");
        if (env) {
            if (!strcmp(env, "peer"))  { return COPY_PEER;  }
            if (!strcmp(env, "stage")) { return COPY_STAGE; }
        }
        return COPY_AUTO;
    }();

    // Cache P2P capability per (src, dst) pair: the copy is issued on the SRC stream, so the
    // initiator is srcDevice and the invariant is hipDeviceCanAccessPeer(src, dst). The query
    // direction must match the initiator (same convention as the enable loop in ggml_cuda_init).
    // hipDeviceCanAccessPeer is a host call but not free, and ggml_cuda_op_mul_mat hits this every multi-GPU matmul.
    static int s_p2p_cache[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {{-1}};
    static std::once_flag s_p2p_cache_init;
    std::call_once(s_p2p_cache_init, []() {
        for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
            for (int j = 0; j < GGML_CUDA_MAX_DEVICES; ++j) {
                s_p2p_cache[i][j] = -1;
            }
        }
    });

    int can_access_peer = 0;
    if (s_strategy != COPY_STAGE) {
        const bool p2p_env_set = (s_strategy == COPY_PEER) || (getenv("GGML_CUDA_P2P") != nullptr);
        if (p2p_env_set) {
            int & cached = s_p2p_cache[srcDevice][dstDevice];
            if (cached < 0) {
                // failed query must mean "no peer" (cached stayed -1, which is truthy)
                // initiator = srcDevice (copy issued on its stream): query (initiator, other)
                if (hipDeviceCanAccessPeer(&cached, srcDevice, dstDevice) != hipSuccess) {
                    (void) hipGetLastError();
                    cached = 0;
                }
            }
            can_access_peer = cached > 0;
        }
    }

    if (can_access_peer) {
        // P2P explicitly enabled: async row-by-row peer copies.
        for (size_t i = 0; i < height; ++i) {
            cudaError_t err = cudaMemcpyPeerAsync(
                (char *) dst + i*dpitch, dstDevice,
                (const char *) src + i*spitch, srcDevice,
                width, stream);
            if (err != cudaSuccess) { return err; }
        }
        hip_xdev_stats_record_peer();
        return cudaSuccess;
    }

    // No P2P: host stage via hip_xdev_stage_impl (WC sticky slabs).
    // Caller must set g_hip_xdev_src_tag if not already (default: other).
    hipError_t err = hip_xdev_stage_impl(dst, dstDevice, dpitch, src, srcDevice, spitch,
                                         width, height, stream);
    g_hip_xdev_src_tag = hip_xdev_src_tag::other;
    return (err == hipSuccess) ? cudaSuccess : (cudaError_t) err;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // FP8_B128 phase 2: the CUDA buffer interface opportunistically converts
    // any in-place-eligible FP8_B128 weight into the AITER preshuffle layout
    // as soon as it's uploaded (ggml_cuda_ml8_inplace_eligible + set_tensor),
    // regardless of which op ends up consuming it. There is no dedicated
    // FP8_B128 GEMM wired into this generic cuBLAS path (that's
    // GGML_OP_FP8_MUL_MAT's job) -- this is only the plain-MUL_MAT dequant
    // fallback (test-backend-ops' FP8_B128 correctness sweep, and any other
    // caller that mat-muls an FP8_B128 tensor without going through the
    // dedicated op). If the weight was already packed on upload, its bytes
    // are the AITER-shuffled layout, not the on-disk block_fp8_b128 layout
    // ggml_get_to_fp32/fp16_cuda's generic dequantizer expects. Mirror what
    // getrows.cu already does for the identical reason: unpack once into a
    // scratch on-disk-layout buffer and read that instead of the live
    // (possibly packed) src0->data.
    ggml_tensor src0_unpacked_storage;
    void * fp8_b128_unpack_scratch = nullptr;
    if (src0->type == GGML_TYPE_FP8_B128) {
        fp8_b128_unpack_scratch = ggml_cuda_ml8_inplace_fp8_b128_unpack_to_device(ctx.stream(), src0);
        if (fp8_b128_unpack_scratch != nullptr) {
            src0_unpacked_storage = *src0;
            src0_unpacked_storage.data = fp8_b128_unpack_scratch;
            src0 = &src0_unpacked_storage;
        }
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[ctx.device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        // fork: F32 at every batch size on AMD without BF16 hardware (RDNA2/GCN) and on
        // pre-Volta NVIDIA. Upstream's batch thresholds (> 32 / > 128) put the small
        // speculative verify batches that fall off MMVF (n = 9..16, measured on the
        // GTX 1070 2026-08-16) back on emulated BF16 compute. F32 keeps the BF16
        // conversion exact. Volta/Turing keep upstream's > 8 threshold.
        if (GGML_CUDA_CC_IS_AMD(cc) ||
            (GGML_CUDA_CC_IS_NVIDIA(cc) && (cc < GGML_CUDA_CC_VOLTA || src1->ne[1] > 8))) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }

    if (fp8_b128_unpack_scratch != nullptr) {
        // The dispatch above enqueued its dequant/convert + GEMM work on
        // ctx.stream(); make sure it's done reading the scratch buffer
        // before freeing it.
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFree(fp8_b128_unpack_scratch));
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    // radiance NVFP4 weights (flagged) are only run by their own MUL_MAT_ID path: never fuse them with stock kernels.
    if (ggml_cuda_is_nvfp4_radiance(ffn_up->src[0]) || ggml_cuda_is_nvfp4_radiance(ffn_gate->src[0]) ||
        ggml_cuda_is_ml8_fp8_moe(ffn_up->src[0]) || ggml_cuda_is_ml8_fp8_moe(ffn_gate->src[0])) {
        return false;
    }

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

// GGML_HINT_MUL_MAT_PIN on a MUL_MAT_ID op pins it to the matrix kernel regardless of
// token count (the worker's grouped prefill sets it); the env below is the older
// token-count-driven form of the same pin
static bool ggml_cuda_mul_mat_id_hint_pinned(const ggml_tensor * dst) {
    return dst->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(dst, 1) == GGML_HINT_MUL_MAT_PIN;
}

static void ggml_cuda_trim_ascii(std::string & s) {
    const size_t begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        s.clear();
        return;
    }
    const size_t end = s.find_last_not_of(" \t\r\n");
    s = s.substr(begin, end - begin + 1);
}

// GGML_MUL_MAT_PIN_KERNEL / WP_EXPERT_MM_PIN_KERNEL, per device. Default MMQ.
// "mmvq" / "1" -> mmvq on every device. "ROCm0:mmvq,CUDA0:mmvq" is a map.
// "ROCm0,CUDA0" / "!CPU" is the same allow-list as WP_EXPERT_ARENA_PREFILL.
static bool ggml_cuda_parse_pin_kernel_mmvq(const char * env, const char * device_name) {
    if (env == nullptr || device_name == nullptr) {
        return false;
    }
    std::string value(env);
    ggml_cuda_trim_ascii(value);
    if (value.empty() || value == "0" || value == "mmq") {
        return false;
    }
    if (value == "mmvq" || value == "1") {
        return true;
    }
    if (value.compare(0, 5, "mmvq:") == 0) {
        value.erase(0, 5);
        env = value.c_str();
    } else if (value.compare(0, 4, "mmq:") == 0) {
        return false;
    }
    const bool mapped = value.find(':') != std::string::npos;
    if (mapped) {
        bool all_mapped = true;
        bool found = false;
        bool hit = false;
        size_t start = 0;
        while (start <= value.size()) {
            const size_t comma = value.find(',', start);
            std::string item = (comma == std::string::npos) ?
                value.substr(start) : value.substr(start, comma - start);
            ggml_cuda_trim_ascii(item);
            const size_t colon = item.find(':');
            if (colon == std::string::npos) {
                all_mapped = false;
                break;
            }
            std::string name = item.substr(0, colon);
            std::string kernel = item.substr(colon + 1);
            ggml_cuda_trim_ascii(name);
            ggml_cuda_trim_ascii(kernel);
            if (!name.empty() && name == device_name) {
                hit = true;
                found = (kernel == "mmvq" || kernel == "1");
            }
            if (comma == std::string::npos) {
                break;
            }
            start = comma + 1;
        }
        if (all_mapped) {
            return hit && found;
        }
    }
    bool negate = false;
    if (!value.empty() && value[0] == '!') {
        negate = true;
        value.erase(0, 1);
    }
    bool listed = false;
    size_t start = 0;
    while (start <= value.size()) {
        const size_t comma = value.find(',', start);
        std::string name = (comma == std::string::npos) ?
            value.substr(start) : value.substr(start, comma - start);
        ggml_cuda_trim_ascii(name);
        if (!name.empty() && name == device_name) {
            listed = true;
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return negate ? !listed : listed;
}

static bool ggml_cuda_pin_kernel_mmvq(ggml_backend_cuda_context & ctx) {
    if (ctx.wp_pin_mmvq < 0) {
        const char * env = std::getenv("GGML_MUL_MAT_PIN_KERNEL");
        if (env != nullptr && env[0] != '\0') {
            ctx.wp_pin_mmvq = ggml_cuda_parse_pin_kernel_mmvq(env, ctx.name.c_str()) ? 1 : 0;
        } else {
            ctx.wp_pin_mmvq = ggml_cuda_parse_pin_kernel_mmvq(
                std::getenv("WP_EXPERT_MM_PIN_KERNEL"), ctx.name.c_str()) ? 1 : 0;
        }
    }
    return ctx.wp_pin_mmvq == 1;
}

static bool ggml_cuda_mul_mat_id_force_mm(const int64_t total_tokens) {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_MUL_MAT_ID_FORCE_MM");
        return env != nullptr && std::strtol(env, nullptr, 10) != 0;
    }();
    static const int64_t min_tokens = [] {
        const char * env = std::getenv("GGML_MUL_MAT_ID_FORCE_MM_MIN_TOKENS");
        if (env == nullptr) {
            return int64_t(64);
        }
        char * end = nullptr;
        const long value = std::strtol(env, &end, 10);
        return end != env && *end == '\0' && value >= 0 ? int64_t(value) : int64_t(64);
    }();
    return enabled && total_tokens >= min_tokens;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_is_nvfp4_radiance(src0) || ggml_cuda_is_ml8_fp8_moe(src0)) {
        return false;
    }

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    if (tensor->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(tensor, 1) == GGML_HINT_MUL_MAT_PIN) {
        return false;
    }

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (is_mul_mat_id && (ggml_cuda_mul_mat_id_force_mm(src1->ne[2]) || ggml_cuda_mul_mat_id_hint_pinned(tensor))) {
        return false;
    }
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ggml_cuda_is_nvfp4_radiance(src0) || ggml_cuda_is_ml8_fp8_moe(src0)) {
        return false;
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;
    // PIN stays unfused. Fusion launches only at ncols_dst=1 (mmvq.cu asserts
    // that). The mmvq pin pads to MMVQ_MAX_BATCH_SIZE=8 so nwarps/rows_per_block
    // do not depend on ne11; fused ncols=1 uses a different nwarps (RDNA2 Q4_K:
    // 2 vs 1) so the last bits would depend on draft length. Same K order at
    // equal ncols_dst, but equal ncols is 8 here, which fusion cannot take.
    if (tensor->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(tensor, 1) == GGML_HINT_MUL_MAT_PIN) {
        return false;
    }
    if (is_mul_mat_id && (ggml_cuda_mul_mat_id_force_mm(src1->ne[2]) || ggml_cuda_mul_mat_id_hint_pinned(tensor))) {
        return false;
    }

    const bool is_tq_weight = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S);
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    // ML8 weights have their own kernels (ML8_MUL_MAT / mmq ML8 loaders) and never join the mmvq gate/up fusion
    const bool is_ml8_weight = (src0->type == GGML_TYPE_ML8_4 || src0->type == GGML_TYPE_ML8_3);
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear && !is_tq_weight && !is_ml8_weight &&
                             src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }
    // the radiance NVFP4 scale2 is folded into the blob; no per-expert scale MUL is fused for flagged weights.
    if (ggml_cuda_is_nvfp4_radiance(mm_node->src[0]) || ggml_cuda_is_ml8_fp8_moe(mm_node->src[0])) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }
    if (ggml_cuda_is_nvfp4_radiance(mm_node->src[0]) || ggml_cuda_is_ml8_fp8_moe(mm_node->src[0])) {
        return nullptr;
    }
    {   // TEMP diagnostic (Inkling NVFP4 garbage bisect): disable only the per-expert scale fusion
        static const bool off = getenv("GGML_CUDA_DISABLE_MMID_SCALE_FUSION") != nullptr;
        if (off) {
            return nullptr;
        }
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
// up_scale/gate_scale: the MUL nodes that apply the NVFP4 weight scales (per tensor or per expert) between the MUL_MATs and the GLU.
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if (ggml_cuda_is_nvfp4_radiance(x_up) || ggml_cuda_is_nvfp4_radiance(gate->src[0]) ||
        ggml_cuda_is_ml8_fp8_moe(x_up) || ggml_cuda_is_ml8_fp8_moe(gate->src[0])) {
        return false;
    }

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, up_scale, gate_scale)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // fork: ML8_4/ML8_3 weights are loaded through their own mmq tile loaders (codebook sidecar) that have no
    // gate/up fused write-back: they never join the gate/up + GLU fusion.
    for (const ggml_tensor * w : { up->src[0], gate->src[0] }) {
        if (w->type == GGML_TYPE_ML8_4 || w->type == GGML_TYPE_ML8_3) {
            return false;
        }
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device, up_scale, gate_scale) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // rdna4 radiance-packed MXFP4 weights (GGML_TENSOR_FLAG_MXFP4_RADIANCE): the bytes are not block_mxfp4,
    // so this must run before any stock MXFP4 path. Aborts if radiance is unavailable on this device.
    if (src0->type == GGML_TYPE_MXFP4 && (src0->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE)) {
        ggml_cuda_mul_mat_mxfp4_radiance(ctx, src0, src1, dst);
        return false;
    }

    // radiance NVFP4 weights are MUL_MAT_ID only (ggml_cuda_mul_mat_id_nvfp4_radiance); there is no dense path.
    GGML_ASSERT(!ggml_cuda_is_nvfp4_radiance(src0) && "NVFP4 radiance weights require MUL_MAT_ID");
    GGML_ASSERT(!ggml_cuda_is_ml8_fp8_moe(src0) && "ML8_FP8 MoE radiance weights require MUL_MAT_ID");

    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return false;
    }

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }
    const bool force_mm = ggml_get_op_params_i32(dst, 1) == GGML_HINT_MUL_MAT_PIN;

    // MAD Task 11: scaled-fp8 (ml8-fp8) weights stay a plain GGML_OP_MUL_MAT
    // (no centroid sidecar, no load-time op-swap). Route them to the no-LUT
    // FP8-WMMA path (WEIGHT_FORMAT=0) before any of the generic mul_mat
    // kernels — none of which understand the ML8_FP8 block layout.
    if (src0->type == GGML_TYPE_ML8_FP8) {
        // ggml_cuda_mul_mat_id() decomposes a MoE op into per-expert slices and calls
        // us with a synthetic dst (memset to 0), so dst->src[] is null on that path --
        // it passes the operands as arguments instead. ggml_cuda_op_ml8_fp8_mul_mat()
        // reads dst->src[0]/[1], so hand it a copy with those wired up. When we are
        // called normally from ggml_cuda_compute_forward these already match dst->src[].
        ggml_tensor dst_ml8 = *dst;
        dst_ml8.src[0] = const_cast<ggml_tensor *>(src0);
        dst_ml8.src[1] = const_cast<ggml_tensor *>(src1);
        ggml_cuda_op_ml8_fp8_mul_mat(ctx, &dst_ml8);
        return false;
    }

    // SYNC: the former ml8-4 sidecar guard (MAD-223) asserted src0 != F8_E4M3 here. Upstream now
    // supports F8_E4M3 as a real MUL_MAT weight (ggml_cuda_mul_mat_fp8 below, then cuBLAS fallback), so
    // the guard was removed; the ml8 centroid sidecars are still only consumed via GGML_OP_ML8_MUL_MAT.

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (force_mm) {
        GGML_ASSERT(!bad_padding_clear);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
        // Default pin = MMQ: at 1-8 columns it costs the same as the MMVQ groups and at
        // 64-512 columns it is 2-12x cheaper on R9700, 6900XT and GTX1070
        // (test-wp-mul-mat-pin WP_PIN_TEST_BENCH, 2026-09-02). GGML_MUL_MAT_PIN_KERNEL=mmvq
        // (or WP_EXPERT_MM_PIN_KERNEL, per device) runs the vector kernel in fixed
        // groups of MMVQ_MAX_BATCH_SIZE columns instead (tail zero-padded); both keep
        // a column's arithmetic independent of ne11. If ne11 is already a multiple of
        // the group, skip the per-mul_mat memset/memcpy -- the worker pads once.
        const bool pin_mmvq = ggml_cuda_pin_kernel_mmvq(ctx);
        const bool mmvq_ok = pin_mmvq && ggml_is_quantized(src0->type) && ne12 == 1 && ne13 == 1 &&
            ggml_is_contiguous(src1) && ggml_is_contiguous(dst);
        if (!mmvq_ok) {
            GGML_ASSERT(ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0, true));
            ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, true);
            return false;
        }
        constexpr int64_t group = MMVQ_MAX_BATCH_SIZE;
        auto mmvq_group_view = [&](const ggml_tensor * src1_v, ggml_tensor * dst_v, int64_t c0) {
            ggml_tensor y = *src1_v;
            ggml_tensor d = *dst_v;
            y.ne[1] = group; y.ne[2] = 1; y.ne[3] = 1;
            y.nb[1] = ne10 * sizeof(float); y.nb[2] = y.nb[1] * group; y.nb[3] = y.nb[2];
            d.ne[1] = group; d.ne[2] = 1; d.ne[3] = 1;
            d.nb[1] = ne0 * sizeof(float); d.nb[2] = d.nb[1] * group; d.nb[3] = d.nb[2];
            y.data = (char *) src1_v->data + c0 * nb11;
            d.data = (char *) dst_v->data + c0 * nb1;
            y.src[0] = nullptr; y.view_src = nullptr; y.op = GGML_OP_NONE;
            d.src[0] = nullptr; d.src[1] = nullptr; d.view_src = nullptr;
            ggml_cuda_mul_mat_vec_q(ctx, src0, &y, nullptr, &d);
        };
        if (ne11 == group) {
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
            return false;
        }
        if (ne11 % group == 0) {
            for (int64_t c0 = 0; c0 < ne11; c0 += group) {
                mmvq_group_view(src1, dst, c0);
            }
            return false;
        }
        cudaStream_t stream = ctx.stream();
        ggml_cuda_pool_alloc<float> y_pad(ctx.pool());
        ggml_cuda_pool_alloc<float> d_pad(ctx.pool());
        for (int64_t c0 = 0; c0 < ne11; c0 += group) {
            const int64_t nc = std::min(group, ne11 - c0);
            if (nc == group) {
                mmvq_group_view(src1, dst, c0);
                continue;
            }
            ggml_tensor y = *src1;
            ggml_tensor d = *dst;
            y.ne[1] = group; y.ne[2] = 1; y.ne[3] = 1;
            y.nb[1] = ne10 * sizeof(float); y.nb[2] = y.nb[1] * group; y.nb[3] = y.nb[2];
            d.ne[1] = group; d.ne[2] = 1; d.ne[3] = 1;
            d.nb[1] = ne0 * sizeof(float); d.nb[2] = d.nb[1] * group; d.nb[3] = d.nb[2];
            y_pad.alloc((size_t) (ne10 * group));
            d_pad.alloc((size_t) (ne0 * group));
            CUDA_CHECK(cudaMemsetAsync(y_pad.get(), 0, (size_t) (ne10 * group) * sizeof(float), stream));
            CUDA_CHECK(cudaMemcpyAsync(y_pad.get(), (char *) src1->data + c0 * nb11,
                (size_t) (ne10 * nc) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            y.data = y_pad.get();
            d.data = d_pad.get();
            y.src[0] = nullptr; y.view_src = nullptr; y.op = GGML_OP_NONE;
            d.src[0] = nullptr; d.src[1] = nullptr; d.view_src = nullptr;
            ggml_cuda_mul_mat_vec_q(ctx, src0, &y, nullptr, &d);
            CUDA_CHECK(cudaMemcpyAsync((char *) dst->data + c0 * nb1, d_pad.get(),
                (size_t) (ne0 * nc) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        return false;
    }
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return false;
    }

    // fork: TQ weight types (TQ4_1S/TQ3_1S) have bespoke kernels and are not
    // understood by the mmvq/mmq paths, so they are dispatched here rather than
    // being excluded from each generic predicate as before the 2026-07-31 sync.
    if (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S) {
        if (src1->ne[1] <= MMVQ_MAX_BATCH_SIZE) {
            // Fused TQ weight mul_mat: handles decode (ne[1]=1) and speculative (ne[1]<=8)
            ggml_cuda_mul_mat_tq(ctx, src0, src1, dst);
        } else if (src0->type == GGML_TYPE_TQ4_1S) {
            // Large prefill: runtime TQ4_1S → fp16 dequant + cuBLAS tensor cores
            ggml_cuda_mul_mat_tq4_1s_cublas(ctx, src0, src1, dst);
        } else {
            ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        }
        return false;
    }

    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // Router-like small-batch GEMV (ne11 in [1,32], 2D): weight read once for all columns (GGML_CUDA_F32_SMALLM_GEMV).
    if (ggml_cuda_should_use_smallm_gemv(src0, src1, dst, warp_size)) {
        ggml_cuda_mul_mat_smallm_gemv(ctx, src0, src1, dst);
        return false;
    }

    if (ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne11)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    // NOTE: the threshold here is deliberately MMVQ_MAX_BATCH_SIZE (8) and not
    // MMVF_MAX_BATCH_SIZE: MMVF was widened to 16 for BF16 on pre-Ampere/pre-RDNA3, but this
    // transposed-vector fallback is an F32 heuristic whose tuning point did not move.
    if (ne01 == 1 && ne11 > MMVQ_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, cc, warp_size, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVQ and MMQ
    // SYNC-TODO: the non-ID path does not check force_mm / routing_active (pinned or expert_ptrs runs). Harmless on HIP (mmq_few is stubbed off); add the guards before CUDA pin runs.
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, cc);
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, /*force_mm_id =*/ false, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    return false;
}

// GGML_OP_ML8_MUL_MAT on a device the gfx1201 ML8_4 GEMMs cannot serve (see
// ggml_cuda_ml8_4_use_generic). Narrow activations go to the fused LUT kernel;
// wide ones dequantize the weight to f16 in pool scratch and run the regular
// mul_mat on it, writing straight into dst.
static void ggml_cuda_ml8_mul_mat_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w    = dst->src[0];
    const ggml_tensor * cent = dst->src[1];
    const ggml_tensor * x    = dst->src[2];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        "generic ML8_4 mul_mat takes F32 activations and writes F32");

    // decode / verify widths: fused LUT kernel, weight read once
    if (ggml_cuda_ml8_4_gemv_generic(ctx, dst)) {
        return;
    }
    // wide (prefill) batches: one dequant pass amortized over the GEMM

    ggml_cuda_pool_alloc<half> w_f16_buf(ctx.pool(), ggml_nelements(w));
    ggml_cuda_ml8_4_dequant_f16(ctx, w, cent, ggml_get_op_params_i32(dst, 0), w_f16_buf.get());

    ggml_tensor w_f16 = *w;
    w_f16.type  = GGML_TYPE_F16;
    w_f16.data  = w_f16_buf.get();
    w_f16.nb[0] = sizeof(half);
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        w_f16.nb[d] = w_f16.nb[d - 1] * w_f16.ne[d - 1];
    }
    w_f16.view_src = nullptr;
    w_f16.extra    = nullptr;

    // plain MUL_MAT view of dst: ML8's op_params[0] is the LUT group offset,
    // which ggml_cuda_mul_mat would read as a hint.
    ggml_tensor dst_mm = *dst;
    dst_mm.op = GGML_OP_MUL_MAT;
    memset(dst_mm.op_params, 0, sizeof(dst_mm.op_params));
    dst_mm.src[0] = &w_f16;
    dst_mm.src[1] = const_cast<ggml_tensor *>(x);
    for (int k = 2; k < GGML_MAX_SRC; ++k) {
        dst_mm.src[k] = nullptr;
    }
    ggml_cuda_mul_mat(ctx, &w_f16, x, &dst_mm);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    // radiance MXFP4 MUL_MAT_ID is fully device-side (mxfp4-radiance.cu): never needs a host sync.
    if (src0->type == GGML_TYPE_MXFP4 && (src0->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE)) {
        return false;
    }
    // radiance NVFP4 MUL_MAT_ID is device-side as well (nvfp4-radiance.cu).
    if (ggml_cuda_is_nvfp4_radiance(src0) || ggml_cuda_is_ml8_fp8_moe(src0)) {
        return false;
    }
    const bool force_mm = ggml_cuda_mul_mat_id_force_mm(src1->ne[2]) || ggml_cuda_mul_mat_id_hint_pinned(dst);
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {  // fork: no BF16 src1 kernels (#32533 not taken)
        return true;
    }

    // TQ weight types have no mmvq/mmq kernels: they always take the
    // dequant-to-f16 cuBLAS fallback, which synchronizes the stream.
    if (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S) {
        return true;
    }

    if (!force_mm && dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, cc, warp_size, dst->ne[2])) {
            return false;
        } else if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && src0->ne[0] % 2 == 0) {
            return false;
        }
    }

    if (!force_mm && ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2], force_mm)) {
        return false;
    }

    if (!force_mm && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    // rdna4 radiance-packed MXFP4 weights: see the note in ggml_cuda_mul_mat.
    if (src0->type == GGML_TYPE_MXFP4 && (src0->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE)) {
        ggml_cuda_mul_mat_id_mxfp4_radiance(ctx, dst);
        return false;
    }

    // rdna4 radiance-packed NVFP4 weights (GGML_TENSOR_FLAG_NVFP4_RADIANCE): see the note in ggml_cuda_mul_mat.
    if (ggml_cuda_is_nvfp4_radiance(src0)) {
        ggml_cuda_mul_mat_id_nvfp4_radiance(ctx, dst);
        return false;
    }

    // rdna4 radiance-packed ML8_FP8 MoE weights (GGML_TENSOR_FLAG_ML8_FP8_MOE): see the note in ggml_cuda_mul_mat.
    // The stock per-expert slice fallback below never sees a flagged weight.
    if (ggml_cuda_is_ml8_fp8_moe(src0)) {
        ggml_cuda_mul_mat_id_ml8fp8_moe(ctx, dst);
        return false;
    }

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const bool force_mm = ggml_cuda_mul_mat_id_force_mm(ne12) || ggml_cuda_mul_mat_id_hint_pinned(dst);

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    // TQ weight types use dequant-to-f16 cuBLAS path only (no mmvq/mmq kernels)
    const bool is_tq_weight_id = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S);

    // MAD-88 Phase 2 (A2): when the weight-pager eval callback armed
    // routing-aware expert pointers for this op, both MMVQ and MMQ honor
    // them (MMVQ via Phase A2, MMQ via Phase A1). MMVF does not — gate
    // it off when routing is active. The consolidated parent's
    // src0->data is a placeholder; kernels that ignore expert_ptrs and
    // dereference it with the per-expert stride will fault.
    const bool routing_active = ggml_cuda_has_routed_expert_ptrs() ||
        ggml_mul_mat_id_get_expert_ptrs_n_as(dst) > 0;

    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        // MMVF is instantiated at least as wide as MMVQ, so the single MMVQ-sized gate below
        // bounds both the quantized (MMVQ) and non-quantized (MMVF) MUL_MAT_ID branches.
        // MUL_MAT_ID routing intentionally stays at the MMVQ width.
        static_assert(MMVF_MAX_BATCH_SIZE >= MMVQ_MAX_BATCH_SIZE);
        // few-row MMQ (up to 24 tokens) is faster than MMQ; it ignores expert_ptrs, so skip it when routing or pinned
        const bool use_mmq_few = !force_mm && !routing_active && ggml_cuda_should_use_mmq_few(src0, src1, ids, cc);
        if (!force_mm && !use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type) && !is_tq_weight_id) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne2)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            } else if (!ggml_is_quantized(src0->type)) {
                // MMVF reads src0 in pairs of values, so it needs an even number of columns
                if (!routing_active && src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) && ne00 % 2 == 0) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return false;
                }
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        // routing_active forces MMQ: it is the only mul_mat_id path that honors the
        // weight-pager expert pointers here (MMVQ handled above for small batch). On
        // gfx80x ggml_cuda_should_use_mmq() now returns false for large batches (no
        // hardware dp4a -> route to dequant+hipBLAS), so without this OR the routing
        // case would fall through to the GGML_ABORT below.
        if (routing_active || ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02, force_mm)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, force_mm);
            return false;
        }

        if (!force_mm && !routing_active && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }

        if (routing_active) {
            // Routing was armed but no kernel path honors expert_ptrs for
            // this op shape. Falling through to the dequant path below
            // would read the consolidated placeholder and fault. Abort
            // with a clear message — at this point only the cuBLAS
            // dequant path is left, which would need its own hook.
            GGML_ABORT("weight-pager routing armed but no routing-aware kernel "
                       "matched (src0 type %s, ne12=%lld, ne02=%lld).",
                       ggml_type_name(src0->type), (long long) ne12, (long long) ne02);
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= 0 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
static __global__ void mul_mat_scale_dense(float * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] *= *(const float *) ((const char *) scale + si);
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
static __global__ void mul_mat_scale_id(float * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] *= *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride);
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    float       * dst_d   = (float       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (per_expert) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : scale->nb[0]);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

// GGML_OP_ML8_WIRE_PACK: the expert-dispatch ml8_4 wire pack on the compute stream (see ggml_ml8_wire_pack()).
static void ggml_cuda_op_ml8_wire_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];
    const int32_t       mode = ((const int32_t *) dst->op_params)[0];
    if (mode == GGML_ML8_WIRE_MODE_FP8) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
        const int32_t    rot_kind = ((const int32_t *) dst->op_params)[1];
        const float *    h_a      = dst->src[1] != nullptr ? (const float *) dst->src[1]->data : nullptr;
        ggml_cuda_ml8_wire_pack_fp8_async(src, h_a, dst->data, rot_kind, ctx.stream());
#else
        GGML_ABORT("ML8_WIRE_PACK fp8 mode needs the HIP ML8 MoE build");
#endif
    } else if (mode == GGML_ML8_WIRE_MODE_BF16) {
        ggml_cuda_bf16_wire_pack_async((const float *) src->data, dst->data, src->ne[0] * src->ne[1], ctx.stream());
    } else {
        ggml_cuda_ml8_wire_pack_async((const float *) src->data, dst->data, src->ne[0] * src->ne[1], ctx.stream());
    }
}


// ---- WP_GPU_NODE_HASH=<prefix>[|<prefix>...] (debug, default off): SYNC-FREE per-node output hash. After a node whose
// name starts with a prefix is computed by the main graph walk (eager or captured), a 1-block kernel on the same stream
// hashes its bytes (order-independent integer sum of mixed words: deterministic) and appends {dev, seq, name hash,
// nbytes, hash} to that device's region of a host-mapped ring. A host thread writes records, in per-device seq order,
// to WP_GPU_NODE_HASH_FILE.<pid>. No host synchronisation, so a timing-dependent bug is not hidden by the
// instrumentation. Fused-away nodes are not seen. Devices 0..3.
struct wp_gnh_rec { uint32_t valid, seq, name_h, dev; uint64_t nbytes, h; };
static constexpr uint32_t k_wp_gnh_cap  = 1u << 20;   // records per device
static constexpr int      k_wp_gnh_ndev = 4;
static __device__ __forceinline__ uint64_t wp_gnh_mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
static __global__ void k_wp_gnh(const uint8_t * __restrict__ p, uint64_t nbytes, wp_gnh_rec * ring, uint32_t * ctr,
                                uint32_t dev, uint32_t name_h) {
    __shared__ unsigned long long acc;
    if (threadIdx.x == 0) acc = 0;
    __syncthreads();
    unsigned long long a = 0;
    const uint64_t nw = nbytes / 4;
    const uint32_t * w = (const uint32_t *) p;
    for (uint64_t i = threadIdx.x; i < nw; i += blockDim.x) a += wp_gnh_mix(((uint64_t) w[i] << 32) ^ i);
    for (uint64_t i = nw * 4 + threadIdx.x; i < nbytes; i += blockDim.x) a += wp_gnh_mix(((uint64_t) p[i] << 40) ^ i);
    atomicAdd(&acc, a);
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t idx = atomicAdd(ctr, 1u);
        wp_gnh_rec * r = &ring[(size_t) (idx % k_wp_gnh_cap)];
        r->seq = idx; r->name_h = name_h; r->dev = dev; r->nbytes = nbytes; r->h = acc;
        __threadfence_system();
        __hip_atomic_store(&r->valid, idx + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}
struct wp_gnh_state {
    std::vector<std::string> prefixes;
    wp_gnh_rec * ring = nullptr;                 // host-mapped, portable: k_wp_gnh_ndev regions of k_wp_gnh_cap
    uint32_t *   dctr[k_wp_gnh_ndev] = {};       // device counters
    std::mutex   mtx;
    std::unordered_map<uint32_t, std::string> names;
    std::string  path;
};
static wp_gnh_state * wp_gnh() {
    static wp_gnh_state * st = [] () -> wp_gnh_state * {
        const char * e = std::getenv("WP_GPU_NODE_HASH");
        if (e == nullptr || e[0] == '\0') return nullptr;
        auto * s = new wp_gnh_state();
        std::string v(e); size_t a = 0;
        while (a <= v.size()) { size_t b = v.find('|', a); if (b == std::string::npos) b = v.size(); if (b > a) s->prefixes.push_back(v.substr(a, b - a)); a = b + 1; }
        const char * f = std::getenv("WP_GPU_NODE_HASH_FILE");
        s->path = std::string(f && f[0] ? f : "wp-gpu-node-hash") + "." + std::to_string((long long) getpid());
        const size_t bytes = sizeof(wp_gnh_rec) * (size_t) k_wp_gnh_cap * k_wp_gnh_ndev;
        if (hipHostMalloc((void **) &s->ring, bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            fprintf(stderr, "WP_GPU_NODE_HASH: host alloc failed\n"); return nullptr;
        }
        memset(s->ring, 0, bytes);
        // device counters now, outside any stream capture (hipMalloc/hipMemset are illegal while capturing)
        int ndev = 0; (void) hipGetDeviceCount(&ndev);
        int prev = 0; (void) hipGetDevice(&prev);
        for (int d = 0; d < ndev && d < k_wp_gnh_ndev; ++d) {
            (void) hipSetDevice(d);
            if (hipMalloc((void **) &s->dctr[d], sizeof(uint32_t)) == hipSuccess) (void) hipMemset(s->dctr[d], 0, sizeof(uint32_t));
        }
        (void) hipSetDevice(prev);
        std::thread([s] {
            FILE * out = fopen(s->path.c_str(), "w");
            uint64_t cur[k_wp_gnh_ndev] = {};
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                for (int d = 0; d < k_wp_gnh_ndev; ++d) {
                    for (;;) {
                        wp_gnh_rec * r = &s->ring[(size_t) d * k_wp_gnh_cap + (cur[d] % k_wp_gnh_cap)];
                        if (__atomic_load_n(&r->valid, __ATOMIC_ACQUIRE) != (uint32_t) (cur[d] + 1)) break;
                        std::string nm;
                        { std::lock_guard<std::mutex> lk(s->mtx); auto it = s->names.find(r->name_h); if (it != s->names.end()) nm = it->second; }
                        if (out) fprintf(out, "GNH dev=%d seq=%llu %s n=%llu h=%016llx\n", d, (unsigned long long) cur[d], nm.c_str(),
                                         (unsigned long long) r->nbytes, (unsigned long long) r->h);
                        ++cur[d];
                    }
                }
                if (out) fflush(out);
            }
        }).detach();
        fprintf(stderr, "WP_GPU_NODE_HASH: %zu prefixes -> %s\n", s->prefixes.size(), s->path.c_str());
        return s;
    }();
    return st;
}
static void wp_gnh_srcs(ggml_backend_cuda_context & ctx, const ggml_tensor * node, wp_gnh_state * s, wp_gnh_rec * ring, int dev, uint32_t h, const char * tag) {
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const ggml_tensor * sr = node->src[i];
        if (sr == nullptr || sr->data == nullptr || !ggml_is_contiguous(sr) || sr->buffer == nullptr) continue;
        static const bool with_w = std::getenv("WP_GPU_NODE_HASH_WEIGHTS") && std::getenv("WP_GPU_NODE_HASH_WEIGHTS")[0] == '1';
        if (!with_w && ggml_backend_buffer_get_usage(sr->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
        if (ggml_backend_buffer_is_host(sr->buffer)) continue;
        uint32_t hs = h ^ (0x9E3779B9u * (uint32_t) (i + 1)) ^ (tag[1] == 'r' ? 0x5bd1e995u : 0u);
        { std::lock_guard<std::mutex> lk(s->mtx); s->names.emplace(hs, std::string(node->name) + "|" + ggml_op_name(node->op) + "|" + tag + "src" + std::to_string(i) + "=" + sr->name); }
        k_wp_gnh<<<1, 1024, 0, ctx.stream()>>>((const uint8_t *) sr->data, ggml_nbytes(sr), ring + (size_t) dev * k_wp_gnh_cap,
                                               s->dctr[dev], (uint32_t) dev, hs);
    }
}
static void wp_gnh_after_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node, bool pre = false) {
    wp_gnh_state * s = wp_gnh();
    if (s == nullptr || node->data == nullptr || !ggml_is_contiguous(node)) return;
    bool hit = false;
    const size_t nl = strlen(node->name);
    for (const std::string & pf : s->prefixes) {
        if (pf[0] == '*') {   // "*sfx": name ends with sfx
            const size_t k = pf.size() - 1;
            if (nl >= k && memcmp(node->name + nl - k, pf.c_str() + 1, k) == 0) { hit = true; break; }
        } else if (strncmp(node->name, pf.c_str(), pf.size()) == 0) { hit = true; break; }
    }
    if (!hit) return;
    const int dev = ctx.device;
    if (dev < 0 || dev >= k_wp_gnh_ndev) return;
    uint32_t h = 2166136261u; for (const char * c = node->name; *c; ++c) { h ^= (uint8_t) *c; h *= 16777619u; }
    { std::lock_guard<std::mutex> lk(s->mtx); s->names.emplace(h, std::string(node->name) + "|" + ggml_op_name(node->op)); }
    if (s->dctr[dev] == nullptr) return;   // allocated at init (ggml_backend_cuda_init)
    wp_gnh_rec * ring = nullptr;
    (void) hipHostGetDevicePointer((void **) &ring, s->ring, 0);
    if (pre) {
        wp_gnh_srcs(ctx, node, s, ring, dev, h, "pre");
        const uint32_t hd = h ^ 0x27d4eb2fu;   // the output buffer's contents BEFORE the node writes it
        { std::lock_guard<std::mutex> lk(s->mtx); s->names.emplace(hd, std::string(node->name) + "|" + ggml_op_name(node->op) + "|predst"); }
        k_wp_gnh<<<1, 1024, 0, ctx.stream()>>>((const uint8_t *) node->data, ggml_nbytes(node), ring + (size_t) dev * k_wp_gnh_cap,
                                               s->dctr[dev], (uint32_t) dev, hd);
        return;
    }
    wp_gnh_srcs(ctx, node, s, ring, dev, h, "post");
    k_wp_gnh<<<1, 1024, 0, ctx.stream()>>>((const uint8_t *) node->data, ggml_nbytes(node), ring + (size_t) dev * k_wp_gnh_cap,
                                           s->dctr[dev], (uint32_t) dev, h);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    // MAD-230 DIAG: host-side log of every op being dispatched, including
    // src data pointers. Gated by env GGML_CUDA_OP_TRACE=1. Purely passive
    // (CPU fprintf only — no sync, no DMA, no GPU scheduling impact). When
    // the GPU faults, the LAST printed op identifies the kernel-in-flight
    // (or the one launched immediately before). Src data ptrs in low
    // address range (< 0x100000) flag a tensor whose data wasn't patched
    // by the weight pager (would manifest as a near-null GPU fault).
    static const bool s_op_trace = []() {
        const char * env = std::getenv("GGML_CUDA_OP_TRACE");
        return env != nullptr && env[0] == '1';
    }();
    if (s_op_trace) {
        static int s_op_idx = 0;
        ++s_op_idx;
        const bool routing_set = ggml_cuda_has_routed_expert_ptrs();
        const char * route_tag = routing_set ? " ROUTING_SET" : "";
        fprintf(stderr, "[op #%d] %s name=%s%s",
                s_op_idx, ggml_op_name(dst->op), dst->name, route_tag);
        for (int i = 0; i < 3; ++i) {
            struct ggml_tensor * s = dst->src[i];
            if (s == nullptr) break;
            const uintptr_t a = (uintptr_t) s->data;
            const char * warn = (a != 0 && a < 0x100000ULL) ? " <-- LOW_ADDR" : "";
            fprintf(stderr, "  src[%d]=%s data=0x%lx%s",
                    i, s->name, (unsigned long) a, warn);
        }
        fprintf(stderr, "\n");
        fflush(stderr);
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_TURBO_WHT:
            ggml_cuda_turbo_wht(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_SINKHORN_NORM:
            ggml_cuda_op_sinkhorn_norm(ctx, dst);
            break;
        case GGML_OP_WAIT_ADD:
            ggml_cuda_op_wait_add(ctx, dst);
            break;
        case GGML_OP_WP_FLAG_GATE:
            ggml_cuda_op_wp_flag_gate(ctx, dst);
            break;
        case GGML_OP_WP_ISSUE_PUBLISH:
            ggml_cuda_op_wp_issue_publish(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT: {
                // upstream automatic weight scale (#28898): applied here unless the kernel folded it
                const bool scale_folded = ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_MUL_MAT_ID: {
                const bool scale_folded = ggml_cuda_mul_mat_id(ctx, dst);
                if (ggml_get_src_scale(dst, 0) != NULL && !scale_folded) {
                    ggml_cuda_op_mul_mat_scale(ctx, dst);
                }
            } break;
        case GGML_OP_ML8_MUL_MAT:
            if (dst->src[0]->type != GGML_TYPE_ML8_3 && ggml_cuda_ml8_4_use_generic(ctx.device)) {
                ggml_cuda_ml8_mul_mat_generic(ctx, dst);
            } else {
                ggml_cuda_op_ml8_mul_mat(ctx, dst);
            }
            break;
        case GGML_OP_ML8_APPLY_ROTATION:
            ggml_cuda_op_ml8_apply_rotation(ctx, dst);
            break;
        case GGML_OP_ML8_MUL_MAT_ID:
#if defined(GGML_HIP_R4D_MOE)
            if (ggml_cuda_ml8_moe_r4d_enabled() && ggml_cuda_r4d_moe_ml8_mul_mat_id(ctx, dst)) {
                break;
            }
#endif
            ggml_cuda_op_ml8_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_ML8_GET_ROWS:
            ggml_cuda_op_ml8_get_rows(ctx, dst);
            break;
        case GGML_OP_ML8_MOE_FFN:
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
            // WP_LOCAL_PHASED: op_params[14] != 0 only when the knob is on (llama-graph build_local_experts_partial).
            if (!ggml_cuda_wp_ml8_phased(ctx, dst)) {
                ggml_cuda_ml8_moe_ffn(ctx, dst);
            }
            break;
#else
            return false;
#endif // GGML_USE_HIP
        case GGML_OP_FP8_QUANT_ROT:
            ggml_cuda_op_fp8_quant_rot(ctx, dst);
            break;
        case GGML_OP_FP8_MUL_MAT:
            ggml_cuda_op_fp8_mul_mat(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_PAGED_ATTN_MT:
            mt::ggml_cuda_op_paged_attn_mt(ctx, dst);
            break;
        case GGML_OP_SPARSE_ATTN_DSV4:
            mt::ggml_cuda_op_sparse_attn_dsv4(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_GDN_MIX:
            ggml_cuda_op_gdn_mix(ctx, dst);
            break;
        case GGML_OP_MOE_ROUTE_POST:
            ggml_cuda_op_moe_route_post(ctx, dst);
            break;
        case GGML_OP_MOE_TAIL:
            ggml_cuda_op_moe_tail(ctx, dst);
            break;
        case GGML_OP_QSA_POOL_QPREP:
            ggml_cuda_op_qsa_pool_qprep(ctx, dst);
            break;
        case GGML_OP_QSA_SCORE:
            ggml_cuda_op_qsa_score(ctx, dst);
            break;
        case GGML_OP_QSA_SELECT_MASK:
            ggml_cuda_op_qsa_select_mask(ctx, dst);
            break;
        case GGML_OP_QSA_PROLOGUE:
            ggml_cuda_op_qsa_prologue(ctx, dst);
            break;
        case GGML_OP_QSA_EPILOGUE:
            ggml_cuda_op_qsa_epilogue(ctx, dst);
            break;
        case GGML_OP_DFLASH_CONV:
            ggml_cuda_op_dflash_conv(ctx, dst);
            break;
        case GGML_OP_TP_ALLREDUCE:
            ggml_cuda_op_tp_allreduce(ctx, dst);
            break;
        case GGML_OP_ML8_WIRE_PACK:
            ggml_cuda_op_ml8_wire_pack(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_HC_READ_DOWN:
            ggml_cuda_op_hc_read_down(ctx, dst);
            break;
        case GGML_OP_HC_READ_MIX:
            ggml_cuda_op_hc_read_mix(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_SLEEP:
            ggml_cuda_op_sleep(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            if (!ggml_cuda_lightning_indexer(ctx, dst)) {
                return false;
            }
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

// Non-static wrapper around the per-node executor above, exported so
// mt_gdn_r4d.cu (GGML_HIP_R4D's GDN conv-prep fusion) can run a node's
// compute out of the main graph-walk order -- the GDN a/b projection
// MUL_MAT nodes sit AFTER SSM_CONV in the cgraph, but conv_prep needs their
// results before SSM_CONV's own turn. Declared in mt_gdn_r4d.cuh; no header
// change needed on this file's side. Same contract as
// ggml_cuda_compute_forward itself: returns false (nothing further
// dispatched) if the op's own dispatch declined, true otherwise -- CUDA/HIP
// errors from within the op's launch already surface via CUDA_CHECK inside
// ggml_cuda_compute_forward before this returns.
bool ggml_cuda_compute_node_now(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    return ggml_cuda_compute_forward(ctx, node);
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_device_active_count_dec(backend->device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_cuda_buft_on_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_cuda_ml8_inplace_ok(tensor)) {
        ggml_cuda_ml8_inplace_set(cuda_ctx->stream(), tensor, data, offset, size, 1, size, size);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
    ggml_cuda_wp_xcopy_note("H2D", size, cuda_ctx, cuda_ctx->stream());
    ggml_cuda_ml8_fp8_radiance_preconverted_note(tensor);
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_cuda_buft_on_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
    ggml_cuda_wp_xcopy_note("D2H", size, cuda_ctx, cuda_ctx->stream());
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_cuda_buft_on_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    // A degenerate 2D copy (one row, or rows that are contiguous on both
    // sides) is a plain 1D copy. On ROCm this matters: CLR runs every 2D host
    // copy through its "unpinned rect" path, which is synchronous and queues
    // behind all in-flight work even from pinned memory (the meta backend's
    // per-device splice of a row-split input is exactly this shape).
    if (n_copies == 1 || (stride_tensor == size && stride_data == size)) {
        CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size * n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_cuda_buft_on_device(buf->buft, cuda_ctx->device) && "unsupported buffer type");

    if (n_copies == 1 || (stride_tensor == size && stride_data == size)) {
        CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size * n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
        return;
    }
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // the copy runs on the src stream, so it must wait for the work queued on the dst stream that still reads dst
        if (!cuda_ctx_dst->copy_event) {
            ggml_cuda_set_device(cuda_ctx_dst->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_dst->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(cuda_ctx_dst->copy_event, cuda_ctx_dst->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), cuda_ctx_dst->copy_event, 0));

        // copy on src stream: the source device is the initiator for the copies below
        ggml_cuda_device_scope initiator_scope(cuda_ctx_src->device);
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#elif defined(GGML_USE_HIP)
            // BEGIN HIP-P2P-INITIATOR (GGML_HIP_P2P_INITIATOR=1, xdev-p2p.cu): one-directional peer copy, no host sync.
            bool hip_p2p_pushed = false;
            if (ggml_is_contiguous(src) && ggml_is_contiguous(dst) && ggml_nbytes(src) == ggml_nbytes(dst)) {
                const ggml_hip_xdev_dir dir = ggml_hip_p2p_initiator_dir(src_physical, dst_physical);
                // xdev-p2p.cu takes PHYSICAL ordinals (hipSetDevice / event tables); cuda_ctx->device may be virtual.
                if (dir != GGML_HIP_XDEV_NONE && ggml_hip_p2p_batch_enabled()) {
                    // queued: one multi-segment kernel + one event pair per group, flushed before the next
                    // graph compute / synchronize (ggml_hip_p2p_batch_flush via hip_xdev_batch_flush)
                    ggml_hip_p2p_batch_queue(src_physical, dst_physical,
                                             cuda_ctx_src->stream(), cuda_ctx_dst->stream(),
                                             src->data, dst->data, ggml_nbytes(dst), dir == GGML_HIP_XDEV_PUSH);
                    return true;
                }
                if (dir == GGML_HIP_XDEV_PUSH) {
                    // Source device writes the destination on the source stream; the event below orders the consumer.
                    // First make the source stream wait (on the GPU) for the destination stream's queued work, so the
                    // copy cannot overwrite an input buffer the destination is still reading (this replaces the
                    // scheduler's host drain under WP_SCHED_XGPU_NO_DRAIN).
                    {
                        static thread_local cudaEvent_t dst_done[GGML_HIP_XDEV_MAX_DEVICES] = {};
                        const int dd = cuda_ctx_dst->device;
                        if (dst_done[dd] == nullptr) {
                            ggml_cuda_set_device(dd);
                            CUDA_CHECK(cudaEventCreateWithFlags(&dst_done[dd], cudaEventDisableTiming));
                        }
                        ggml_cuda_set_device(dd);
                        CUDA_CHECK(cudaEventRecord(dst_done[dd], cuda_ctx_dst->stream()));
                        ggml_cuda_set_device(cuda_ctx_src->device);
                        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_src->stream(), dst_done[dd], 0));
                    }
                    ggml_hip_p2p_copy_launch(src_physical, cuda_ctx_src->stream(), src->data, dst->data, ggml_nbytes(dst), true);
                } else if (dir == GGML_HIP_XDEV_PULL) {
                    // Destination device reads the source: wait (on the GPU) for the producer, then copy on the consumer stream.
                    if (!cuda_ctx_src->copy_event) {
                        ggml_cuda_set_device(cuda_ctx_src->device);
                        CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
                    }
                    CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));
                    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
                    ggml_hip_p2p_copy_launch(dst_physical, cuda_ctx_dst->stream(), src->data, dst->data, ggml_nbytes(dst), false);
                    return true;
                }
                hip_p2p_pushed = dir == GGML_HIP_XDEV_PUSH;
            }
            // END HIP-P2P-INITIATOR
            if (!hip_p2p_pushed) {
                const size_t nb = ggml_nbytes(dst);
                // For anonymous graph nodes, key by op+shape so we can fix sources.
                if (src->name[0] && strncmp(src->name, "node_", 5) == 0) {
                    char key[64];
                    snprintf(key, sizeof(key), "node/%s/%ldx%ldx%ld%s",
                             ggml_op_name(src->op),
                             (long) src->ne[0], (long) src->ne[1], (long) src->ne[2],
                             src->view_src ? "/v" : "");
                    hip_xdev_note_name(key, nb);
                } else if (src->name[0]) {
                    hip_xdev_note_name(src->name, nb);
                } else if (dst->name[0]) {
                    hip_xdev_note_name(dst->name, nb);
                } else {
                    char key[64];
                    snprintf(key, sizeof(key), "node/%s/%ldx%ldx%ld",
                             ggml_op_name(src->op),
                             (long) src->ne[0], (long) src->ne[1], (long) src->ne[2]);
                    hip_xdev_note_name(key, nb);
                }
                g_hip_xdev_src_tag = hip_xdev_src_tag::sched;
                // Queue for multi-input batch flush before graph_compute.
                // Falls back to immediate stage if batching disabled.
                // hip_xdev_stage_impl issues raw hipSetDevice on these ids: pass physical ordinals.
                if (hip_xdev_batch_queue(dst->data, dst_physical,
                                         src->data, src_physical,
                                         nb, cuda_ctx_src->stream())) {
                    // Defer host-stage until graph_compute/synchronize flush.
                    // Do NOT skip events when batch is empty after a forced
                    // path; only skip when items are still pending.
                    if (g_hip_xdev_batch.n > 0) {
                        g_hip_xdev_src_tag = hip_xdev_src_tag::other;
                        return true;
                    }
                    // Flushed inside queue (batch was full) - fall through to
                    // events so dst stream is ordered for subsequent work.
                } else {
                    CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(dst->data, cuda_ctx_dst->device, nb,
                        const_cast<void *>(src->data), cuda_ctx_src->device, nb, nb, 1, cuda_ctx_src->stream()));
                }
                g_hip_xdev_src_tag = hip_xdev_src_tag::other;
            }
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        {
            char tag[80];
            snprintf(tag, sizeof(tag), "cpy<-dev%d:%s", cuda_ctx_src->device, dst->name);
            ggml_cuda_ar_wait_logged(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, tag, 0, cuda_ctx_dst->device);
        }
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
#if defined(GGML_USE_HIP)
    hip_xdev_batch_flush();
#endif
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    if (cuda_ctx->wp_copy_enabled && cuda_ctx->wp_copy_stream != nullptr) {
        ggml_cuda_wp_copy_note("HOST_SYNC_COPYSTREAM", 0, nullptr, "backend_synchronize", nullptr, 0);
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->wp_copy_stream));
    }

    GGML_UNUSED(backend);
}

bool ggml_backend_cuda_synchronize_compute(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    return true;
}

bool ggml_backend_cuda_moe_fused_set(ggml_backend_t backend, const ggml_backend_cuda_moe_fused_sink * sink) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
    if (!ggml_backend_is_cuda(backend) || sink == nullptr) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->moe_fused_sink  = *sink;
    cuda_ctx->moe_fused_armed = true;
    return true;
#else
    GGML_UNUSED(backend); GGML_UNUSED(sink);
    return false;
#endif
}

bool ggml_backend_cuda_moe_fused_ok(ggml_backend_t backend, int T, int top_k, int n_as) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
    return ggml_backend_is_cuda(backend) && ggml_cuda_ml8_moe_fused_decode_ok(T, top_k, n_as);
#else
    GGML_UNUSED(backend); GGML_UNUSED(T); GGML_UNUSED(top_k); GGML_UNUSED(n_as);
    return false;
#endif
}

// ggml_cuda_is_view_or_noop: now defined in common.cuh (upstream, identical body)

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_wp_persistent_graphs_enabled() {
    static const bool enabled = [] {
        // Deliberately a SEPARATE knob from WP_PERSISTENT_GRAPHS (vk plans):
        // this one overrides the sub-Volta CUDA-graph arch guard, which has
        // historically shielded capture bugs — measure it as its own arm.
        const char * env = getenv("WP_PERSISTENT_CUDA_GRAPHS");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return enabled;
}

bool ggml_cuda_ml8_fp8_radiance_capture_ok(const ggml_tensor * node);
static bool ggml_cuda_wp_hip_graphs_enabled() {
    // Cached: this is called ~6x per backend graph_compute, and the split
    // decode forward makes ~86 of those per token, so a raw getenv() here was
    // ~500 environ scans/token for a value that cannot change mid-process.
    static const bool enabled = [] {
        const char * env = getenv("WP_HIP_GRAPHS");
        return env != nullptr && strcmp(env, "1") == 0;
    }();
    return enabled || ggml_cuda_wp_persistent_graphs_enabled();
}

// WP_DECODE_LAUNCH_OPT=1 (default off): host-side per-split work elision for decode-width splits, keyed on the
// scheduler's cgraph->uid (a reused split graph keeps its uid and with it its nodes, shapes and tensor addresses;
// a rebuilt one gets a fresh uid -- the same invariant ggml_cuda_graph_update_required's uid shortcut uses).
//   1. graph_compute: the O(n_nodes) capture-compatibility walk + prefill-shape walk run once per uid, not per step.
//      Only a "compatible" verdict is cached (an incompatible one can flip, e.g. HC read weights converting).
//   2. node loop: ggml_cuda_try_fuse() declines (return 0, no side effect) are remembered per (uid, node index) so
//      the ~30 can_fuse probes per node are skipped on the eager / capture pass of an unchanged split.
// Only active while the published ubatch width is 1..ggml_cuda_graph_max_decode_width() (prefill and radiance
// plan state always take the stock path).
static bool ggml_cuda_wp_decode_launch_opt() {
    static const bool enabled = [] {
        const char * e = getenv("WP_DECODE_LAUNCH_OPT");
        return e != nullptr && e[0] == '1';
    }();
    return enabled;
}

struct ggml_cuda_wp_split_cache {
    uint64_t             uid        = 0;
    int32_t              width_hint = 0;
    bool                 compat_ok  = false;   // check_compability + prefill-shape walk both passed
    std::vector<uint8_t> fuse_none;            // per node: try_fuse declined with no side effect
    uint32_t             fuse_seen  = 0;       // passes that populated fuse_none (cache is used from the 2nd)
};

static ggml_cuda_wp_split_cache * ggml_cuda_wp_split_cache_get(const ggml_cgraph * cgraph) {
    thread_local std::unordered_map<const ggml_cgraph *, ggml_cuda_wp_split_cache> cache;
    if (cgraph->uid == 0) {
        return nullptr;
    }
    ggml_cuda_wp_split_cache & c = cache[cgraph];
    if (c.uid != cgraph->uid || (int) c.fuse_none.size() != cgraph->n_nodes) {
        c = ggml_cuda_wp_split_cache();
        c.uid = cgraph->uid;
        c.fuse_none.assign(cgraph->n_nodes, 0);
    }
    return &c;
}

struct ggml_cuda_wp_graph_counters {
    std::atomic<uint64_t> captures{0};
    std::atomic<uint64_t> replays{0};
    std::atomic<uint64_t> fallbacks{0};
    // WHY a capture happened. capture_reason was already recorded per graph but
    // never read, so a collapsing capture:replay ratio was indistinguishable
    // between "new shape" (benign warmup) and "cache too small" (thrash).
    std::atomic<uint64_t> cap_newkey{0};
    std::atomic<uint64_t> cap_lru{0};
    std::atomic<uint64_t> cap_ttl{0};
    std::atomic<uint64_t> cap_recapture{0};
    // wp hip-graphs churn diagnostic: recapture cause/flip breakdown, updated
    // only from ggml_cuda_graph_update_required's real-recapture path (see
    // that function) -- these cost nothing on the no-change hot path.
    // recap_total/recap_topo/recap_addr classify every real recapture by
    // cause (topo-only vs addr-only vs both, where "both" is
    // recap_total - recap_topo - recap_addr); recap_flip counts how many of
    // those recaptures were an A->B->A flip back to a value seen two
    // recaptures ago at the same key (see ggml_cuda_graph::last_recap_data0 /
    // recap_prev2_data0 in common.cuh).
    std::atomic<uint64_t> recap_total{0};
    std::atomic<uint64_t> recap_flip{0};
    std::atomic<uint64_t> recap_topo{0};
    std::atomic<uint64_t> recap_addr{0};
    // WP_HIP_GRAPH_VARIANTS: lookups that matched a non-primary address variant
    // (recaptures avoided). Bumped in ggml_cuda_graph_select_variant().
    std::atomic<uint64_t> variant_hit{0};
    std::atomic<uint64_t> live_graphs{0};
    // 2026-09-11: deferred-destroy retired-graph list (common.cuh
    // ggml_cuda_graph_retire()/drain_retired()) -- see hipgraph-ttl-race.patch.
    // retired = current size of the per-device retired list (gauge);
    // retired_freed = cumulative graphs actually destroyed via that list;
    // retired_synced = of those, how many needed the bounded-list fallback sync.
    std::atomic<uint64_t> retired{0};
    std::atomic<uint64_t> retired_freed{0};
    std::atomic<uint64_t> retired_synced{0};
    // vram-budget: sum of measured hipGraphInstantiate deltas (ggml_cuda_graph::
    // exec_bytes) for execs currently alive on this device -- added at
    // instantiate, subtracted when the exec is actually destroyed (either the
    // HIP recapture destroy site below or ~ggml_cuda_graph()). budget_evicted
    // counts LRU evictions triggered specifically because exec_bytes_live
    // exceeded GGML_CUDA_GRAPH_VRAM_BUDGET_MB, as opposed to the cap/TTL
    // evictions already tracked above.
    std::atomic<size_t>   exec_bytes_live{0};
    std::atomic<uint64_t> budget_evicted{0};
    // WP_SKIP_REPLAY_DRAIN: forced pre-WAIT_ADD drains skipped (split will replay) vs taken (kept).
    std::atomic<uint64_t> drain_skipped{0};
    std::atomic<uint64_t> drain_taken{0};
    // WP_HIP_GRAPH_EAGER_FIRST_ALL: first visits of a new graph key run eagerly (no capture).
    std::atomic<uint64_t> eager_first{0};
};

static ggml_cuda_wp_graph_counters ggml_cuda_wp_graph_counts[GGML_CUDA_MAX_DEVICES];

#ifdef USE_CUDA_GRAPH
// vram-budget: accessors declared in common.cuh so ggml_cuda_graph's
// destructor and ggml_backend_cuda_context::cuda_graph()/ggml_cuda_graph_retire()
// (both header-only, included before this struct exists) can reach the
// per-device counters above without common.cuh needing to know about
// ggml_cuda_wp_graph_counters itself.
void ggml_cuda_graph_wp_live_inc(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_wp_graph_counts[device].live_graphs.fetch_add(1, std::memory_order_relaxed);
}

void ggml_cuda_graph_wp_live_dec(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_wp_graph_counts[device].live_graphs.fetch_sub(1, std::memory_order_relaxed);
}

void ggml_cuda_graph_wp_exec_bytes_sub(int device, size_t bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || bytes == 0) {
        return;
    }
    ggml_cuda_wp_graph_counts[device].exec_bytes_live.fetch_sub(bytes, std::memory_order_relaxed);
}
#endif // USE_CUDA_GRAPH
// WP_HIP_GRAPH_EAGER_FIRST_ALL=1 (default off): the first visit of EVERY new graph key runs eagerly
// (use_cuda_graph=false, the same per-node path as GGML_CUDA_DISABLE_GRAPHS=1); the next visit of that
// key captures. Independent of op types, unlike WP_HIP_GRAPH_RADIANCE_EAGER_FIRST.
static bool ggml_cuda_wp_eager_first_all_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_EAGER_FIRST_ALL");
        const bool v = e != nullptr && e[0] == '1';
        if (v) {
            fprintf(stderr, "wp hip-graphs: WP_HIP_GRAPH_EAGER_FIRST_ALL=1: first visit of each new graph key runs eager, captures on the next visit\n");
        }
        return v;
    }();
    return on;
}

static std::once_flag ggml_cuda_wp_graph_atexit_once;

static void ggml_cuda_wp_graph_print_counts() {
    uint64_t captures = 0, replays = 0, fallbacks = 0;
    uint64_t newkey = 0, lru = 0, ttl = 0, live = 0, recap = 0;
    uint64_t retired = 0, retired_freed = 0, retired_synced = 0;
    uint64_t budget_evicted = 0;
    uint64_t recap_total = 0, recap_flip = 0, recap_topo = 0, recap_addr = 0;
    uint64_t variant_hit = 0;
    uint64_t drain_skipped = 0, drain_taken = 0;
    uint64_t eager_first = 0;
    size_t   exec_bytes_live_total = 0;
    // vram-budget: per-device exec_mb, appended to the line below so a
    // per-device VRAM skew (e.g. two contexts sharing one device) is visible
    // without cross-referencing the "wp vram:" line.
    char exec_mb_per_dev[256];
    size_t exec_mb_per_dev_len = 0;
    exec_mb_per_dev[0] = '\0';
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        captures += ggml_cuda_wp_graph_counts[i].captures.load(std::memory_order_relaxed);
        replays += ggml_cuda_wp_graph_counts[i].replays.load(std::memory_order_relaxed);
        fallbacks += ggml_cuda_wp_graph_counts[i].fallbacks.load(std::memory_order_relaxed);
        newkey += ggml_cuda_wp_graph_counts[i].cap_newkey.load(std::memory_order_relaxed);
        lru += ggml_cuda_wp_graph_counts[i].cap_lru.load(std::memory_order_relaxed);
        ttl += ggml_cuda_wp_graph_counts[i].cap_ttl.load(std::memory_order_relaxed);
        recap += ggml_cuda_wp_graph_counts[i].cap_recapture.load(std::memory_order_relaxed);
        live += ggml_cuda_wp_graph_counts[i].live_graphs.load(std::memory_order_relaxed);
        retired += ggml_cuda_wp_graph_counts[i].retired.load(std::memory_order_relaxed);
        retired_freed += ggml_cuda_wp_graph_counts[i].retired_freed.load(std::memory_order_relaxed);
        retired_synced += ggml_cuda_wp_graph_counts[i].retired_synced.load(std::memory_order_relaxed);
        budget_evicted += ggml_cuda_wp_graph_counts[i].budget_evicted.load(std::memory_order_relaxed);
        recap_total += ggml_cuda_wp_graph_counts[i].recap_total.load(std::memory_order_relaxed);
        recap_flip += ggml_cuda_wp_graph_counts[i].recap_flip.load(std::memory_order_relaxed);
        recap_topo += ggml_cuda_wp_graph_counts[i].recap_topo.load(std::memory_order_relaxed);
        recap_addr += ggml_cuda_wp_graph_counts[i].recap_addr.load(std::memory_order_relaxed);
        variant_hit += ggml_cuda_wp_graph_counts[i].variant_hit.load(std::memory_order_relaxed);
        drain_skipped += ggml_cuda_wp_graph_counts[i].drain_skipped.load(std::memory_order_relaxed);
        drain_taken += ggml_cuda_wp_graph_counts[i].drain_taken.load(std::memory_order_relaxed);
        eager_first += ggml_cuda_wp_graph_counts[i].eager_first.load(std::memory_order_relaxed);
        const size_t dev_exec_bytes = ggml_cuda_wp_graph_counts[i].exec_bytes_live.load(std::memory_order_relaxed);
        exec_bytes_live_total += dev_exec_bytes;
        if (dev_exec_bytes != 0 && exec_mb_per_dev_len < sizeof(exec_mb_per_dev) - 32) {
            const int n = snprintf(exec_mb_per_dev + exec_mb_per_dev_len, sizeof(exec_mb_per_dev) - exec_mb_per_dev_len,
                                    " dev%d=%.1f", i, dev_exec_bytes / 1048576.0);
            if (n > 0) {
                exec_mb_per_dev_len += (size_t) n;
            }
        }
    }
    static std::atomic<uint64_t> last_captures{0};
    static std::atomic<uint64_t> last_replays{0};
    static std::atomic<uint64_t> last_fallbacks{0};
    const uint64_t interval_captures = captures - last_captures.exchange(captures, std::memory_order_relaxed);
    const uint64_t interval_replays  = replays  - last_replays.exchange(replays, std::memory_order_relaxed);
    const uint64_t interval_fallbacks = fallbacks - last_fallbacks.exchange(fallbacks, std::memory_order_relaxed);
    // WP_HIP_GRAPHS_LOG=1 to print; counters above are still maintained either way.
    if (!ggml_cuda_wp_hip_graphs_log_enabled() && !ggml_cuda_wp_eager_first_all_enabled()) {
        return;
    }
    fprintf(stderr, "wp hip-graphs: hits=%llu captures=%llu fallbacks=%llu "
            "interval(hits=%llu captures=%llu fallbacks=%llu) "
            "(newkey=%llu lru_evicted=%llu ttl_evicted=%llu recapture=%llu live=%llu "
            "retired=%llu retired_freed=%llu retired_synced=%llu budget_evicted=%llu "
            "recap_total=%llu recap_flip=%llu recap_topo=%llu recap_addr=%llu "
            "variant_hit=%llu drain_skipped=%llu drain_taken=%llu eager_first=%llu "
            "exec_mb=%.1f exec_mb_per_dev=[%s])\n",
            (unsigned long long) replays, (unsigned long long) captures,
            (unsigned long long) fallbacks,
            (unsigned long long) interval_replays, (unsigned long long) interval_captures,
            (unsigned long long) interval_fallbacks,
            (unsigned long long) newkey,
            (unsigned long long) lru, (unsigned long long) ttl,
            (unsigned long long) recap, (unsigned long long) live,
            (unsigned long long) retired, (unsigned long long) retired_freed,
            (unsigned long long) retired_synced, (unsigned long long) budget_evicted,
            (unsigned long long) recap_total, (unsigned long long) recap_flip,
            (unsigned long long) recap_topo, (unsigned long long) recap_addr,
            (unsigned long long) variant_hit,
            (unsigned long long) drain_skipped, (unsigned long long) drain_taken,
            (unsigned long long) eager_first,
            exec_bytes_live_total / 1048576.0, exec_mb_per_dev);
    // MAD-LAB 2026-09-13: VRAM trace in the same periodic line -- free/total per
    // device from the driver (includes every other process on the card), so the
    // server log shows when device memory moves and next to which graph stats.
    {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess) {
            int cur = 0;
            (void)cudaGetDevice(&cur);
            std::string line = "wp vram:";
            for (int d = 0; d < ndev && d < GGML_CUDA_MAX_DEVICES; ++d) {
                size_t free_b = 0, total_b = 0;
                if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    char buf[96];
                    snprintf(buf, sizeof(buf), " dev%d free=%.0fMiB used=%.0fMiB", d,
                             free_b / 1048576.0, (total_b - free_b) / 1048576.0);
                    line += buf;
                }
            }
            (void)cudaSetDevice(cur);
            (void)cudaGetLastError();
            fprintf(stderr, "%s\n", line.c_str());
        }
    }
}

bool ggml_backend_cuda_wp_graph_counts(
        ggml_backend_t backend,
        uint64_t * captures, uint64_t * replays, uint64_t * fallbacks,
        uint64_t * cap_newkey, uint64_t * cap_lru) {
    if (!ggml_backend_is_cuda(backend) || backend->context == nullptr) {
        return false;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (ctx->device < 0 || ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const ggml_cuda_wp_graph_counters & c = ggml_cuda_wp_graph_counts[ctx->device];
    if (captures) {
        *captures = c.captures.load(std::memory_order_relaxed);
    }
    if (replays) {
        *replays = c.replays.load(std::memory_order_relaxed);
    }
    if (fallbacks) {
        *fallbacks = c.fallbacks.load(std::memory_order_relaxed);
    }
    if (cap_newkey) {
        *cap_newkey = c.cap_newkey.load(std::memory_order_relaxed);
    }
    if (cap_lru) {
        *cap_lru = c.cap_lru.load(std::memory_order_relaxed);
    }
    return true;
}

void ggml_backend_cuda_ar_dump_state(const char * reason) {
    ggml_cuda_ar_dump_state(reason);
}

static void ggml_cuda_wp_graph_count_init() {
    std::call_once(ggml_cuda_wp_graph_atexit_once, []() { atexit(ggml_cuda_wp_graph_print_counts); });
}

// Periodic dump, because the atexit() above is NOT reachable in this harness:
// the router SIGKILLs its model children, so atexit handlers never run and these
// counters were silently unobservable for the whole life of the process. (Logged
// in the KG after it ate a hip-graphs engagement measurement once already --
// exit-time prints are incompatible with a SIGKILL teardown.)
//
// Fires every WP_HIP_GRAPHS_LOG_EVERY graph_compute calls (default 256, 0 = off)
// so "are graphs actually replaying, or capturing/falling back every token" is
// answerable from a live process.
static void ggml_cuda_wp_graph_count_tick() {
    static const uint64_t every = [] {
        const char * e = std::getenv("WP_HIP_GRAPHS_LOG_EVERY");
        if (e == nullptr) {
            return (uint64_t) 256;
        }
        const long v = std::atol(e);
        return v >= 0 ? (uint64_t) v : (uint64_t) 256;
    }();
    if (every == 0) {
        return;
    }
    static std::atomic<uint64_t> calls{0};
    if ((calls.fetch_add(1, std::memory_order_relaxed) + 1) % every == 0) {
        ggml_cuda_wp_graph_print_counts();
    }
}

// WP_HIP_GRAPH_EXCLUDE_OPS=OP1,OP2|name=substr : bisect knob (separators: ',' ':' '|'). A fragment holding
// any matching node is treated as graph-incompatible, i.e. runs eagerly while all
// other fragments keep using graphs. Entries match ggml_op_name(op), and for
// UNARY/GLU/custom ops also ggml_op_desc(node); "name:X" matches nodes whose
// name contains X (prefix is "name=", since ":" is a list separator). Unset = no effect.
static const std::vector<std::string> & ggml_cuda_wp_graph_exclude_list() {
    static const std::vector<std::string> list = [] {
        std::vector<std::string> v;
        const char * e = std::getenv("WP_HIP_GRAPH_EXCLUDE_OPS");
        if (e == nullptr) { return v; }
        std::string cur;
        for (const char * c = e;; ++c) {
            if (*c == ',' || *c == ':' || *c == '|' || *c == '\0') {
                while (!cur.empty() && isspace((unsigned char) cur.back())) { cur.pop_back(); }
                if (!cur.empty()) { v.push_back(cur); }
                cur.clear();
                if (*c == '\0') { break; }
            } else if (!cur.empty() || !isspace((unsigned char) *c)) {
                cur += *c;
            }
        }
        return v;
    }();
    return list;
}

// Returns the matching list entry's label (op name) or nullptr.
static bool ggml_cuda_wp_graph_exclude_match(const ggml_tensor * node, std::string * label) {
    const std::vector<std::string> & list = ggml_cuda_wp_graph_exclude_list();
    for (const std::string & ent : list) {
        bool hit = false;
        if (ent.compare(0, 5, "name=") == 0) {
            hit = ent.size() > 5 && strstr(node->name, ent.c_str() + 5) != nullptr;
        } else if (ent == ggml_op_name(node->op)) {
            hit = true;
        } else if (node->op == GGML_OP_UNARY || node->op == GGML_OP_GLU || node->op >= GGML_OP_CUSTOM) {
            hit = ent == ggml_op_desc(node);
        }
        if (hit) {
            if (label) { *label = ent; }
            return true;
        }
    }
    return false;
}

static void ggml_cuda_wp_graph_exclude_log(const std::string & label) {
    if (!ggml_cuda_wp_hip_graphs_log_enabled()) {
        return;
    }
    static std::mutex m;
    static std::set<std::string> seen;
    {
        std::lock_guard<std::mutex> lock(m);
        if (!seen.insert(label).second) { return; }
    }
    fprintf(stderr, "wp hip-graphs exclude: op=%s forced eager\n", label.c_str());
}

static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

// 2026-09-07: `blocker`/`why` (both optional) report WHICH node vetoed capture.
// Without them the wp hip-graphs counter could say "64 fallbacks, 0 captures"
// forever with no way to attribute it: a graph that fails this test never
// reaches ggml_cuda_graph_update_required(), so the churn diagnostic -- the
// only other per-graph log -- can never see it.
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph,
        const ggml_tensor ** blocker = nullptr, const char ** why = nullptr) {

    bool use_cuda_graph = true;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (!ggml_cuda_wp_graph_exclude_list().empty()) {
            std::string label;
            if (ggml_cuda_wp_graph_exclude_match(node, &label)) {
                ggml_cuda_wp_graph_exclude_log(label);
                if (blocker) { *blocker = node; }
                if (why)     { *why = "WP_HIP_GRAPH_EXCLUDE_OPS match"; }
                return false;
            }
        }

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // (TQ weight types included -- see the helper)
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (blocker) { *blocker = node; }
                if (why)     { *why = "MUL_MAT_ID needs a stream sync"; }
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
            // expert_ptrs live on the node. Replay skips the host dispatcher, so
            // take() never runs and the fail-safe (n_as set, TLS miss -> op_params)
            // never sees the node. Keep these graphs eager.
            if (ggml_mul_mat_id_get_expert_ptrs_n_as(node) > 0) {
                use_cuda_graph = false;
                if (blocker) { *blocker = node; }
                if (why)     { *why = "MUL_MAT_ID carries host expert_ptrs"; }
            }
        }
        // MAD-244: ml8 MoE dispatch downloads ids host-side to bin by expert
        // (see ggml_cuda_op_ml8_mul_mat_id in ml8.cu) — incompatible with
        // graph capture, which forbids hipStreamSynchronize. Always disable
        // capture when an ml8 MoE op is present.
        // hc-fuse: the adapter runs without host syncs once its radiance weight is converted. An
        // unconverted weight converts on the next eager call, so the graph stays eager until then.
        if (node->op == GGML_OP_FP8_MUL_MAT && !ggml_cuda_ml8_fp8_radiance_capture_ok(node)) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "FP8_MUL_MAT weight not yet radiance-converted (eager first)"; }
        }
        if ((node->op == GGML_OP_HC_READ_DOWN || node->op == GGML_OP_HC_READ_MIX) &&
            !ggml_cuda_hc_read_capture_ok(node)) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "HC read weight not yet radiance-converted (eager first)"; }
        }
        // WP_WORKER_FUSED_DECODE: the node reads a per-request side-channel sink (op_params[13] == 1) whose device
        // pointers are baked into kernel arguments; a replayed graph would reuse stale ones. Keep it eager.
        if (node->op == GGML_OP_ML8_MOE_FFN && node->op_params[13] != 0) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "ML8_MOE_FFN fused-decode sink (eager-only)"; }
        }
        // WP_LOCAL_PHASED: the phased node reads its per-execution state on the device (bound host-coherent words), so it
        // is capturable. WP_LOCAL_PHASED_EAGER=1 (debug) keeps its split eager, as the first version did.
        static const bool wp_phased_eager = [] {
            const char * e = getenv("WP_LOCAL_PHASED_EAGER");
            return e != nullptr && e[0] == '1';
        }();
        if (wp_phased_eager && node->op == GGML_OP_ML8_MOE_FFN && node->op_params[14] != 0) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "ML8_MOE_FFN phased local node (WP_LOCAL_PHASED_EAGER)"; }
        }
        if (node->op == GGML_OP_ML8_MUL_MAT_ID) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "ml8 MoE host-side routing"; }
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to ml8 MoE host-side routing\n", __func__);
#endif
        }

        // TP allreduce copy-engine path (payload >= GGML_TP_DMA_MIN_BYTES) is eager-only: keep the graph eager.
        if (node->op == GGML_OP_TP_ALLREDUCE && ggml_cuda_tp_allreduce_is_eager_only(node)) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "TP_ALLREDUCE copy-engine path is eager-only"; }
        }

        // WP_FLAG_GATE bakes its epoch into op_params and spins on device flags the copy stream writes;
        // a replayed graph would wait for the wrong epoch. Keep graphs holding it eager.
        // WP_FLAG_GATE_GRAPHS=1 (default off, read once): the device poll modes (sleep/spin) are replay-safe -- k_wp_flag_gate
        // reads expect = *gen_done + 1 at run time and its only arguments are persistent pointers (flag, gen_done, fail) and
        // the timeout; SIGNAL is pointer-only too. So they may be captured. host mode (heap state freed by the callback) and
        // semaphore mode (expect baked at enqueue) stay eager. Without this the whole async-decode step (one split of
        // thousands of nodes) is launched eagerly every step and the spine becomes host-launch bound.
        static const bool wp_gate_graphs = [] {
            const char * e = std::getenv("WP_FLAG_GATE_GRAPHS");
            return e != nullptr && e[0] == '1';
        }();
        bool wp_gate_capturable = false;
#if defined(GGML_USE_HIP)
        {
            const ggml_cuda_flag_gate_mode gm = ggml_cuda_flag_gate_mode_get();
            wp_gate_capturable = wp_gate_graphs &&
                (gm == GGML_CUDA_FLAG_GATE_SLEEP || gm == GGML_CUDA_FLAG_GATE_SPIN || gm == GGML_CUDA_FLAG_GATE_CP);
        }
#endif
        (void) wp_gate_graphs;
        if (node->op == GGML_OP_WP_FLAG_GATE && !wp_gate_capturable) {
            use_cuda_graph = false;
            if (blocker) { *blocker = node; }
            if (why)     { *why = "WP_FLAG_GATE epoch is baked at build time (eager-only)"; }
        }

        // MAD-288 (2026-09-13): capture is disabled for any graph holding a
        // GGML_OP_PAGED_ATTN_MT node. Original reason: the op's workspace came
        // from ctx.pool() per call, so a replayed graph could alias recycled
        // pool memory. That half is fixed (mt_pagedattn_aiter.cu,
        // mt_aiter_persist_get, 2026-09-16: persistent scratch that never
        // moves). The exclusion STAYS ON because with capture enabled the
        // production TP alias wedges deterministically at 16k prefill
        // (2026-09-16 chains 22/24/25/26: both GPUs 99-100% busy, duplex AR
        // ops never complete, spin trap not fired) -- the AITER launch still
        // bakes grid dims / kernel-handle selection derived from tensor DATA
        // (context lens) into the captured node, invisible to the topology
        // compare. Cost of the exclusion, measured: -12% prefill, -20% decode
        // on qwen38-27b-q8-tp. WP_HIP_GRAPHS_PAGED_ATTN=1 re-enables capture
        // for A/B only.
        if (node->op == GGML_OP_PAGED_ATTN_MT) {
            static const bool allow_paged_attn_mt_graphs = [] {
                const char * e = std::getenv("WP_HIP_GRAPHS_PAGED_ATTN");
                return e != nullptr && e[0] == '1';
            }();
            if (!allow_paged_attn_mt_graphs) {
                use_cuda_graph = false;
                if (blocker) { *blocker = node; }
                if (why)     { *why = "PAGED_ATTN_MT: launch geometry not replay-safe (MAD-288)"; }
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// Declared weak in src/llama-context.cpp, which calls it with ubatch.n_tokens
// before every graph compute. The llama side landed in c4b0762e8 without this
// definition, so the call was a no-op and the shape rules kept misreading DS4.1
// decode fragments as prefill. Read by ggml_cuda_graph_prefill_shaped_node().
// WP_HIP_GRAPHS_WIDTH_HINT=1 opts in (default off). On DS4.1 it makes every
// decode attention segment capturable, ~5200 graphs across verify widths: under
// the default 512 MB / 2 MB-floor budget that churned (budget_evicted ~6000,
// ~+60 ms per verify step), and with the budget lifted it replayed fine but did
// not move spine time (host syncs/copies dominate, not kernel launches).
extern "C" void ggml_cuda_wp_set_ubatch_width_hint(int32_t n_tokens) {
    static const bool enabled = [] {
        const char * e = std::getenv("WP_HIP_GRAPHS_WIDTH_HINT");
        return e != nullptr && e[0] == '1';
    }();
    if (enabled) {
        g_ggml_cuda_wp_ubatch_width_hint.store(n_tokens, std::memory_order_relaxed);
    }
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    if (cgraph->n_nodes == 0) {
        return cgraph;
    }
    if (!ggml_cuda_wp_hip_graphs_enabled()) {
        // Upstream default: key on the first node's address.
        return cgraph->nodes[0];
    }
    // WP_HIP_GRAPHS: the backend scheduler splits the decode forward on every
    // in-graph CPU dispatch op, then throws the split cgraph away. Keying on
    // nodes[0] (a fresh pointer) makes the capture cache a 100% miss.
    //
    // Key on the structural fingerprint; the post-lookup property check compares resolved device addresses before replay.
    // Including pointers here turns moving activation or KV views into new entries, so the recurring split is never found.
    //
    // WP_HIP_GRAPH_KEY_ADDRS=1 restores address-keyed entries for a diagnostic
    // run. Persistent worker graphs keep their existing address-keyed behavior.
    static const bool key_addrs = [] {
        if (ggml_cuda_wp_persistent_graphs_enabled()) {
            return true;
        }
        const char * e = std::getenv("WP_HIP_GRAPH_KEY_ADDRS");
        return e != nullptr && e[0] == '1';
    }();

    // WP_HIP_GRAPH_KEYDIFF=1 (diagnostic): for graphs of >= 1000 nodes, print the first nodes whose
    // key contribution differs from the previous graph with the same node count -- what makes a
    // recurring step land on a new key every time.
    static const bool keydiff = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_KEYDIFF");
        return e != nullptr && e[0] == '1';
    }();
    // The scheduler gives every split graph a fresh uid when it (re)builds it, and a reused graph keeps its
    // uid -- the same invariant ggml_cuda_graph_update_required's uid shortcut relies on. A uid seen before
    // for this cgraph object therefore has the key computed then. WP_HIP_GRAPH_KEY_UID_CACHE=0 disables.
    static const bool uid_cache = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_KEY_UID_CACHE");
        return e == nullptr || e[0] != '0';
    }();
    thread_local std::unordered_map<const ggml_cgraph *, std::pair<uint64_t, uint64_t>> key_by_graph;
    if (uid_cache && !keydiff && cgraph->uid != 0) {
        const auto it = key_by_graph.find(cgraph);
        if (it != key_by_graph.end() && it->second.first == cgraph->uid) {
            return (const void *) (uintptr_t) it->second.second;
        }
    }

    std::vector<uint64_t> node_h;
    if (keydiff && cgraph->n_nodes >= 1000) {
        node_h.reserve(cgraph->n_nodes);
    }

    uint64_t h = 1469598103934665603ULL;
    h = ggml_cuda_graph_fnv1a_mix(h, (uint64_t) (unsigned) cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (keydiff && cgraph->n_nodes >= 1000) {
            uint64_t nh = ggml_cuda_graph_mix_tensor_topo(1469598103934665603ULL, cgraph->nodes[i]);
            nh = ggml_cuda_graph_mix_rcache_offset(nh, cgraph->nodes[i]);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    nh = ggml_cuda_graph_mix_tensor_topo(nh, cgraph->nodes[i]->src[j]);
                    nh = ggml_cuda_graph_mix_rcache_offset(nh, cgraph->nodes[i]->src[j]);
                }
            }
            node_h.push_back(nh);
        }
        h = ggml_cuda_graph_mix_tensor_topo(h, cgraph->nodes[i]);
        h = ggml_cuda_graph_mix_rcache_offset(h, cgraph->nodes[i]);
        if (key_addrs) {
            h = ggml_cuda_graph_mix_tensor_addrs(h, cgraph->nodes[i]);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                h = ggml_cuda_graph_mix_tensor_topo(h, cgraph->nodes[i]->src[j]);
                h = ggml_cuda_graph_mix_rcache_offset(h, cgraph->nodes[i]->src[j]);
                if (key_addrs) {
                    h = ggml_cuda_graph_mix_tensor_addrs(h, cgraph->nodes[i]->src[j]);
                }
            } else {
                h = ggml_cuda_graph_fnv1a_mix(h, 0);
            }
        }
    }
    if (!node_h.empty()) {
        static std::mutex m;
        static std::map<int, std::vector<uint64_t>> prev;
        static std::map<int, uint64_t> prev_key;
        static int n_logged = 0;
        std::lock_guard<std::mutex> lock(m);
        auto & pv = prev[cgraph->n_nodes];
        if (!pv.empty() && prev_key[cgraph->n_nodes] != h && n_logged < 60) {
            int shown = 0;
            for (int i = 0; i < cgraph->n_nodes && shown < 3; ++i) {
                if (pv[i] == node_h[i]) {
                    continue;
                }
                const ggml_tensor * n = cgraph->nodes[i];
                fprintf(stderr, "wp keydiff n=%d node[%d] op=%s name='%s' ne=[%lld,%lld,%lld,%lld] op_params=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                        cgraph->n_nodes, i, ggml_op_name(n->op), n->name,
                        (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                        n->op_params[0], n->op_params[1], n->op_params[2], n->op_params[3],
                        n->op_params[4], n->op_params[5], n->op_params[6], n->op_params[7]);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    const ggml_tensor * sj = n->src[j];
                    if (sj) {
                        fprintf(stderr, "    src%d op=%s name='%s' ne=[%lld,%lld,%lld,%lld] nb1=%zu\n", j, ggml_op_name(sj->op), sj->name,
                                (long long) sj->ne[0], (long long) sj->ne[1], (long long) sj->ne[2], (long long) sj->ne[3], sj->nb[1]);
                    }
                }
                shown++;
            }
            n_logged++;
        }
        pv = std::move(node_h);
        prev_key[cgraph->n_nodes] = h;
    }
    if (uid_cache && cgraph->uid != 0) {
        if (key_by_graph.size() > 256) {
            key_by_graph.clear();
        }
        key_by_graph[cgraph] = { cgraph->uid, h };
    }
    return (const void *) (uintptr_t) h;
}

static bool ggml_cuda_graph_node_topo_equal(
        const ggml_cuda_graph::node_properties & a,
        const ggml_cuda_graph::node_properties & b) {
    if (!ggml_cuda_graph_tensor_topo_equal(a.node, b.node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (memcmp(a.node_src_ne[j], b.node_src_ne[j], sizeof(a.node_src_ne[j])) != 0) {
            return false;
        }
        if (memcmp(a.node_src_nb[j], b.node_src_nb[j], sizeof(a.node_src_nb[j])) != 0) {
            return false;
        }
    }
    return true;
}

static bool ggml_cuda_graph_node_addrs_equal(
        const ggml_cuda_graph::node_properties & a,
        const ggml_cuda_graph::node_properties & b) {
    // View/noop nodes do not launch. Their dest pointer is only relevant as
    // a later kernel's src, which is compared via node_src_data_ptrs.
    if (!ggml_cuda_graph_tensor_is_view_or_noop(&a.node) &&
        a.node.data != b.node.data) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        if (a.node_src_data_ptrs[j] != b.node_src_data_ptrs[j]) {
            return false;
        }
    }
    return true;
}

// WP_HIP_GRAPH_FAST_PROPS=1 (default off) enables this allocation-free
// unchanged-node check.
//
// The stock loop builds a fully zeroed ggml_cuda_graph::node_properties on the
// stack for EVERY node (memset ~1 KiB), memcpy's the whole ggml_tensor plus up
// to GGML_MAX_SRC ne/nb pairs into it, then memcmp's the lot. That is ~2.5 KiB
// of memory traffic per node, on a graph that is re-walked for every split of
// every token, purely to answer "did anything change?" — which in warm steady
// state is always "no".
//
// This predicate answers the same question by reading the live tensors, and
// short-circuits on the first difference. It is deliberately conservative: it
// returns true only when the node is already stored AND matches on exactly the
// fields the stock path would have compared (topology, src ne/nb, and resolved
// device addresses). When it returns true the stock path would have set neither
// `res` nor cleared `only_src_data_ptrs_changed`; the only thing skipped is
// refreshing object pointers (src[], buffer, extra, view_src, and VIEW
// op_params) inside node_props, and nothing ever reads those back.
static bool ggml_cuda_graph_props_unchanged(
        const ggml_cuda_graph::node_properties & p, const ggml_tensor * n) {
    const bool stored = p.node.op != GGML_OP_NONE ||
                        p.node.ne[0] != 0 ||
                        p.node.data != nullptr;
    if (!stored) {
        return false;
    }
    if (!ggml_cuda_graph_tensor_topo_equal(p.node, *n)) {
        return false;
    }
    if (!ggml_cuda_graph_tensor_is_view_or_noop(&p.node) && p.node.data != n->data) {
        return false;
    }
    static const int64_t zero_ne[GGML_MAX_DIMS] = {};
    static const size_t  zero_nb[GGML_MAX_DIMS] = {};
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * s = n->src[j];
        if (p.node_src_data_ptrs[j] != (s ? s->data : nullptr)) {
            return false;
        }
        const void * ne = s ? (const void *) s->ne : (const void *) zero_ne;
        const void * nb = s ? (const void *) s->nb : (const void *) zero_nb;
        if (memcmp(p.node_src_ne[j], ne, sizeof(p.node_src_ne[j])) != 0 ||
            memcmp(p.node_src_nb[j], nb, sizeof(p.node_src_nb[j])) != 0) {
            return false;
        }
    }
    return true;
}

static bool ggml_cuda_graph_fast_props_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("WP_HIP_GRAPH_FAST_PROPS");
        return e != nullptr && e[0] == '1';
    }();
    return enabled;
}

// graph_key MUST be the key the caller already obtained for this exact cgraph.
// It used to be recomputed here, which meant the O(n_nodes * n_src) structural
// hash ran a second time per split per token for a provably identical result.
// WP_HIP_GRAPH_VARIANTS=N (default 4, 1 = one captured graph per key, the old
// behaviour): under WP_HIP_GRAPHS a structural key may hold up to N graphs that
// differ only in resolved device addresses. Spec decode ping-pongs buffers
// (result slots, fc_out / input_embed ping-pong) so one key flips between 2-4
// address sets; with a single slot each flip is a recapture. Variant v of a key
// is a separate cache entry at a derived key (v == 0 is the key itself), so cap,
// TTL, LRU, retire and budget eviction all apply per variant unchanged.
static int ggml_cuda_graph_variants() {
    static const int n = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_VARIANTS");
        const long v = e != nullptr ? std::strtol(e, nullptr, 10) : 4;
        return v > 0 ? (int) (v > 16 ? 16 : v) : 1;
    }();
    return n;
}

static const void * ggml_cuda_graph_variant_key(const void * base_key, int v) {
    if (v == 0) {
        return base_key;
    }
    // splitmix64 finalizer over (base, v): a deterministic slot id per variant.
    uint64_t h = (uint64_t) (uintptr_t) base_key + 0x9E3779B97F4A7C15ULL * (uint64_t) v;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (const void *) (uintptr_t) h;
}

// True when the stored node_props of g describe exactly the live addresses and
// topology of cgraph, i.e. ggml_cuda_graph_update_required() would return false.
static bool ggml_cuda_graph_props_match(const ggml_cuda_graph * g, const ggml_cgraph * cgraph) {
    if (g->node_props.size() != (size_t) cgraph->n_nodes) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!ggml_cuda_graph_props_unchanged(g->node_props[i], cgraph->nodes[i])) {
            return false;
        }
    }
    return true;
}

// Pick the variant of base_key to use for cgraph. Order: a variant whose
// captured props match (replay); else an unused slot (capture there); else the
// least recently used variant is retired and its slot recaptured.
static const void * ggml_cuda_graph_select_variant(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, const void * base_key) {
    const int n_var = ggml_cuda_graph_variants();
    if (n_var <= 1 || cgraph->n_nodes == 0) {
        return base_key;
    }
    // A variant last captured/updated from this very cgraph (same scheduler uid) is a replay without the
    // O(n_nodes) property comparison: the same uid invariant ggml_cuda_graph_update_required's uid shortcut
    // relies on. Checked for every variant before any full comparison, so a hit on variant 2 does not first
    // pay two full mismatching compares. WP_HIP_GRAPH_VARIANT_UID=0 disables.
    static const bool variant_uid = [] {
        const char * e  = std::getenv("WP_HIP_GRAPH_VARIANT_UID");
        const char * e2 = std::getenv("WP_HIP_GRAPH_NO_UID_SHORTCUT");
        return (e == nullptr || e[0] != '0') && !(e2 != nullptr && e2[0] == '1');
    }();
    if (variant_uid && cgraph->uid != 0) {
        for (int v = 0; v < n_var; ++v) {
            const void * vk = ggml_cuda_graph_variant_key(base_key, v);
            const auto it = cuda_ctx->cuda_graphs.find(vk);
            if (it != cuda_ctx->cuda_graphs.end() && it->second->uid == cgraph->uid &&
                    it->second->node_props.size() == (size_t) cgraph->n_nodes) {
                if (v > 0) {
                    ggml_cuda_wp_graph_count_init();
                    ggml_cuda_wp_graph_counts[cuda_ctx->device].variant_hit.fetch_add(1, std::memory_order_relaxed);
                }
                return vk;
            }
        }
    }
    const void * free_key = nullptr;
    const void * lru_key  = nullptr;
    int64_t      lru_time = 0;
    for (int v = 0; v < n_var; ++v) {
        const void * vk = ggml_cuda_graph_variant_key(base_key, v);
        const auto it = cuda_ctx->cuda_graphs.find(vk);
        if (it == cuda_ctx->cuda_graphs.end() || it->second->node_props.empty()) {
            if (free_key == nullptr) {
                free_key = vk;
            }
            continue;
        }
        if (ggml_cuda_graph_props_match(it->second.get(), cgraph)) {
            if (v > 0) {
                ggml_cuda_wp_graph_count_init();
                ggml_cuda_wp_graph_counts[cuda_ctx->device].variant_hit.fetch_add(1, std::memory_order_relaxed);
            }
            return vk;
        }
        if (lru_key == nullptr || it->second->last_used_time < lru_time) {
            lru_key  = vk;
            lru_time = it->second->last_used_time;
        }
    }
    if (free_key != nullptr) {
        return free_key;
    }
    // All N variants hold other addresses: retire the LRU one and recapture into its slot.
    const auto it = cuda_ctx->cuda_graphs.find(lru_key);
    std::unique_ptr<ggml_cuda_graph> victim = std::move(it->second);
    cuda_ctx->cuda_graphs.erase(it);
    cuda_ctx->ggml_cuda_graph_retire(std::move(victim));
    // Create the entry now so it can be labelled as an LRU capture (lru_evicted stats).
    cuda_ctx->cuda_graph(lru_key)->capture_reason = ggml_cuda_graph::CAPTURE_LRU;
    return lru_key;
}

static bool ggml_cuda_graph_update_required(
        ggml_backend_cuda_context * cuda_ctx,
        ggml_cgraph * cgraph,
        const void * graph_key,
        bool * src_data_ptrs_only) {
    bool res = false;
    bool only_src_data_ptrs_changed = true;
    if (src_data_ptrs_only != nullptr) {
        *src_data_ptrs_only = false;
    }

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    // WP_HIP_GRAPHS churn diagnostic.
    //
    // churn_log_budget (WP_HIP_GRAPHS_CHURN_BUDGET, default 400) now gates a
    // single compact line per REAL recapture only -- an entry that already
    // had node_props from a prior capture (not a first_snapshot) and for
    // which ggml_cuda_graph_update_required is about to return true because
    // of a topology or resolved-address change. Whether a given call is a
    // real recapture can only be known after the per-node comparison loop
    // below, so the budget is spent (fetch_sub) only after the loop, and
    // only on that classification -- first-snapshot captures (a brand new
    // key, or the SIZE-changed resize below) and no-change lookups never
    // touch the budget. That is the fix for the budget being exhausted by
    // startup captures before any steady-state churn could be logged.
    static std::atomic<int> churn_log_budget{[] {
        const char * e = std::getenv("WP_HIP_GRAPHS_CHURN_BUDGET");
        if (e == nullptr) { return 400; }
        const long v = std::strtol(e, nullptr, 10);
        return (v > 0 && v < 10000000) ? (int) v : 400;
    }()};
    // WP_HIP_GRAPHS_CHURN_VERBOSE=1 restores the old per-node dump (the first
    // few differing nodes, unthrottled by the budget). Off by default: the
    // one-line recap summary below is what the default run relies on.
    static const bool churn_verbose = [] {
        const char * e = std::getenv("WP_HIP_GRAPHS_CHURN_VERBOSE");
        return e != nullptr && e[0] == '1';
    }();
    const bool wp_hip_graphs = ggml_cuda_wp_hip_graphs_enabled();

    // WP_HIP_GRAPH_NO_UID_SHORTCUT=1: skip the uid early return so the full
    // comparison always runs. Under WP_HIP_GRAPHS_LOG, a case where the shortcut
    // WOULD have returned false but the comparison finds an update is required
    // is logged as "uid-shortcut MISMATCH" (the shortcut hiding a real change).
    static const bool no_uid_shortcut = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_NO_UID_SHORTCUT");
        return e != nullptr && e[0] == '1';
    }();
    const bool uid_shortcut_would_hit = cgraph->uid != 0 && cgraph->uid == graph->uid;
    int         uid_diff_idx    = -1;
    const char * uid_diff_reason = "n_nodes";
    if (uid_shortcut_would_hit && !no_uid_shortcut) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        }
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }
    const uint64_t uid_prev = graph->uid;

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        only_src_data_ptrs_changed = false;
        graph->node_props.resize(cgraph->n_nodes);
    }

    // Only safe to skip work when the verbose per-node dump is not
    // classifying this pass (it needs the full memcmp to tell
    // object_ptr_only from addr_ptr_only for every differing node).
    const bool fast_props = !churn_verbose && ggml_cuda_graph_fast_props_enabled();

    // Diagnostic-only accounting for a real recapture on this call (see the
    // "wp hip-graphs recap:" line below and the recap_* counters in
    // ggml_cuda_wp_graph_counters). Cheap: only touched for nodes that a) are
    // not skipped by fast_props (which only skips provably-unchanged nodes)
    // and b) already had stored props and topo/addr-changed. Gated on
    // wp_hip_graphs so a non-WP_HIP_GRAPHS run pays nothing extra.
    int        recap_addr_nodes   = 0;
    int        recap_src_nodes    = 0;
    bool       recap_any_topo     = false;
    bool       recap_any_addr     = false;
    int        recap_first_idx    = -1;
    ggml_op    recap_first_op     = GGML_OP_NONE;
    const void * recap_first_old_data = nullptr;
    const void * recap_first_new_data = nullptr;
    const void * recap_first_old_src0 = nullptr;
    const void * recap_first_new_src0 = nullptr;

    int churn_nodes_logged = 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (fast_props && ggml_cuda_graph_props_unchanged(graph->node_props[i], cgraph->nodes[i])) {
            continue;
        }
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        const bool stored = graph->node_props[i].node.op != GGML_OP_NONE ||
                            graph->node_props[i].node.ne[0] != 0 ||
                            graph->node_props[i].node.data != nullptr;
        if (memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            const bool topo_changed  = stored && !ggml_cuda_graph_node_topo_equal(graph->node_props[i], prop);
            const bool addrs_changed = stored && !ggml_cuda_graph_node_addrs_equal(graph->node_props[i], prop);
            if (topo_changed) {
                only_src_data_ptrs_changed = false;
            }
            // Real-recapture accounting: only nodes that already had stored
            // props AND changed topology or resolved addresses count -- a
            // first_snapshot node (stored == false) never contributes.
            if (wp_hip_graphs && stored && (topo_changed || addrs_changed)) {
                const bool node_addr_diff = graph->node_props[i].node.data != prop.node.data;
                bool node_src_diff = false;
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (graph->node_props[i].node_src_data_ptrs[j] != prop.node_src_data_ptrs[j]) {
                        node_src_diff = true;
                        break;
                    }
                }
                if (node_addr_diff) { ++recap_addr_nodes; }
                if (node_src_diff)  { ++recap_src_nodes; }
                if (topo_changed)   { recap_any_topo = true; }
                if (addrs_changed)  { recap_any_addr = true; }
                if (recap_first_idx < 0) {
                    recap_first_idx     = i;
                    recap_first_op      = cgraph->nodes[i]->op;
                    recap_first_old_data = graph->node_props[i].node.data;
                    recap_first_new_data = prop.node.data;
                    recap_first_old_src0 = graph->node_props[i].node_src_data_ptrs[0];
                    recap_first_new_src0 = prop.node_src_data_ptrs[0];
                }
            }
            // WP_HIP_GRAPHS_CHURN_VERBOSE=1: log the first few differing nodes.
            if (churn_verbose && churn_nodes_logged < 6) {
                ++churn_nodes_logged;
                const char * kind = !stored ? "first_snapshot" :
                                   (topo_changed ? "TOPOLOGY(ne/nb/op)" :
                                   (addrs_changed ? "addr_ptr_only" : "object_ptr_only"));
                fprintf(stderr, "wp hip-graphs churn: node[%d] op=%s name='%s' %s\n",
                        i, ggml_op_name(cgraph->nodes[i]->op), cgraph->nodes[i]->name, kind);
            }
            if (uid_shortcut_would_hit && uid_diff_idx < 0 && (!stored || topo_changed || addrs_changed)) {
                const ggml_cuda_graph::node_properties & o = graph->node_props[i];
                uid_diff_idx = i;
                if (!stored)                                            { uid_diff_reason = "first_snapshot"; }
                else if (o.node.op != prop.node.op)                     { uid_diff_reason = "op"; }
                else if (memcmp(o.node.ne, prop.node.ne, sizeof(prop.node.ne)) != 0) { uid_diff_reason = "ne"; }
                else if (memcmp(o.node.nb, prop.node.nb, sizeof(prop.node.nb)) != 0) { uid_diff_reason = "nb"; }
                else if (o.node.data != prop.node.data)                 { uid_diff_reason = "data ptr"; }
                else if (memcmp(o.node_src_data_ptrs, prop.node_src_data_ptrs, sizeof(prop.node_src_data_ptrs)) != 0) { uid_diff_reason = "src ptr"; }
                else if (memcmp(o.node_src_ne, prop.node_src_ne, sizeof(prop.node_src_ne)) != 0) { uid_diff_reason = "src ne"; }
                else if (memcmp(o.node_src_nb, prop.node_src_nb, sizeof(prop.node_src_nb)) != 0) { uid_diff_reason = "src nb"; }
                else                                                    { uid_diff_reason = "other"; }
            }
            graph->node_props[i] = prop;
            // Object-pointer churn (src[] / buffer / extra) is expected on
            // ephemeral split rebuilds and is not a capture miss. Only topology
            // or resolved device addresses require an update.
            if (!stored || topo_changed || addrs_changed) {
                res = true;
            }
        }
    }

    // This call was a real recapture iff some node already had stored props
    // and its topology or a resolved address changed (recap_first_idx set).
    if (wp_hip_graphs && recap_first_idx >= 0) {
        ggml_cuda_wp_graph_counters & dc = ggml_cuda_wp_graph_counts[cuda_ctx->device];
        dc.recap_total.fetch_add(1, std::memory_order_relaxed);
        // Pure topology vs addr-only classification (task 4): "pure topology"
        // is a topology change with no node-owned address movement at all;
        // "addr-only" is a resolved-address change with no topology change.
        // A recapture that is neither (both topo and addr moved) falls into
        // neither bucket -- recap_total - recap_topo - recap_addr recovers it.
        if (recap_addr_nodes == 0 && recap_any_topo) {
            dc.recap_topo.fetch_add(1, std::memory_order_relaxed);
        }
        if (recap_any_addr && !recap_any_topo) {
            dc.recap_addr.fetch_add(1, std::memory_order_relaxed);
        }

        // Always-on A/B/A flip detector (no budget cost): does the NEW data
        // pointer of the first differing node match what that same slot held
        // two recaptures ago at this key? See ggml_cuda_graph::
        // last_recap_data0 / recap_prev2_data0 (common.cuh).
        if (graph->recap_prev2_data0 != nullptr && recap_first_new_data == graph->recap_prev2_data0) {
            graph->recap_flips++;
            dc.recap_flip.fetch_add(1, std::memory_order_relaxed);
        }
        graph->recap_prev2_data0 = graph->last_recap_data0;
        graph->last_recap_data0  = recap_first_new_data;

        // Budget-gated one-line summary. Spent only here -- real recaptures --
        // never on first_snapshot captures or no-change lookups.
        // Refill: 20 recap lines per 5 s of wall clock, forever, so a long-lived
        // router child keeps sampling steady-state churn instead of going
        // silent after the first burst (and so journald's rate limit keeps
        // most of them).
        {
            static std::atomic<int64_t> recap_refill_us{0};
            const int64_t now_us = ggml_time_us();
            int64_t last = recap_refill_us.load(std::memory_order_relaxed);
            if (now_us - last > 5000000 && recap_refill_us.compare_exchange_strong(last, now_us, std::memory_order_relaxed)) {
                churn_log_budget.store(20, std::memory_order_relaxed);
            }
        }
        if (ggml_cuda_wp_hip_graphs_log_enabled() && churn_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
            const char * cause = (recap_any_topo && recap_any_addr) ? "both" :
                                 (recap_any_topo ? "topo" : "addr");
            fprintf(stderr,
                    "wp hip-graphs recap: key=%016llx n_nodes=%d cause=%s topo_changed=%d addr_nodes=%d src_nodes=%d "
                    "first=[%d] op=%s name='%s' data %p->%p src0 %p->%p\n",
                    (unsigned long long) (uintptr_t) graph_key, cgraph->n_nodes, cause,
                    (int) recap_any_topo, recap_addr_nodes, recap_src_nodes,
                    recap_first_idx, ggml_op_name(recap_first_op), cgraph->nodes[recap_first_idx]->name,
                    recap_first_old_data, recap_first_new_data,
                    recap_first_old_src0, recap_first_new_src0);
            fflush(stderr);
        }
    }

    if (uid_shortcut_would_hit && res && ggml_cuda_wp_hip_graphs_log_enabled()) {
        static std::atomic<uint64_t> uid_mismatch_count{0};
        const uint64_t n = uid_mismatch_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 20 || n % 1000 == 0) {
            const ggml_tensor * dn = uid_diff_idx >= 0 ? cgraph->nodes[uid_diff_idx] : nullptr;
            fprintf(stderr,
                    "wp hip-graphs uid-shortcut MISMATCH key=%016llx uid=%llu n_nodes=%d first_diff_node=%d "
                    "op=%s name=%s reason=%s (count=%llu)\n",
                    (unsigned long long) (uintptr_t) graph_key, (unsigned long long) uid_prev, cgraph->n_nodes,
                    uid_diff_idx, dn ? ggml_op_name(dn->op) : "-", dn ? dn->name : "-", uid_diff_reason,
                    (unsigned long long) n);
            fflush(stderr);
        }
    }

    if (src_data_ptrs_only != nullptr) {
        *src_data_ptrs_only = res && only_src_data_ptrs_changed;
    }
    return res;
}

#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
static std::vector<ggml_cuda_graph_cluster> ggml_cuda_graph_get_clusters(cudaGraph_t cuda_graph, int device) {
    std::vector<ggml_cuda_graph_cluster> clusters;
    static const bool runtime_affected = [] {
        int version = 0;
        CUDA_CHECK(cudaRuntimeGetVersion(&version));
        // TODO: upper bound once fixed in the CUDA runtime
        return version >= 11080;
    }();
    if (!runtime_affected || ggml_cuda_info().devices[device].cc < GGML_CUDA_CC_HOPPER) {
        return clusters;
    }
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes));
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    CUDA_CHECK(cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes));
    for (size_t i = 0; i < n_nodes; ++i) {
        cudaGraphNodeType type;
        CUDA_CHECK(cudaGraphNodeGetType(nodes[i], &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        cudaLaunchAttributeValue val = {};
        CUDA_CHECK(cudaGraphKernelNodeGetAttribute(nodes[i], cudaLaunchAttributeClusterDimension, &val));
        if (val.clusterDim.x * val.clusterDim.y * val.clusterDim.z > 1) {
            clusters.push_back({ i, val.clusterDim.x, val.clusterDim.y, val.clusterDim.z });
        }
    }
    return clusters;
}
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

static void ggml_cuda_graph_update_executable(ggml_cuda_graph_instance & instance, cudaGraph_t cuda_graph, int device) {
#if defined(GGML_USE_HIP)
    // HIP: never hipGraphExecUpdate. It SIGSEGV'd on this path (s0 2026-08-20, SEGV_MAPERR inside
    // hipGraphExecUpdate <- compute_batch), so re-instantiating is the whole update.
    GGML_UNUSED(device);
    if (instance.handle != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy(instance.handle));
        instance.handle = nullptr;
    }
    CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    return;
#endif // GGML_USE_HIP
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
    std::vector<ggml_cuda_graph_cluster> clusters = ggml_cuda_graph_get_clusters(cuda_graph, device);
    if (instance.clusters != clusters) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: cluster dims changed, re-instantiating CUDA graph\n", __func__);
        }
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
        instance.clusters = std::move(clusters);
        return;
    }
#else
    GGML_UNUSED(device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance.handle = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&instance.handle, cuda_graph, nullptr, nullptr, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// number of ggml nodes per CUDA graph chunk, 0 captures the whole ggml graph as one CUDA graph
static int ggml_cuda_graph_chunk_size() {
    static const int chunk_size = [] {
        const char * env = getenv("GGML_CUDA_GRAPH_CHUNK_SIZE");
#if defined(GGML_USE_HIP)
        // fork: HIP keeps one exec per cache entry (no chunking) by default, the graph cache (TTL/LRU, deferred
        // destroy, vram-budget accounting, no-ExecUpdate recapture) is built around that. Opt in with the env.
        return env != nullptr ? atoi(env) : 0;
#else
        return env != nullptr ? atoi(env) : 512;
#endif
    }();
    return chunk_size;
}

// end the capture of chunk `idx`, update or create its executable and launch it
static void ggml_cuda_graph_launch_chunk(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));

    if (idx < graph->instances.size()) {
        ggml_cuda_graph_update_executable(graph->instances[idx], cuda_graph, cuda_ctx->device);
    } else {
        GGML_ASSERT(idx == graph->instances.size());
        graph->instances.emplace_back();
        CUDA_CHECK(cudaGraphInstantiate(&graph->instances[idx].handle, cuda_graph, nullptr, nullptr, 0));
#ifdef USE_CUDA_GRAPH_CLUSTER_CHECK
        graph->instances[idx].clusters = ggml_cuda_graph_get_clusters(cuda_graph, cuda_ctx->device);
#endif // USE_CUDA_GRAPH_CLUSTER_CHECK
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));

    CUDA_CHECK(cudaGraphLaunch(graph->instances[idx], cuda_ctx->stream()));

    // fork: lets an evictor tell "safe to destroy now" from "a replay may still be running" (deferred graph destroy)
    if (graph->last_launch_event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&graph->last_launch_event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(graph->last_launch_event, cuda_ctx->stream()));
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox and (i)mrope modes (not vision)
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    // f16 cache (LLAMA_SSM_STATE_TYPE=f16): only the folded-replay AR kernel writes 16-bit state
    const bool f16_ok = dst->type == GGML_TYPE_F16 && K == 1 && gdn->src[3]->ne[0] == 1 &&
                        ggml_cuda_gdn_replay_foldable(gdn);
    if (dst->op != GGML_OP_VIEW || (dst->type != GGML_TYPE_F32 && !f16_ok) || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(dst->type) || dst->nb[1] != (size_t) ggml_row_size(dst->type, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / ggml_type_size(dst->type)) : 0;
    fused_state_cpy.type        = dst->type;
    fused_state_cpy.base        = nullptr;

    // LLAMA_GDN_REPLAY: the next real node may be the base cpy (group 1 <- the op's replayed input
    // state, a reshape of src[5]); the kernel writes it from registers after the replay.
    static const bool base_fuse = [] { const char * e = getenv("GGML_GDN_BASE_FUSE"); return e == nullptr || atoi(e) != 0; }();
    if (base_fuse && gdn->src[6] != nullptr && K == 1 && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16)) {
        const ggml_tensor * s_in = gdn->src[5];
        for (int j = node_idx + skip + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                break;
            }
            const ggml_tensor * bs = n->src[0];
            const ggml_tensor * bd = n->src[1];
            const bool src_ok = (bs == s_in || (bs->data != nullptr && bs->data == s_in->data)) &&
                                ggml_is_contiguous(bs) && ggml_is_contiguous(s_in) &&
                                (s_in->type == GGML_TYPE_F32 || s_in->type == dst->type) &&
                                ggml_nelements(bs) == D * n_seqs;
            const bool dst_ok = bd->op == GGML_OP_VIEW && bd->type == dst->type && bd->data != nullptr &&
                                bd->ne[0] == D && bd->ne[1] == n_seqs && bd->nb[0] == ggml_type_size(dst->type) &&
                                bd->nb[1] == (size_t) ggml_row_size(dst->type, D);
            if (src_ok && dst_ok) {
                fused_state_cpy.base = bd->data;
                skip = j - node_idx;
            }
            break;
        }
    }

    // ... and then the four log puts (k, v, g, beta of the last L tokens into the log rows): the kernel
    // writes them as it reads each token (the replay reads a gathered copy of the old log, src[6], so
    // nothing reads the rows it overwrites). GGML_GDN_LOG_FUSE=0 keeps the CPYs.
    static const bool log_fuse = [] { const char * e = getenv("GGML_GDN_LOG_FUSE"); return e == nullptr || atoi(e) != 0; }();
    if (log_fuse && fused_state_cpy.base != nullptr && ggml_cuda_gdn_replay_foldable(gdn)) {
        float * ptr[4] = {};
        int64_t nb2 = -1, nb3 = -1, L = -1;
        int     last = -1;
        int     n_found = 0;
        for (int j = node_idx + skip + 1; j < cgraph->n_nodes && n_found < 4; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                break;
            }
            const ggml_tensor * ls = n->src[0];
            const ggml_tensor * ld = n->src[1];
            const ggml_tensor * want = gdn->src[1 + n_found]; // k, v, g, beta
            // ls: [ne0, ne1, L, n_seqs] view of `want` starting at token n_tokens - L
            const int64_t Lc = ls->ne[2];
            const bool ok = ls->type == GGML_TYPE_F32 && ld->type == GGML_TYPE_F32 && ld->data != nullptr &&
                            Lc > 0 && Lc <= n_tokens && ls->ne[3] == n_seqs &&
                            ls->nb[0] == sizeof(float) && ls->nb[1] == want->nb[1] && ls->nb[2] == want->nb[2] &&
                            ls->nb[3] == want->nb[3] &&
                            ls->data == (const char *) want->data + (n_tokens - Lc) * want->nb[2] &&
                            ggml_are_same_shape(ls, ld) && ld->nb[0] == sizeof(float) &&
                            ld->nb[1] == (size_t) ld->ne[0] * sizeof(float) &&
                            (n_found == 0 ? (ls->ne[0] == S_v && ls->ne[1] <= H) :
                             n_found == 1 ? (ls->ne[0] == S_v && ls->ne[1] == H) : (ls->ne[0] == 1 && ls->ne[1] == H)) &&
                            (nb2 < 0 || ((int64_t) ld->nb[2] == nb2 && (int64_t) ld->nb[3] == nb3 && Lc == L));
            if (!ok) {
                break;
            }
            nb2 = (int64_t) ld->nb[2];
            nb3 = (int64_t) ld->nb[3];
            L   = Lc;
            ptr[n_found++] = (float *) ld->data;
            last = j;
        }
        if (n_found == 4) {
            fused_state_cpy.log_k   = ptr[0];
            fused_state_cpy.log_v   = ptr[1];
            fused_state_cpy.log_g   = ptr[2];
            fused_state_cpy.log_b   = ptr[3];
            fused_state_cpy.log_nb2 = nb2;
            fused_state_cpy.log_nb3 = nb3;
            fused_state_cpy.log_L   = (int) L;
            skip = last - node_idx;
        }
    }
    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    // every match below starts at cgraph->nodes[node_idx] with ops[0]; reject a mismatch up front
    if (node_idx >= cgraph->n_nodes || (ops.size() > 0 && cgraph->nodes[node_idx]->op != *ops.begin())) {
        return false;
    }

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (is_equal(mul_mat_id_bias_glu_ops, ops) &&
                (ggml_cuda_has_routed_expert_ptrs() ||
                 ggml_mul_mat_id_get_expert_ptrs_n_as(ffn_gate) > 0 ||
                 ggml_mul_mat_id_get_expert_ptrs_n_as(ffn_up) > 0)) {
            return false;
        }

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (is_equal(mul_mat_id_glu_ops, ops) &&
                (ggml_cuda_has_routed_expert_ptrs() ||
                 ggml_mul_mat_id_get_expert_ptrs_n_as(ffn_gate) > 0 ||
                 ggml_mul_mat_id_get_expert_ptrs_n_as(ffn_up) > 0)) {
            return false;
        }

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // RMS_NORM+MUL+FP8_QUANT_ROT cannot go through ggml_can_fuse: that helper
    // requires identical shapes, and per-row QUANT_ROT is [K+4] I8 vs MUL [K].
    std::initializer_list<enum ggml_op> rms_norm_mul_qrot_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_FP8_QUANT_ROT };
    if (is_equal(rms_norm_mul_qrot_ops, ops)) {
        if (node_idx + 3 > cgraph->n_nodes) {
            return false;
        }
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }
        const ggml_tensor * rms  = cgraph->nodes[node_idx];
        const ggml_tensor * mul  = cgraph->nodes[node_idx + 1];
        const ggml_tensor * qrot = cgraph->nodes[node_idx + 2];
        if (qrot->src[0] != mul) {
            return false;
        }
        if (mul->src[0] != rms && mul->src[1] != rms) {
            return false;
        }
        int out_nodes[] = { node_idx + 2 };
        return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // sigmoid(logits) -> scale_out as the hc_post weights, no leading SCALE (qwen4exp hc_combine);
    // logits may be a non-contiguous view, read with its own strides by dsv4_hc_post_sigmoid_f32
    std::initializer_list<enum ggml_op> hc_post_sigmoid_ops = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_sigmoid_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];
        const ggml_tensor * hc_post   = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2] with no comb, bias on the scale must be 0, all F32
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            hc_post->src[3] == nullptr &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == GGML_TYPE_F32 && sigmoid->type == GGML_TYPE_F32 &&
            scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid->src[0], scale_out) &&
            scale_out->ne[0] == hc_post->src[1]->ne[1] && scale_out->ne[1] == hc_post->src[0]->ne[1] &&
            scale_out->ne[2] == 1 && scale_out->ne[3] == 1) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    // scale + unary [+ scale], generalization of the softcap pattern above to other unary ops.
    // The fused kernel carries the scale bias through, so no bias check is needed here.
    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY
     && (ops.size() == 2 || ops.begin()[2] == GGML_OP_SCALE) && unary_ops.size() == 1) {
        const enum ggml_unary_op uop = unary_ops.begin()[0];

        if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_TANH) {
            return false;
        }

        const ggml_tensor * scale  = cgraph->nodes[node_idx];
        const ggml_tensor * unary  = cgraph->nodes[node_idx+1];
        const ggml_tensor * scale2 = ops.size() == 3 ? cgraph->nodes[node_idx+2] : nullptr;
        const ggml_tensor * dst    = scale2 ? scale2 : unary;

        if (ggml_get_unary_op(unary) != uop) {
            return false;
        }

        // the fused kernel is f32-only and indexes both ends linearly
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
            unary->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
            return false;
        }

        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(dst)) {
            return false;
        }

        return true;
    }

    return false;
}

// WP_FUSE_BCAST_MUL_ADD: 0 = off, 1 = {REPEAT,MUL,ADD} only, 2 = also {MUL,ADD}. Default 2.
static int ggml_cuda_bcast_mul_add_level() {
    static const int level = []() {
        const char * e = getenv("WP_FUSE_BCAST_MUL_ADD");
        return e == nullptr ? 2 : std::atoi(e);
    }();
    return level;
}

// Fuse {REPEAT(_4D), MUL, ADD} -- and the {MUL, ADD} pair where ggml's implicit
// binary broadcast already avoids the repeat -- into a single dst = a*b + c pass.
//
// The win is memory traffic, not flops: the repeat's materialized intermediate
// and the mul's intermediate both disappear, and dst is written once instead of
// three times. The kernel keeps the multiply and the add as two separately
// rounded F32 ops in the original operand order and never contracts them into
// an FMA, so every output element is bit-identical to the unfused chain.
//
// Returns the number of *extra* nodes consumed (2 or 1), or 0 if not applicable.
static int ggml_cuda_try_fuse_bcast_mul_add(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const int level = ggml_cuda_bcast_mul_add_level();
    if (level <= 0) {
        return 0;
    }

    const bool with_repeat = cgraph->nodes[i]->op == GGML_OP_REPEAT;

    if (with_repeat) {
        if (!ggml_can_fuse(cgraph, i, { GGML_OP_REPEAT, GGML_OP_MUL, GGML_OP_ADD })) {
            return 0;
        }
    } else {
        if (level < 2 || !ggml_can_fuse(cgraph, i, { GGML_OP_MUL, GGML_OP_ADD })) {
            return 0;
        }
    }

    // ggml_can_fuse already guarantees: ops match, the intermediates have exactly
    // one use and are neither views nor graph outputs, each node consumes the
    // previous one, and all three nodes have the same shape.
    ggml_tensor * repeat = with_repeat ? cgraph->nodes[i] : nullptr;
    ggml_tensor * mul    = cgraph->nodes[i + (with_repeat ? 1 : 0)];
    ggml_tensor * add    = cgraph->nodes[i + (with_repeat ? 2 : 1)];

    // F32 only. This is what makes the fusion value-preserving: the intermediate
    // that the unfused chain round-tripped through memory was already a float, so
    // eliding the store/load pair drops no rounding step. With an F16 dst the
    // unfused mul would have rounded to half first -- not bit-exact, so bail.
    if (mul->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return 0;
    }
    if (mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    if (add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32) {
        return 0;
    }
    if (with_repeat && (repeat->type != GGML_TYPE_F32 || repeat->src[0]->type != GGML_TYPE_F32)) {
        return 0;
    }

    // resolve the three real operands, replacing the repeat by its source
    const ggml_tensor * a = mul->src[0];
    const ggml_tensor * b = mul->src[1];

    if (with_repeat) {
        if (a == repeat) {
            a = repeat->src[0];
        }
        if (b == repeat) {
            b = repeat->src[0];
        }
        if (a == repeat || b == repeat) {
            return 0;
        }
    }

    const bool mul_first = add->src[0] == mul;
    if (!mul_first && add->src[1] != mul) {
        return 0;
    }

    const ggml_tensor * c = mul_first ? add->src[1] : add->src[0];

    // no operand may be one of the elided intermediates (e.g. add(m, m))
    if (a == mul || b == mul || c == mul || (with_repeat && c == repeat)) {
        return 0;
    }

    // The kernel indexes every operand with a plain modulo over its own extents.
    // That is exactly ggml_repeat's tiling and ggml's implicit binary broadcast,
    // but it needs the divisibility that ggml_can_repeat asserts, and it assumes
    // contiguous operands so the strides are the canonical ones.
    if (!ggml_is_contiguous(add) || !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(c)) {
        return 0;
    }
    if (!ggml_can_repeat(a, add) || !ggml_can_repeat(b, add) || !ggml_can_repeat(c, add)) {
        return 0;
    }

    // index space must fit the kernel's uint32 flat index / strides
    if (ggml_nelements(add) <= 0 || ggml_nelements(add) > (int64_t) std::numeric_limits<int32_t>::max()) {
        return 0;
    }

    // Aliasing: an operand that shares dst's shape, layout and base pointer is
    // read and written at the identical index by the same thread, which is safe
    // in place (this is the common residual-add case). Any other overlap with dst
    // could be clobbered by one thread before another thread reads it.
    auto overlaps_dst = [&](const ggml_tensor * x) {
        const char * xs = (const char *) x->data;
        const char * xe = xs + ggml_nbytes(x);
        const char * ds = (const char *) add->data;
        const char * de = ds + ggml_nbytes(add);
        return xs < de && ds < xe;
    };
    auto operand_ok = [&](const ggml_tensor * x) {
        return !overlaps_dst(x) || (x->data == add->data && ggml_are_same_shape(x, add));
    };

    if (!operand_ok(a) || !operand_ok(b) || !operand_ok(c)) {
        return 0;
    }

    ggml_cuda_op_fused_bcast_mul_add(*cuda_ctx, a, b, c, add, mul_first);

    return with_repeat ? 2 : 1;
}

// QUANT_ROT nodes fused early (RMS+MUL consumer is not the next graph node).
// Cleared at the start of each host-side graph walk. thread_local: two GPUs
// can evaluate on two host threads.
static thread_local std::unordered_set<const ggml_tensor *> g_fused_qrot_skip;
// Process-wide count of qrot scratch->node redirects (MT_ML8_4_RADIANCE_REDIRECT); test observability only.
static std::atomic<int64_t> g_ml8_4_radiance_qrot_redirect_count{0};

// Per-walk index for ggml_cuda_find_qrot_consumer: (src[0], node index) of every FP8_QUANT_ROT
// node, sorted by src[0] then index. Built once before the host node loop of
// ggml_cuda_graph_evaluate_and_capture. The walk never reorders nodes or rewrites src pointers
// (ml8 radiance redirects only change tensor->data), so the index is exact for the whole loop.
static thread_local const ggml_cgraph *                                g_qrot_index_graph = nullptr;
static thread_local std::vector<std::pair<const ggml_tensor *, int>> g_qrot_index;

static bool ggml_cuda_qrot_index_less(const std::pair<const ggml_tensor *, int> & a,
                                      const std::pair<const ggml_tensor *, int> & b) {
    if (a.first != b.first) {
        return std::less<const ggml_tensor *>()(a.first, b.first);
    }
    return a.second < b.second;
}

struct ggml_cuda_qrot_index_scope {
    explicit ggml_cuda_qrot_index_scope(const ggml_cgraph * cgraph) {
        g_qrot_index.clear();
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_FP8_QUANT_ROT && n->src[0] != nullptr) {
                g_qrot_index.emplace_back(n->src[0], j);
            }
        }
        std::sort(g_qrot_index.begin(), g_qrot_index.end(), ggml_cuda_qrot_index_less);
        g_qrot_index_graph = cgraph;
    }

    ~ggml_cuda_qrot_index_scope() {
        g_qrot_index_graph = nullptr;
        g_qrot_index.clear();
    }

    ggml_cuda_qrot_index_scope(const ggml_cuda_qrot_index_scope &) = delete;
    ggml_cuda_qrot_index_scope & operator=(const ggml_cuda_qrot_index_scope &) = delete;
};

static ggml_tensor * ggml_cuda_find_qrot_consumer(const ggml_cgraph * cgraph, int mul_idx) {
    if (!ggml_node_has_n_uses(cgraph, mul_idx, 1)) {
        return nullptr;
    }
    const ggml_tensor * mul = cgraph->nodes[mul_idx];
    if (g_qrot_index_graph == cgraph) {
        // first FP8_QUANT_ROT after mul_idx reading mul -- the same node the scan below returns
        const auto it = std::lower_bound(g_qrot_index.begin(), g_qrot_index.end(),
                                         std::make_pair(mul, mul_idx + 1), ggml_cuda_qrot_index_less);
        return it != g_qrot_index.end() && it->first == mul ? cgraph->nodes[it->second] : nullptr;
    }
    for (int j = mul_idx + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * cand = cgraph->nodes[j];
        if (cand->op == GGML_OP_FP8_QUANT_ROT && cand->src[0] == mul) {
            return cand;
        }
    }
    return nullptr;
}

// MT_ML8_QROT_PROLOGUE_EXT: a folded producer runs at its own position, so the quant's dst is written early. Safe only
// if no node strictly between nodes[from] and nodes[qrot_idx] reads or writes memory overlapping dst (dst's allocation
// may otherwise alias a tensor still live in that window).
static bool ggml_cuda_qrot_ext_window_clear(const ggml_cgraph * cgraph, int from, int qrot_idx, const ggml_tensor * dst) {
    auto hits = [&](const ggml_tensor * t) {
        if (t == nullptr || t->data == nullptr) {
            return false;
        }
        const char * t0 = (const char *) t->data;
        const char * d0 = (const char *) dst->data;
        return t0 < d0 + ggml_nbytes(dst) && d0 < t0 + ggml_nbytes(t);
    };
    for (int j = from + 1; j < qrot_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (hits(n)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (hits(n->src[s])) {
                return false;
            }
        }
    }
    return true;
}

// MT_ML8_QROT_PROLOGUE_EXT: nodes[i..last] (a single-reader elementwise producer chain, last = the node whose output the
// quant reads) are folded into the quant launch. Returns the ggml_cuda_try_fuse skip count, 0 if declined.
static int ggml_cuda_try_qrot_ext(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i, int last,
                                  int mode, const ggml_tensor * a, const ggml_tensor * b) {
    ggml_tensor * qrot = ggml_cuda_find_qrot_consumer(cgraph, last);  // requires last's single reader
    if (qrot == nullptr) {
        return 0;
    }
    int q = -1;
    for (int j = last + 1; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j] == qrot) {
            q = j;
            break;
        }
    }
    if (q < 0 || !ggml_cuda_qrot_ext_window_clear(cgraph, last, q, qrot)) {
        return 0;
    }
    if (!ggml_cuda_op_fp8_quant_rot_fused_ext(ctx, mode, a, b, qrot)) {
        return 0;
    }
    if (q == last + 1) {
        return q - i;  // nodes i..q are all consumed; the loop resumes after the quant
    }
    // quant runs now, at the producer's position; the producers and the quant are skipped when the loop reaches them
    g_fused_qrot_skip.insert(qrot);
    for (int j = i; j <= last; ++j) {
        g_fused_qrot_skip.insert(cgraph->nodes[j]);
    }
    return 0;
}

// ───────────────────────────────────────────────────────────────────────
// MT_ML8_4_RADIANCE_FUSE (default 0): fold the ml8-4 activation pipeline
// straight into radiance's tiled fp8 A layout, replacing:
//   Pattern A: [ADD(x, residual)] -> RMS_NORM -> MUL(norm_w) -> FP8_QUANT_ROT
//              -> ML8_MUL_MAT (one or more, memo-shared, e.g. q/k/v)
//   Pattern C: RMS_NORM -> MUL(norm_w) -> MUL(silu(z)) -> FP8_QUANT_ROT
//              -> ML8_MUL_MAT (ssm_out) -- the GDN output gated norm
//   Pattern B(split): ML8_MUL_MAT(gate)/ML8_MUL_MAT(up) -> GLU(swiglu,
//              split) -> FP8_QUANT_ROT -> ML8_MUL_MAT (down)
// with one load-fused kernel (rdna4_ml8_qrot_{add_,silu_mul_,gated_norm_,}tiled)
// per pattern that writes radiance's TILED A + a_scale straight into the
// qrot's OWN dst buffer (qrot->data; see ml8.cuh's ML8_QROT_FLAG_TILED doc
// comment for the exact layout) and sets that flag, so every consumer
// ML8_MUL_MAT reads it via ml8_mul_mat_core's own existing x_prequant/
// x_tiled branch (ml8.cu) -- no separate pool scratch, no eager consumer
// dispatch.
//
// Chain-227 EXECUTION MODEL (2026-09-19 rework): the fused kernel does NOT
// run at the chain's head (the ADD/RMS_NORM/GLU anchor). ggml's graph
// allocator assumes in-order execution when it assigns/reuses buffers --
// running the kernel (and, in the pre-227 design, the consumer GEMMs too)
// at the head's position executes them before every node strictly between
// the head and the qrot has run, so a still-live intermediate in that span
// can share a buffer with the early-executed write (and any pool scratch
// held across nodes is freed LIFO at return, outliving nothing). Instead:
// the pattern functions below only DETECT the chain at its head and
// register a deferred ml8_radiance_plan (keyed by the qrot tensor) plus
// mark every matched node skipped; the plan actually RUNS later, at the
// qrot's own normal cgraph turn (ggml_cuda_try_ml8_radiance_exec_copy),
// by which point every node in between has genuinely executed and the
// allocator's assumption holds. Declining anywhere along the chain (at
// either detection or, in principle, execution -- see that function's own
// comment) leaves every node untouched: nothing is skipped, no plan is
// registered, no partial state.
//
// 2026-09-19 rework: the first cut required each hop (ADD->RMS_NORM->MUL->
// FP8_QUANT_ROT, or gate_up->GLU->FP8_QUANT_ROT) to sit at exact adjacent
// cgraph indices, and only logged decline reasons from INSIDE the pattern
// functions -- so a graph whose real shape didn't even reach the adjacency
// pre-check (checked in ggml_cuda_try_fuse itself) silently never fired,
// with zero diagnostics (this is exactly what happened for the attention
// qkv group and the FFN gate_up/down pair on chain 223: pattern A fired
// only for the GDN in_proj group, pattern B never fired at all, and NOTHING
// was logged for either miss). Two changes fix that:
//   1. Every early-out, in both the trigger site and the pattern bodies,
//      now goes through ml8_4_radiance_fuse_log_once with the concrete op
//      sequence it actually saw (op name + tensor name), not just a static
//      message. MT_ML8_4_GEMM_LOG=2 additionally dumps the full node
//      sequence around the first M>32 ML8_MUL_MAT once, so the real graph
//      shape is visible without guessing.
//   2. The next-hop lookups (RMS_NORM's consumer, MUL's consumer, gate_up's
//      consumer, GLU's consumer) no longer require index adjacency: they
//      walk forward through ml8_radiance_find_real_consumer, which follows
//      a chain of single-use VIEW/RESHAPE/TRANSPOSE/PERMUTE/NONE wrappers
//      (ggml_cuda_is_view_or_noop -- already dispatched as pure no-ops by
//      the main graph-walk loop, so folding them into our own nodes_to_skip
//      range changes nothing about what actually runs) to the first REAL
//      op that consumes the tensor, wherever it sits. Anything else in the
//      way (an AWQ-scale MUL, a real CONT, two unrelated ops interleaved,
//      an unexpected op) is NOT bridged -- it is a correctness requirement
//      that everything our nodes_to_skip range spans either IS part of the
//      matched chain or was already a no-op, since ggml_cuda_try_fuse's
//      return value can only skip a contiguous range and anything skipped
//      that wasn't actually one of those two things would silently never
//      execute. Declining logs the actual op found so the reason is
//      diagnosable (AWQ scale vs. an unrelated op vs. two-tensor GLU, etc.)
//      instead of a guess.
// MT_ML8_4_RADIANCE_FUSE is a bitmask: 1=pattern A, 4=pattern B(split),
// 8=pattern C. Bit 2 (the fused, non-split gate_up form, "pattern B") is
// dead -- production graphs never build that shape (ggml_glu_split is
// always used), so that pattern was removed entirely rather than kept
// unreachable; the bit is reserved (no-op) for numbering stability. Any
// nonzero value that only sets bits outside {1,4,8} (e.g. the historical
// "=1") means pattern A only; use 13 (1|4|8) for everything.
// true when cgraph's ML8 GEMMs run above the decode band (see ggml_cuda_ml8_4_decode_band_max_m), i.e. the
// radiance prefill fusions can apply; cached per graph (node array, node count, first node's row count)
static bool ml8_4_radiance_graph_is_prefill(const ggml_cgraph * cgraph) {
    // No cache. The old cache keyed on (node array pointer, n_nodes, nodes[0]->ne[1]); that key does not
    // carry M (nodes[0] need not be an M-row tensor, e.g. a head-major RMS_NORM), so a later graph built
    // at the same allocation with the same node count could inherit a stale decode/prefill answer. The
    // scan stops at the first ML8_MUL_MAT, so it costs nothing next to the per-node fusion walk.
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_ML8_MUL_MAT && n->src[2] != nullptr) {
            const int64_t m = n->src[2]->ne[1] * n->src[2]->ne[2] * n->src[2]->ne[3];
            return m > ggml_cuda_ml8_4_decode_band_max_m();
        }
    }
    return true; // no ML8 GEMM found: keep the patterns' own checks
}

static int ml8_4_radiance_fuse_mask() {
    static const int mask = [] {
        const char * e = std::getenv("MT_ML8_4_RADIANCE_FUSE");
        return e != nullptr ? std::atoi(e) : 0;
    }();
    return mask;
}
static bool ml8_4_radiance_fuse_enabled() {
    return ml8_4_radiance_fuse_mask() != 0;
}

static bool ml8_4_prefill_radiance_active() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_PREFILL_RADIANCE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// MT_ML8_4_RADIANCE_VERIFY=1: every pattern still runs its fused kernel at
// the head, into a scratch slot, exactly as in normal mode -- but registers
// only a verify plan (never a real copy/skip plan) and touches NO graph
// node's skip state at all. Every original node (add/rms/mul/silu/mul_gate/
// glu, and the qrot itself) executes completely normally; at the qrot's own
// turn the plain path's own result is compared against our scratch,
// reported once per site, and left untouched -- verify mode never changes
// what the graph actually computes.
static bool ml8_4_radiance_verify_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_RADIANCE_VERIFY");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// MT_ML8_4_RADIANCE_DIRECT=1 (default OFF): chain 258's direct-write
// optimization -- writing A_tiled/a_scale (and, when a chain has y_out,
// the plain-normalized row) straight into the real destination tensor's
// own buffer instead of a scratch slot + deferred D2D copy. Chain 274
// rocprof showed this net LOSING ~80us/16k-prefill-token versus plain
// scratch+copy (copyBuffer time saved was more than offset by a per-kernel
// slowdown writing into qrot->data directly -- plausibly its weaker 128B
// buffer-pool alignment guarantee versus a dedicated cudaMalloc's, see the
// pattern A/C direct-write comments -- plus one MUL no longer being
// skipped at some pattern C sites). Default OFF reproduces plain
// chain-258 scratch+copy behavior exactly (the refcount/leak fixes from
// chains 269/271 stay in effect either way -- they are about the scratch
// path's own correctness, not the direct-write decision). Gated
// independently per call site below rather than short-circuited once,
// so `ml8_radiance_direct_write_safe` is never even invoked when off.
static bool ml8_4_radiance_direct_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_RADIANCE_DIRECT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// MT_ML8_4_GEMM_LOG=1: decline reasons + first-fusion lines (used by ml8.cu
// too, same env var). =2: also the one-shot full graph-shape dump below.
static int ml8_4_radiance_fuse_log_level() {
    static const int lvl = [] {
        const char * e = std::getenv("MT_ML8_4_GEMM_LOG");
        return e ? std::atoi(e) : 0;
    }();
    return lvl;
}
static bool ml8_4_radiance_fuse_log_enabled() { return ml8_4_radiance_fuse_log_level() >= 1; }

// Log `msg` under key `key` at most once per process (decline reasons and
// the first-fusion-per-pattern line share this — MT_ML8_4_GEMM_LOG=1).
static void ml8_4_radiance_fuse_log_once(const std::string & key, const std::string & msg) {
    if (!ml8_4_radiance_fuse_log_enabled()) {
        return;
    }
    static std::mutex                            mu;
    static std::unordered_map<std::string, bool> seen;
    std::lock_guard<std::mutex> lock(mu);
    if (seen.emplace(key, true).second) {
        fprintf(stderr, "[ml8-4][radiance-fuse] %s\n", msg.c_str());
    }
}

static const char * ml8_radiance_tname(const ggml_tensor * t) {
    return t ? (t->name[0] ? t->name : ggml_op_name(t->op)) : "(null)";
}

// Diagnostic-only (chain 243 item 4b): when a hop's own bounded/single-use
// walk (ml8_radiance_find_real_consumer / ml8_radiance_find_op_multiuse)
// fails to find ANY consumer at all, that walk's own `why` string can't say
// what the tensor's real consumer actually is (it never found one under its
// own single-use/target-op constraints). This does an unconstrained scan of
// the WHOLE graph for the first node that has `t` as any src, purely to
// name it in a decline log -- never used to gate a fusion decision.
static std::string ml8_radiance_describe_any_consumer(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        ggml_tensor * cand = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (cand->src[k] == t) {
                return "real consumer: " + std::string(ggml_op_name(cand->op)) + " '" +
                       std::string(ml8_radiance_tname(cand)) + "' (node[" + std::to_string(j) + "])";
            }
        }
    }
    return "no consumer anywhere in the graph (possibly a graph output)";
}

// MT_ML8_4_GEMM_LOG=2: once per process, dump the node sequence from the
// first M>32 ML8_MUL_MAT node through the following 40 nodes (index, op
// name, tensor name, ne[0..2], src names) so the real layer shape can be
// read off directly instead of guessed at from decline messages.
static void ml8_4_radiance_maybe_dump_graph_shape(const ggml_cgraph * cgraph, int mm_idx) {
    static std::atomic<bool> dumped{false};
    if (ml8_4_radiance_fuse_log_level() < 2 || dumped.exchange(true)) {
        return;
    }
    const ggml_tensor * mm = cgraph->nodes[mm_idx];
    const int64_t        M = mm->ne[1] * mm->ne[2] * mm->ne[3];
    if (M <= 32) {
        dumped = false; // decode-only graph so far -- try again on a later (prefill) graph
        return;
    }
    fprintf(stderr, "[ml8-4][radiance-fuse] graph dump: M=%lld, starting at ML8_MUL_MAT node[%d] (%s)\n",
            (long long) M, mm_idx, ml8_radiance_tname(mm));
    const int end = std::min(cgraph->n_nodes, mm_idx + 40);
    for (int j = mm_idx; j < end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        fprintf(stderr, "  [%3d] %-16s name=%-28s ne=(%lld,%lld,%lld) src=(%s,%s,%s,%s)\n",
                j, ggml_op_name(n->op), ml8_radiance_tname(n),
                (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2],
                ml8_radiance_tname(n->src[0]), ml8_radiance_tname(n->src[1]),
                ml8_radiance_tname(n->src[2]), ml8_radiance_tname(n->src[3]));
    }
}

// Walk forward from `src` (cgraph index `src_idx`) through a chain of
// single-use, view-or-noop wrapper nodes (ggml_cuda_is_view_or_noop --
// VIEW/RESHAPE/TRANSPOSE/PERMUTE/NONE; these are already treated as pure
// no-ops by the main graph-walk loop, so any of them our own nodes_to_skip
// range spans changes nothing about what actually executes) to the first
// REAL (non-view/noop) node that consumes it, searched within `search_from`
// .. `max_idx` inclusive. A VIEW with a nonzero byte offset is refused (its
// data pointer is NOT `src`'s own -- reading `src->data` directly, which is
// what every rdna4_ml8_qrot_* launcher call site below does, would be
// wrong), as is any node with more than one use (ggml_node_has_n_uses) or a
// tensor with more than one direct consumer. Returns the found node's
// cgraph index, or -1 (nothing within the window / not single-use / an
// offset view / it fans out) -- `*why` gets a short, human-readable reason
// and `*found_op`/`*found_name` describe whatever WAS actually found there
// (for the caller's decline log), when non-null.
// TP_ALLREDUCE reads a row-parallel GEMM's real output (the peer's partial) and writes the sum;
// no radiance chain may fuse into or across it, so a walk that reaches one declines.
static bool ml8_radiance_feeds_tp_allreduce(const ggml_cgraph * cgraph, const ggml_tensor * src, int src_idx, int max_idx) {
    for (int j = src_idx + 1; j < cgraph->n_nodes && j <= max_idx; ++j) {
        const ggml_tensor * cand = cgraph->nodes[j];
        if (cand->op != GGML_OP_TP_ALLREDUCE) {
            continue;
        }
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (cand->src[k] == src) {
                return true;
            }
        }
    }
    return false;
}

static int ml8_radiance_find_real_consumer(
        const ggml_cgraph * cgraph, const ggml_tensor * src, int src_idx, int max_idx,
        std::string * why, std::vector<int> * hops = nullptr) {
    const ggml_tensor * cur     = src;
    int                  cur_idx = src_idx;
    for (int hop = 0; hop < 8; ++hop) { // bounded: real graphs never need more than a couple of reshape hops
        if (!ggml_node_has_n_uses(cgraph, cur_idx, 1)) {
            if (why) *why = "'" + std::string(ml8_radiance_tname(cur)) + "' has more than one use";
            return -1;
        }
        if (ml8_radiance_feeds_tp_allreduce(cgraph, cur, cur_idx, max_idx)) {
            if (why) *why = "'" + std::string(ml8_radiance_tname(cur)) + "' feeds TP_ALLREDUCE (never fused across it)";
            return -1;
        }
        ggml_tensor * next     = nullptr;
        int           next_idx = -1;
        for (int j = cur_idx + 1; j < cgraph->n_nodes && j <= max_idx; ++j) {
            ggml_tensor * cand    = cgraph->nodes[j];
            bool           is_use = false;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (cand->src[k] == cur) { is_use = true; break; }
            }
            if (is_use) {
                if (next != nullptr) {
                    if (why) *why = "'" + std::string(ml8_radiance_tname(cur)) + "' fans out to more than one consumer";
                    return -1;
                }
                next     = cand;
                next_idx = j;
            }
        }
        if (next == nullptr) {
            if (why) *why = "no consumer of '" + std::string(ml8_radiance_tname(cur)) +
                             "' found within the search window";
            return -1;
        }
        if (!ggml_cuda_is_view_or_noop(next)) {
            return next_idx;
        }
        if (next->op == GGML_OP_VIEW && next->view_offs != 0) {
            if (why) *why = "'" + std::string(ml8_radiance_tname(next)) + "' is a VIEW with a nonzero byte offset (a slice, not a reshape)";
            return -1;
        }
        if (hops) hops->push_back(next_idx);
        cur     = next;
        cur_idx = next_idx;
    }
    if (why) *why = "more than 8 reshape/view hops";
    return -1;
}

// Task-2 relaxation: `ml8_radiance_find_real_consumer` refuses as soon as
// `src` has more than one use -- correct for every hop except two observed
// on chain 224: pattern A's RMS_NORM*w MUL output ('attn_norm-0' feeds both
// the Q/K/V group's memoized qrot AND a second, unrelated consumer -- an
// AWQ-scale MUL, a non-fusable grouped qrot, or the attention output gate
// reading the plain normalized row) and pattern B's gate_up ML8_MUL_MAT
// ('linear_attn_qkv_mixed-0', the GDN in_proj output, feeds both the conv
// path and the b/a projections -- never a GLU at all). This walks every
// DIRECT consumer of `src`, resolves each one through its own single-use
// view/noop chain (same rule as every other hop -- a branch that itself fans
// out further is refused, not silently ignored), and requires exactly one
// branch to land on `target_op` (GGML_OP_FP8_QUANT_ROT for pattern A's MUL
// hop, GGML_OP_GLU for pattern B's gate_up hop). Every other branch is left
// completely alone (not part of `matched`, never skipped) -- for pattern A
// this is safe because the caller arranges for the fused kernel to also
// write the plain fp32 row into `src`'s own dst buffer (`y_out`), so any
// node still reading `src` directly sees exactly what it would have read
// had the MUL actually run; for pattern B's gate_up hop no such buffer is
// needed since gate_up's OWN GEMM still runs normally regardless (it is
// never skipped -- only the GLU+qrot span is). Sets `*any_other_consumer`
// when such a branch exists. Returns `target_op`'s cgraph index, or -1
// (why set) if no branch resolves to it, more than one does, or some OTHER
// branch itself can't be resolved (fans out further / an offset-VIEW slice /
// no consumer at all within the window) -- that branch's own op/name go in
// `*why` so the decline log names the actual blocker, not a guess.
// Recursive worker for ml8_radiance_find_op_multiuse: explores every DIRECT
// consumer of `node`. A view/noop consumer is recursed INTO (so multi-use
// is tolerated at ANY depth, not just at the root -- chain 226 hit this one
// level down: pattern C's MUL(gate) -> 'final_output-0' (a RESHAPE) ->
// {FP8_QUANT_ROT, a second real consumer}, i.e. the VIEW itself had 2 uses,
// not the MUL). A real (non-view) consumer is recorded as the `target_op`
// match (at most one across the whole tree, else decline -- ambiguous) or
// as an "other" leaf (left completely untouched; the caller's y_out /
// residual_out mechanism is what makes that safe).
static bool ml8_radiance_walk_multiuse(
        const ggml_cgraph * cgraph, const ggml_tensor * node, int node_idx, int max_idx,
        ggml_op target_op, int * found_idx, bool * other, std::vector<int> * other_indices,
        std::string * why, int depth) {
    if (depth > 8) {
        if (why) *why = "more than 8 reshape/view hops";
        return false;
    }
    bool any = false;
    for (int j = node_idx + 1; j < cgraph->n_nodes && j <= max_idx; ++j) {
        ggml_tensor * cand    = cgraph->nodes[j];
        bool           is_use = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (cand->src[k] == node) { is_use = true; break; }
        }
        if (!is_use) {
            continue;
        }
        any = true;
        if (ggml_cuda_is_view_or_noop(cand)) {
            if (cand->op == GGML_OP_VIEW && cand->view_offs != 0) {
                if (why) *why = "'" + std::string(ml8_radiance_tname(cand)) + "' is a VIEW with a nonzero byte offset";
                return false;
            }
            if (!ml8_radiance_walk_multiuse(cgraph, cand, j, max_idx, target_op, found_idx, other, other_indices, why, depth + 1)) {
                return false;
            }
        } else if (cand->op == target_op) {
            if (*found_idx >= 0) {
                if (why) *why = "more than one " + std::string(ggml_op_name(target_op)) + " branch off '" +
                                 std::string(ml8_radiance_tname(node)) + "'";
                return false;
            }
            *found_idx = j;
        } else {
            if (other) *other = true; // a plain reader of the root's data -- left untouched
            if (other_indices) other_indices->push_back(j);
        }
    }
    if (!any) {
        if (why) *why = "no consumer of '" + std::string(ml8_radiance_tname(node)) + "' found within the search window";
        return false;
    }
    return true;
}

// `other_indices` (optional): cgraph index of every "other" (non-target_op)
// leaf found -- chain 226's execute-at-qrot rework needs these to enforce
// "an other-consumer's own index must be AFTER the qrot" (its y_out data is
// only written when the deferred kernel runs, at the qrot's own node
// position -- see ggml_cuda_try_ml8_radiance_pattern_a/_c).
static int ml8_radiance_find_op_multiuse(
        const ggml_cgraph * cgraph, const ggml_tensor * src, int src_idx, int max_idx,
        ggml_op target_op, std::string * why, bool * any_other_consumer, std::vector<int> * other_indices = nullptr) {
    int  found_idx = -1;
    bool other      = false;
    if (ml8_radiance_feeds_tp_allreduce(cgraph, src, src_idx, max_idx)) {
        if (why) *why = "'" + std::string(ml8_radiance_tname(src)) + "' feeds TP_ALLREDUCE (never fused across it)";
        return -1;
    }
    if (!ml8_radiance_walk_multiuse(cgraph, src, src_idx, max_idx, target_op, &found_idx, &other, other_indices, why, 0)) {
        return -1;
    }
    if (found_idx < 0 && why) {
        *why = "no consumer of '" + std::string(ml8_radiance_tname(src)) + "' found within the search window";
    }
    if (any_other_consumer) *any_other_consumer = other;
    return found_idx;
}

// Chain-227 execution-model rework: patterns no longer run their kernel (or
// skip via a contiguous index range) at the chain HEAD. ggml's graph
// allocator assigns/reuses buffers assuming in-order execution -- running
// the fused kernel AND the consumer ML8_MUL_MATs early (at the head's
// position) executes them before every node between the head and the qrot
// has run, so a still-live intermediate in that span can own the same
// buffer the allocator later hands the early-executed consumer's dst (or
// the qrot's own pool scratch, freed LIFO at return, outliving nothing).
// New model: detect the whole chain at the head (this function), but ONLY
// register a deferred ml8_radiance_plan (keyed by the qrot tensor pointer)
// and mark every matched node's tensor -- EXCEPT the qrot itself -- into
// `g_fused_qrot_skip so the main graph-walk loop skips them in their normal
// position, in order. The qrot node's OWN normal turn (later, once every
// node between the head and it has actually run) is where
// ggml_cuda_try_ml8_radiance_exec_copy looks the plan up and runs the
// deferred kernel, writing straight into qrot->data (radiance's TILED
// layout) and setting ML8_QROT_FLAG_TILED -- the qrot's own plain dispatch
// never runs, but every consumer ML8_MUL_MAT still runs in ITS own normal
// (later) turn, taking the tiled-consumer branch in ml8_mul_mat_core
// because the flag is now set.
static void ml8_radiance_mark_chain_skipped(
        const ggml_cgraph * cgraph, ggml_tensor * head, const std::vector<int> & matched) {
    g_fused_qrot_skip.insert(head);
    for (int idx : matched) {
        g_fused_qrot_skip.insert(cgraph->nodes[idx]);
    }
    // qrot is deliberately NOT inserted -- it still runs, via
    // ggml_cuda_try_ml8_radiance_exec_copy, at its own normal turn.
}

#ifdef GGML_HIP_R4D
// Exported so mt_gdn_r4d.cu's conv_prep fusion can skip matched producers by
// identity the same way the radiance patterns do, instead of a contiguous
// index count (production graphs interleave unrelated nodes between
// SSM_CONV and GATED_DELTA_NET). Declared in mt_gdn_r4d.cuh.
void ggml_cuda_mark_fused_skip(const ggml_tensor * node) {
    if (node != nullptr) {
        g_fused_qrot_skip.insert(node);
    }
}
#endif

// Best-effort label for the per-layer-type "first fusion" log lines
// (MT_ML8_4_GEMM_LOG=1) -- strips a "blk.<N>." prefix and a trailing
// ".weight"/".weight.qrot"/".qrot" suffix off a tensor name so
// 'blk.0.ffn_up.weight.qrot' reads as "ffn_up", 'blk.0.attn_qkv.weight.qrot'
// as "attn_qkv", etc. Purely cosmetic (for grepping the journal to see which
// of the ~6 ml8 GEMM sites per layer are covered) -- never used for matching.
static std::string ml8_radiance_site_label(const char * name) {
    std::string s = name ? name : "";
    const size_t dot1 = s.find('.');
    if (dot1 != std::string::npos) {
        const size_t dot2 = s.find('.', dot1 + 1);
        if (dot2 != std::string::npos && s.compare(0, 4, "blk.") == 0) {
            s = s.substr(dot2 + 1);
        }
    }
    for (const char * suffix : { ".weight.qrot", ".qrot", ".weight" }) {
        const size_t slen = strlen(suffix);
        if (s.size() > slen && s.compare(s.size() - slen, slen, suffix) == 0) {
            s = s.substr(0, s.size() - slen);
            break;
        }
    }
    return s;
}

// Chain 226 item (d): a GLU's gate/up operand is not always the
// GGML_OP_ML8_MUL_MAT tensor itself -- build_lora_mm's own w_s (output-
// channel scale, a MUL) or a LoRA residual (an ADD) can wrap it. Peels
// through view_src (a pure VIEW/RESHAPE/... alias, same underlying data),
// CONT/CPY/DUP (a real copy, but single-src so trivially "the same value
// elsewhere"), and ADD (try each operand; an ADD's bias/LoRA operand won't
// itself resolve to ML8_MUL_MAT, so trying both is enough to find the base
// GEMM term without needing to know which operand is which). Returns
// whatever real node it bottoms out at (which the caller checks for
// GGML_OP_ML8_MUL_MAT) -- this is validation-only, never used to pick which
// buffer's data gets read (that's always `gate`/`up` themselves, unmodified).
static const ggml_tensor * ml8_radiance_peel_to_mul_mat(const ggml_tensor * t, int depth = 0) {
    if (!t || depth > 8) {
        return t;
    }
    if (t->op == GGML_OP_ML8_MUL_MAT) {
        return t;
    }
    if (t->view_src) {
        return ml8_radiance_peel_to_mul_mat(t->view_src, depth + 1);
    }
    if ((t->op == GGML_OP_CONT || t->op == GGML_OP_CPY || t->op == GGML_OP_DUP) && t->src[0]) {
        return ml8_radiance_peel_to_mul_mat(t->src[0], depth + 1);
    }
    if (t->op == GGML_OP_ADD) {
        for (int k = 0; k < 2; ++k) {
            if (t->src[k]) {
                const ggml_tensor * r = ml8_radiance_peel_to_mul_mat(t->src[k], depth + 1);
                if (r && r->op == GGML_OP_ML8_MUL_MAT) {
                    return r;
                }
            }
        }
    }
    return t;
}

// Every node whose src[k] (any k) points at `qrot` must be a
// GGML_OP_ML8_MUL_MAT reading it as src[2] -- qrot's memo key (see
// get_or_build_fp8_quant_rot in llama-ml8-registry.cpp) does not include
// the weight type, so a G=0 quant_rot node CAN in principle be shared with
// an FP8_MUL_MAT (FP8_B128 weight) consumer; that mixed case can't be
// satisfied by ggml_cuda_ml8_4_mul_mat_prequant, so decline the whole
// fusion rather than guess. `expected_uses` is qrot's own ggml use-count
// (ggml_node_get_use_count) -- every use must be accounted for by an
// ML8_MUL_MAT we found, or we may be missing one.
static bool ml8_4_radiance_collect_mul_mat_consumers(
        const ggml_cgraph * cgraph, const ggml_tensor * qrot, int32_t expected_uses,
        std::vector<ggml_tensor *> & out, std::string * why) {
    out.clear();
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        bool touches_qrot = false;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            if (n->src[k] == qrot) {
                touches_qrot = true;
                break;
            }
        }
        if (!touches_qrot) {
            continue;
        }
        if (n->op != GGML_OP_ML8_MUL_MAT || n->src[2] != qrot) {
            if (why) *why = "consumer '" + std::string(ml8_radiance_tname(n)) + "' is " +
                             std::string(ggml_op_name(n->op)) + ", not ML8_MUL_MAT(src[2]=qrot)";
            return false;
        }
        out.push_back(n);
    }
    if (out.empty()) {
        if (why) *why = "no ML8_MUL_MAT consumer found at all";
        return false;
    }
    if ((int32_t) out.size() != expected_uses) {
        if (why) *why = "found " + std::to_string(out.size()) + " ML8_MUL_MAT consumer(s) but qrot's use-count is " +
                         std::to_string(expected_uses);
        return false;
    }
    return true;
}

// Chain-227: the pool a_tiled/a_scale scratch + eager-dispatch-every-consumer
// idiom is gone -- consumers now run in their own NORMAL later turn (no
// early dispatch, no skip-marking for them at all); ml8_4_radiance_dispatch_consumers
// is deleted. What used to be its job (drive the prequant GEMM directly) is
// now just "set ML8_QROT_FLAG_TILED on qrot and let ml8_mul_mat_core's own
// x_prequant/x_tiled branch handle it" -- see ggml_cuda_try_ml8_radiance_exec_copy.

// Chain-241 aliasing fix: executing the fused kernel (or even just
// deferring ITS materialization) at the QROT's own position is unsafe --
// ggml's allocator frees each input buffer at the position of ITS OWN last
// consumer (the ADD/RMS_NORM/GLU/SILU node this fusion skips), so the
// qrot's dst buffer -- allocated separately, at the qrot's LATER position
// -- can be handed the exact same memory the allocator just freed one of
// our inputs from. Reading and writing overlapping memory in one kernel
// launch is undefined (row-major in, tiled out -- a real cross-row
// clobber, not just a stale-read hazard).
//
// New model: the fused kernel runs immediately, AT THE HEAD's own cgraph
// position -- the one point every one of its inputs (add->src[0/1],
// rms->src[0], gate/up) is guaranteed live, since the head node is each
// one's own normal consumer (z is the one exception -- see pattern C's own
// comment for its explicit index check). It writes A_tiled+a_scale into a
// dedicated, persistent scratch slot -- NOT the LIFO pool (a slot must
// outlive the pool-alloc/free scope of every node between the head and the
// qrot) and NOT qrot->data (that allocation doesn't reliably exist yet as
// the SAME buffer at the head's position, and is exactly the aliasing-prone
// target this fix avoids). At the qrot's own later turn, the slot is
// copied (D2D) into qrot->data and released.
//
// y_out is UNSUPPORTED as a result: it would need to write into `mul`'s (or
// `mul_gate`'s) own dst buffer, which is allocated at MUL's position --
// AFTER the head -- so at head-execution time that buffer isn't
// (reliably) the right one yet. If `mul`/`mul_gate` has another consumer,
// pattern A/C decline outright for that site instead (logged once).
// residual_out is UNAFFECTED: add->data is allocated at the ADD's own
// position, which IS the head -- writing it there is exactly what the
// ADD's own (skipped) dispatch would have done.
//
// Chain 258: the scratch+copy path above costs a real D2D memcpy per site
// per layer per ubatch (measured: 1258 calls, 182ms total, ~145us each --
// __amd_rocclr_copyBuffer in rocprof). It is provably UNNECESSARY whenever
// qrot->data's own byte range doesn't overlap anything the head-time kernel
// reads, or anything any OTHER real (non-skipped, non-view) node writes
// between the head and the qrot -- because in that case qrot's buffer is
// simply idle, untouched memory for that whole span, and writing the final
// TILED bytes into it immediately (instead of into scratch, then copying
// them there later) produces the identical end state. Same reasoning for
// y_out directly into mul's/mul_gate's own buffer. See
// ml8_radiance_direct_write_safe below for the exact overlap test.
struct ml8_byte_range {
    const uint8_t * lo = nullptr;
    const uint8_t * hi = nullptr; // [lo, hi)
};
static ml8_byte_range ml8_radiance_tensor_range(const ggml_tensor * t) {
    if (!t || !t->data) {
        return {};
    }
    const uint8_t * p = (const uint8_t *) t->data;
    return { p, p + ggml_nbytes(t) };
}
static ml8_byte_range ml8_radiance_raw_range(const void * p, size_t n) {
    if (!p || n == 0) {
        return {};
    }
    const uint8_t * b = (const uint8_t *) p;
    return { b, b + n };
}
static bool ml8_radiance_ranges_overlap(const ml8_byte_range & a, const ml8_byte_range & b) {
    if (!a.lo || !b.lo) {
        return false;
    }
    return a.lo < b.hi && b.lo < a.hi;
}

// Is it safe to write `target` (qrot->data's own range, or mul's/mul_gate's
// own range for y_out) directly, AT THE HEAD, instead of into scratch?
// Safe iff `target` overlaps NONE of:
//   - `reads`: every tensor the head-time kernel actually reads (data
//     pointers are final by compute time, so this is exact, not an
//     estimate);
//   - `other_writes`: the OTHER destination(s) this SAME kernel launch
//     writes simultaneously (qrot's own range when checking mul, and vice
//     versa) -- concurrent writes to overlapping memory are broken
//     regardless of "read" semantics;
//   - the dst buffer of any REAL (non-view, not already in the skip set,
//     not one of THIS chain's own about-to-be-skipped `matched` nodes)
//     node strictly between `head_idx` and `qrot_idx`. That last check is
//     the crux: the only way the allocator could have handed `target`'s
//     memory to something else in that span is if it went to one of the
//     head's own (still-live, checked via `reads`) inputs, or to an
//     intermediate we're skipping (never written, so harmless) -- so if
//     some OTHER real node's own dst genuinely overlaps, direct-write is
//     not safe: the allocator's in-order-execution assumption would be
//     violated exactly the way chain 243's aliasing bug was.
static bool ml8_radiance_direct_write_safe(
        const ggml_cgraph * cgraph, int head_idx, int qrot_idx, const std::vector<int> & matched,
        const ml8_byte_range & target, const std::vector<ml8_byte_range> & reads,
        const std::vector<ml8_byte_range> & other_writes, std::string * why) {
    if (!target.lo) {
        if (why) *why = "null target";
        return false;
    }
    for (const ml8_byte_range & r : reads) {
        if (ml8_radiance_ranges_overlap(target, r)) {
            if (why) *why = "overlaps a read range";
            return false;
        }
    }
    for (const ml8_byte_range & r : other_writes) {
        if (ml8_radiance_ranges_overlap(target, r)) {
            if (why) *why = "overlaps another simultaneous write target of the same kernel launch";
            return false;
        }
    }
    for (int j = head_idx + 1; j < qrot_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue; // owns no backing memory of its own
        }
        if (std::find(matched.begin(), matched.end(), j) != matched.end() || g_fused_qrot_skip.count(n)) {
            continue; // this chain's own (or an earlier chain's) skipped intermediate -- never written
        }
        if (ml8_radiance_ranges_overlap(target, ml8_radiance_tensor_range(n))) {
            if (why) {
                *why = "node[" + std::to_string(j) + "] " + std::string(ggml_op_name(n->op)) + " '" +
                       std::string(ml8_radiance_tname(n)) + "' writes into the same range";
            }
            return false;
        }
    }
    return true;
}

// Can a head-time kernel write `target` (a LATER node's dst) and have it survive until that
// node's turn at `tail_idx`? The allocator only promised the range to the tail node from its own
// position on, so no real node strictly between `head_idx` and `tail_idx` may write it (dst) or
// read it (a src still living in that memory) -- matched/skipped nodes never run.
static bool ml8_radiance_span_untouched(
        const ggml_cgraph * cgraph, int head_idx, int tail_idx, const std::vector<int> & matched,
        const ml8_byte_range & target) {
    for (int j = head_idx + 1; j < tail_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (std::find(matched.begin(), matched.end(), j) != matched.end() || g_fused_qrot_skip.count(n)) {
            continue;
        }
        if (!ggml_cuda_is_view_or_noop(n) && ml8_radiance_ranges_overlap(target, ml8_radiance_tensor_range(n))) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (n->src[s] && ml8_radiance_ranges_overlap(target, ml8_radiance_tensor_range(n->src[s]))) {
                return false;
            }
        }
    }
    return true;
}

// Process-wide totals (chain 258 item: "count both per process") --
// reported inline in each site's own once-per-site "fused" log line.
static std::atomic<uint64_t> g_ml8_radiance_direct_writes{0};
static std::atomic<uint64_t> g_ml8_radiance_scratch_writes{0};

struct ml8_radiance_scratch_slot {
    void * ptr      = nullptr;
    size_t capacity = 0;
    bool   in_use   = false;
    int    refcount = 0; // outstanding copies still to fire -- see ml8_radiance_release_scratch_slot
};
// thread_local: two GPUs can evaluate on two host threads, each with its
// own device context. A small fixed ring -- only a handful of these chains
// are ever "in flight" (claimed at their head, released at their qrot)
// simultaneously; if every slot is claimed, that specific plan declines
// (logged once) rather than growing the ring or blocking.
static constexpr int ML8_RADIANCE_SLOTS_PER_DEV = 4;
static constexpr int ML8_RADIANCE_SLOT_COUNT   = GGML_CUDA_MAX_DEVICES * ML8_RADIANCE_SLOTS_PER_DEV;
// Per-DEVICE rings (MAD 2026-10 TP fix): each slot's buffer is cudaMalloc'd on the device
// that is current at claim time, and only kernels on that same device may touch it. The
// two TP devices share this host thread, so a single process-wide ring let a dev1 kernel
// reuse a dev0-allocated buffer (dev0->dev1 peer access is refused on this rig).
// A slot id encodes its device: id = dev * ML8_RADIANCE_SLOTS_PER_DEV + i. Every later
// lookup (release, exec_copy, exec_verify, graph-start sweep) goes through the id, so none
// of them depend on which device happens to be current.
static thread_local std::array<ml8_radiance_scratch_slot, ML8_RADIANCE_SLOTS_PER_DEV>
    g_ml8_radiance_scratch_slots[GGML_CUDA_MAX_DEVICES];
static ml8_radiance_scratch_slot & ml8_radiance_slot(int id) {
    GGML_ASSERT(id >= 0 && id < ML8_RADIANCE_SLOT_COUNT);
    return g_ml8_radiance_scratch_slots[id / ML8_RADIANCE_SLOTS_PER_DEV][id % ML8_RADIANCE_SLOTS_PER_DEV];
}

// Claims a free slot with at least `bytes` capacity, growing it (via
// cudaFree+cudaMalloc -- lazy, monotonic, never shrinks) if its current
// capacity is too small. Returns the slot index, or -1 if every slot is
// currently claimed or the allocation itself fails.
// Retired (outgrown) slot buffers are NEVER freed: a HIP graph captured
// while they were live replays the recorded pointers, so freeing one is a
// use-after-free on the next replay (chain 242, RC2). Growth is rare (a
// slot is outgrown at most a couple of times per process: K=5120 -> 6144 ->
// N=17408 at ubatch M) and best-fit claiming below keeps it to a bounded
// few hundred MB worst case.
static thread_local std::vector<void *> g_ml8_radiance_retired_scratch;
// `refcount`: how many independent copies will be made FROM this claim
// before it goes back on the free list (see ml8_radiance_release_scratch_slot)
// -- 1 for the ordinary single-copy case (B_SPLIT, or pattern A/C without
// y_out), 2 when a y_out region shares the slot (the qrot's own copy AND
// the mul's/mul_gate's y_out copy each release it once).
static int ml8_radiance_claim_scratch_slot(size_t bytes, int refcount = 1) {
    // The buffer below is cudaMalloc'd on the CURRENT device, so claim from that device's ring.
    int dev = 0;
    (void) cudaGetDevice(&dev);
    GGML_ASSERT(dev >= 0 && dev < GGML_CUDA_MAX_DEVICES);
    const int base = dev * ML8_RADIANCE_SLOTS_PER_DEV;
    auto & ring = g_ml8_radiance_scratch_slots[dev];
    const int n = ML8_RADIANCE_SLOTS_PER_DEV;
    // Best fit: the smallest free slot that already fits.
    int best = -1;
    for (int i = 0; i < n; ++i) {
        const ml8_radiance_scratch_slot & slot = ring[i];
        if (slot.in_use || slot.capacity < bytes) {
            continue;
        }
        if (best < 0 || slot.capacity < ring[best].capacity) {
            best = i;
        }
    }
    if (best < 0) {
        // No fit: grow the free slot with the SMALLEST capacity (an empty
        // one first), so large slots stay large and growth events stay rare.
        for (int i = 0; i < n; ++i) {
            const ml8_radiance_scratch_slot & slot = ring[i];
            if (slot.in_use) {
                continue;
            }
            if (best < 0 || slot.capacity < ring[best].capacity) {
                best = i;
            }
        }
        if (best < 0) {
            // Chain 269 fix 4: every slot of THIS device's ring is in_use -- genuinely
            // exhausted (as opposed to a per-call cudaMalloc failure below). Log the
            // ring's own state once so a leaked reference shows up immediately.
            std::string ring_state;
            for (int i = 0; i < n; ++i) {
                const ml8_radiance_scratch_slot & s = ring[i];
                if (!ring_state.empty()) ring_state += ", ";
                ring_state += "slot" + std::to_string(base + i) + "[in_use=" + (s.in_use ? "1" : "0") +
                              " refcount=" + std::to_string(s.refcount) +
                              " capacity=" + std::to_string(s.capacity) + "]";
            }
            ml8_4_radiance_fuse_log_once("bug-ring-exhausted",
                "ml8-4 radiance BUG (chain 269): scratch-slot ring exhausted on device " + std::to_string(dev) +
                " (all " + std::to_string(n) + " slots in_use) -- " + ring_state);
            return -1;
        }
        ml8_radiance_scratch_slot & slot = ring[best];
        if (slot.ptr) {
            g_ml8_radiance_retired_scratch.push_back(slot.ptr); // never freed, see above
            slot.ptr      = nullptr;
            slot.capacity = 0;
        }
        void *      p   = nullptr;
        cudaError_t err = cudaMalloc(&p, bytes);
        if (err != cudaSuccess) {
            (void) cudaGetLastError(); // clear the sticky error -- an alloc failure is a normal decline here
            return -1;
        }
        // MAD-LAB 2026-09-20 diag: this cudaMalloc bypasses ggml_cuda_device_malloc
        // (thread_local ring, never freed on growth -- see g_ml8_radiance_retired_scratch
        // above), so WP_ALLOC_LOG=1 never saw it before this line. Log it so a run that
        // shows unexplained per-round VRAM growth can confirm or rule that out.
        wp_alloc_log("ml8_radiance_scratch_grow", dev, bytes, 0);
        slot.ptr      = p;
        slot.capacity = bytes;
    }
    ring[best].in_use   = true;
    ring[best].refcount = refcount;
    return base + best;
}
// Chain 243 addendum: claiming for a y_out-bearing plan reserves the slot
// for TWO independent copies (the qrot's own A_tiled+a_scale region AND
// mul's/mul_gate's y_out region) that fire at two different, unrelated
// node turns -- the slot can only truly go back on the free list once BOTH
// have happened. `refcount` defaults to 1 (the single-copy case, e.g.
// B_SPLIT or a single-use mul); pattern A/C pass 2 when y_out is needed.
static void ml8_radiance_release_scratch_slot(int idx) {
    if (idx < 0) {
        return;
    }
    ml8_radiance_scratch_slot & slot = ml8_radiance_slot(idx);
    if (--slot.refcount <= 0) {
        slot.in_use   = false;
        slot.refcount = 0;
    }
}

// One outstanding copy per (slot, destination) pair: the slot already holds
// the FINISHED bytes (the kernel ran at head-detection time, not deferred)
// -- all that's left, at the destination tensor's own normal cgraph turn,
// is the D2D copy from `slot.ptr + offset` for `bytes`, then releasing the
// slot (see refcount above). Two plans can share one slot: `dst == qrot`
// (offset 0, the A_tiled+a_scale region, `is_qrot` true -- also sets
// ML8_QROT_FLAG_TILED) and, when y_out is needed, `dst == mul`/`mul_gate`
// (the region right after, `is_qrot` false -- just the copy, no flag).
// Keyed by the destination tensor pointer in `g_ml8_radiance_plans` below;
// cleared alongside g_fused_qrot_skip at the start of each graph compute.
struct ml8_radiance_plan {
    int    slot;
    size_t offset;
    size_t bytes;
    bool   is_qrot;
    // Chain 269: the OTHER plan sharing this same slot (qrot's plan points
    // at mul's/mul_gate's tensor when both share a slot; null otherwise).
    // Only ever set on the qrot-side plan -- mul's own turn always comes
    // first in cgraph order, so qrot is the only side that can usefully
    // act as a backstop if its sibling's own turn never fired. See
    // ggml_cuda_try_ml8_radiance_exec_copy.
    const ggml_tensor * sibling = nullptr;
};
static thread_local std::unordered_map<const ggml_tensor *, ml8_radiance_plan> g_ml8_radiance_plans;

// Chain 269 backstop: force a y_out sibling's still-pending copy (see exec_copy).
static void ml8_radiance_force_sibling(ggml_backend_cuda_context * cuda_ctx, const ml8_radiance_plan & plan,
                                       const ggml_tensor * node) {
    auto sib_it = g_ml8_radiance_plans.find(plan.sibling);
    if (sib_it != g_ml8_radiance_plans.end()) {
        const ml8_radiance_plan sib_plan = sib_it->second;
        g_ml8_radiance_plans.erase(sib_it);
        ggml_tensor * sib_node = const_cast<ggml_tensor *>(plan.sibling);
        GGML_ASSERT(sib_plan.slot >= 0 && (size_t) sib_plan.slot < ML8_RADIANCE_SLOT_COUNT);
        const ml8_radiance_scratch_slot & sib_slot_info = ml8_radiance_slot(sib_plan.slot);
        const uint8_t * sib_src = (const uint8_t *) sib_slot_info.ptr + sib_plan.offset;
        GGML_ASSERT(sib_src != nullptr && sib_slot_info.ptr != nullptr &&
                    sib_plan.offset + sib_plan.bytes <= sib_slot_info.capacity &&
                    "ml8-4 radiance exec_copy backstop: sibling plan offset/bytes do not fit the slot");
        CUDA_CHECK(cudaMemcpyAsync(sib_node->data, sib_src, sib_plan.bytes, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
        ml8_radiance_release_scratch_slot(sib_plan.slot);
        if (sib_plan.is_qrot) {
            ggml_set_op_params_i32(sib_node, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
        }
        g_fused_qrot_skip.insert(sib_node);
        ml8_4_radiance_fuse_log_once(
            std::string("bug-plan-backstop-") + ml8_radiance_tname(sib_node),
            "ml8-4 radiance BUG (chain 269): '" + std::string(ml8_radiance_tname(sib_node)) +
            "' plan never fired at its own cgraph turn -- forced here instead, at its sibling '" +
            std::string(ml8_radiance_tname(node)) + "'s own turn, to avoid leaking its scratch-slot reference");
    }
}

// Called from ggml_cuda_try_fuse for EVERY node (cheap map lookup) while the
// radiance fuse is enabled: if a copy plan was registered for THIS node's
// own tensor (by pattern A/C/B_SPLIT's detection, at the chain's head,
// keyed either by the qrot itself or -- for a y_out-bearing chain -- by the
// multi-use MUL/mul_gate too), copy the finished bytes from scratch into
// this node's own dst buffer now (this IS the one point that buffer is
// guaranteed to be the right, live allocation: qrot's own turn for the
// qrot-copy, mul's/mul_gate's own turn for the y_out-copy), mark the node
// skipped (its own plain dispatch -- FP8_QUANT_ROT's quant kernel, or MUL's
// elementwise multiply -- must not also run and clobber what we just
// copied), and release the slot's reference. Returns 0 always (the actual
// "don't dispatch me" signal goes through g_fused_qrot_skip, checked by the
// main loop both before AND after calling ggml_cuda_try_fuse -- returning a
// nonzero COUNT here would skip whatever node happens to sit right after
// this one in cgraph order, e.g. the qrot's own consumer ML8_MUL_MAT: chain
// 242's garbage).
// Qrot plans without a y_out sibling skip the scratch->qrot D2D copy entirely: at the
// qrot's turn its data pointer is pointed at the scratch slot itself, so its consumers
// (the ML8_MUL_MAT GEMMs right after it) read the finished TILED bytes in place. The
// slot stays claimed and the original pointer is restored once the last consumer has
// been dispatched (or at the end of the graph compute, whichever comes first). Saves
// one copy per GEMM input group per layer per ubatch (~175 ms per 16k prefill on the
// R9700, Qwen3.8-27B ml8-4). MT_ML8_4_RADIANCE_REDIRECT=0 restores the copy.
struct ml8_radiance_redirect {
    void * orig;
    int    slot;
    int    remaining; // consumers still to be dispatched
};
static thread_local std::unordered_map<ggml_tensor *, ml8_radiance_redirect> g_ml8_radiance_redirects;

static bool ml8_4_radiance_redirect_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("MT_ML8_4_RADIANCE_REDIRECT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

static void ml8_radiance_redirect_restore(ggml_tensor * t, const ml8_radiance_redirect & r) {
    t->data = r.orig;
    ml8_radiance_release_scratch_slot(r.slot);
}

// After `node` has been dispatched: count it against every redirected source it reads.
static void ml8_radiance_redirect_note_consumer(const ggml_tensor * node) {
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        ggml_tensor * src = node->src[k];
        if (src == nullptr) {
            continue;
        }
        auto it = g_ml8_radiance_redirects.find(src);
        if (it != g_ml8_radiance_redirects.end() && --it->second.remaining <= 0) {
            ml8_radiance_redirect_restore(src, it->second);
            g_ml8_radiance_redirects.erase(it);
        }
    }
}

// Consumers fused into another node's launch are never dispatched themselves, so
// anything still redirected at the end of a graph compute is restored here.
static void ml8_radiance_redirect_restore_all() {
    for (auto & [t, r] : g_ml8_radiance_redirects) {
        ml8_radiance_redirect_restore(t, r);
    }
    g_ml8_radiance_redirects.clear();
}

static int ggml_cuda_try_ml8_radiance_exec_copy(
        ggml_backend_cuda_context * cuda_ctx, ggml_tensor * node,
        const ggml_cgraph * cgraph = nullptr, int node_idx = -1) {
    auto it = g_ml8_radiance_plans.find(node);
    if (it == g_ml8_radiance_plans.end()) {
        return 0;
    }
    const ml8_radiance_plan plan = it->second;
    g_ml8_radiance_plans.erase(it);

    // Chain 266: a plan registered with the wrong offset for the slot's
    // ACTUAL layout (e.g. hardcoding "y_out always sits at qrot_bytes" when
    // qrot was actually written directly, so the slot holds ONLY y_out at
    // offset 0) reads/writes past the slot or off a null base -- catch it
    // here instead of letting hipMemcpyAsync fail with an opaque
    // "invalid argument" deep inside the driver.
    GGML_ASSERT(plan.slot >= 0 && (size_t) plan.slot < ML8_RADIANCE_SLOT_COUNT);
    const ml8_radiance_scratch_slot & slot_info = ml8_radiance_slot(plan.slot);
    const uint8_t * src = (const uint8_t *) slot_info.ptr + plan.offset;
    GGML_ASSERT(src != nullptr && slot_info.ptr != nullptr &&
                plan.offset + plan.bytes <= slot_info.capacity &&
                "ml8-4 radiance exec_copy: plan offset/bytes do not fit the slot's actual layout");
    if (plan.is_qrot && cgraph != nullptr && node_idx >= 0 &&
        ml8_4_radiance_redirect_enabled()) {
        int  n_consumers = 0;
        bool viewed      = false;
        bool to_tp_ar    = false; // TP_ALLREDUCE must read the real output, never a scratch alias
        for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * t = cgraph->nodes[j];
            if (t->view_src == node) {
                viewed = true; // a view would capture the original pointer -- keep the copy
                break;
            }
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (t->src[k] == node) {
                    ++n_consumers;
                    to_tp_ar = to_tp_ar || t->op == GGML_OP_TP_ALLREDUCE;
                    break;
                }
            }
        }
        if (!viewed && !to_tp_ar && n_consumers > 0 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            // a y_out sibling still pending here gets its copy now, exactly as the copy path's
            // backstop below would; only the qrot's own bytes stay in the slot
            if (plan.sibling != nullptr) {
                ml8_radiance_force_sibling(cuda_ctx, plan, node);
            }
            g_ml8_radiance_redirects[node] = ml8_radiance_redirect{ node->data, plan.slot, n_consumers };
            node->data = const_cast<uint8_t *>(src);
            ggml_set_op_params_i32(node, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
            g_fused_qrot_skip.insert(node);
            g_ml8_4_radiance_qrot_redirect_count.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }
    }
    // y_out plans (the f32 normalized row a GDN in_proj norm also feeds to its non-ml8 ssm_ba
    // MUL_MAT) are redirected the same way instead of copied: at 4096 tokens that copy is 84 MB per
    // GDN layer, serialized between the qrot and the z GEMM. Only consumers that will actually be
    // dispatched count -- the fused qrot (pending plan) and already-skipped nodes never call
    // ml8_radiance_redirect_note_consumer, and counting them would pin the slot to graph end.
    // MT_ML8_4_RADIANCE_REDIRECT_YOUT=1 enables it.
    static const bool redirect_yout = [] {
        const char * e = std::getenv("MT_ML8_4_RADIANCE_REDIRECT_YOUT");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!plan.is_qrot && redirect_yout && cgraph != nullptr && node_idx >= 0 &&
        ml8_4_radiance_redirect_enabled()) {
        int  n_consumers = 0;
        bool viewed      = false;
        bool to_tp_ar    = false; // TP_ALLREDUCE must read the real output, never a scratch alias
        for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->view_src == node) {
                viewed = true;
                break;
            }
            bool reads = false;
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (t->src[k] == node) {
                    reads = true;
                    break;
                }
            }
            if (!reads || g_fused_qrot_skip.count(t) || g_ml8_radiance_plans.count(t)) {
                continue;
            }
            to_tp_ar = to_tp_ar || t->op == GGML_OP_TP_ALLREDUCE;
            ++n_consumers;
        }
        if (!viewed && !to_tp_ar && n_consumers > 0 && !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            g_ml8_radiance_redirects[node] = ml8_radiance_redirect{ node->data, plan.slot, n_consumers };
            node->data = const_cast<uint8_t *>(src);
            g_fused_qrot_skip.insert(node);
            return 0;
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(node->data, src, plan.bytes, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    ml8_radiance_release_scratch_slot(plan.slot);
    if (plan.is_qrot) {
        ggml_set_op_params_i32(node, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
    }
    g_fused_qrot_skip.insert(node);

    // Chain 269 backstop: `plan.sibling` is only ever set on the qrot-side
    // plan of a y_out-bearing chain (see pattern A/C's commit blocks). mul's
    // /mul_gate's own turn always comes first in cgraph order, so by the
    // time we're here (qrot's turn) it should already have fired and erased
    // itself from the map. If it is STILL present, its own turn never
    // consumed it -- an unrelated fusion's contiguous skip could have
    // jumped over its index, or some other ordering accident raced it --
    // force it now instead of leaking its half of this slot's refcount
    // forever (chain 269 journal: "no free scratch slot" by ~layer 9, the
    // 4-slot ring silently exhausted one leaked reference at a time).
    if (plan.sibling != nullptr) {
        ml8_radiance_force_sibling(cuda_ctx, plan, node);
        // Both halves of this slot's refcount are now accounted for --
        // either both fired naturally, or the second was just forced above
        // (or is still held by a y_out redirect, released at its last consumer).
        int held_by_redirect = 0;
        for (const auto & [t, r] : g_ml8_radiance_redirects) {
            held_by_redirect += r.slot == plan.slot;
        }
        GGML_ASSERT(ml8_radiance_slot(plan.slot).refcount == held_by_redirect &&
                    "ml8-4 radiance: y_out-sharing slot's refcount did not reach 0 after both plans were consumed");
    }
    return 0;
}

// MT_ML8_4_RADIANCE_VERIFY=1: registered instead of the real copy plan(s)
// above -- everything a pattern needs to compare its own scratch result
// against the plain path's independently-computed result at the qrot's own
// turn, plus the diagnostic values requested (shapes, strides, pointers).
// `yout_ref`/`residual_ref` are null when that pattern/site has none.
struct ml8_radiance_verify_plan {
    std::string site;
    int         slot;
    int32_t     M = 0, K = 0;
    int32_t     a_dim = 0, b_dim = 0, rot_kind = 0;
    float       eps = 0.0f;
    int32_t     head_dim = 0, n_heads = 0; // pattern C only; 0 elsewhere
    const void * o_ptr    = nullptr;
    const void * z_ptr    = nullptr; // pattern C only
    const void * normw_ptr = nullptr;
    size_t       z_nb1 = 0, z_nb2 = 0; // pattern C only
    ggml_tensor * yout_ref     = nullptr; // mul (A) or mul_gate (C); now ALWAYS set (chain 249 item 1)
    size_t        yout_offset  = 0;
    ggml_tensor * residual_ref = nullptr; // add, pattern A(add) only; null otherwise
    size_t        residual_offset = 0;

    // Chain 249 items 3/4: pure shape/structure diagnostics, no GPU access
    // needed -- printed as-is from these tensor pointers at report time.
    ggml_tensor * rms_t   = nullptr;
    ggml_tensor * mul_w_t = nullptr; // pattern C's MUL(norm_w); null for A (yout_ref itself plays that role)
    ggml_tensor * silu_t  = nullptr; // pattern C only
    ggml_tensor * qrot_t  = nullptr;
    int32_t        norm_w_ne0 = 0;
    int            silu_src_of_yout = -1; // which src index of yout_ref (mul_gate) is the SILU -- pattern C only
};
static thread_local std::unordered_map<const ggml_tensor *, ml8_radiance_verify_plan> g_ml8_radiance_verify_plans;

static std::string ml8_radiance_ptr_str(const void * p) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%p", p);
    return std::string(buf);
}

static std::string ml8_radiance_ne_str(const ggml_tensor * t) {
    if (!t) return "(null)";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "(%lld,%lld,%lld,%lld)",
                  (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
    return std::string(buf);
}

// Chain 249 item 1: float-precision comparison of the y_out/residual fp32
// [K,M] region -- max |diff|, max relative diff (|diff|/|ref|, guarding a
// near-zero denominator), how many elements exceed 1e-3 relative diff, and
// the first 8 floats of row 0 and row 1 from both sides (a per-row SCALE
// error shows up here as a near-constant ratio across all 8 -- eyeballable).
static void ml8_radiance_verify_append_float_diff(
        const char * label, const void * slot_ptr, size_t slot_off, const ggml_tensor * ref,
        int32_t M, int32_t K, std::string & out) {
    const size_t n = (size_t) M * (size_t) K;
    std::vector<float> ours(n), theirs(n);
    CUDA_CHECK(cudaMemcpy(ours.data(), (const uint8_t *) slot_ptr + slot_off, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(theirs.data(), ref->data, n * sizeof(float), cudaMemcpyDeviceToHost));
    float  max_abs = 0.0f, max_rel = 0.0f;
    size_t cnt_rel = 0;
    for (size_t i = 0; i < n; ++i) {
        const float d  = ours[i] - theirs[i];
        const float ad = d < 0.0f ? -d : d;
        max_abs        = std::max(max_abs, ad);
        const float ref_abs = theirs[i] < 0.0f ? -theirs[i] : theirs[i];
        const float rel      = ref_abs > 1e-12f ? ad / ref_abs : ad;
        max_rel               = std::max(max_rel, rel);
        if (rel > 1e-3f) ++cnt_rel;
    }
    out += std::string(label) + " max|diff|=" + std::to_string(max_abs) + " max_rel_diff=" + std::to_string(max_rel) +
           " elems_rel>1e-3=" + std::to_string(cnt_rel) + "/" + std::to_string(n) + "; ";
    auto append_row = [&](int32_t row) {
        out += std::string(label) + " row" + std::to_string(row) + " ours=[";
        for (int32_t k = 0; k < 8 && k < K; ++k) {
            out += std::to_string(ours[(size_t) row * (size_t) K + k]) + (k < 7 && k + 1 < K ? "," : "");
        }
        out += "] theirs=[";
        for (int32_t k = 0; k < 8 && k < K; ++k) {
            out += std::to_string(theirs[(size_t) row * (size_t) K + k]) + (k < 7 && k + 1 < K ? "," : "");
        }
        out += "]; ";
    };
    append_row(0);
    if (M > 1) append_row(1);
}

// MAD_USE_R4D_GDN_RAW_OUT=1 follow-up: pattern C's own _r4d-vs-plain cross-check compares two
// scratch buffers this function ALREADY computed on-device (unlike ml8_radiance_verify_append_
// float_diff above, whose `theirs` side is a real ggml_tensor's ->data) -- these two variants take
// raw device pointers on both sides instead.
static void ml8_radiance_verify_append_raw_diff(
        const char * label, const void * a, const void * b, size_t n_bytes, std::string & out) {
    std::vector<uint8_t> ha(n_bytes), hb(n_bytes);
    CUDA_CHECK(cudaMemcpy(ha.data(), a, n_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), b, n_bytes, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < n_bytes; ++i) {
        if (ha[i] != hb[i]) ++diffs;
    }
    out += std::string(label) + " byte_diffs=" + std::to_string(diffs) + "/" + std::to_string(n_bytes) + "; ";
}

static void ml8_radiance_verify_append_float_diff_raw(
        const char * label, const float * a, const float * b, size_t n, std::string & out) {
    std::vector<float> ha(n), hb(n);
    CUDA_CHECK(cudaMemcpy(ha.data(), a, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), b, n * sizeof(float), cudaMemcpyDeviceToHost));
    float  max_abs = 0.0f, max_rel = 0.0f;
    size_t cnt_rel = 0;
    for (size_t i = 0; i < n; ++i) {
        const float d  = ha[i] - hb[i];
        const float ad = d < 0.0f ? -d : d;
        max_abs        = std::max(max_abs, ad);
        const float ref_abs = hb[i] < 0.0f ? -hb[i] : hb[i];
        const float rel      = ref_abs > 1e-12f ? ad / ref_abs : ad;
        max_rel               = std::max(max_rel, rel);
        if (rel > 1e-3f) ++cnt_rel;
    }
    out += std::string(label) + " max|diff|=" + std::to_string(max_abs) + " max_rel_diff=" + std::to_string(max_rel) +
           " elems_rel>1e-3=" + std::to_string(cnt_rel) + "/" + std::to_string(n) + "; ";
}

// Called from ggml_cuda_try_fuse for every node while MT_ML8_4_RADIANCE_VERIFY=1:
// if a verify plan is pending for THIS node (always the qrot -- registered
// by pattern A/C/B_SPLIT's detection at the chain's head), run the qrot's
// OWN plain dispatch ourselves right here (ggml_cuda_compute_node_now --
// ggml_cuda_try_fuse is normally called BEFORE the main loop's own normal
// dispatch, so "after the plain qrot op has run" has to happen inside this
// hook), then diff our scratch against whatever it produced, print the
// report, and mark the node skipped so the main loop doesn't dispatch it a
// second time. Nothing about the graph's real result is touched.
static int ggml_cuda_try_ml8_radiance_exec_verify(ggml_backend_cuda_context * cuda_ctx, ggml_tensor * qrot) {
    auto it = g_ml8_radiance_verify_plans.find(qrot);
    if (it == g_ml8_radiance_verify_plans.end()) {
        return 0;
    }
    const ml8_radiance_verify_plan plan = it->second;
    g_ml8_radiance_verify_plans.erase(it);

    (void) ggml_cuda_compute_node_now(*cuda_ctx, qrot);
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    const bool plain_tiled =
        (ggml_get_op_params_i32(qrot, ML8_QROT_OP_PARAM_FLAGS) & ML8_QROT_FLAG_TILED) != 0;

    std::string report = "[verify] " + plan.site + ": M=" + std::to_string(plan.M) + " K=" + std::to_string(plan.K);
    if (plan.head_dim) {
        report += " head_dim=" + std::to_string(plan.head_dim) + " n_heads=" + std::to_string(plan.n_heads);
    }
    report += " a_dim=" + std::to_string(plan.a_dim) + " b_dim=" + std::to_string(plan.b_dim) +
              " kind=" + std::to_string(plan.rot_kind) + " eps=" + std::to_string(plan.eps);
    if (plan.z_ptr) {
        report += " z_nb1=" + std::to_string(plan.z_nb1) + " z_nb2=" + std::to_string(plan.z_nb2);
    }
    report += " o_ptr=" + ml8_radiance_ptr_str(plan.o_ptr) + " z_ptr=" + ml8_radiance_ptr_str(plan.z_ptr) +
              " normw_ptr=" + ml8_radiance_ptr_str(plan.normw_ptr) + "; ";

    // Chain 249 items 3/4: shape/structure diagnostics -- pure host-side
    // metadata, no GPU access.
    report += "shapes: rms=" + ml8_radiance_ne_str(plan.rms_t);
    if (plan.mul_w_t) report += " mul_w=" + ml8_radiance_ne_str(plan.mul_w_t);
    if (plan.silu_t) report += " silu=" + ml8_radiance_ne_str(plan.silu_t);
    report += " yout_ref(mul/mul_gate)=" + ml8_radiance_ne_str(plan.yout_ref) +
              " qrot=" + ml8_radiance_ne_str(plan.qrot_t) + " norm_w_ne0=" + std::to_string(plan.norm_w_ne0);
    if (plan.silu_src_of_yout >= 0) {
        report += " silu_is_src[" + std::to_string(plan.silu_src_of_yout) + "]_of_yout_ref";
    }
    if (plan.rms_t && plan.rms_t->src[0]) {
        const ggml_tensor * s0 = plan.rms_t->src[0];
        report += " rms->src[0]_op=" + std::string(ggml_op_name(s0->op)) +
                   " rms->src[0]->view_src_op=" + std::string(s0->view_src ? ggml_op_name(s0->view_src->op) : "(none)");
    }
    report += "; ";

    void * slot_ptr = ml8_radiance_slot(plan.slot).ptr;
    if (!plain_tiled) {
        report += "plain path did NOT produce TILED layout (MT_ML8_4_QROT_TILED off, or the shape declined "
                   "there) -- skipping the A/a_scale byte compare (layouts differ, not comparable); ";
    } else {
        const size_t a_bytes = (size_t) plan.M * (size_t) plan.K;
        std::vector<uint8_t> ours(a_bytes + (size_t) plan.M * sizeof(float));
        std::vector<uint8_t> theirs(ours.size());
        CUDA_CHECK(cudaMemcpy(ours.data(), slot_ptr, ours.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(theirs.data(), qrot->data, theirs.size(), cudaMemcpyDeviceToHost));
        size_t a_diff = 0, first_diff = SIZE_MAX;
        std::vector<uint8_t> row_diff((size_t) plan.M, 0);
        for (size_t i = 0; i < a_bytes; ++i) {
            if (ours[i] != theirs[i]) {
                ++a_diff;
                if (first_diff == SIZE_MAX) first_diff = i;
                row_diff[i / (size_t) plan.K] = 1;
            }
        }
        size_t rows_diff = 0;
        for (uint8_t d : row_diff) rows_diff += d;
        const float * our_scale   = (const float *) (ours.data() + a_bytes);
        const float * their_scale = (const float *) (theirs.data() + a_bytes);
        float max_scale_diff = 0.0f;
        for (int32_t m = 0; m < plan.M; ++m) {
            const float d = our_scale[m] - their_scale[m];
            max_scale_diff = std::max(max_scale_diff, d < 0.0f ? -d : d);
        }
        report += "A bytes differ " + std::to_string(a_diff) + "/" + std::to_string(a_bytes);
        if (first_diff != SIZE_MAX) {
            report += ", first diff at byte " + std::to_string(first_diff) + " (row " +
                       std::to_string(first_diff / (size_t) plan.K) + ")";
        }
        report += ", a_scale max diff " + std::to_string(max_scale_diff) + ", rows with any diff " +
                   std::to_string(rows_diff) + "/" + std::to_string(plan.M) + "; ";

        // Chain 249 item 2: raw first-few values from both sides, row 0.
        report += "a_scale[0..3] fused=[";
        for (int32_t m = 0; m < 4 && m < plan.M; ++m) report += std::to_string(our_scale[m]) + (m < 3 ? "," : "");
        report += "] plain=[";
        for (int32_t m = 0; m < 4 && m < plan.M; ++m) report += std::to_string(their_scale[m]) + (m < 3 ? "," : "");
        report += "]; A[0][0..7] fused=[";
        for (int32_t k = 0; k < 8 && k < plan.K; ++k) report += std::to_string((int) ours[k]) + (k < 7 ? "," : "");
        report += "] plain=[";
        for (int32_t k = 0; k < 8 && k < plan.K; ++k) report += std::to_string((int) theirs[k]) + (k < 7 ? "," : "");
        report += "]; ";
    }

    // Chain 249 item 1: y_out is now ALWAYS computed into scratch (see the
    // pattern bodies), so this always runs when the pattern has a
    // norm*w/gated stage at all -- comparing it isolates whether the
    // norm/gate stage or the rotate/quant stage produced a wrong result.
    if (plan.yout_ref != nullptr) {
        ml8_radiance_verify_append_float_diff("y_out", slot_ptr, plan.yout_offset, plan.yout_ref, plan.M, plan.K, report);
    }
    if (plan.residual_ref != nullptr) {
        ml8_radiance_verify_append_float_diff("residual", slot_ptr, plan.residual_offset, plan.residual_ref, plan.M, plan.K, report);
    }

    ml8_4_radiance_fuse_log_once("verify-" + plan.site, report);

    ml8_radiance_release_scratch_slot(plan.slot);
    g_fused_qrot_skip.insert(qrot); // already ran it above -- the main loop must not dispatch it again
    return 0;
}

static int g_ml8_4_radiance_pattern_a_count = 0;
static int g_ml8_4_radiance_pattern_b_count = 0;
static int g_ml8_4_radiance_pattern_c_count = 0;
static std::atomic<int64_t> g_ml8_4_pair_fused_count{0};

int64_t ggml_backend_cuda_ml8_radiance_fused_count(int pattern) {
    switch (pattern) {
        case 0: return g_ml8_4_radiance_pattern_a_count;
        case 1: return g_ml8_4_radiance_pattern_b_count;
        case 2: return g_ml8_4_radiance_pattern_c_count;
        case 3: return g_ml8_4_radiance_qrot_redirect_count.load(std::memory_order_relaxed);
        default: return 0;
    }
}

int64_t ggml_backend_cuda_ml8_4_pair_fused_count(void) {
    return g_ml8_4_pair_fused_count.load(std::memory_order_relaxed);
}

// ML8_RAD_COUNT=1: one stderr line per fused pattern instance ("ML8RAD <A|B|C> <running count>"),
// so a run's fusion counts per step can be read off the log. Off by default (no output).
static bool ml8_rad_count_enabled() {
    static const bool on = [] { const char * e = std::getenv("ML8_RAD_COUNT"); return e != nullptr && e[0] == '1'; }();
    return on;
}

// Pattern A. `anchor_idx` (the chain's HEAD) is either an ADD node
// (residual form) or a RMS_NORM node (no-residual form, e.g. first layer,
// or the fallback call at the RMS_NORM's own index -- see the trigger
// site). DETECTION ONLY (chain-227 rework): no kernel runs here. On success
// this registers a deferred ml8_radiance_plan keyed by the qrot tensor
// (executed later, at the qrot's own normal turn, by
// ggml_cuda_try_ml8_radiance_exec_copy) and marks every matched node
// (head, RMS_NORM if via ADD, MUL) skipped via g_fused_qrot_skip -- the
// qrot itself is NOT marked skipped, it still runs (just not its plain
// dispatch). Returns nonzero purely as an internal "did this fire" signal
// for the trigger site; 0 to decline (no side effects; every decline path
// logs the concrete reason, or is a documented silent not-applicable/hand-off).
static int ggml_cuda_try_ml8_radiance_pattern_a(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int anchor_idx) {
    ggml_tensor * anchor = cgraph->nodes[anchor_idx];
    const bool    has_add = anchor->op == GGML_OP_ADD;
    ggml_tensor * add     = has_add ? anchor : nullptr;
    std::string   why;
    std::vector<int> matched; // every real node this plan accounts for (the span-check's allow-list)

    // Hop 1: anchor -> RMS_NORM (only meaningful for the residual-add form;
    // the no-residual form's anchor IS already the RMS_NORM).
    ggml_tensor * rms;
    int            rms_idx;
    if (has_add) {
        // Production chain 226: the residual sum is NORMALLY consumed by
        // BOTH the norm AND the next layer's own residual add -- that's not
        // an edge case, it's the common case. The add-variant kernel
        // (rdna4_ml8_qrot_add_tiled) already has residual_out for exactly
        // this (written when the deferred plan runs, based on ADD's own
        // independent use-count/OUTPUT-flag check below), so tolerate add
        // having more than one use here the same way pattern A's own MUL
        // hop already tolerates it. (ADD's own "other consumer" doesn't need
        // the rule-1 after-qrot check -- it's always the NEXT layer's own
        // residual add, structurally guaranteed to run later.)
        bool add_has_other_consumer = false; // informational only -- residual_out's own check below is independent
        rms_idx = ml8_radiance_find_op_multiuse(cgraph, add, anchor_idx, cgraph->n_nodes - 1,
                                                 GGML_OP_RMS_NORM, &why, &add_has_other_consumer);
        if (rms_idx < 0 || cgraph->nodes[rms_idx]->op != GGML_OP_RMS_NORM) {
            // Task 3: an ADD feeding straight into a UNARY (e.g. GDN's a =
            // dt_bias + a_raw -> softplus gate-prep branch) is structurally
            // never going to reach an RMS_NORM -- it isn't an ml8 input-norm
            // site at all, so don't spam a decline for it.
            if (rms_idx >= 0 && cgraph->nodes[rms_idx]->op == GGML_OP_UNARY) {
                return 0;
            }
            // Chain 243 item 4b: when our own bounded walk found no
            // consumer at all, name the ADD's ACTUAL (unconstrained) real
            // consumer -- diagnostic only, not part of the fusion decision
            // -- so it's clear whether this is a too-short search window or
            // genuinely not-applicable.
            const std::string detail =
                rms_idx < 0 ? (why + " -- " + ml8_radiance_describe_any_consumer(cgraph, add))
                            : ("found " + std::string(ggml_op_name(cgraph->nodes[rms_idx]->op)) + " '" +
                               ml8_radiance_tname(cgraph->nodes[rms_idx]) + "' instead");
            ml8_4_radiance_fuse_log_once("decline-a-add-to-norm",
                "pattern A decline: ADD '" + std::string(ml8_radiance_tname(add)) +
                "' -> RMS_NORM not found (" + detail + ")");
            return 0;
        }
        rms = cgraph->nodes[rms_idx];
        matched.push_back(rms_idx);
    } else {
        rms     = anchor;
        rms_idx = anchor_idx;
    }

    // Hop 2: RMS_NORM -> MUL(norm_w).
    const int mul_idx = ml8_radiance_find_real_consumer(cgraph, rms, rms_idx, cgraph->n_nodes - 1, &why, &matched);
    if (mul_idx < 0 || cgraph->nodes[mul_idx]->op != GGML_OP_MUL) {
        // Task 3: a weightless RMS_NORM feeding a SCALE (the GDN q/k L2-norm
        // + scale path, e.g. 'q_conv_predelta') is not an ml8 input norm --
        // this fuse requires RMS_NORM -> MUL(norm_w) specifically. Not
        // applicable, not a decline: no log.
        if (mul_idx >= 0 && cgraph->nodes[mul_idx]->op == GGML_OP_SCALE) {
            return 0;
        }
        ml8_4_radiance_fuse_log_once("decline-a-norm-to-mul",
            "pattern A decline: RMS_NORM '" + std::string(ml8_radiance_tname(rms)) +
            "' -> MUL not found (" + (mul_idx < 0 ? why : ("found " + std::string(ggml_op_name(cgraph->nodes[mul_idx]->op)) + " '" + ml8_radiance_tname(cgraph->nodes[mul_idx]) + "' instead")) + ")");
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[mul_idx];
    // NOTE: mul_idx is pushed into `matched` (the head-time skip-list)
    // further down, AFTER we know whether y_out is needed -- when it is,
    // mul must NOT be pre-skipped at head time; its own normal turn is
    // where ggml_cuda_try_ml8_radiance_exec_copy runs the y_out copy (see
    // the tail of this function).
    ggml_tensor * norm_w = (mul->src[0] == rms) ? mul->src[1] : (mul->src[1] == rms ? mul->src[0] : nullptr);
    if (norm_w == nullptr) {
        ml8_4_radiance_fuse_log_once("decline-a-mul-operand",
            "pattern A decline: MUL '" + std::string(ml8_radiance_tname(mul)) + "' does not have RMS_NORM '" +
            std::string(ml8_radiance_tname(rms)) + "' as either operand (post-reshape identity mismatch)");
        return 0;
    }

    // Hop 3: MUL -> FP8_QUANT_ROT (an AWQ-scale MUL, if the model has one,
    // would land here as a REAL non-view op and correctly decline -- this
    // fuse has no AWQ-scale support). Chain 243 item 1: `mul` having
    // another use is the NORMAL case for a GDN in_proj norm (attn_norm
    // feeds both the qkvz qrot AND the ssm_alpha/ssm_beta MUL_MATs reading
    // the plain normalized row) -- handled via y_out, written into scratch
    // alongside A_tiled/a_scale and copied into mul->data at MUL'S OWN turn
    // (see the tail of this function and ggml_cuda_try_ml8_radiance_exec_copy).
    bool      mul_has_other_consumer = false;
    const int qrot_idx = ml8_radiance_find_op_multiuse(cgraph, mul, mul_idx, cgraph->n_nodes - 1,
                                                         GGML_OP_FP8_QUANT_ROT, &why, &mul_has_other_consumer);
    if (qrot_idx < 0 || cgraph->nodes[qrot_idx]->op != GGML_OP_FP8_QUANT_ROT) {
        // Chain 226 item (e): a second MUL here whose OTHER operand is a
        // SILU is pattern C's own site (the GDN output gated norm: MUL(norm_w)
        // -> MUL(gated_silu)) reached via pattern A's shared first two hops
        // (both patterns start RMS_NORM -> MUL(norm_w)). That's not a decline
        // for pattern A, it's a hand-off -- pattern C is tried separately on
        // the SAME rms_idx right after pattern A at the trigger site.
        if (qrot_idx >= 0 && cgraph->nodes[qrot_idx]->op == GGML_OP_MUL) {
            ggml_tensor * other_mul = cgraph->nodes[qrot_idx];
            ggml_tensor * other_operand =
                (other_mul->src[0] == mul) ? other_mul->src[1] : (other_mul->src[1] == mul ? other_mul->src[0] : nullptr);
            if (other_operand != nullptr && other_operand->op == GGML_OP_UNARY &&
                ggml_get_unary_op(other_operand) == GGML_UNARY_OP_SILU) {
                return 0; // silent hand-off to pattern C
            }
        }
        // Chain 243 item 4a: MUL -> ROPE is the q/k-norm site (RMSNorm
        // applied per-head to Q/K before rotary embedding) -- not an ml8
        // input norm at all, not a decline.
        if (qrot_idx >= 0 && cgraph->nodes[qrot_idx]->op == GGML_OP_ROPE) {
            return 0;
        }
        ml8_4_radiance_fuse_log_once("decline-a-mul-to-qrot",
            "pattern A decline: MUL '" + std::string(ml8_radiance_tname(mul)) +
            "' -> FP8_QUANT_ROT not found (" + (qrot_idx < 0 ? why : ("found " + std::string(ggml_op_name(cgraph->nodes[qrot_idx]->op)) + " '" + ml8_radiance_tname(cgraph->nodes[qrot_idx]) + "' instead -- e.g. an AWQ-scale MUL, which this fuse doesn't support")) + ")");
        return 0;
    }
    ggml_tensor * qrot = cgraph->nodes[qrot_idx];
    if (!mul_has_other_consumer) {
        matched.push_back(mul_idx);
    }

    // bf16 residual stream: the whole norm chain (and the residual add, checked below) is bf16;
    // the bf16-input kernels read it directly and write residual_out/y_out as bf16
    const bool      bf16_chain = rms->type == GGML_TYPE_BF16;
    const ggml_type chain_type = bf16_chain ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    if (rms->type != chain_type || rms->src[0]->type != chain_type || mul->type != chain_type ||
        qrot->type != GGML_TYPE_I8 ||
        !ggml_is_contiguous(rms->src[0]) || !ggml_is_contiguous(rms) || !ggml_is_contiguous(mul)) {
        ml8_4_radiance_fuse_log_once("decline-a-types",
            "pattern A decline (" + std::string(ml8_radiance_tname(rms)) + "): norm chain is neither all-f32 "
            "nor all-bf16, or non-contiguous");
        return 0;
    }
    if (norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
        norm_w->ne[0] != rms->ne[0] || ggml_nelements(norm_w) != norm_w->ne[0]) {
        ml8_4_radiance_fuse_log_once("decline-a-normw",
            "pattern A decline (" + std::string(ml8_radiance_tname(rms)) + "): norm weight '" +
            std::string(ml8_radiance_tname(norm_w)) + "' isn't a plain [K] f32 broadcast row");
        return 0;
    }

    const int32_t * pp    = (const int32_t *) qrot->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G = pp[3];
    const ggml_tensor * h_a = qrot->src[1];
    if (G != 0 || kind == GGML_FP8_QUANT_ROT_KIND_NONE) {
        ml8_4_radiance_fuse_log_once("decline-a-qrot",
            "pattern A decline (" + std::string(ml8_radiance_tname(qrot)) + "): FP8_QUANT_ROT is grouped (G=" +
            std::to_string(G) + ") or has no rotation (kind=" + std::to_string(kind) +
            ") -- rdna4_ml8_qrot_{add_,}tiled require G=0 and a Kronecker/block-Hadamard rotation");
        return 0;
    }
    const int32_t K = (int32_t) rms->ne[0];
    if ((int64_t) a_dim * (int64_t) b_dim != K || K % 16 != 0) {
        ml8_4_radiance_fuse_log_once("decline-a-kdim",
            "pattern A decline (" + std::string(ml8_radiance_tname(qrot)) + "): K=" + std::to_string(K) +
            " a_dim=" + std::to_string(a_dim) + " b_dim=" + std::to_string(b_dim) +
            " (a_dim*b_dim!=K, or K%16!=0 -- radiance's tiled A requirement)");
        return 0;
    }
    const int32_t M = (int32_t) (mul->ne[1] * mul->ne[2] * mul->ne[3]);
    if (M <= ggml_cuda_ml8_4_decode_band_max_m()) {
        return 0; // decode tile -- not worth logging, this fires every decode step
    }

    std::vector<ggml_tensor *> consumers;
    if (!ml8_4_radiance_collect_mul_mat_consumers(cgraph, qrot, ggml_node_get_use_count(cgraph, qrot_idx), consumers, &why)) {
        ml8_4_radiance_fuse_log_once("decline-a-consumers",
            "pattern A decline (" + std::string(ml8_radiance_tname(qrot)) + ", K=" + std::to_string(K) + "): " + why);
        return 0;
    }

    const bool   verify     = ml8_4_radiance_verify_enabled();
    // Chain 249 item 1: in verify mode, ALWAYS compute y_out into scratch
    // (not just when mul actually has another consumer) so it can be
    // compared against mul->data regardless -- isolates whether the
    // norm/gate stage or the rotate/quant stage is the one producing a
    // wrong result.
    if (verify && bf16_chain) {
        return 0; // the verify comparisons are f32-only
    }
    // bf16 residual stream: a GDN in_proj norm's other consumer is the f32 cast feeding the
    // beta/alpha GEMM. Write that f32 row straight into the cast's dst from this kernel and skip
    // both the bf16 y_out and the cast, which would otherwise read the bf16 row back to widen it.
    ggml_tensor * cast_f32 = nullptr;
    int           cast_idx = -1;
    if (bf16_chain && mul_has_other_consumer) {
        std::vector<int> others;
        bool             any_other = false;
        std::string      why_cast;
        ml8_radiance_find_op_multiuse(cgraph, mul, mul_idx, cgraph->n_nodes - 1, GGML_OP_FP8_QUANT_ROT,
                                      &why_cast, &any_other, &others);
        ggml_tensor * c = others.size() == 1 ? cgraph->nodes[others[0]] : nullptr;
        if (ml8_4_radiance_fuse_log_enabled()) {
            std::string d = "pattern A bf16 y_out->cast: " + std::to_string(others.size()) + " other reader(s)";
            for (int oi : others) {
                const ggml_tensor * o = cgraph->nodes[oi];
                d += std::string(" [") + ggml_op_name(o->op) + " '" + ml8_radiance_tname(o) + "' type=" + ggml_type_name(o->type) +
                     " src0==mul=" + std::to_string(o->src[0] == mul) + "]";
            }
            ml8_4_radiance_fuse_log_once("a-cast-cand-" + std::to_string(others.size()), d);
        }
        if (c != nullptr && c->op == GGML_OP_CPY && c->src[0] == mul && c->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(c) && ggml_nelements(c) == ggml_nelements(mul) && c->data != nullptr) {
            std::vector<int> scan = matched;
            scan.push_back(mul_idx);
            scan.push_back(others[0]);
            const ml8_byte_range cast_range = ml8_radiance_tensor_range(c);
            bool safe = ml8_radiance_span_untouched(cgraph, anchor_idx, others[0], scan, cast_range) &&
                        !ml8_radiance_ranges_overlap(cast_range, ml8_radiance_tensor_range(norm_w)) &&
                        !ml8_radiance_ranges_overlap(cast_range, ml8_radiance_raw_range(qrot->data, ml8_qrot_tiled_bytes(M, K)));
            if (add != nullptr) {
                for (const ggml_tensor * t : { (const ggml_tensor *) add->src[0], (const ggml_tensor *) add->src[1], (const ggml_tensor *) add }) {
                    safe = safe && !ml8_radiance_ranges_overlap(cast_range, ml8_radiance_tensor_range(t));
                }
            } else {
                safe = safe && !ml8_radiance_ranges_overlap(cast_range, ml8_radiance_tensor_range(rms->src[0]));
            }
            if (safe) {
                cast_f32 = c;
                cast_idx = others[0];
            }
            ml8_4_radiance_fuse_log_once(std::string("a-cast-") + (safe ? "taken" : "unsafe"),
                std::string("pattern A bf16 y_out->cast '") + ml8_radiance_tname(c) + "': " +
                (safe ? "fused (f32 row written into the cast's dst)" : "declined (a node between the head and the cast touches its range)"));
        }
    }
    const bool   need_yout  = (mul_has_other_consumer && cast_f32 == nullptr) || verify;
    if (cast_f32 != nullptr) {
        matched.push_back(mul_idx);  // its only other reader, the cast, is fed directly below
        matched.push_back(cast_idx);
    }
    float * const y_out_cast = cast_f32 != nullptr ? (float *) cast_f32->data : nullptr;
    const size_t qrot_bytes = ml8_qrot_tiled_bytes(M, K);
    const size_t yout_bytes = need_yout ? (size_t) M * (size_t) K * ggml_type_size(chain_type) : 0;
    const size_t resid_bytes = (verify && add != nullptr) ? (size_t) M * (size_t) K * sizeof(float) : 0;

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const void * h_a_data = h_a ? h_a->data : nullptr;

    // Chain 258: decide direct-vs-scratch BEFORE claiming anything -- never
    // in verify mode (verify must never touch the real buffers early; it
    // needs the plain path's OWN independent computation intact). See
    // ml8_radiance_direct_write_safe's own comment for the exact test.
    std::vector<ml8_byte_range> reads;
    reads.push_back(ml8_radiance_tensor_range(norm_w));
    if (h_a) reads.push_back(ml8_radiance_tensor_range(h_a));
    if (add != nullptr) {
        reads.push_back(ml8_radiance_tensor_range(add->src[0]));
        reads.push_back(ml8_radiance_tensor_range(add->src[1]));
    } else {
        reads.push_back(ml8_radiance_tensor_range(rms->src[0]));
    }
    const ml8_byte_range qrot_range = ml8_radiance_raw_range(qrot->data, qrot_bytes);
    const ml8_byte_range mul_range  = need_yout ? ml8_radiance_tensor_range(mul) : ml8_byte_range{};
    std::string why_direct;
    // Chain 267/268: `mul_idx` is only pushed into `matched` further down
    // (deferred until we know need_yout), but it is ALWAYS "ours" -- either
    // eagerly skipped (single-use) or lazily skipped via its own deferred
    // copy plan at its own turn (multi-use/y_out) -- never a genuinely
    // foreign node the interstitial span-scan should treat as unaccounted.
    // Scan with it included from the start so the safety check's verdict
    // doesn't depend on an ordering accident of when `matched` gets mul_idx.
    std::vector<int> matched_for_scan = matched;
    matched_for_scan.push_back(mul_idx);
    const bool direct_enabled = ml8_4_radiance_direct_enabled();
    const bool qrot_direct = direct_enabled && !verify && ml8_radiance_direct_write_safe(
        cgraph, anchor_idx, qrot_idx, matched_for_scan, qrot_range, reads,
        need_yout ? std::vector<ml8_byte_range>{ mul_range } : std::vector<ml8_byte_range>{}, &why_direct);
    const bool yout_direct = direct_enabled && !verify && need_yout && ml8_radiance_direct_write_safe(
        cgraph, anchor_idx, qrot_idx, matched_for_scan, mul_range, reads, { qrot_range }, &why_direct);

    const size_t qrot_scratch_bytes = qrot_direct ? 0 : qrot_bytes;
    const size_t yout_scratch_bytes = (need_yout && !yout_direct) ? yout_bytes : 0;
    const size_t total_scratch      = qrot_scratch_bytes + yout_scratch_bytes + resid_bytes;
    // Chain 271: refcount must equal the number of plans that will ACTUALLY
    // be registered against this slot, not just "y_out is present at all".
    // The old `(need_yout && !yout_direct) ? 2 : 1` claimed 2 references
    // whenever y_out used scratch, even when qrot was ALSO direct (so qrot
    // never gets a plan of its own) -- that slot only ever has ONE plan
    // (mul's y_out copy) to release it, so the refcount could never reach
    // 0 and the slot stayed in_use forever (chain 271 journal: 4/4 slots
    // stuck at refcount=1, all y_out-only capacities). In verify mode the
    // slot is a single unit released once by ggml_cuda_try_ml8_radiance_
    // exec_verify regardless of how many regions it holds, so that case
    // keeps its own fixed refcount of 1.
    const int qrot_plans  = qrot_direct ? 0 : 1;
    const int yout_plans  = (need_yout && !yout_direct) ? 1 : 0;
    const int refcount = verify ? 1 : (qrot_plans + yout_plans);
    int slot = -1;
    if (total_scratch > 0) {
        GGML_ASSERT(refcount > 0 && "ml8-4 radiance: claiming a scratch slot with a zero refcount would leak it forever");
        slot = ml8_radiance_claim_scratch_slot(total_scratch, refcount);
        if (slot < 0) {
            ml8_4_radiance_fuse_log_once("decline-a-noslot",
                "pattern A decline (" + std::string(ml8_radiance_tname(qrot)) + "): no free scratch slot for " +
                std::to_string(total_scratch) + " bytes -- too many ml8-4 radiance chains in flight, or the "
                "allocation failed");
            return 0;
        }
    }
    int plans_registered_for_slot = 0; // Chain 271: must equal `refcount` exactly once this chain commits
    // Chain 266: each region's SCRATCH offset must be tracked explicitly
    // (not assumed to be a fixed layout like "qrot always at 0, y_out
    // always at qrot_bytes") -- whichever regions actually land in scratch
    // pack from offset 0, in whatever order they're assigned below, and the
    // plan registered for each one (further down) must use ITS OWN actual
    // offset, not a hardcoded one that silently assumed qrot was also in
    // scratch.
    uint8_t * scratch_base   = slot >= 0 ? (uint8_t *) ml8_radiance_slot(slot).ptr : nullptr;
    size_t    scratch_cursor = 0;
    size_t    qrot_scratch_off = 0, yout_scratch_off = 0;
    uint8_t * a_tiled;
    if (qrot_direct) {
        a_tiled = (uint8_t *) qrot->data;
    } else {
        qrot_scratch_off = scratch_cursor;
        a_tiled          = scratch_base + scratch_cursor;
        scratch_cursor  += qrot_bytes;
    }
    float * a_scale = (float *) (a_tiled + ml8_qrot_tiled_scale_offset(M, K));
    float * y_out   = nullptr;
    if (need_yout) {
        if (yout_direct) {
            y_out = (float *) mul->data;
        } else {
            yout_scratch_off = scratch_cursor;
            y_out            = (float *) (scratch_base + scratch_cursor);
            scratch_cursor  += yout_bytes;
        }
    }
    float * resid_scratch = nullptr;
    size_t  resid_scratch_off = 0;
    if (resid_bytes) {
        resid_scratch_off = scratch_cursor;
        resid_scratch     = (float *) (scratch_base + scratch_cursor);
        scratch_cursor   += resid_bytes;
    }

    bool ok;
    if (add != nullptr) {
        // RC3 (chain 242 review): the fused add kernel reads both ADD
        // operands as dense float rows of exactly K; the earlier contiguity
        // checks only covered rms/mul. Release the slot and decline otherwise.
        for (int si = 0; si < 2; ++si) {
            const ggml_tensor * asrc = add->src[si];
            if (asrc == nullptr || asrc->type != chain_type || add->type != chain_type || !ggml_is_contiguous(asrc) ||
                asrc->ne[0] != K || ggml_nrows(asrc) != M || asrc->data == nullptr) {
                if (slot >= 0) {
                    ml8_radiance_release_scratch_slot(slot);
                    if (refcount > 1) ml8_radiance_release_scratch_slot(slot); // drop the 2nd ref
                }
                ml8_4_radiance_fuse_log_once("decline-a-add-src",
                    "pattern A(add) decline (" + std::string(ml8_radiance_tname(qrot)) + "): ADD src[" +
                    std::to_string(si) + "] '" + ml8_radiance_tname(asrc) + "' is not a contiguous f32 [K, M] tensor");
                return 0;
            }
        }
        // Normal mode: residual is consumed elsewhere iff ADD is a graph
        // output or has more than the one use we're about to fuse away --
        // add->data is allocated at the ADD's own position (the head), so
        // writing it here is exactly what the ADD's own dispatch would
        // have done. Verify mode: ADD runs normally regardless, so
        // residual_out must go to scratch (resid_scratch), never add->data.
        const bool need_residual_out = (add->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                        ggml_node_get_use_count(cgraph, anchor_idx) > 1;
        float * residual_out = verify ? resid_scratch : (need_residual_out ? (float *) add->data : nullptr);
        ok = bf16_chain
            ? rdna4_ml8_qrot_add_tiled_bf16res(
                add->src[0]->data, add->src[1]->data, residual_out,
                h_a_data, kind, a_dim, b_dim, (const float *) norm_w->data, eps,
                M, K, a_tiled, a_scale, cuda_ctx->stream(), y_out_cast ? y_out_cast : y_out,
                /*y_out_bf16=*/y_out_cast == nullptr)
            : rdna4_ml8_qrot_add_tiled(
                (const float *) add->src[0]->data, (const float *) add->src[1]->data, residual_out,
                h_a_data, kind, a_dim, b_dim, (const float *) norm_w->data, eps,
                M, K, a_tiled, a_scale, cuda_ctx->stream(), y_out);
    } else {
        ok = bf16_chain
            ? rdna4_ml8_qrot_tiled_bf16(
                rms->src[0]->data, h_a_data, kind, a_dim, b_dim,
                (const float *) norm_w->data, eps, M, K, a_tiled, a_scale, cuda_ctx->stream(),
                y_out_cast ? y_out_cast : y_out, /*y_out_bf16=*/y_out_cast == nullptr)
            : rdna4_ml8_qrot_tiled(
                (const float *) rms->src[0]->data, h_a_data, kind, a_dim, b_dim,
                (const float *) norm_w->data, eps, M, K, a_tiled, a_scale, cuda_ctx->stream(), y_out);
    }
    if (!ok) {
        if (slot >= 0) {
            ml8_radiance_release_scratch_slot(slot);
            if (refcount > 1) ml8_radiance_release_scratch_slot(slot); // drop the 2nd ref too
        }
        ml8_4_radiance_fuse_log_once("decline-a-kernel",
            "pattern A decline (" + std::string(ml8_radiance_tname(qrot)) + "): rdna4_ml8_qrot_{add_,}tiled itself "
            "declined M=" + std::to_string(M) + " K=" + std::to_string(K) + " a_dim=" + std::to_string(a_dim) +
            " b_dim=" + std::to_string(b_dim) + " kind=" + std::to_string(kind) +
            " -- if that shape looks legitimate, this is the quant kernel's own (a_dim,b_dim)/K "
            "dispatch-table coverage, not a graph-pattern-matching problem");
        return 0;
    }
    CUDA_CHECK(cudaGetLastError());

    if (verify) {
        ml8_radiance_verify_plan vplan;
        vplan.site          = "pattern A" + std::string(has_add ? "(add)" : "") + ": " +
                               ml8_radiance_site_label(ml8_radiance_tname(qrot));
        vplan.slot          = slot;
        vplan.M             = M;
        vplan.K             = K;
        vplan.a_dim         = a_dim;
        vplan.b_dim         = b_dim;
        vplan.rot_kind      = kind;
        vplan.eps           = eps;
        vplan.o_ptr         = add ? add->src[0]->data : rms->src[0]->data;
        vplan.normw_ptr     = norm_w->data;
        vplan.rms_t         = rms;
        vplan.qrot_t        = qrot;
        vplan.norm_w_ne0    = (int32_t) norm_w->ne[0];
        // y_out is now always computed (need_yout); always compare it,
        // regardless of whether mul ACTUALLY has another consumer.
        vplan.yout_ref    = mul;
        vplan.yout_offset = yout_scratch_off;
        if (add != nullptr) {
            vplan.residual_ref    = add;
            vplan.residual_offset = resid_scratch_off;
        }
        g_ml8_radiance_verify_plans[qrot] = vplan;
        // Do NOT mark anything skipped -- every original node (add/rms/mul
        // and qrot) must run its own normal dispatch for verify mode to
        // have something independent to compare against.
        return 1;
    }

    // Chain 258: commit whichever mode each target actually used. Direct
    // targets need no deferred plan at all -- the correct bytes are already
    // sitting in the real tensor's own buffer, so just flag/skip immediately
    // (qrot) or fold into the ordinary single-use skip (mul).
    if (qrot_direct) {
        ggml_set_op_params_i32(qrot, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
        g_fused_qrot_skip.insert(qrot);
        g_ml8_radiance_direct_writes.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_ml8_radiance_plans[qrot] = ml8_radiance_plan{ slot, qrot_scratch_off, qrot_bytes, /*is_qrot=*/true };
        g_ml8_radiance_scratch_writes.fetch_add(1, std::memory_order_relaxed);
        ++plans_registered_for_slot;
    }
    if (need_yout) {
        if (yout_direct) {
            matched.push_back(mul_idx); // correct value already in mul->data -- skip its own redundant dispatch
            g_ml8_radiance_direct_writes.fetch_add(1, std::memory_order_relaxed);
        } else {
            // Chain 266 fix: use THIS region's own scratch offset -- when
            // qrot is direct (writes straight to qrot->data), the slot
            // holds ONLY y_out (at offset 0), not "y_out after qrot_bytes".
            g_ml8_radiance_plans[mul] = ml8_radiance_plan{ slot, yout_scratch_off, yout_bytes, /*is_qrot=*/false };
            g_ml8_radiance_scratch_writes.fetch_add(1, std::memory_order_relaxed);
            ++plans_registered_for_slot;
            // Chain 269: if qrot ALSO ended up scratch, both plans share
            // this slot but fire at two different, independent node turns
            // (mul's own turn, always earlier in cgraph order, then qrot's).
            // Link qrot's plan -> mul so that if mul's own turn somehow
            // never consumes it (an unrelated fusion's contiguous skip
            // jumping over its index, or any other ordering accident), the
            // backstop in ggml_cuda_try_ml8_radiance_exec_copy forces it at
            // qrot's turn instead of leaking this slot's second reference
            // forever (chain 269 journal: ring exhausted by ~layer 9).
            auto qrot_plan_it = g_ml8_radiance_plans.find(qrot);
            if (qrot_plan_it != g_ml8_radiance_plans.end()) {
                qrot_plan_it->second.sibling = mul;
            }
        }
    }
    // Chain 271: the slot's claimed refcount must equal exactly the number
    // of plans just registered against it -- a mismatch (e.g. the old
    // "y_out present => refcount 2" rule, which over-counted whenever qrot
    // was direct and only the y_out plan actually existed) means the slot
    // can never fully release, permanently shrinking the 4-slot ring.
    if (slot >= 0) {
        GGML_ASSERT(plans_registered_for_slot == refcount &&
                    "ml8-4 radiance: number of plans registered against this slot does not match its claimed refcount");
    }
    ml8_radiance_mark_chain_skipped(cgraph, anchor, matched);

    ++g_ml8_4_radiance_pattern_a_count;
    if (ml8_rad_count_enabled()) fprintf(stderr, "ML8RAD A %d\n", g_ml8_4_radiance_pattern_a_count);
    // One line per SITE (not just once globally) so the journal shows which
    // of the ~6 ml8 GEMM sites per layer are actually covered.
    const std::string site = ml8_radiance_site_label(ml8_radiance_tname(qrot));
    ml8_4_radiance_fuse_log_once("fused-a-first-" + site,
        "pattern A" + std::string(has_add ? "(add)" : "") + ": " + site + " fused (RMS_NORM/MUL/FP8_QUANT_ROT '" +
        std::string(ml8_radiance_tname(qrot)) + "', K=" + std::to_string(K) + " -> " + std::to_string(consumers.size()) +
        " ML8_MUL_MAT consumer(s), qrot=" + std::string(qrot_direct ? "direct" : "scratch") +
        (need_yout ? (std::string(", y_out=") + (yout_direct ? "direct" : "scratch")) : "") +
        " [process totals: direct=" + std::to_string(g_ml8_radiance_direct_writes.load(std::memory_order_relaxed)) +
        " scratch=" + std::to_string(g_ml8_radiance_scratch_writes.load(std::memory_order_relaxed)) + "])");
    return 1; // internal "detected" signal only -- see ml8_radiance_mark_chain_skipped's comment
}

// Pattern C: the GDN OUTPUT gated RMSNorm feeding ssm_out (qwen35.cpp's
// build_norm_gated, src/models/qwen35.cpp:521-529, called at :743):
//   RMS_NORM(output) [per-head, ne[0]=head_dim, ne[1]=n_heads]
//     -> MUL(norm_w [head_dim])                          -- "normalized"
//     -> MUL(gated_silu)                                 -- gated_silu is a
//        SIBLING branch: UNARY/SILU(z), NOT reachable by walking forward
//        from the norm*w MUL (z is an independent input, the fused qkvz
//        gate projection, possibly a strided view -- see below)
//     -> [optional RESHAPE, e.g. reshape_3d to flatten head_dim*n_heads]
//     -> FP8_QUANT_ROT (K = head_dim*n_heads, e.g. 6144 = 128*48, Kronecker)
//     -> one or more ML8_MUL_MAT(ssm_out) consumers.
// `rms_idx` is the RMS_NORM's own index (this has no residual-add form in
// the source graph -- build_norm_gated's `input` is build_recurrent_attn's
// raw output, not an ADD). Unlike patterns A/B, the SILU branch is NOT
// discovered by walking forward from any node already in our chain (it
// consumes `z`, not `mul_w`) -- it is read directly off MUL(gate)'s own
// non-mul_w operand, then located in the cgraph by pointer search so it can
// be added to `matched` (skipped, since the fused kernel recomputes
// silu(z) itself from raw z) if and only if its own index falls inside our
// eventual [rms_idx, qrot_idx] span; if it sits OUTSIDE that span (already
// dispatched by an earlier main-loop turn, which is where it normally lives
// since z's projection long predates the end-of-layer output norm), it is
// left alone -- redundant separate execution, harmless, not our concern.
// `plan_only` (MAD_USE_R4D_GDN_RAW_OUT=1 follow-up): when true, this runs ONLY the structural
// detection below (shapes/types/op_params -- never tensor data) far enough to know whether this
// RMS_NORM chain WOULD be fused, then returns without touching g_fused_qrot_skip/
// g_ml8_radiance_plans/scratch or dispatching any kernel. Used by a whole-cgraph PLAN prepass
// (ggml-cuda.cu's graph-compute entry, before any node has run) so the r4d GDN adapter
// (mt_gdn_r4d.cu), whose own turn sits EARLIER in cgraph order than this RMS_NORM, can decide
// -- ahead of time -- whether it may skip writing its fp32 un-permuted output for this call. See
// mt_gdn_r4d.cuh's r4d_gdn_raw_out doc comment for the full handshake. Decline logging is
// suppressed in this mode (see `log_decline` below) so it never steals the real exec-time pass's
// once-only diagnostic message.
static int ggml_cuda_try_ml8_radiance_pattern_c(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int rms_idx, bool plan_only = false) {
    ggml_tensor * rms = cgraph->nodes[rms_idx];
    std::string   why;
    std::vector<int> matched;
    const auto log_decline = [plan_only](const std::string & key, const std::string & msg) {
        if (!plan_only) {
            ml8_4_radiance_fuse_log_once(key, msg);
        }
    };

    // Chain 226 item (c) / chain 243 item 2: this RMS_NORM anchor is ALSO
    // tried by pattern A (both patterns share the RMS_NORM trigger), so
    // most RMS_NORM nodes pattern C sees are NOT the GDN output site at all
    // (attn_norm, ffn_norm, ...). `rms->ne[1] > 1` alone is NOT a reliable
    // per-head signal -- for a 3D-batched input (multi-token prefill) a
    // perfectly ordinary flat full-embd-width norm ALSO has ne[1] (token
    // count) > 1, which is exactly why attn_norm was reaching hop 1 here.
    // Gate on the strong positive signal (src[0] a GATED_DELTA_NET output)
    // OR the genuine per-head shape this model's build_norm_gated actually
    // has: ne[0] == head_dim (128, this architecture's fixed GDN head_dim
    // -- see the K=6144=128*48 comments elsewhere in this file) AND
    // ne[1] == n_heads (> 1) specifically, not just "some second dim > 1".
    const bool looks_like_gdn_out =
        (rms->src[0] && rms->src[0]->op == GGML_OP_GATED_DELTA_NET) || (rms->ne[0] == 128 && rms->ne[1] > 1);
    if (!looks_like_gdn_out) {
        // Chain 241 item 4: this used to be silent ("not this site, not a
        // decline") to avoid spamming once per attn_norm/ffn_norm in every
        // layer -- but with pattern C never firing at all in production,
        // logging is more useful than quiet here too. Keyed per rms name so
        // it's still only once per SITE, not once per token/layer-visit.
        log_decline("decline-c-not-eligible-" + ml8_radiance_site_label(ml8_radiance_tname(rms)),
            "gdn_out decline: RMS_NORM '" + std::string(ml8_radiance_tname(rms)) + "' not eligible (ne=(" +
            std::to_string(rms->ne[0]) + "," + std::to_string(rms->ne[1]) + "), src[0]=" +
            std::string(rms->src[0] ? ggml_op_name(rms->src[0]->op) : "(null)") +
            " -- needs ne[0]==128 && ne[1]>1, or a GATED_DELTA_NET src[0])");
        return 0;
    }

    // Hop 1: RMS_NORM -> MUL(norm_w).
    const int mul_w_idx = ml8_radiance_find_real_consumer(cgraph, rms, rms_idx, cgraph->n_nodes - 1, &why, &matched);
    if (mul_w_idx < 0 || cgraph->nodes[mul_w_idx]->op != GGML_OP_MUL) {
        // Same not-applicable case pattern A's own hop 2 already silences:
        // the GDN q/k L2-norm's weightless RMS_NORM -> SCALE path (e.g.
        // 'q_conv_predelta') is also per-head-shaped (ne[1]>1) but isn't
        // this site either.
        if (mul_w_idx >= 0 && cgraph->nodes[mul_w_idx]->op == GGML_OP_SCALE) {
            return 0;
        }
        log_decline("decline-c-norm-to-mul",
            "gdn_out decline: RMS_NORM '" + std::string(ml8_radiance_tname(rms)) +
            "' -> MUL not found (" + (mul_w_idx < 0 ? why : ("found " + std::string(ggml_op_name(cgraph->nodes[mul_w_idx]->op)) + " '" + ml8_radiance_tname(cgraph->nodes[mul_w_idx]) + "' instead")) + ")");
        return 0;
    }
    ggml_tensor * mul_w = cgraph->nodes[mul_w_idx];
    matched.push_back(mul_w_idx);
    ggml_tensor * norm_w = (mul_w->src[0] == rms) ? mul_w->src[1] : (mul_w->src[1] == rms ? mul_w->src[0] : nullptr);
    if (norm_w == nullptr) {
        log_decline("decline-c-mul-operand",
            "gdn_out decline: MUL '" + std::string(ml8_radiance_tname(mul_w)) + "' does not have RMS_NORM '" +
            std::string(ml8_radiance_tname(rms)) + "' as either operand (post-reshape identity mismatch)");
        return 0;
    }

    // Hop 2: MUL(norm_w) -> MUL(gated_silu). The gate operand (gated_silu)
    // is read directly off this MUL's OTHER src, not discovered by walking
    // forward -- see the function comment.
    const int mul_gate_idx = ml8_radiance_find_real_consumer(cgraph, mul_w, mul_w_idx, cgraph->n_nodes - 1, &why, &matched);
    if (mul_gate_idx < 0 || cgraph->nodes[mul_gate_idx]->op != GGML_OP_MUL) {
        log_decline("decline-c-mulw-to-mulgate",
            "gdn_out decline: MUL(norm_w) '" + std::string(ml8_radiance_tname(mul_w)) + "' -> MUL(gate) not found (" +
            (mul_gate_idx < 0 ? why : ("found " + std::string(ggml_op_name(cgraph->nodes[mul_gate_idx]->op)) + " '" + ml8_radiance_tname(cgraph->nodes[mul_gate_idx]) + "' instead")) + ")");
        return 0;
    }
    ggml_tensor * mul_gate = cgraph->nodes[mul_gate_idx];
    // NOTE: mul_gate_idx is pushed into `matched` further down (hop 3),
    // AFTER we know whether y_out is needed -- see that hop's own comment.
    ggml_tensor * gated_silu =
        (mul_gate->src[0] == mul_w) ? mul_gate->src[1] : (mul_gate->src[1] == mul_w ? mul_gate->src[0] : nullptr);
    if (gated_silu == nullptr) {
        log_decline("decline-c-mulgate-operand",
            "gdn_out decline: MUL '" + std::string(ml8_radiance_tname(mul_gate)) + "' does not have MUL(norm_w) '" +
            std::string(ml8_radiance_tname(mul_w)) + "' as either operand");
        return 0;
    }
    if (gated_silu->op != GGML_OP_UNARY || ggml_get_unary_op(gated_silu) != GGML_UNARY_OP_SILU) {
        log_decline("decline-c-not-silu",
            "gdn_out decline: MUL(gate)'s other operand '" + std::string(ml8_radiance_tname(gated_silu)) +
            "' is " + std::string(ggml_op_name(gated_silu->op)) + ", not UNARY/SILU");
        return 0;
    }
    ggml_tensor * z = gated_silu->src[0];
    if (z == nullptr) {
        log_decline("decline-c-no-z",
            "gdn_out decline: SILU '" + std::string(ml8_radiance_tname(gated_silu)) + "' has no src[0]");
        return 0;
    }

    // Locate SILU's own cgraph index (it is NOT reachable by the forward
    // find_real_consumer walk -- it consumes z, not anything already in our
    // chain) to check its use-count and, if it falls inside our span,
    // declare it matched (intentionally skipped: the fused kernel
    // recomputes silu(z) itself from raw z, see rdna4_ml8_qrot_gated_norm_tiled).
    int silu_idx = -1;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j] == gated_silu) { silu_idx = j; break; }
    }
    if (silu_idx < 0) {
        log_decline("decline-c-silu-not-found",
            "gdn_out decline: SILU '" + std::string(ml8_radiance_tname(gated_silu)) + "' not found in cgraph (unexpected)");
        return 0;
    }
    if (!ggml_node_has_n_uses(cgraph, silu_idx, 1)) {
        log_decline("decline-c-silu-multiuse",
            "gdn_out decline: SILU '" + std::string(ml8_radiance_tname(gated_silu)) + "' has more than one use");
        return 0;
    }
    if (silu_idx >= mul_gate_idx) {
        log_decline("decline-c-silu-order",
            "gdn_out decline: SILU '" + std::string(ml8_radiance_tname(gated_silu)) +
            "' does not precede its own consumer MUL(gate) '" + std::string(ml8_radiance_tname(mul_gate)) +
            "' in cgraph order (unexpected)");
        return 0;
    }
    // Chain 241 addendum: the fused kernel now runs AT THE HEAD (rms_idx),
    // reading z directly there -- so z's underlying buffer must still be
    // live at that position. z's only consumer is this SILU (the use-count
    // check above already proved that); the allocator keeps a buffer alive
    // through its last consumer's own position, so z is only guaranteed
    // live at rms_idx if that consumer's index is >= rms_idx. Every OTHER
    // input this pattern reads (rms->src[0], norm_w) is safe by
    // construction (the head IS RMS_NORM's own consumer of src[0]).
    // z's PRODUCER (through views) must already have run when the head-time
    // kernel reads it -- chain 254: the z GEMM sat after the RMS_NORM in
    // cgraph order and the fused kernel read zeros. (qwen35.cpp now expands z
    // early; this guard keeps the fusion correct for any graph that doesn't.)
    {
        const ggml_tensor * zp = z;
        while (zp && zp->view_src && (zp->op == GGML_OP_VIEW || zp->op == GGML_OP_RESHAPE ||
                                      zp->op == GGML_OP_PERMUTE || zp->op == GGML_OP_TRANSPOSE)) {
            zp = zp->view_src;
        }
        if (zp && zp->op != GGML_OP_NONE) {
            int zp_idx = -1;
            for (int j = 0; j < cgraph->n_nodes; ++j) { if (cgraph->nodes[j] == zp) { zp_idx = j; break; } }
            if (zp_idx < 0 || zp_idx > rms_idx) {
                log_decline("decline-c-z-producer",
                    "gdn_out decline: z producer '" + std::string(ml8_radiance_tname(zp)) + "' (node[" +
                    std::to_string(zp_idx) + "]) does not precede the RMS_NORM head (node[" + std::to_string(rms_idx) +
                    "]) -- z would be read before it is written");
                return 0;
            }
        }
    }
    if (silu_idx < rms_idx) {
        log_decline("decline-c-z-precedes-head",
            "gdn_out decline: z consumed before head -- SILU '" + std::string(ml8_radiance_tname(gated_silu)) +
            "' (node[" + std::to_string(silu_idx) + "]) precedes the RMS_NORM head '" +
            std::string(ml8_radiance_tname(rms)) + "' (node[" + std::to_string(rms_idx) + "]); z's buffer may "
            "already have been reused by the time the head-execution kernel needs to read it");
        return 0;
    }
    // Skipped (the fused kernel recomputes silu(z) itself from raw z).
    matched.push_back(silu_idx);

    // Hop 3: MUL(gate) -> FP8_QUANT_ROT (an optional RESHAPE, e.g. flattening
    // [head_dim,n_heads,T,seqs] -> [K,T*seqs], is handled transparently, and
    // that RESHAPE ('final_output-0' in production) can itself have more
    // than one use -- e.g. also feeding ssm_out's own LoRA branch directly
    // through the view. Chain 243 item 1: served via y_out (same scratch
    // trick as pattern A's attn_norm), copied into mul_gate->data at
    // mul_gate's OWN turn -- any consumer reading mul_gate's data through
    // that view (or directly) then sees exactly what MUL(gate) would have
    // produced.
    bool             mul_gate_has_other_consumer = false;
    const int        qrot_idx = ml8_radiance_find_op_multiuse(cgraph, mul_gate, mul_gate_idx, cgraph->n_nodes - 1,
                                                                GGML_OP_FP8_QUANT_ROT, &why, &mul_gate_has_other_consumer);
    if (qrot_idx < 0 || cgraph->nodes[qrot_idx]->op != GGML_OP_FP8_QUANT_ROT) {
        log_decline("decline-c-mulgate-to-qrot",
            "gdn_out decline: MUL(gate) '" + std::string(ml8_radiance_tname(mul_gate)) +
            "' -> FP8_QUANT_ROT not found (" + (qrot_idx < 0 ? why : ("found " + std::string(ggml_op_name(cgraph->nodes[qrot_idx]->op)) + " '" + ml8_radiance_tname(cgraph->nodes[qrot_idx]) + "' instead")) + ")");
        return 0;
    }
    ggml_tensor * qrot = cgraph->nodes[qrot_idx];
    // Chain 274: pattern A's own hop 3 (its identical spot) eagerly pushes
    // its single-use MUL into `matched` right here when it has no other
    // consumer -- this function was missing that same push for the
    // single-use (need_yout == false) case, meaning a mul_gate with no
    // other consumer was NEVER added to `matched` by ANY path (the only
    // other push lives further down, inside `if (yout_direct)`, which is
    // unreachable when need_yout is false) and so never landed in
    // g_fused_qrot_skip -- it always ran its own normal dispatch. When
    // mul_gate DOES have another consumer (need_yout == true, the common
    // production shape at ssm_out -- the 'final_output' reshape view also
    // feeding the GDN's own LoRA branch), this push is skipped exactly as
    // before and mul_gate_idx is instead pushed further down, once we know
    // whether y_out ends up direct-written into mul_gate->data (chain 258)
    // or copied from scratch at mul_gate's own turn -- see that decision.
    if (!mul_gate_has_other_consumer) {
        matched.push_back(mul_gate_idx);
    }

    if (rms->type != GGML_TYPE_F32 || mul_w->type != GGML_TYPE_F32 || mul_gate->type != GGML_TYPE_F32 ||
        qrot->type != GGML_TYPE_I8 || !ggml_is_contiguous(rms->src[0]) || !ggml_is_contiguous(rms) ||
        !ggml_is_contiguous(mul_w) || !ggml_is_contiguous(mul_gate)) {
        log_decline("decline-c-types",
            "gdn_out decline (" + std::string(ml8_radiance_tname(rms)) + "): non-f32/non-contiguous norm/gate chain");
        return 0;
    }
    if (norm_w->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm_w) ||
        norm_w->ne[0] != rms->ne[0] || ggml_nelements(norm_w) != norm_w->ne[0]) {
        log_decline("decline-c-normw",
            "gdn_out decline (" + std::string(ml8_radiance_tname(rms)) + "): norm weight '" +
            std::string(ml8_radiance_tname(norm_w)) + "' isn't a plain [head_dim] f32 broadcast row");
        return 0;
    }
    // z: head_dim must be contiguous (the kernel takes nb1/nb2 as-is for
    // whatever stride the graph actually has between heads/tokens -- it may
    // be a genuinely strided view of a larger fused projection, per the
    // graph comment above; only the innermost (per-element) stride matters
    // here).
    if (z->type != GGML_TYPE_F32 || z->nb[0] != ggml_element_size(z)) {
        log_decline("decline-c-z",
            "gdn_out decline (" + std::string(ml8_radiance_tname(qrot)) + "): z '" +
            std::string(ml8_radiance_tname(z)) + "' isn't a contiguous-per-head-dim f32 tensor");
        return 0;
    }

    const int32_t * pp    = (const int32_t *) qrot->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G = pp[3];
    const ggml_tensor * h_a = qrot->src[1];
    if (G != 0 || kind == GGML_FP8_QUANT_ROT_KIND_NONE) {
        log_decline("decline-c-qrot",
            "gdn_out decline (" + std::string(ml8_radiance_tname(qrot)) + "): FP8_QUANT_ROT is grouped (G=" +
            std::to_string(G) + ") or has no rotation (kind=" + std::to_string(kind) + ")");
        return 0;
    }
    const int32_t head_dim = (int32_t) rms->ne[0];
    const int32_t n_heads  = (int32_t) rms->ne[1];
    const int32_t K        = head_dim * n_heads;
    if ((int64_t) a_dim * (int64_t) b_dim != K || K % 16 != 0 ||
        mul_gate->ne[0] * mul_gate->ne[1] != K || head_dim % 16 != 0) {
        log_decline("decline-c-kdim",
            "gdn_out decline (" + std::string(ml8_radiance_tname(qrot)) + "): head_dim=" + std::to_string(head_dim) +
            " n_heads=" + std::to_string(n_heads) + " K=" + std::to_string(K) + " a_dim=" + std::to_string(a_dim) +
            " b_dim=" + std::to_string(b_dim) + " (a_dim*b_dim!=K, K%16!=0, or head_dim%16!=0)");
        return 0;
    }
    const int32_t M = (int32_t) (mul_gate->ne[2] * mul_gate->ne[3]);
    if (M <= ggml_cuda_ml8_4_decode_band_max_m()) {
        return 0; // decode tile
    }

    std::vector<ggml_tensor *> consumers;
    if (!ml8_4_radiance_collect_mul_mat_consumers(cgraph, qrot, ggml_node_get_use_count(cgraph, qrot_idx), consumers, &why)) {
        log_decline("decline-c-consumers",
            "gdn_out decline (" + std::string(ml8_radiance_tname(qrot)) + ", K=" + std::to_string(K) + "): " + why);
        return 0;
    }

    // PLAN step (MAD_USE_R4D_GDN_RAW_OUT=1 follow-up): every check above this point reads only
    // tensor ne/nb/type/op_params, never data, so it is safe to run this far before the graph has
    // executed at all. Everything below this point either dispatches a kernel or mutates
    // g_fused_qrot_skip/g_ml8_radiance_plans/scratch state, none of which plan_only may touch --
    // stop here, having confirmed this chain WOULD be fused, and hand that fact to the r4d GDN
    // adapter (mt_gdn_r4d.cu) if its output feeds this site and the raw-out feature is on.
    // skip_fp32 is false under verify (mt_gdn_r4d.cuh's protocol: verify mode wants the fp32 copy
    // produced too, so this same function's exec-time turn can cross-check the _r4d kernel
    // against the plain one -- see that block further down).
    if (plan_only) {
        if (r4d_gdn_raw_out_enabled() && rms->src[0]->op == GGML_OP_GATED_DELTA_NET) {
            ggml_cuda_gdn_r4d_mark_raw_wanted(rms->src[0], /*skip_fp32=*/!ml8_4_radiance_verify_enabled());
        }
        return 1;
    }

    const bool   verify     = ml8_4_radiance_verify_enabled();
    // Chain 249 item 1: always compute y_out in verify mode -- see pattern
    // A's own comment on `need_yout`.
    const bool   need_yout  = mul_gate_has_other_consumer || verify;
    const size_t qrot_bytes = ml8_qrot_tiled_bytes(M, K);
    const size_t yout_bytes = need_yout ? (size_t) M * (size_t) K * sizeof(float) : 0;

    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));

    // Chain 258: direct-vs-scratch decision -- see pattern A's own comment
    // for the full reasoning (identical here). z is deliberately NOT in
    // `reads` for the interstitial-write scan target comparison beyond
    // being a read range like any other -- it's already proven live at the
    // head by the z-precedes-head check above; here it's just one more
    // buffer the qrot/y_out write targets must not alias.
    std::vector<ml8_byte_range> reads;
    reads.push_back(ml8_radiance_tensor_range(norm_w));
    reads.push_back(ml8_radiance_tensor_range(rms->src[0]));
    reads.push_back(ml8_radiance_tensor_range(z));
    if (h_a) reads.push_back(ml8_radiance_tensor_range(h_a));
    const ml8_byte_range qrot_range = ml8_radiance_raw_range(qrot->data, qrot_bytes);
    const ml8_byte_range mul_range  = need_yout ? ml8_radiance_tensor_range(mul_gate) : ml8_byte_range{};
    std::string why_direct;
    // Chain 267/268: mul_gate_idx is only pushed into `matched` further down
    // (deferred until we know need_yout) -- see pattern A's identical
    // comment. Include it in the span-scan's allow-list from the start so
    // the safety verdict never depends on that ordering.
    std::vector<int> matched_for_scan = matched;
    matched_for_scan.push_back(mul_gate_idx);
    const bool direct_enabled = ml8_4_radiance_direct_enabled();
    const bool qrot_direct = direct_enabled && !verify && ml8_radiance_direct_write_safe(
        cgraph, rms_idx, qrot_idx, matched_for_scan, qrot_range, reads,
        need_yout ? std::vector<ml8_byte_range>{ mul_range } : std::vector<ml8_byte_range>{}, &why_direct);
    const bool yout_direct = direct_enabled && !verify && need_yout && ml8_radiance_direct_write_safe(
        cgraph, rms_idx, qrot_idx, matched_for_scan, mul_range, reads, { qrot_range }, &why_direct);

    const size_t qrot_scratch_bytes = qrot_direct ? 0 : qrot_bytes;
    const size_t yout_scratch_bytes = (need_yout && !yout_direct) ? yout_bytes : 0;
    const size_t total_scratch      = qrot_scratch_bytes + yout_scratch_bytes;
    // Chain 271: refcount = number of plans ACTUALLY registered against
    // this slot -- see pattern A's identical comment (this is the fix for
    // the ssm_out mul_gate y_out-only slots the chain 271 journal named
    // stuck at refcount=1/K=6144).
    const int qrot_plans  = qrot_direct ? 0 : 1;
    const int yout_plans  = (need_yout && !yout_direct) ? 1 : 0;
    const int refcount = verify ? 1 : (qrot_plans + yout_plans);
    int slot = -1;
    if (total_scratch > 0) {
        GGML_ASSERT(refcount > 0 && "ml8-4 radiance: claiming a scratch slot with a zero refcount would leak it forever");
        slot = ml8_radiance_claim_scratch_slot(total_scratch, refcount);
        if (slot < 0) {
            ml8_4_radiance_fuse_log_once("decline-c-noslot",
                "gdn_out decline (" + std::string(ml8_radiance_tname(qrot)) + "): no free scratch slot for " +
                std::to_string(total_scratch) + " bytes -- too many ml8-4 radiance chains in flight, or the "
                "allocation failed");
            return 0;
        }
    }
    int plans_registered_for_slot = 0; // Chain 271: must equal `refcount` exactly once this chain commits
    // Chain 266: track each region's own scratch offset explicitly -- see
    // pattern A's identical comment.
    uint8_t * scratch_base   = slot >= 0 ? (uint8_t *) ml8_radiance_slot(slot).ptr : nullptr;
    size_t    scratch_cursor = 0;
    size_t    qrot_scratch_off = 0, yout_scratch_off = 0;
    uint8_t * a_tiled;
    if (qrot_direct) {
        a_tiled = (uint8_t *) qrot->data;
    } else {
        qrot_scratch_off = scratch_cursor;
        a_tiled          = scratch_base + scratch_cursor;
        scratch_cursor  += qrot_bytes;
    }
    float * a_scale = (float *) (a_tiled + ml8_qrot_tiled_scale_offset(M, K));
    float * y_out   = nullptr;
    if (need_yout) {
        if (yout_direct) {
            y_out = (float *) mul_gate->data;
        } else {
            yout_scratch_off = scratch_cursor;
            y_out            = (float *) (scratch_base + scratch_cursor);
            scratch_cursor  += yout_bytes;
        }
    }

    // Raw-output handoff (MAD_USE_R4D_GDN_RAW_OUT=1): take_raw_out is CONSUMING -- by this point
    // every eligibility check this function performs has already passed (only the kernel's own
    // dispatch-table coverage remains), so this is the correct, final place to claim the record.
    // Not verify: use it as the PRIMARY (only) path, since the r4d GDN adapter may already have
    // skipped writing rms->src[0]'s fp32 data for this exact call (see mt_gdn_r4d.cuh's
    // r4d_gdn_raw_out protocol) -- there is no valid fp32 to fall back to read here. Verify: never
    // used as primary (the plain kernel below still runs first, into `a_tiled`/`y_out`, using the
    // fp32 the adapter was told to keep in that mode); the raw kernel instead runs as a SEPARATE
    // cross-check further down, diffed against this call's own output.
    r4d_gdn_raw_out raw{};
    const bool have_raw = rms->src[0]->op == GGML_OP_GATED_DELTA_NET &&
                          ggml_cuda_gdn_r4d_take_raw_out(rms->src[0], &raw);
    const bool use_raw_primary = have_raw && !verify;
    const bool ok = use_raw_primary
        ? rdna4_ml8_qrot_gated_norm_tiled_r4d(
              raw.o_bf16, raw.o_nb_head, raw.o_nb_tok, raw.head_src,
              (const float *) z->data, z->nb[1], z->nb[2], (const float *) norm_w->data, eps,
              raw.head_dim, raw.n_heads, h_a ? h_a->data : nullptr, kind, a_dim, b_dim, M,
              a_tiled, a_scale, cuda_ctx->stream(), y_out)
        : rdna4_ml8_qrot_gated_norm_tiled(
              (const float *) rms->src[0]->data, (const float *) z->data, z->nb[1], z->nb[2],
              (const float *) norm_w->data, eps, head_dim, n_heads,
              h_a ? h_a->data : nullptr, kind, a_dim, b_dim, M, a_tiled, a_scale, cuda_ctx->stream(), y_out);
    if (!ok) {
        if (use_raw_primary) {
            // The PLAN pass (this same detection, run identically over the identical graph
            // before any node executed) already told the r4d GDN adapter to skip rms->src[0]'s
            // fp32 write for this call -- there is no valid data to fall back to reading. Both
            // passes run the same deterministic shape checks, so this kernel decision must agree
            // with the PLAN pass's; a mismatch is a real bug, not an expected runtime condition.
            GGML_ABORT("ml8-4 radiance pattern C: rdna4_ml8_qrot_gated_norm_tiled_r4d declined for '%s' "
                       "(head_dim=%d n_heads=%d M=%d a_dim=%d b_dim=%d kind=%d) after the r4d GDN adapter "
                       "already skipped this call's fp32 output -- PLAN/EXEC detection mismatch",
                       ml8_radiance_tname(qrot), head_dim, n_heads, M, a_dim, b_dim, kind);
        }
        if (slot >= 0) {
            ml8_radiance_release_scratch_slot(slot);
            if (refcount > 1) ml8_radiance_release_scratch_slot(slot); // drop the 2nd ref too
        }
        ml8_4_radiance_fuse_log_once("decline-c-kernel",
            "gdn_out decline (" + std::string(ml8_radiance_tname(qrot)) + "): rdna4_ml8_qrot_gated_norm_tiled itself "
            "declined M=" + std::to_string(M) + " head_dim=" + std::to_string(head_dim) + " n_heads=" +
            std::to_string(n_heads) + " a_dim=" + std::to_string(a_dim) + " b_dim=" + std::to_string(b_dim) +
            " kind=" + std::to_string(kind) + " -- if that shape looks legitimate, this is the quant kernel's "
            "own dispatch-table coverage, not a graph-pattern-matching problem");
        return 0;
    }
    CUDA_CHECK(cudaGetLastError());

    // Raw-out cross-check (verify mode only): also run the _r4d kernel against libr4d's raw bf16
    // output and diff it against the plain kernel's result just computed above -- a DIFFERENT
    // check from the verify plan registered below (which diffs the plain-fused kernel against a
    // real, unfused dispatch of the whole RMS_NORM/MUL/MUL/FP8_QUANT_ROT chain); this one diffs
    // the two FUSED variants against each other. Diagnostic only, using a throwaway scratch slot
    // released immediately after -- never touches g_ml8_radiance_verify_plans/g_fused_qrot_skip.
    if (verify && have_raw) {
        const size_t r4d_bytes = qrot_bytes + yout_bytes; // verify always claims both (need_yout, !qrot_direct)
        const int    r4d_slot  = ml8_radiance_claim_scratch_slot(r4d_bytes, 1);
        if (r4d_slot < 0) {
            ml8_4_radiance_fuse_log_once("decline-c-raw-verify-noslot",
                "gdn_out raw-verify (" + std::string(ml8_radiance_tname(qrot)) + "): no free scratch slot for the "
                "_r4d cross-check -- skipped this call's comparison (not a correctness issue, just missed coverage)");
        } else {
            uint8_t * r4d_base  = (uint8_t *) ml8_radiance_slot(r4d_slot).ptr;
            uint8_t * r4d_tiled = r4d_base;
            float *   r4d_scale = (float *) (r4d_tiled + ml8_qrot_tiled_scale_offset(M, K));
            float *   r4d_yout  = (float *) (r4d_base + qrot_bytes);
            const bool ok_r4d = rdna4_ml8_qrot_gated_norm_tiled_r4d(
                raw.o_bf16, raw.o_nb_head, raw.o_nb_tok, raw.head_src,
                (const float *) z->data, z->nb[1], z->nb[2], (const float *) norm_w->data, eps,
                raw.head_dim, raw.n_heads, h_a ? h_a->data : nullptr, kind, a_dim, b_dim, M,
                r4d_tiled, r4d_scale, cuda_ctx->stream(), r4d_yout);
            if (ok_r4d) {
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                std::string report = "pattern C _r4d cross-check " + std::string(ml8_radiance_tname(qrot)) + ": ";
                ml8_radiance_verify_append_raw_diff("A_tiled", r4d_tiled, a_tiled, (size_t) M * (size_t) K, report);
                ml8_radiance_verify_append_float_diff_raw("a_scale", r4d_scale, a_scale, (size_t) M, report);
                ml8_radiance_verify_append_float_diff_raw("y_out", r4d_yout, y_out, (size_t) M * (size_t) K, report);
                ml8_4_radiance_fuse_log_once("verify-r4d-" + ml8_radiance_site_label(ml8_radiance_tname(qrot)), report);
            } else {
                ml8_4_radiance_fuse_log_once("decline-c-raw-verify-kernel",
                    "gdn_out raw-verify (" + std::string(ml8_radiance_tname(qrot)) + "): "
                    "rdna4_ml8_qrot_gated_norm_tiled_r4d declined during the cross-check (dispatch-table "
                    "coverage, not a plan bug -- the plain kernel above already succeeded for this same shape)");
            }
            ml8_radiance_release_scratch_slot(r4d_slot);
        }
    }

    if (verify) {
        ml8_radiance_verify_plan vplan;
        vplan.site      = "pattern C: " + ml8_radiance_site_label(ml8_radiance_tname(qrot));
        vplan.slot      = slot;
        vplan.M         = M;
        vplan.K         = K;
        vplan.a_dim     = a_dim;
        vplan.b_dim     = b_dim;
        vplan.rot_kind  = kind;
        vplan.eps       = eps;
        vplan.head_dim  = head_dim;
        vplan.n_heads   = n_heads;
        vplan.o_ptr     = rms->src[0]->data;
        vplan.z_ptr     = z->data;
        vplan.z_nb1     = z->nb[1];
        vplan.z_nb2     = z->nb[2];
        vplan.normw_ptr = norm_w->data;
        vplan.rms_t     = rms;
        vplan.mul_w_t   = mul_w;
        vplan.silu_t    = gated_silu;
        vplan.qrot_t    = qrot;
        vplan.norm_w_ne0 = (int32_t) norm_w->ne[0];
        vplan.silu_src_of_yout = (mul_gate->src[0] == gated_silu) ? 0 : 1;
        // y_out is now always computed (need_yout); always compare it.
        vplan.yout_ref    = mul_gate;
        vplan.yout_offset = yout_scratch_off;
        // Chain 252: fused y_out/a_scale/A were ALL ZERO at this site -- sample the
        // kernel's inputs right here, at head time, on this stream, to see which
        // input is not yet materialized when the head-time kernel reads it.
        {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            float ho[8] = {0}, hz[8] = {0}, hw[8] = {0};
            CUDA_CHECK(cudaMemcpy(ho, rms->src[0]->data, sizeof(ho), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hz, z->data, sizeof(hz), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hw, norm_w->data, sizeof(hw), cudaMemcpyDeviceToHost));
            char buf[512];
            snprintf(buf, sizeof(buf),
                "[verify-head] pattern C %s: stream_no=%d o[0..7]=%g,%g,%g,%g,%g,%g,%g,%g z[0..7]=%g,%g,%g,%g,%g,%g,%g,%g w[0..3]=%g,%g,%g,%g",
                ml8_radiance_tname(qrot), cuda_ctx->curr_stream_no,
                ho[0],ho[1],ho[2],ho[3],ho[4],ho[5],ho[6],ho[7], hz[0],hz[1],hz[2],hz[3],hz[4],hz[5],hz[6],hz[7], hw[0],hw[1],hw[2],hw[3]);
            ml8_4_radiance_fuse_log_once(std::string("verify-head-c-") + ml8_radiance_tname(qrot), buf);
        }
        g_ml8_radiance_verify_plans[qrot] = vplan;
        return 1; // nothing marked skipped -- every original node runs normally
    }

    // Chain 258: commit whichever mode each target actually used -- see
    // pattern A's own comment on this same commit shape.
    if (qrot_direct) {
        ggml_set_op_params_i32(qrot, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
        g_fused_qrot_skip.insert(qrot);
        g_ml8_radiance_direct_writes.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_ml8_radiance_plans[qrot] = ml8_radiance_plan{ slot, qrot_scratch_off, qrot_bytes, /*is_qrot=*/true };
        g_ml8_radiance_scratch_writes.fetch_add(1, std::memory_order_relaxed);
        ++plans_registered_for_slot;
    }
    if (need_yout) {
        if (yout_direct) {
            matched.push_back(mul_gate_idx); // correct value already in mul_gate->data -- skip its own dispatch
            g_ml8_radiance_direct_writes.fetch_add(1, std::memory_order_relaxed);
        } else {
            // Chain 266 fix: this region's OWN scratch offset (0 when qrot
            // is direct and y_out is the slot's only occupant).
            g_ml8_radiance_plans[mul_gate] = ml8_radiance_plan{ slot, yout_scratch_off, yout_bytes, /*is_qrot=*/false };
            g_ml8_radiance_scratch_writes.fetch_add(1, std::memory_order_relaxed);
            ++plans_registered_for_slot;
            // Chain 269: link qrot's plan -> mul_gate as a backstop, same
            // reasoning as pattern A's identical comment.
            auto qrot_plan_it = g_ml8_radiance_plans.find(qrot);
            if (qrot_plan_it != g_ml8_radiance_plans.end()) {
                qrot_plan_it->second.sibling = mul_gate;
            }
        }
    }
    // Chain 271: see pattern A's identical assertion/comment.
    if (slot >= 0) {
        GGML_ASSERT(plans_registered_for_slot == refcount &&
                    "ml8-4 radiance: number of plans registered against this slot does not match its claimed refcount");
    }
    ml8_radiance_mark_chain_skipped(cgraph, rms, matched);

    ++g_ml8_4_radiance_pattern_c_count;
    if (ml8_rad_count_enabled()) fprintf(stderr, "ML8RAD C %d\n", g_ml8_4_radiance_pattern_c_count);
    ml8_4_radiance_fuse_log_once("fused-c-first-" + ml8_radiance_site_label(ml8_radiance_tname(qrot)),
        "pattern C: ssm_out fused (RMS_NORM/MUL/MUL(SILU)/FP8_QUANT_ROT '" + std::string(ml8_radiance_tname(qrot)) +
        "', head_dim=" + std::to_string(head_dim) + " n_heads=" + std::to_string(n_heads) + " K=" + std::to_string(K) +
        " -> " + std::to_string(consumers.size()) + " ML8_MUL_MAT(ssm_out) consumer(s), qrot=" +
        std::string(qrot_direct ? "direct" : "scratch") +
        (need_yout ? (std::string(", y_out=") + (yout_direct ? "direct" : "scratch")) : "") +
        " [process totals: direct=" + std::to_string(g_ml8_radiance_direct_writes.load(std::memory_order_relaxed)) +
        " scratch=" + std::to_string(g_ml8_radiance_scratch_writes.load(std::memory_order_relaxed)) + "])");
    return 1; // internal "detected" signal only -- see ml8_radiance_mark_chain_skipped's comment
}

// Task 1: Pattern B, ggml_glu_split form -- GLU(swiglu, src[0]=gate,
// src[1]=up), each an independent ML8_MUL_MAT output (no single fused
// [M,2N] gate_up tensor to anchor the combined pattern's trigger on), ->
// FP8_QUANT_ROT (no norm) -> one or more ML8_MUL_MAT(down) consumers.
// `glu_idx` is the GLU node's own index -- this is triggered directly off
// GGML_OP_GLU (see ggml_cuda_try_fuse below), not off either producing
// ML8_MUL_MAT, since there is no single "the" gate_up matmul for the split
// form. The two producing GEMMs (gate, up) run completely normally -- they
// sit at earlier cgraph indices than `glu_idx` and are never touched by this
// function's own skip range (which only ever starts AT glu_idx); only the
// GLU and its FP8_QUANT_ROT are fused away and skipped.
static int ggml_cuda_try_ml8_radiance_pattern_b_split(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int glu_idx) {
    ggml_tensor * glu = cgraph->nodes[glu_idx];
    if (glu->src[1] == nullptr) {
        return 0; // combined (non-split) form -- never observed in production; not handled (pattern B removed)
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-gluop",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(glu)) + "'): GLU op is " +
            std::to_string((int) ggml_get_glu_op(glu)) + ", not SWIGLU");
        return 0;
    }
    // ggml_glu_split (ggml.c:3181-3187) always calls ggml_glu_impl with
    // swapped=false, and unary.cu's split-form kernel (ggml_cuda_op_unary_gated
    // / ggml_cuda_op_swiglu's src0_p/src1_p offset dance) only ever consults
    // op_params[1] when src[1] is null -- when both srcs are present (our
    // case here) it is unconditionally `dst[i] = silu(src0[j0]) * src1[j1]`.
    // So src[0] is unconditionally the SiLU-activated "gate" operand and
    // src[1] the linear "up" multiplier for the split form; there is no
    // swapped-based reordering to apply. (Read, not guessed -- see the two
    // file/line refs above.)
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up   = glu->src[1];
    // Chain 243 item 3: computed early so the notmm decline below can name
    // M and suppress the M<=32 decode-graph case entirely (ML8_MUL_MAT is
    // dispatched differently -- or not at all -- for the decode tile, so
    // plain MUL_MAT there is expected, not a genuine "not ml8" finding).
    const int32_t bsplit_M_early = (int32_t) (glu->ne[1] * glu->ne[2] * glu->ne[3]);
    // Chain 226 item (d): gate/up are NOT necessarily the ML8_MUL_MAT nodes
    // themselves -- e.g. an output-channel scale (ffn_gate_s/ffn_up_s, a
    // MUL) or a LoRA residual add can sit between build_lora_mm's raw
    // ml8_mul_mat() result and what the GLU actually reads. We still read
    // gate->data/up->data AS-IS below (whatever wrapper computed there is
    // the value SiLU/MUL would have read in the unfused graph) -- this walk
    // is validation-only, confirming the pairing traces back to a genuine
    // ml8 GEMM pair rather than an unrelated MUL_MAT.
    const ggml_tensor * gate_producer = ml8_radiance_peel_to_mul_mat(gate);
    const ggml_tensor * up_producer   = ml8_radiance_peel_to_mul_mat(up);
    if (!gate_producer || gate_producer->op != GGML_OP_ML8_MUL_MAT ||
        !up_producer || up_producer->op != GGML_OP_ML8_MUL_MAT) {
        if (bsplit_M_early <= 32) {
            return 0; // decode graph -- ML8_MUL_MAT dispatch differs there; plain MUL_MAT is expected, not applicable
        }
        ml8_4_radiance_fuse_log_once("decline-bsplit-notmm-" + ml8_radiance_site_label(ml8_radiance_tname(glu)),
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(glu)) + "', M=" +
            std::to_string(bsplit_M_early) + "): gate '" + std::string(ml8_radiance_tname(gate)) +
            "' traces back to " + std::string(gate_producer ? ggml_op_name(gate_producer->op) : "(null)") +
            " / up '" + std::string(ml8_radiance_tname(up)) + "' traces back to " +
            std::string(up_producer ? ggml_op_name(up_producer->op) : "(null)") +
            " -- neither resolves (through view_src / CONT / CPY / DUP / an ADD-bias operand) to an ML8_MUL_MAT "
            "(likely this layer's FFN weights are not ML8-quantized)");
        return 0;
    }
    // gate/up/GLU are all F32 (default) or all BF16 (LLAMA_ACT_BF16 prefill:
    // build_layer_ffn's ffn_up/ffn_gate GEMMs and swiglu emit bf16). Mixed
    // types decline. The BF16 case dispatches the bf16-input split kernel.
    const bool bsplit_bf16 = glu->type == GGML_TYPE_BF16 && gate->type == GGML_TYPE_BF16 && up->type == GGML_TYPE_BF16;
    const bool bsplit_f32  = glu->type == GGML_TYPE_F32  && gate->type == GGML_TYPE_F32  && up->type == GGML_TYPE_F32;
    if ((!bsplit_bf16 && !bsplit_f32) ||
        !ggml_is_contiguous(glu) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(up)) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-types",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(glu)) + "'): gate/up/GLU not all-f32 or all-bf16, or non-contiguous");
        return 0;
    }

    // GLU's output must have no OTHER consumer besides our FP8_QUANT_ROT --
    // find_real_consumer already enforces single-use on `glu` itself before
    // even searching, so a second consumer declines right here with a log.
    std::string       why;
    std::vector<int>  matched;
    const int qrot_idx = ml8_radiance_find_real_consumer(cgraph, glu, glu_idx, cgraph->n_nodes - 1, &why, &matched);
    if (qrot_idx < 0 || cgraph->nodes[qrot_idx]->op != GGML_OP_FP8_QUANT_ROT) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-glu-to-qrot",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(glu)) + "'): GLU -> FP8_QUANT_ROT not found (" +
            (qrot_idx < 0 ? why : ("found " + std::string(ggml_op_name(cgraph->nodes[qrot_idx]->op)) + " '" + ml8_radiance_tname(cgraph->nodes[qrot_idx]) + "' instead")) + ")");
        return 0;
    }
    ggml_tensor * qrot = cgraph->nodes[qrot_idx];
    if (qrot->type != GGML_TYPE_I8) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-qrot-type",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(qrot)) + "'): unexpected dst type");
        return 0;
    }

    const int32_t * pp    = (const int32_t *) qrot->op_params;
    const int32_t   a_dim = pp[0], b_dim = pp[1], kind = pp[2], G = pp[3];
    const ggml_tensor * h_a = qrot->src[1];
    if (G != 0 || kind == GGML_FP8_QUANT_ROT_KIND_NONE) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-qrot",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(qrot)) + "'): FP8_QUANT_ROT after the GLU is "
            "grouped (G=" + std::to_string(G) + ") or has no rotation (kind=" + std::to_string(kind) + ")");
        return 0;
    }
    const int32_t N = (int32_t) gate->ne[0];
    if (gate->ne[0] != up->ne[0] || (int64_t) a_dim * (int64_t) b_dim != N || N % 16 != 0) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-ndim",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(qrot)) + "'): gate width=" +
            std::to_string(gate->ne[0]) + " up width=" + std::to_string(up->ne[0]) + " N=" + std::to_string(N) +
            " a_dim=" + std::to_string(a_dim) + " b_dim=" + std::to_string(b_dim) +
            " (gate/up widths must match and N==a_dim*b_dim, N%16==0)");
        return 0;
    }
    const int32_t M = (int32_t) (glu->ne[1] * glu->ne[2] * glu->ne[3]);
    if (M <= ggml_cuda_ml8_4_decode_band_max_m()) {
        return 0; // decode tile
    }

    std::vector<ggml_tensor *> consumers;
    if (!ml8_4_radiance_collect_mul_mat_consumers(cgraph, qrot, ggml_node_get_use_count(cgraph, qrot_idx), consumers, &why)) {
        ml8_4_radiance_fuse_log_once("decline-bsplit-consumers",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(qrot)) + "', N=" + std::to_string(N) + "): " + why);
        return 0;
    }

    // gate/up are read here, at the head (glu_idx) -- glu is their own
    // normal consumer, so both buffers are guaranteed live at this position
    // regardless of how the allocator reused anything between glu_idx and
    // qrot_idx (no aliasing hazard for this pattern's inputs).
    const size_t bytes = ml8_qrot_tiled_bytes(M, N);

    // Chain 258: direct-vs-scratch -- see pattern A's own comment. Never
    // direct in verify mode (it must never touch qrot->data early).
    const bool verify = ml8_4_radiance_verify_enabled();
    const std::vector<ml8_byte_range> reads = {
        ml8_radiance_tensor_range(gate), ml8_radiance_tensor_range(up),
        h_a ? ml8_radiance_tensor_range(h_a) : ml8_byte_range{}
    };
    const ml8_byte_range qrot_range = ml8_radiance_raw_range(qrot->data, bytes);
    std::string why_direct;
    const bool qrot_direct = ml8_4_radiance_direct_enabled() && !verify && ml8_radiance_direct_write_safe(
        cgraph, glu_idx, qrot_idx, matched, qrot_range, reads, {}, &why_direct);

    int slot = -1;
    if (!qrot_direct) {
        slot = ml8_radiance_claim_scratch_slot(bytes);
        if (slot < 0) {
            ml8_4_radiance_fuse_log_once("decline-bsplit-noslot",
                "pattern B(split) decline ('" + std::string(ml8_radiance_tname(qrot)) + "'): no free scratch slot for " +
                std::to_string(bytes) + " bytes -- too many ml8-4 radiance chains in flight, or the allocation failed");
            return 0;
        }
    }
    uint8_t * a_tiled = qrot_direct ? (uint8_t *) qrot->data : (uint8_t *) ml8_radiance_slot(slot).ptr;
    float   * a_scale = (float *) (a_tiled + ml8_qrot_tiled_scale_offset(M, N));

    const bool ok = bsplit_bf16
        ? rdna4_ml8_qrot_silu_mul_split_tiled_bf16(
              gate->data, up->data, h_a ? h_a->data : nullptr, kind, a_dim, b_dim,
              M, N, a_tiled, a_scale, cuda_ctx->stream())
        : rdna4_ml8_qrot_silu_mul_split_tiled(
              (const float *) gate->data, (const float *) up->data, h_a ? h_a->data : nullptr, kind, a_dim, b_dim,
              M, N, a_tiled, a_scale, cuda_ctx->stream());
    if (!ok) {
        if (slot >= 0) ml8_radiance_release_scratch_slot(slot);
        ml8_4_radiance_fuse_log_once("decline-bsplit-kernel",
            "pattern B(split) decline ('" + std::string(ml8_radiance_tname(qrot)) + "'): rdna4_ml8_qrot_silu_mul_split_tiled "
            "itself declined M=" + std::to_string(M) + " N=" + std::to_string(N) + " a_dim=" + std::to_string(a_dim) +
            " b_dim=" + std::to_string(b_dim) + " kind=" + std::to_string(kind) +
            " -- if that shape looks legitimate, this is the quant kernel's own dispatch-table coverage, "
            "not a graph-pattern-matching problem");
        return 0;
    }
    CUDA_CHECK(cudaGetLastError());

    if (verify) {
        ml8_radiance_verify_plan vplan;
        vplan.site      = "pattern B(split): " + ml8_radiance_site_label(ml8_radiance_tname(qrot));
        vplan.slot      = slot;
        vplan.M         = M;
        vplan.K         = N;
        vplan.a_dim     = a_dim;
        vplan.b_dim     = b_dim;
        vplan.rot_kind  = kind;
        vplan.o_ptr     = gate->data; // B_SPLIT has no single "o"/z/norm_w -- gate/up reported via the log line below
        g_ml8_radiance_verify_plans[qrot] = vplan;
        ml8_4_radiance_fuse_log_once("verify-bsplit-ptrs-" + ml8_radiance_site_label(ml8_radiance_tname(qrot)),
            "[verify] " + vplan.site + " inputs: gate_ptr=" + ml8_radiance_ptr_str(gate->data) + " up_ptr=" +
            ml8_radiance_ptr_str(up->data));
        return 1; // nothing marked skipped -- gate/up/glu/qrot all run normally
    }

    // Chain 258: commit whichever mode qrot actually used.
    if (qrot_direct) {
        ggml_set_op_params_i32(qrot, ML8_QROT_OP_PARAM_FLAGS, ML8_QROT_FLAG_TILED);
        g_fused_qrot_skip.insert(qrot);
        g_ml8_radiance_direct_writes.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_ml8_radiance_plans[qrot] = ml8_radiance_plan{ slot, 0, bytes, /*is_qrot=*/true };
        g_ml8_radiance_scratch_writes.fetch_add(1, std::memory_order_relaxed);
    }
    ml8_radiance_mark_chain_skipped(cgraph, glu, matched);

    ++g_ml8_4_radiance_pattern_b_count;
    if (ml8_rad_count_enabled()) fprintf(stderr, "ML8RAD B %d\n", g_ml8_4_radiance_pattern_b_count);
    ml8_4_radiance_fuse_log_once("fused-bsplit-first-" + ml8_radiance_site_label(ml8_radiance_tname(qrot)),
        "pattern B(split): " + ml8_radiance_site_label(ml8_radiance_tname(qrot)) +
        " fused (GLU(split)/FP8_QUANT_ROT '" + std::string(ml8_radiance_tname(qrot)) + "', N=" + std::to_string(N) +
        " -> " + std::to_string(consumers.size()) + " ML8_MUL_MAT(down) consumer(s), gate='" +
        std::string(ml8_radiance_tname(gate)) + "' up='" + std::string(ml8_radiance_tname(up)) + "', qrot=" +
        std::string(qrot_direct ? "direct" : "scratch") +
        " [process totals: direct=" + std::to_string(g_ml8_radiance_direct_writes.load(std::memory_order_relaxed)) +
        " scratch=" + std::to_string(g_ml8_radiance_scratch_writes.load(std::memory_order_relaxed)) + "])");
    return 1; // internal "detected" signal only -- see ml8_radiance_mark_chain_skipped's comment
}

// LLAMA_ML8_PAIR_GEMM (default 1; 0 disables): two ML8_MUL_MAT nodes that are
// ADJACENT in the graph (node i and node i+1) and share the same quantized
// activation (src[2]) -- e.g. FFN gate and up -- are launched as one decode-v2
// m64 kernel (ggml_cuda_ml8_mul_mat_pair_m64) which writes both dsts; node i+1
// is then skipped. Safety: node i+1 must not read node i's dst or alias its
// memory, and the pair entry itself declines (no launch, no skip) on any shape,
// layout, or env it cannot reproduce exactly. Only adjacency is matched (no
// lookahead). The gate/up swiglu fusion runs first in ggml_cuda_try_fuse and
// keeps precedence; this only sees pairs that fusion did not take.
static int ggml_cuda_try_ml8_pair_gemm(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * e = getenv("LLAMA_ML8_PAIR_GEMM");
        return e == nullptr || e[0] != '0';
    }();
    if (!enabled || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * d0 = cgraph->nodes[i];
    ggml_tensor * d1 = cgraph->nodes[i + 1];
    if (d0->op != GGML_OP_ML8_MUL_MAT || d1->op != GGML_OP_ML8_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * x = d0->src[2];
    if (x == nullptr || d1->src[2] != x) {
        return 0;
    }
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (d1->src[s] == d0) {
            return 0;   // node i+1 consumes node i's output
        }
    }
    if (d0->data == d1->data || d0->data == x->data || d1->data == x->data) {
        return 0;
    }
    // ML8_3 gate/up pairs: same adjacency/alias rules above, ML8_3 pair launch (ml8_3_decode.cu).
    if (d0->src[0] != nullptr && d1->src[0] != nullptr &&
        d0->src[0]->type == GGML_TYPE_ML8_3 && d1->src[0]->type == GGML_TYPE_ML8_3) {
        return ggml_cuda_ml8_3_mul_mat_pair_m64(*ctx, d0, d1) ? 1 : 0;
    }
    // ML8_4-only kernel (decode-v2 m64 pair): never hand it an ML8_3 weight.
    if (d0->src[0] == nullptr || d1->src[0] == nullptr ||
        d0->src[0]->type != GGML_TYPE_ML8_4 || d1->src[0]->type != GGML_TYPE_ML8_4) {
        return 0;
    }
    if (ggml_cuda_ml8_mul_mat_pair_m64(*ctx, d0, d1)) {
        g_ml8_4_pair_fused_count.fetch_add(1, std::memory_order_relaxed);
        return 1;
    }
    return 0;
}

// try and fuse nodes and return the number of nodes to skip
// WP_ML8_GROUP_FUSE=1: DS4.1's split wo_a (src/models/deepseek41.cpp
// build_attention_tail) emits, per group g of G on attn_derope [K, G, M]:
//   [VIEW (g>0)] CONT FP8_QUANT_ROT ML8_MUL_MAT RESHAPE [CONCAT (g>0)]
// ending in CONCAT [N, G, M]. Matched at group 0's CONT and replaced by one
// quantize + one grouped GEMM (ggml_cuda_ml8_4_grouped_decode) writing the
// final CONCAT directly; every node in between is skipped. The chain's only
// outside inputs are x3d and the weights, and each intermediate has exactly
// one use, so skipping them cannot starve another consumer, and nothing live
// across the chain can share the final CONCAT's memory.
// WP_ML8_GROUP_FUSE_VERIFY=1 also runs the original nodes afterwards and logs
// the max difference (the original result is what stays in dst).
static int ggml_cuda_try_ml8_group_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] { const char * e = getenv("WP_ML8_GROUP_FUSE"); return e != nullptr && e[0] == '1'; }();
    static const bool verify  = [] { const char * e = getenv("WP_ML8_GROUP_FUSE_VERIFY"); return e != nullptr && e[0] == '1'; }();
    if (!enabled) {
        return 0;
    }
    ggml_tensor * cont0 = cgraph->nodes[i];
    if (cont0->op != GGML_OP_CONT || cont0->src[0] == nullptr || cont0->src[0]->op != GGML_OP_VIEW) {
        return 0;
    }
    const ggml_tensor * view0 = cont0->src[0];
    const ggml_tensor * x3d   = view0->src[0];
    if (x3d == nullptr || view0->view_offs != 0 || !ggml_is_contiguous(x3d) || x3d->ne[3] != 1) {
        return 0;
    }
    const int G = (int) x3d->ne[1];
    if (G < 2 || G > 8 || x3d->ne[2] > 16) {
        return 0;
    }
    const ggml_tensor * mm[8];
    const ggml_tensor * qrot0 = nullptr;
    const ggml_tensor * acc   = nullptr;
    int j = i;
    for (int g = 0; g < G; ++g) {
        if (g > 0) {
            if (j >= cgraph->n_nodes) return 0;
            const ggml_tensor * v = cgraph->nodes[j];
            if (v->op != GGML_OP_VIEW || v->src[0] != x3d || v->view_offs != (size_t) g * x3d->nb[1]) return 0;
            ++j;
        }
        if (j + 3 >= cgraph->n_nodes) return 0;
        const ggml_tensor * c  = cgraph->nodes[j];
        const ggml_tensor * q  = cgraph->nodes[j + 1];
        const ggml_tensor * m  = cgraph->nodes[j + 2];
        const ggml_tensor * rs = cgraph->nodes[j + 3];
        if (c->op != GGML_OP_CONT || (g > 0 && c->src[0] != cgraph->nodes[j - 1])) return 0;
        if (q->op != GGML_OP_FP8_QUANT_ROT || q->src[0] != c) return 0;
        if (m->op != GGML_OP_ML8_MUL_MAT || m->src[2] != q) return 0;
        if (m->src[0] == nullptr || m->src[0]->type != GGML_TYPE_ML8_4) return 0;   // ML8_4-only grouped kernel
        if (rs->op != GGML_OP_RESHAPE || rs->src[0] != m) return 0;
        if (!ggml_node_has_n_uses(cgraph, j, 1) || !ggml_node_has_n_uses(cgraph, j + 1, 1) ||
            !ggml_node_has_n_uses(cgraph, j + 2, 1)) return 0;
        if (g == 0) {
            qrot0 = q;
        } else if (memcmp(q->op_params, qrot0->op_params, 4 * sizeof(int32_t)) != 0 ||
                   q->src[1] != qrot0->src[1] || q->src[2] != nullptr) {
            return 0;   // every group must quantize identically for one shared quantize
        }
        mm[g] = m;
        j += 4;
        if (g == 0) {
            acc = rs;
        } else {
            if (j >= cgraph->n_nodes) return 0;
            const ggml_tensor * cc = cgraph->nodes[j];
            if (cc->op != GGML_OP_CONCAT || cc->src[0] != acc || cc->src[1] != rs || ggml_get_op_params_i32(cc, 0) != 1) return 0;
            if (g < G - 1 && !ggml_node_has_n_uses(cgraph, j, 1)) return 0;
            acc = cc;
            ++j;
        }
    }
    const int last = j - 1;
    ggml_tensor * dst = cgraph->nodes[last];

    if (!verify) {
        return ggml_cuda_ml8_4_grouped_decode(*ctx, qrot0, x3d, mm, G, dst) ? last - i : 0;
    }
    // Verify: the fused path reads its own copy of x3d and writes a scratch
    // output (the allocator may place dst over x3d, which is dead by then), the
    // original nodes then compute dst as usual, and the two are compared.
#ifdef GGML_USE_HIP
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    hipStreamIsCapturing(ctx->stream(), &cap);
    if (cap != hipStreamCaptureStatusNone) {
        return 0;   // verify syncs; leave captured segments on the original path
    }
#endif // GGML_USE_HIP
    ggml_cuda_pool_alloc<uint8_t> x_copy(ctx->pool(), ggml_nbytes(x3d));
    ggml_cuda_pool_alloc<uint8_t> out_copy(ctx->pool(), ggml_nbytes(dst));
    CUDA_CHECK(cudaMemcpyAsync(x_copy.get(), x3d->data, ggml_nbytes(x3d), cudaMemcpyDeviceToDevice, ctx->stream()));
    ggml_tensor x3d_v = *x3d;
    x3d_v.data = x_copy.get();
    ggml_tensor dst_v = *dst;
    dst_v.data = out_copy.get();
    if (!ggml_cuda_ml8_4_grouped_decode(*ctx, qrot0, &x3d_v, mm, G, &dst_v)) {
        return 0;
    }
    const size_t nbytes = ggml_nbytes(dst);
    std::vector<float> fused(nbytes / sizeof(float)), ref(nbytes / sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(fused.data(), out_copy.get(), nbytes, cudaMemcpyDeviceToHost, ctx->stream()));
    for (int k = i; k <= last; ++k) {
        ggml_tensor * n = cgraph->nodes[k];
        if (!ggml_cuda_is_view_or_noop(n)) {
            ggml_cuda_compute_forward(*ctx, n);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(ref.data(), dst->data, nbytes, cudaMemcpyDeviceToHost, ctx->stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t e = 0; e < ref.size(); ++e) {
        max_abs = std::max(max_abs, (double) std::fabs(fused[e] - ref[e]));
        max_ref = std::max(max_ref, (double) std::fabs(ref[e]));
    }
    static std::atomic<int> logged_per_m[17] = {};
    const double rel = max_ref > 0 ? max_abs / max_ref : 0.0;
    const int m_idx = (int) std::min<int64_t>(x3d->ne[2], 16);
    if (rel > 1e-4 || logged_per_m[m_idx].fetch_add(1) < 20) {
        fprintf(stderr, "wp ml8 group fuse verify: %s G=%d M=%lld N=%lld max_abs=%.6g max_ref=%.6g rel=%.3g\n",
                dst->name, G, (long long) x3d->ne[2], (long long) dst->ne[0], max_abs, max_ref,
                max_ref > 0 ? max_abs / max_ref : 0.0);
    }
    return last - i;
}

// Delta-net gate/beta prologue (qwen35.cpp build_layer_attn_linear): from the merged beta/alpha GEMM
// output ba, CONT(view alpha) -> ADD(dt) -> SOFTPLUS -> MUL(A) = gate and CONT(view beta) -> SIGMOID = beta,
// six launches per layer. Matched at the first of them when all six sit in one window with nothing but
// views between them and every intermediate has exactly one reader; one kernel then writes the MUL and
// SIGMOID dsts and the window is skipped. GGML_CUDA_GDN_GATE_FUSE=0 disables.
static int ggml_cuda_try_gdn_gate_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = [] { const char * e = getenv("GGML_CUDA_GDN_GATE_FUSE"); return e && e[0] == '0'; }();
    const ggml_tensor * first = cgraph->nodes[i];
    if (off || first->op != GGML_OP_CONT || first->src[0]->op != GGML_OP_VIEW) {
        return 0;
    }
    // a RESHAPE/VIEW of x has view_src == x (ggml collapses view chains)
    auto base = [](const ggml_tensor * t) {
        return (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_src != nullptr ? t->view_src : t;
    };
    const ggml_tensor * ba = first->src[0]->view_src;
    if (ba == nullptr || ba->type != GGML_TYPE_F32 || ba->nb[0] != sizeof(float) || ba->ne[2] != 1 || ba->ne[3] != 1) {
        return 0;
    }

    const ggml_tensor * cont_a = nullptr, * cont_b = nullptr, * add = nullptr, * sp = nullptr, * mul = nullptr, * sig = nullptr;
    int last = -1;
    const int W = std::min(cgraph->n_nodes, i + 24);
    for (int j = i; j < W && last < 0; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == ba && (!cont_a || !cont_b)) {
            // which half is alpha is decided by the ADD that reads it
            if (cont_a == nullptr && cont_b == nullptr) { cont_a = n; } else if (cont_b == nullptr) { cont_b = n; } else { return 0; }
        } else if (n->op == GGML_OP_ADD && add == nullptr) {
            add = n;
        } else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SOFTPLUS && sp == nullptr) {
            sp = n;
        } else if (n->op == GGML_OP_MUL && mul == nullptr) {
            mul = n;
        } else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID && sig == nullptr) {
            sig = n;
        } else {
            return 0;
        }
        if (cont_a && cont_b && add && sp && mul && sig) {
            last = j;
        }
    }
    if (last < 0) {
        return 0;
    }
    // orient: the ADD reads alpha (through reshapes), the SIGMOID reads beta
    if (base(add->src[0]) == cont_b) {
        std::swap(cont_a, cont_b);
    }
    const ggml_tensor * dt = add->src[1];
    const ggml_tensor * A  = mul->src[1];
    const int64_t       H  = cont_a->ne[0];
    if (base(add->src[0]) != cont_a || base(sig->src[0]) != cont_b || sp->src[0] != add || mul->src[0] != sp ||
        dt->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 || ggml_nelements(dt) != H || ggml_nelements(A) != H ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(A) ||
        cont_b->ne[0] != H || ggml_nelements(cont_a) != ggml_nelements(cont_b) ||
        cont_a->src[0]->nb[0] != sizeof(float) || cont_b->src[0]->nb[0] != sizeof(float) ||
        cont_a->src[0]->nb[1] != ba->nb[1] || cont_b->src[0]->nb[1] != ba->nb[1] ||
        ggml_nelements(cont_a) != H * ba->ne[1] ||
        mul->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mul) || !ggml_is_contiguous(sig) || ggml_nelements(mul) != ggml_nelements(cont_a) ||
        ggml_nelements(sig) != ggml_nelements(cont_b) ||
        (mul->flags | sig->flags | add->flags | sp->flags | cont_a->flags | cont_b->flags) & GGML_TENSOR_FLAG_OUTPUT) {
        return 0;
    }
    // intermediates are read only inside the chain; the outputs may not overlap what the kernel reads
    for (int j = i; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC && n->src[k]; ++k) {
            const ggml_tensor * src = n->src[k];
            for (const ggml_tensor * mid : { cont_a, cont_b, (const ggml_tensor *) add, sp }) {
                if ((src == mid || src->view_src == mid) && n != add && n != sp && n != mul && n != sig &&
                    !ggml_cuda_is_view_or_noop(n)) {
                    return 0;
                }
            }
        }
    }
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    bool alias_ba = false;
    for (const ggml_tensor * out : { mul, sig }) {
        if (overlap(out, dt) || overlap(out, A)) {
            return 0;
        }
        alias_ba = alias_ba || overlap(out, ba);
    }
    if (overlap(mul, sig)) {
        return 0;
    }
    if (!ggml_cuda_gdn_gate_beta(cuda_ctx->stream(), ba->data, (int64_t) ba->nb[1],
                                 (int64_t) cont_a->src[0]->view_offs, (int64_t) cont_b->src[0]->view_offs,
                                 (const float *) dt->data, (const float *) A->data, (float *) mul->data, (float *) sig->data,
                                 (int) H, ggml_nelements(cont_a) / H, alias_ba)) {
        return 0;
    }
    return last - i;
}


// Direct-view form of the gate/beta prologue (qwen4exp build_layer_attn_linear): no CONT between ba and the
// ops, so alpha = VIEW(ba) feeds ADD(dt) and beta = VIEW(ba) feeds SIGMOID. Same chain, same kernel and same
// skip as ggml_cuda_try_gdn_gate_fuse, matched at the first non-view node of the chain. Opt-in only:
// GGML_CUDA_GDN_GATE_FUSE=1 enables this form (the CONT form above is on unless set to 0).
static int ggml_cuda_try_gdn_gate_fuse_view(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_GATE_FUSE"); return e && e[0] == '1'; }();
    if (!on) {
        return 0;
    }
    const ggml_tensor * first = cgraph->nodes[i];
    auto is_unary = [](const ggml_tensor * n, ggml_unary_op u) { return n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == u; };
    if (!(first->op == GGML_OP_ADD || is_unary(first, GGML_UNARY_OP_SIGMOID)) || first->src[0] == nullptr ||
        first->src[0]->op != GGML_OP_VIEW) {
        return 0;
    }
    const ggml_tensor * ba = first->src[0]->view_src;
    if (ba == nullptr || ba->type != GGML_TYPE_F32 || ba->nb[0] != sizeof(float)) {
        return 0;
    }

    const ggml_tensor * alpha = nullptr, * beta = nullptr, * add = nullptr, * sp = nullptr, * mul = nullptr, * sig = nullptr;
    int last = -1;
    const int W = std::min(cgraph->n_nodes, i + 24);
    for (int j = i; j < W && last < 0; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        const bool src0_view_of_ba = n->src[0] != nullptr && n->src[0]->op == GGML_OP_VIEW && n->src[0]->view_src == ba;
        if (n->op == GGML_OP_ADD && add == nullptr && src0_view_of_ba) {
            add   = n;
            alpha = n->src[0];
        } else if (is_unary(n, GGML_UNARY_OP_SIGMOID) && sig == nullptr && src0_view_of_ba) {
            sig  = n;
            beta = n->src[0];
        } else if (is_unary(n, GGML_UNARY_OP_SOFTPLUS) && sp == nullptr) {
            sp = n;
        } else if (n->op == GGML_OP_MUL && mul == nullptr) {
            mul = n;
        } else {
            return 0;
        }
        if (add && sp && mul && sig) {
            last = j;
        }
    }
    if (last < 0) {
        return 0;
    }

    // alpha: [H, T, S] rows of ba (row r = t + s*T); beta: [1, H, T, S] with h at 4-byte stride
    const ggml_tensor * dt = add->src[1];
    const ggml_tensor * A  = mul->src[1];
    const int64_t       H  = alpha->ne[0];
    const int64_t       T  = alpha->ne[1];
    const int64_t       S  = alpha->ne[2];
    if (alpha->ne[3] != 1 || alpha->type != GGML_TYPE_F32 || alpha->nb[0] != sizeof(float) ||
        alpha->nb[1] != ba->nb[1] || alpha->nb[2] != ba->nb[1] * T ||
        beta->type != GGML_TYPE_F32 || beta->ne[0] != 1 || beta->ne[1] != H || beta->ne[2] != T || beta->ne[3] != S ||
        beta->nb[0] != sizeof(float) || beta->nb[1] != sizeof(float) || beta->nb[2] != ba->nb[1] ||
        beta->nb[3] != ba->nb[1] * T ||
        sp->src[0] != add || mul->src[0] != sp || add->src[0] != alpha || sig->src[0] != beta ||
        dt->type != GGML_TYPE_F32 || A->type != GGML_TYPE_F32 || ggml_nelements(dt) != H || ggml_nelements(A) != H ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(A) ||
        mul->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
        sp->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_is_contiguous(sig) ||
        ggml_nelements(mul) != H * T * S || ggml_nelements(sig) != H * T * S ||
        (mul->flags | sig->flags | add->flags | sp->flags) & GGML_TENSOR_FLAG_OUTPUT) {
        return 0;
    }
    // intermediates (ADD, SOFTPLUS) are read only inside the chain
    for (int j = i; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        for (int k = 0; k < GGML_MAX_SRC && n->src[k]; ++k) {
            const ggml_tensor * src = n->src[k];
            for (const ggml_tensor * mid : { (const ggml_tensor *) add, sp }) {
                if ((src == mid || src->view_src == mid) && n != add && n != sp && n != mul && n != sig &&
                    !ggml_cuda_is_view_or_noop(n)) {
                    return 0;
                }
            }
        }
    }
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    bool alias_ba = false;
    for (const ggml_tensor * out : { mul, sig }) {
        if (overlap(out, dt) || overlap(out, A)) {
            return 0;
        }
        alias_ba = alias_ba || overlap(out, ba);
    }
    if (overlap(mul, sig)) {
        return 0;
    }
    if (!ggml_cuda_gdn_gate_beta(cuda_ctx->stream(), ba->data, (int64_t) ba->nb[1],
                                 (int64_t) alpha->view_offs, (int64_t) beta->view_offs,
                                 (const float *) dt->data, (const float *) A->data, (float *) mul->data, (float *) sig->data,
                                 (int) H, T * S, alias_ba)) {
        return 0;
    }
    return last - i;
}

// GDN conv prologue: SSM_CONV -> SILU -> {RMS_NORM -> SCALE} on the q and k head views of the SiLU
// output (models.h build_gdn_l2_norm) in one kernel (ggml_cuda_op_ssm_conv_silu_l2). Runs at the
// SSM_CONV's turn and skips the four norm nodes by identity, so it requires that nothing but views
// and those four nodes sit between the SiLU and the last SCALE (an early write into a SCALE dst could
// otherwise clobber a still-live tensor the allocator placed there) and that nothing else reads the
// q/k range of the SiLU output, which the fused kernel leaves unwritten. GGML_CUDA_SSM_CONV_L2=0 disables.
static bool ggml_cuda_try_ssm_conv_l2_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = [] { const char * e = getenv("GGML_CUDA_SSM_CONV_L2"); return e && e[0] == '0'; }();
    if (off || !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        return false;
    }
    const ggml_tensor * conv = cgraph->nodes[i];
    ggml_tensor *       silu = cgraph->nodes[i + 1];
    // single-token decode gains nothing from the fused norm (measured) and its reduction order differs
    // from RMS_NORM's: keep decode bit-identical to the unfused graph
    static const bool l2_decode = [] { const char * e = getenv("GGML_CUDA_SSM_CONV_L2_DECODE"); return e && e[0] == '1'; }();
    if (conv->ne[1] < 2 && !l2_decode) {
        return false;
    }

    ggml_tensor * rms[2] = {};
    ggml_tensor * scl[2] = {};
    int           n_found = 0;
    for (int j = i + 2; j < cgraph->n_nodes && n_found < 4; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        const int k = n_found / 2;
        if (n_found % 2 == 0 && n->op == GGML_OP_RMS_NORM && n->src[0]->view_src == silu) {
            rms[k] = n;
        } else if (n_found % 2 == 1 && n->op == GGML_OP_SCALE && n->src[0] == rms[k]) {
            scl[k] = n;
        } else {
            return false;
        }
        n_found++;
    }
    if (n_found != 4) {
        return false;
    }

    const ggml_tensor * vq = rms[0]->src[0];
    const ggml_tensor * vk = rms[1]->src[0];
    const int64_t       qk_ch = vq->ne[0] * vq->ne[1];
    if (vq->type != GGML_TYPE_F32 || vq->ne[0] != 128 || vq->nb[0] != sizeof(float) || vq->nb[1] != 128 * sizeof(float) ||
        vq->nb[2] != silu->nb[1] || vq->ne[2] != silu->ne[1] || vq->ne[3] != silu->ne[2] || vq->view_offs != 0 ||
        vk->type != vq->type || vk->ne[0] != vq->ne[0] || vk->ne[1] != vq->ne[1] || vk->ne[2] != vq->ne[2] ||
        vk->ne[3] != vq->ne[3] || vk->nb[1] != vq->nb[1] || vk->nb[2] != vq->nb[2] ||
        vk->view_offs != (size_t) qk_ch * sizeof(float)) {
        return false;
    }
    float eps[2], post[2];
    for (int k = 0; k < 2; ++k) {
        float bias = 0.0f;
        memcpy(&eps[k],  rms[k]->op_params, sizeof(float));
        memcpy(&post[k], (const float *) scl[k]->op_params + 0, sizeof(float));
        memcpy(&bias,    (const float *) scl[k]->op_params + 1, sizeof(float));
        if (bias != 0.0f || ((rms[k]->flags | vq->flags | vk->flags) & GGML_TENSOR_FLAG_OUTPUT)) {
            return false;
        }
    }
    if (eps[0] != eps[1] || post[0] != post[1]) {
        return false;
    }

    // every reader of the norms' inputs/outputs and of the q/k range of the SiLU output is accounted for
    const size_t qk_end = 2 * (size_t) qk_ch * sizeof(float);
    for (int j = i + 2; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == scl[0] || n == scl[1]) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && n->src[s]; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == rms[0] || src == rms[1] || src->view_src == rms[0] || src->view_src == rms[1]) {
                return false;
            }
            if (n == rms[0] || n == rms[1] || ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            if (src == silu || (src->view_src == silu && src->view_offs < qk_end)) {
                return false;
            }
        }
    }

    if (!ggml_cuda_op_ssm_conv_silu_l2(*cuda_ctx, conv, silu, scl[0], scl[1], qk_ch, eps[0], post[0])) {
        return false;
    }
    // GGML_CUDA_SSM_CONV_L2_VERIFY=1: rerun the unfused conv+SiLU and both norms over the fused
    // outputs and log the max abs difference per tensor (diagnostic only; syncs the stream)
    static const bool verify = [] { const char * e = getenv("GGML_CUDA_SSM_CONV_L2_VERIFY"); return e && e[0] == '1'; }();
    if (verify) {
        cudaStream_t      stream = cuda_ctx->stream();
        std::vector<float> fused[3], ref[3];
        ggml_tensor *      outs[3] = { scl[0], scl[1], silu };
        const size_t       v_off   = 2 * (size_t) qk_ch;
        for (int k = 0; k < 3; ++k) {
            fused[k].resize(ggml_nelements(outs[k]));
            CUDA_CHECK(cudaMemcpyAsync(fused[k].data(), outs[k]->data, ggml_nbytes(outs[k]), cudaMemcpyDeviceToHost, stream));
        }
        ggml_cuda_op_ssm_conv(*cuda_ctx, const_cast<ggml_tensor *>(conv), nullptr, silu);
        for (int k = 0; k < 2; ++k) {
            GGML_ASSERT(ggml_cuda_op_rms_norm_fused_scale(*cuda_ctx, rms[k], scl[k]));
        }
        for (int k = 0; k < 3; ++k) {
            ref[k].resize(ggml_nelements(outs[k]));
            CUDA_CHECK(cudaMemcpyAsync(ref[k].data(), outs[k]->data, ggml_nbytes(outs[k]), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        float md[3] = {}, mr[3] = {};
        for (int k = 0; k < 3; ++k) {
            for (size_t e = 0; e < ref[k].size(); ++e) {
                if (k == 2 && (e % silu->ne[0]) < v_off) {
                    continue;
                }
                md[k] = std::max(md[k], std::fabs(fused[k][e] - ref[k][e]));
                mr[k] = std::max(mr[k], std::fabs(ref[k][e]));
            }
        }
        fprintf(stderr, "ssm_conv_l2 verify %s T=%lld: q maxdiff %.3g (max %.3g) k %.3g (%.3g) v %.3g (%.3g)\n",
                      conv->name, (long long) silu->ne[1], md[0], mr[0], md[1], mr[1], md[2], mr[2]);
    }
    for (int k = 0; k < 2; ++k) {
        g_fused_qrot_skip.insert(rms[k]);
        g_fused_qrot_skip.insert(scl[k]);
    }
    return true;
}

// Batched CPY: a run of consecutive same-shape CPY nodes whose source and destination
// pointers each advance by a constant (possibly negative) byte step becomes one launch.
// The recurrent rollback writes K conv-state snapshots per layer this way (a sliding
// window of conv_input into K cache groups in REVERSED order, see build_conv_state),
// K tiny launches per layer otherwise. GGML_CUDA_CPY_BATCH=0 disables.
template <typename T>
static __global__ void k_cpy_batched(const char * __restrict__ src, char * __restrict__ dst, const int64_t ne,
        const int64_t sne0, const int64_t sne1, const int64_t sne2,
        const int64_t snb0, const int64_t snb1, const int64_t snb2, const int64_t snb3,
        const int64_t dne0, const int64_t dne1, const int64_t dne2,
        const int64_t dnb0, const int64_t dnb1, const int64_t dnb2, const int64_t dnb3,
        const int64_t src_step, const int64_t dst_step) {
    const int64_t j = blockIdx.y;
    for (int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; e < ne; e += (int64_t) gridDim.x * blockDim.x) {
        int64_t r = e;
        const int64_t s0 = r % sne0; r /= sne0;
        const int64_t s1 = r % sne1; r /= sne1;
        const int64_t s2 = r % sne2; const int64_t s3 = r / sne2;
        r = e;
        const int64_t d0 = r % dne0; r /= dne0;
        const int64_t d1 = r % dne1; r /= dne1;
        const int64_t d2 = r % dne2; const int64_t d3 = r / dne2;
        *(T *) (dst + j * dst_step + d0 * dnb0 + d1 * dnb1 + d2 * dnb2 + d3 * dnb3) =
            *(const T *) (src + j * src_step + s0 * snb0 + s1 * snb1 + s2 * snb2 + s3 * snb3);
    }
}

// contiguous src and dst: a flat copy, no per-element index decomposition
template <typename T>
static __global__ void k_cpy_batched_contig(const char * __restrict__ src, char * __restrict__ dst, const int64_t ne,
        const int64_t src_step, const int64_t dst_step) {
    const T * s = (const T *) (src + (int64_t) blockIdx.y * src_step);
    T *       d = (T *)       (dst + (int64_t) blockIdx.y * dst_step);
    for (int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; e < ne; e += (int64_t) gridDim.x * blockDim.x) {
        d[e] = s[e];
    }
}

// byte extent [lo, hi) a strided view touches, relative to its data pointer
static int64_t ggml_cuda_view_extent(const ggml_tensor * t) {
    int64_t hi = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        hi += (t->ne[d] - 1) * (int64_t) t->nb[d];
    }
    return hi;
}

static int ggml_cuda_try_cpy_batch(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_CPY_BATCH");
        return e == nullptr || atoi(e) != 0;
    }();
    const ggml_tensor * c0 = cgraph->nodes[i];
    if (!enabled || c0->op != GGML_OP_CPY) {
        return 0;
    }
    const ggml_tensor * s0 = c0->src[0];
    const ggml_tensor * d0 = c0->src[1];
    if (s0->type != d0->type || ggml_blck_size(s0->type) != 1 ||
        (ggml_type_size(s0->type) != 4 && ggml_type_size(s0->type) != 2) ||
        ggml_nelements(s0) != ggml_nelements(d0) || s0->ne[0] == 0) {
        return 0;
    }
    const int64_t s_ext = ggml_cuda_view_extent(s0);
    const int64_t d_ext = ggml_cuda_view_extent(d0);

    int     n_cpy    = 1;
    int     last     = i;
    int64_t src_step = 0;
    int64_t dst_step = 0;
    const ggml_tensor * ps = s0;
    const ggml_tensor * pd = d0;
    for (int k = i + 1; k < cgraph->n_nodes && n_cpy < 65535; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        if (n->op != GGML_OP_CPY) {
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            break;
        }
        const ggml_tensor * s = n->src[0];
        const ggml_tensor * d = n->src[1];
        if (s->type != s0->type || d->type != d0->type ||
            memcmp(s->ne, s0->ne, sizeof(s->ne)) != 0 || memcmp(s->nb, s0->nb, sizeof(s->nb)) != 0 ||
            memcmp(d->ne, d0->ne, sizeof(d->ne)) != 0 || memcmp(d->nb, d0->nb, sizeof(d->nb)) != 0) {
            break;
        }
        const int64_t ss = (const char *) s->data - (const char *) ps->data;
        const int64_t ds = (const char *) d->data - (const char *) pd->data;
        if (n_cpy == 1) {
            // distinct destinations that never overlap each other
            if (ds == 0 || (ds > 0 ? ds : -ds) < d_ext) {
                break;
            }
            src_step = ss;
            dst_step = ds;
        } else if (ss != src_step || ds != dst_step) {
            break;
        }
        ps = s;
        pd = d;
        ++n_cpy;
        last = k;
    }
    if (n_cpy < 2) {
        return 0;
    }

    // no copy may read bytes another copy of the batch writes
    const char * s_base = (const char *) s0->data;
    const char * d_base = (const char *) d0->data;
    const int64_t s_lo = std::min<int64_t>(0, src_step * (n_cpy - 1));
    const int64_t s_hi = std::max<int64_t>(0, src_step * (n_cpy - 1)) + s_ext;
    const int64_t d_lo = std::min<int64_t>(0, dst_step * (n_cpy - 1));
    const int64_t d_hi = std::max<int64_t>(0, dst_step * (n_cpy - 1)) + d_ext;
    if (s_base + s_lo < d_base + d_hi && d_base + d_lo < s_base + s_hi) {
        return 0;
    }

    const int64_t ne = ggml_nelements(s0);
    const int block = 256;
    const int64_t gx = std::min<int64_t>((ne + block - 1) / block, 4096);
    const dim3 grid((unsigned) gx, (unsigned) n_cpy, 1);
#define GGML_CPY_BATCH_ARGS \
        (const char *) s0->data, (char *) d0->data, ne, \
        s0->ne[0], s0->ne[1], s0->ne[2], (int64_t) s0->nb[0], (int64_t) s0->nb[1], (int64_t) s0->nb[2], (int64_t) s0->nb[3], \
        d0->ne[0], d0->ne[1], d0->ne[2], (int64_t) d0->nb[0], (int64_t) d0->nb[1], (int64_t) d0->nb[2], (int64_t) d0->nb[3], \
        src_step, dst_step
    const bool contig = ggml_is_contiguous(s0) && ggml_is_contiguous(d0);
    if (contig && ggml_type_size(s0->type) == 4) {
        k_cpy_batched_contig<float><<<grid, block, 0, cuda_ctx->stream()>>>(
            (const char *) s0->data, (char *) d0->data, ne, src_step, dst_step);
    } else if (contig) {
        k_cpy_batched_contig<half><<<grid, block, 0, cuda_ctx->stream()>>>(
            (const char *) s0->data, (char *) d0->data, ne, src_step, dst_step);
    } else if (ggml_type_size(s0->type) == 4) {
        k_cpy_batched<float><<<grid, block, 0, cuda_ctx->stream()>>>(GGML_CPY_BATCH_ARGS);
    } else {
        k_cpy_batched<half><<<grid, block, 0, cuda_ctx->stream()>>>(GGML_CPY_BATCH_ARGS);
    }
#undef GGML_CPY_BATCH_ARGS
    CUDA_CHECK(cudaGetLastError());
    return last - i;
}

void ggml_cuda_op_dsv4_hc_post_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * sigmoid, const ggml_tensor * scale_op);

void ggml_cuda_op_dsv4_hc_post_sigmoid_rms(ggml_backend_cuda_context & ctx, ggml_tensor * hc_post,
        const ggml_tensor * sigmoid, const ggml_tensor * scale_op, const ggml_tensor * rms, ggml_tensor * mul);

// GGML_CUDA_HC_DECODE_FUSE=1 turns on the SIGMOID -> SCALE -> DSV4_HC_POST -> RMS_NORM -> MUL fusion (default off)
static bool ggml_cuda_hc_decode_fuse_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_HC_DECODE_FUSE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return enabled;
}

// hc_combine that closes one sublayer (qwen4exp build_hc_combine, comb == nullptr) followed by the
// rms_norm + mul that opens the next build_hc_mix, on F32 streams. Only hc_post and mul may have
// consumers outside the chain; the rms output and the sigmoid/scale intermediates must not.
static bool ggml_cuda_can_fuse_hc_post_rms(const ggml_cgraph * cgraph, int node_idx) {
    const std::initializer_list<enum ggml_op> ops = {
        GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };

    if (node_idx + 5 > cgraph->n_nodes || cgraph->nodes[node_idx]->op != GGML_OP_UNARY) {
        return false;
    }
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2, node_idx + 4 })) {
        return false;
    }
    if (!ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}, {3, 0, 2}})) {
        return false;
    }

    const ggml_tensor * sigmoid = cgraph->nodes[node_idx];
    const ggml_tensor * scale   = cgraph->nodes[node_idx + 1];
    const ggml_tensor * hc_post = cgraph->nodes[node_idx + 2];
    const ggml_tensor * rms     = cgraph->nodes[node_idx + 3];
    const ggml_tensor * mul     = cgraph->nodes[node_idx + 4];

    if (mul->src[0] != rms && mul->src[1] != rms) {
        return false;
    }
    const ggml_tensor * norm_w = mul->src[0] == rms ? mul->src[1] : mul->src[0];

    const ggml_tensor * x        = hc_post->src[0];
    const ggml_tensor * residual = hc_post->src[1];

    if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID || ggml_get_op_params_f32(scale, 1) != 0.0f ||
        hc_post->src[3] != nullptr) {
        return false;
    }
    if (sigmoid->src[0]->type != GGML_TYPE_F32 || sigmoid->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(sigmoid->src[0], scale)) {
        return false;
    }
    // weights are [hc, nt] and must match the residual's hc and x's token count
    if (scale->ne[0] != residual->ne[1] || scale->ne[1] != x->ne[1] || scale->ne[2] != 1 || scale->ne[3] != 1) {
        return false;
    }
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32 ||
        x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float)) {
        return false;
    }
    // rms over [n_embd, hc, nt] with the [n_embd, hc] norm weight broadcast over tokens
    if (!ggml_is_contiguous(hc_post) || rms->type != GGML_TYPE_F32 || !ggml_are_same_shape(rms, hc_post)) {
        return false;
    }
    if (mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, rms) ||
        mul->nb[0] != sizeof(float)) {
        return false;
    }
    if (norm_w->type != GGML_TYPE_F32 || norm_w->nb[0] != sizeof(float) || norm_w->ne[0] != hc_post->ne[0] ||
        norm_w->ne[1] != hc_post->ne[1] || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
        return false;
    }

    int out_nodes[] = { node_idx + 2, node_idx + 4 };
    return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, 5, out_nodes, 2);
}

// index of the first FP8_QUANT_ROT after nodes[src_idx] that reads nodes[src_idx] directly or through one
// RESHAPE/VIEW of it at byte offset 0; -1 if none
static int ggml_cuda_find_qrot_through_view(const ggml_cgraph * cgraph, int src_idx) {
    const ggml_tensor * src = cgraph->nodes[src_idx];
    for (int j = src_idx + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op != GGML_OP_FP8_QUANT_ROT || n->src[0] == nullptr) {
            continue;
        }
        const ggml_tensor * s = n->src[0];
        if (s == src) {
            return j;
        }
        if ((s->op == GGML_OP_RESHAPE || s->op == GGML_OP_VIEW) && s->src[0] == src && s->view_src == src &&
            s->view_offs == 0) {
            return j;
        }
    }
    return -1;
}

// GGML_CUDA_HC_NORM_QROT_FUSE=1 (default off): qwen4exp's hc_combine closing a sublayer, the grouped rms_norm*w opening
// the next build_hc_mix and that mix's hc_down/hc_inject quant (G=32, kind NONE) in one launch:
//   [SCALE(1/hc) ->] SIGMOID -> SCALE(2) -> DSV4_HC_POST -> RMS_NORM -> MUL(norm_w)  ...  [RESHAPE ->] FP8_QUANT_ROT
// The first six (five) nodes are consecutive; the quant may sit later (behind the reshapes) and is written early, so it
// is skipped by identity and no node between the MUL and the quant may touch its memory. Checked ahead of the
// SCALE -> SIGMOID -> SCALE -> HC_POST and the GGML_CUDA_HC_DECODE_FUSE matchers, which would otherwise take the head.
static int ggml_cuda_try_hc_norm_qrot(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node = cgraph->nodes[i];
    bool pre;
    if (node->op == GGML_OP_SCALE) {
        pre = true;
    } else if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID) {
        pre = false;
    } else {
        return 0;
    }
    const int n_ops = pre ? 6 : 5;
    if (i + n_ops > cgraph->n_nodes) {
        return 0;
    }
    const int s0      = pre ? i + 1 : i;   // SIGMOID
    const int hc_idx  = s0 + 2;
    const int mul_idx = s0 + 4;
    const ggml_tensor * sig = cgraph->nodes[s0];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    if (pre) {
        if (!ggml_can_fuse_subgraph(cgraph, i,
                { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                { hc_idx, mul_idx }) ||
            !ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}, {4, 0, 3}})) {
            return 0;
        }
    } else {
        if (!ggml_can_fuse_subgraph(cgraph, i,
                { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                { hc_idx, mul_idx }) ||
            !ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 2, 1}, {3, 0, 2}})) {
            return 0;
        }
    }
    const int q = ggml_cuda_find_qrot_through_view(cgraph, mul_idx);
    if (q < 0) {
        return 0;
    }
    ggml_tensor * qrot = cgraph->nodes[q];
    if (!ggml_cuda_qrot_ext_window_clear(cgraph, mul_idx, q, qrot)) {
        return 0;
    }
    const int out_nodes[] = { hc_idx, mul_idx };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 2)) {
        return 0;
    }
    if (!ggml_cuda_op_hc_post_norm_qrot(*cuda_ctx, pre ? cgraph->nodes[i] : nullptr, sig, cgraph->nodes[s0 + 1],
                                        cgraph->nodes[hc_idx], cgraph->nodes[s0 + 3], cgraph->nodes[mul_idx], qrot)) {
        return 0;
    }
    g_fused_qrot_skip.insert(qrot);
    return n_ops - 1;
}

// GGML_CUDA_QROT_SILU_FUSE=1 (default off): [SCALE ->] SILU -> FP8_QUANT_ROT(G=32, kind NONE) in one launch (qwen4exp
// hc_up input). The SILU must be the quant's only reader and the SCALE the SILU's only reader. The quant may sit later
// than the SILU; it is then written early and skipped by identity (same window rule as MT_ML8_QROT_PROLOGUE_EXT).
static int ggml_cuda_try_qrot_silu(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * node = cgraph->nodes[i];
    const ggml_tensor * scale = nullptr;
    int silu_idx = i;
    if (node->op == GGML_OP_SCALE) {
        if (i + 1 >= cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * nx = cgraph->nodes[i + 1];
        if (nx->op != GGML_OP_UNARY || ggml_get_unary_op(nx) != GGML_UNARY_OP_SILU || nx->src[0] != node ||
            !ggml_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY })) {
            return 0;
        }
        scale    = node;
        silu_idx = i + 1;
    } else if (!(node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU)) {
        return 0;
    }
    ggml_tensor * silu = cgraph->nodes[silu_idx];
    ggml_tensor * qrot = ggml_cuda_find_qrot_consumer(cgraph, silu_idx);  // requires the SILU's single reader
    if (qrot == nullptr) {
        return 0;
    }
    int q = -1;
    for (int j = silu_idx + 1; j < cgraph->n_nodes; ++j) {
        if (cgraph->nodes[j] == qrot) {
            q = j;
            break;
        }
    }
    if (q < 0 || !ggml_cuda_qrot_ext_window_clear(cgraph, silu_idx, q, qrot)) {
        return 0;
    }
    if (!ggml_cuda_op_qrot_g32_scale_silu(*cuda_ctx, scale, silu, qrot)) {
        return 0;
    }
    if (q == silu_idx + 1) {
        return q - i;
    }
    g_fused_qrot_skip.insert(qrot);
    if (silu_idx == i) {
        g_fused_qrot_skip.insert(silu);
        return 0;
    }
    return silu_idx - i;
}

// ---- Upstream Inkling 2 fusions (ggml-org #33060, from upstream ggml-cuda/fusion.cu; 2026-12-01 sync D9) ----
// The fork keeps its own fusion engine in this file and does not build upstream's fusion.cu; only this
// self-contained Inkling block is taken, and ggml_cuda_try_fuse tries it first, as upstream does.
// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, outs, 2) ||
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = cur_in_place || Ts <= 8 ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}


static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }

    // D9: upstream's Inkling 2 chains first (upstream order); a no-match returns 0 and the fork engine runs
    if (const int n_skip = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n_skip;
    }

    // the fork fusions predate upstream's matmul weight scales (#28898, scale as a src of the matmul) and would drop
    // the scale: a scaled matmul runs unfused, and ggml_cuda_compute_forward applies (or the kernel folds) its scale
    {
        const ggml_tensor * n0 = cgraph->nodes[i];
        if ((n0->op == GGML_OP_MUL_MAT || n0->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(n0, 0) != NULL) {
            return 0;
        }
    }

    if (const int n_skip = ggml_cuda_try_cpy_batch(cuda_ctx, cgraph, i)) {
        return n_skip;
    }

    // BEGIN GDN-GLUE-FUSE
    // heterogeneous F32 copies (GDN post-scan state write-back), WP_GDN_GLUE_FUSE=1; see gdn-glue.cu
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
    const bool gdn_glue_stream_busy = !cuda_ctx->stream_context().concurrent_events.empty() || !wp_phase::pending().empty();
#else
    const bool gdn_glue_stream_busy = !cuda_ctx->stream_context().concurrent_events.empty();
#endif
    if (const int n_skip = ggml_cuda_try_gdn_glue_cpy_group(cuda_ctx, cgraph, i, gdn_glue_stream_busy)) {
        return n_skip;
    }
    // END GDN-GLUE-FUSE

    // delta-net gate/beta, direct-view layout (GGML_CUDA_GDN_GATE_FUSE=1; see ggml_cuda_try_gdn_gate_fuse_view)
    if (const int n_skip = ggml_cuda_try_gdn_gate_fuse_view(cuda_ctx, cgraph, i)) {
        return n_skip;
    }

    // BEGIN HC-GLUE-FUSE
    // WP_HC_GLUE_FUSE=1 (default off): decode HC glue in fewer launches, bit-identical to the chain it replaces.
    //   (a) [SCALE(gate_in) ->] SIGMOID -> SCALE(gate_out) -> DSV4_HC_POST -> RMS_NORM -> MUL [-> FP8_QUANT_ROT G=32 NONE]
    //   (b) SCALE -> UNARY(SILU|SIGMOID|TANH) -> SCALE -> FP8_QUANT_ROT G=32 NONE
    // Runs before the SCALE-led {SCALE,UNARY,SCALE,HC_POST} and scale/unary matchers, which otherwise claim the chain at
    // its first node. Kernels: dsv4-hc.cu (ggml_cuda_op_hc_glue_post_rms, ggml_cuda_op_hcg_scale_unary_qrot).
    {
        // WP_HC_GLUE_FUSE bitmask, read once. 1 = HC post + rms_norm (+ quant) glue; 2 = [SCALE ->] UNARY -> [SCALE ->]
        // FP8_QUANT_ROT; 4 = MoE shared-expert issue gate (MOE-GLUE-FUSE block below). "1" alone = glue only.
        static const int wp_hc_glue_mask = [] {
            const char * e = getenv("WP_HC_GLUE_FUSE");
            return e == nullptr ? 0 : (int) strtol(e, nullptr, 0);
        }();
        void ggml_cuda_op_hc_glue_post_rms(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_in,
                const ggml_tensor * sigmoid, const ggml_tensor * scale_out, ggml_tensor * hc_post,
                const ggml_tensor * rms, ggml_tensor * mul, ggml_tensor * q_out, int dep_shift);
        void ggml_cuda_op_hcg_scale_unary_qrot(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_pre,
                const ggml_tensor * unary, const ggml_tensor * scale_post, ggml_tensor * qrot);

        auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
            if (a->data == nullptr || b->data == nullptr) {
                return false;
            }
            const char * a0 = (const char *) a->data;
            const char * b0 = (const char *) b->data;
            return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
        };
        // FP8_QUANT_ROT G=32 kind NONE reading the K-wide [K, nt] f32 row set `src` (src = the producer's output or
        // a view at offset 0 of it); returns its node index, or -1
        auto find_quant = [&](int prod_idx, const ggml_tensor * src_expect, int64_t K, int64_t nt) -> int {
            // the first FP8_QUANT_ROT that reads the producer through any chain of offset-0 RESHAPE/VIEW nodes
            // (the real HC site is MUL -> RESHAPE -> RESHAPE -> FP8_QUANT_ROT)
            int q = -1;
            {
                const ggml_tensor * alias[16];
                int na = 0;
                alias[na++] = cgraph->nodes[prod_idx];
                for (int j = prod_idx + 1; j < cgraph->n_nodes && q < 0; ++j) {
                    const ggml_tensor * t = cgraph->nodes[j];
                    if (t->src[0] == nullptr) {
                        continue;
                    }
                    bool from_alias = false;
                    for (int a = 0; a < na; ++a) {
                        if (t->src[0] == alias[a]) {
                            from_alias = true;
                            break;
                        }
                    }
                    if (!from_alias) {
                        continue;
                    }
                    if (t->op == GGML_OP_FP8_QUANT_ROT) {
                        q = j;
                    } else if ((t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) && t->view_offs == 0 && na < 16) {
                        alias[na++] = t;
                    }
                }
            }
            if (q < 0) {
                return -1;
            }
            const ggml_tensor * qr = cgraph->nodes[q];
            const int32_t *     pp = (const int32_t *) qr->op_params;
            if (qr->type != GGML_TYPE_I8 || !ggml_is_contiguous(qr) || pp[2] != GGML_FP8_QUANT_ROT_KIND_NONE ||
                pp[3] != 32 || qr->src[1] != nullptr || qr->src[2] != nullptr) {
                return -1;
            }
            const ggml_tensor * qx = qr->src[0];
            if (qx == nullptr || qx->type != GGML_TYPE_F32 || !ggml_is_contiguous(qx) || qx->ne[0] != K ||
                ggml_nrows(qx) != nt || qx->data != cgraph->nodes[prod_idx]->data ||
                (src_expect != nullptr && qx != src_expect && qx->view_src != src_expect)) {
                return -1;
            }
            if (K % 32 != 0 || qr->ne[0] != K + (K / 32) * (int64_t) sizeof(float) || ggml_nrows(qr) != nt) {
                return -1;
            }
            // the fused launch writes the quant output at node i, so no node in (i, q) may touch its bytes
            // the consumers read the quant's flags (ML8_QROT_FLAG_TILED layout); the fused launch does not write them,
            // so only a plain (flags == 0) quant is folded
            if (ggml_get_op_params_i32(qr, ML8_QROT_OP_PARAM_FLAGS) != 0) {
                return -1;   // the caller logs the quant-fold decline
            }
            if (!ggml_cuda_qrot_ext_window_clear(cgraph, i, q, qr)) {
                return -1;
            }
            return q;
        };

        // WP_HC_GLUE_LOG=1: one line per declined glue candidate (first 400 only), naming the failed check
        static const bool wp_hc_glue_log = [] {
            const char * e = getenv("WP_HC_GLUE_LOG");
            return e != nullptr && e[0] != '\0' && e[0] != '0';
        }();
        static int wp_hc_glue_log_count = 0;
        auto hc_dec = [&](int idx, const char * why) {
            if (wp_hc_glue_log && wp_hc_glue_log_count < 400) {
                ++wp_hc_glue_log_count;
                fprintf(stderr, "[hc-glue] node %d: %s\n", idx, why);
            }
        };
        // WP_HC_GLUE_LOG: each matched site once (node index + kind), with the names, data pointers and op params of
        // the tensors it consumes (SCALE scale/bias, UNARY op, quant flags)
        static std::set<std::string> wp_hc_logged;
        auto hc_match = [&](int idx, const char * what, std::initializer_list<const ggml_tensor *> ts) {
            if (!wp_hc_glue_log || !wp_hc_logged.insert(std::to_string(idx) + what).second) {
                return;
            }
            fprintf(stderr, "[hc-glue] MATCH node %d %s:", idx, what);
            for (const ggml_tensor * t : ts) {
                if (t == nullptr) {
                    continue;
                }
                fprintf(stderr, " | %s '%s' data=%p bytes=%zu", ggml_op_name(t->op), ggml_get_name(t), t->data, ggml_nbytes(t));
                if (t->op == GGML_OP_SCALE) {
                    fprintf(stderr, " s=%g b=%g", (double) ggml_get_op_params_f32(t, 0), (double) ggml_get_op_params_f32(t, 1));
                }
                if (t->op == GGML_OP_UNARY) {
                    fprintf(stderr, " unary=%d", (int) ggml_get_unary_op(t));
                }
                if (t->op == GGML_OP_FP8_QUANT_ROT) {
                    fprintf(stderr, " flags=%d", (int) ggml_get_op_params_i32(t, ML8_QROT_OP_PARAM_FLAGS));
                }
            }
            fprintf(stderr, "\n");
        };

        // SIGMOID -> SCALE -> HC_POST -> RMS_NORM -> MUL window validator: the checks of ggml_cuda_can_fuse_hc_post_rms with
        // the failing one named (nullptr = ok). The post SCALE's bias is applied by the kernel, so it is not a reason here.
        auto hc_glue_why = [&](int node_idx) -> const char * {
            const std::initializer_list<enum ggml_op> ops = {
                GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };
            if (node_idx + 5 > cgraph->n_nodes) {
                return "window runs past the end of the graph";
            }
            if (cgraph->nodes[node_idx]->op != GGML_OP_UNARY) {
                return "head is not UNARY";
            }
            if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2, node_idx + 4 })) {
                if (wp_hc_glue_log) {
                    // per window node: op, name, readers counted by pointer over the whole graph, graph-output flag
                    fprintf(stderr, "[hc-glue] node %d window:", node_idx);
                    for (int k = 0; k < 5; ++k) {
                        const ggml_tensor * t = cgraph->nodes[node_idx + k];
                        int uses = 0;
                        for (int m = 0; m < cgraph->n_nodes; ++m) {
                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                uses += cgraph->nodes[m]->src[s] == t;
                            }
                        }
                        fprintf(stderr, " [%s '%s' uses=%d out=%d]", ggml_op_name(t->op), ggml_get_name(t), uses,
                                (int) ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0));
                    }
                    fprintf(stderr, "\n");
                }
                return "ggml_can_fuse_subgraph failed (op order, an intermediate read outside the window, or a graph output)";
            }
            if (!ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}, {3, 0, 2}})) {
                return "edges: SCALE must read SIGMOID, HC_POST src[2] the SCALE, RMS src[0] the HC_POST";
            }
            const ggml_tensor * sigmoid = cgraph->nodes[node_idx];
            const ggml_tensor * scale   = cgraph->nodes[node_idx + 1];
            const ggml_tensor * hc_post = cgraph->nodes[node_idx + 2];
            const ggml_tensor * rms     = cgraph->nodes[node_idx + 3];
            const ggml_tensor * mul     = cgraph->nodes[node_idx + 4];
            if (mul->src[0] != rms && mul->src[1] != rms) {
                return "MUL does not read the RMS output";
            }
            const ggml_tensor * norm_w   = mul->src[0] == rms ? mul->src[1] : mul->src[0];
            const ggml_tensor * x        = hc_post->src[0];
            const ggml_tensor * residual = hc_post->src[1];
            if (ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
                return "UNARY is not SIGMOID";
            }
            if (hc_post->src[3] != nullptr) {
                return "HC_POST has a comb operand (src[3])";
            }
            if (sigmoid->src[0]->type != GGML_TYPE_F32 || sigmoid->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
                !ggml_are_same_shape(sigmoid->src[0], scale)) {
                return "SIGMOID/SCALE type or shape";
            }
            if (scale->ne[0] != residual->ne[1] || scale->ne[1] != x->ne[1] || scale->ne[2] != 1 || scale->ne[3] != 1) {
                return "gate weights are not [hc, nt] (hc from the residual, nt from x)";
            }
            if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || hc_post->type != GGML_TYPE_F32 ||
                x->nb[0] != sizeof(float) || residual->nb[0] != sizeof(float)) {
                return "x/residual/HC_POST type or element stride";
            }
            if (!ggml_is_contiguous(hc_post)) {
                return "HC_POST output not contiguous";
            }
            if (rms->type != GGML_TYPE_F32 || !ggml_are_same_shape(rms, hc_post)) {
                return "RMS output type or shape";
            }
            if (mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, rms) ||
                mul->nb[0] != sizeof(float)) {
                return "MUL output type, contiguity or shape";
            }
            if (norm_w->type != GGML_TYPE_F32 || norm_w->nb[0] != sizeof(float) || norm_w->ne[0] != hc_post->ne[0] ||
                norm_w->ne[1] != hc_post->ne[1] || norm_w->ne[2] != 1 || norm_w->ne[3] != 1) {
                return "norm weight is not [n_embd, hc] F32";
            }
            // output/input overlaps are checked by the clobber rule of the matcher below (it also admits the residual alias)
            return nullptr;
        };

        auto hc_glue_try = [&]() -> int {
            const int           n  = cgraph->n_nodes;
            ggml_tensor *       t0 = cgraph->nodes[i];

            // (a) HC glue: SCALE-led (pre) or SIGMOID-led
            if ((wp_hc_glue_mask & 1) &&
                (t0->op == GGML_OP_SCALE || (t0->op == GGML_OP_UNARY && ggml_get_unary_op(t0) == GGML_UNARY_OP_SIGMOID)) &&
                i + 1 < n) {
                const bool pre   = t0->op == GGML_OP_SCALE;
                const int  sig   = pre ? i + 1 : i;
                const int  n_ops = pre ? 6 : 5;
                if (sig + 4 < n) {
                    const int hc_idx  = sig + 2;
                    const int mul_idx = sig + 4;
                    const ggml_tensor * sig_n = cgraph->nodes[sig];
                    bool ok = sig_n->op == GGML_OP_UNARY && ggml_get_unary_op(sig_n) == GGML_UNARY_OP_SIGMOID &&
                              sig_n->src[0] != nullptr && sig_n->src[0]->nb[0] == sizeof(float);
                    if (ok && pre) {
                        // the pre SCALE's bias is applied by the kernel (scale_f32's expression); only the types/edges matter
                        ok = t0->type == GGML_TYPE_F32 && sig_n->src[0] == t0 &&
                             t0->src[0] != nullptr && t0->src[0]->type == GGML_TYPE_F32 && t0->src[0]->nb[0] == sizeof(float) &&
                             ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                                     { hc_idx, mul_idx }) &&
                             ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}, {4, 0, 3}});
                    }
                    if (ok) {
                        // shapes, types and the memory window: the same validator the DECODE_FUSE matcher uses
                        if (!ok) {
                            hc_dec(i, pre ? "pre chain (SCALE,SIGMOID,SCALE,HC_POST,RMS,MUL) subgraph/edges/types declined"
                                          : "SIGMOID chain subgraph/edges/types declined");
                        }
                        if (ok) {
                            if (const char * why = hc_glue_why(sig)) {
                                ok = false;
                                hc_dec(i, why);
                            }
                        }
                    }
                    // the glue kernel's band: whole 32-groups per stream and one float4 slot per thread (n_embd <= 4096)
                    if (ok) {
                        const int64_t n_embd = cgraph->nodes[hc_idx]->src[0]->ne[0];
                        // the blocks (hc * nt) must fit the residual-alias flag array (dsv4-hc.cu hcg_done, 4096)
                        const int64_t n_tok_hc = hc_idx >= 0 ? cgraph->nodes[hc_idx]->src[1]->ne[1] * cgraph->nodes[hc_idx]->src[0]->ne[1] : 0;
                        ok = n_embd % 32 == 0 && n_embd <= 4096 && n_tok_hc <= 4096;
                        if (!ok) {
                            hc_dec(i, "outside the glue band (n_embd %32 and <= 4096, hc*nt <= 4096)");
                        }
                    }
                    if (ok && pre) {
                        // the pre-scale's logits must cover the [hc, nt] weights the kernel reads
                        const ggml_tensor * hp   = cgraph->nodes[hc_idx];
                        const int64_t       hc   = hp->src[1]->ne[1];
                        const int64_t       nt   = hp->src[0]->ne[1];
                        ok = t0->src[0]->ne[0] >= hc && t0->src[0]->ne[1] >= nt;
                    }
                    // the fused launch writes hp and mul while other blocks still read the window's inputs. Those inputs
                    // are checked here, leaves included: ggml_cuda_check_fusion_memory_ranges skips GGML_OP_NONE srcs, and
                    // a freed leaf (e.g. the residual) can be reused by the allocator for an output.
                    if (ok) {
                        const ggml_tensor * whp  = cgraph->nodes[hc_idx];
                        const ggml_tensor * wmul = cgraph->nodes[mul_idx];
                        // mul may alias the residual (real layout: mul(it) == residual(it - k), residual - mul = k whole
                        // token slabs, or identical). The kernel orders that case with dep_shift (dsv4-hc.cu).
                        const ggml_tensor * rsd  = whp->src[1];
                        const int64_t       rdel = (int64_t) ((const char *) rsd->data - (const char *) wmul->data);
                        const bool res_alias_ok = rsd != nullptr && ggml_is_contiguous(rsd) && ggml_is_contiguous(wmul) &&
                                                  rsd->nb[1] == wmul->nb[1] && rsd->nb[2] == wmul->nb[2] && rsd->nb[2] > 0 &&
                                                  (rdel == 0 || (rdel > 0 && rdel % (int64_t) rsd->nb[2] == 0));
                        for (int j = i; j <= mul_idx && ok; ++j) {
                            const ggml_tensor * wn = cgraph->nodes[j];
                            for (int s = 0; s < GGML_MAX_SRC && ok; ++s) {
                                const ggml_tensor * src = wn->src[s];
                                if (src == nullptr) {
                                    continue;
                                }
                                bool elided = false;   // an intermediate of this window: read in-block, never stored
                                for (int k2 = i; k2 <= mul_idx; ++k2) {
                                    if (cgraph->nodes[k2] == src) {
                                        elided = true;
                                        break;
                                    }
                                }
                                const bool mul_res_alias = res_alias_ok && src == rsd && !overlaps(whp, src);
                                if (!elided && (overlaps(whp, src) || (overlaps(wmul, src) && !mul_res_alias))) {
                                    ok = false;
                                    if (wp_hc_glue_log && wp_hc_glue_log_count < 400) {
                                        ++wp_hc_glue_log_count;
                                        fprintf(stderr, "[hc-glue] node %d: clobber: '%s' reads '%s' (%s, delta from mul %lld B) "
                                                        "which overlaps %s\n", i, ggml_get_name(wn), ggml_get_name(src),
                                                ggml_op_name(src->op), (long long) ((const char *) src->data - (const char *) wmul->data),
                                                overlaps(whp, src) ? "hp" : "mul");
                                    }
                                }
                            }
                        }
                    }
                    if (ok) {
                        ggml_tensor *       hp   = cgraph->nodes[hc_idx];
                        ggml_tensor *       mul  = cgraph->nodes[mul_idx];
                        const ggml_tensor * rms  = cgraph->nodes[sig + 3];
                        // residual-alias ordering: the clobber rule above admits an overlap only as the whole-slab alias
                        // (residual - mul = k slabs), so the shift is k * hc blocks; 0 when the ranges do not overlap
                        int dep_shift = 0;
                        {
                            const ggml_tensor * rs = hp->src[1];
                            const int64_t       rd = (int64_t) ((const char *) rs->data - (const char *) mul->data);
                            if (rd > 0 && overlaps(mul, rs) && rs->nb[2] > 0) {
                                dep_shift = (int) ((rd / (int64_t) rs->nb[2]) * rs->ne[1]);
                            }
                        }
                        const ggml_tensor * x    = hp->src[0];
                        const ggml_tensor * res  = hp->src[1];
                        const ggml_tensor * nw   = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                        const ggml_tensor * lg   = pre ? t0->src[0] : sig_n->src[0];
                        const int64_t       K    = x->ne[0] * res->ne[1];
                        const int64_t       nt   = x->ne[1];
                        // quant consumer of the MUL output (possibly behind a view at offset 0)
                        int q = find_quant(mul_idx, mul, K, nt);
                        if (q < 0) {
                            int qn = -1;
                            for (int m = mul_idx + 1; m < n && qn < 0; ++m) {
                                if (cgraph->nodes[m]->op == GGML_OP_FP8_QUANT_ROT) {
                                    qn = m;
                                }
                            }
                            if (wp_hc_glue_log && qn >= 0 && wp_hc_glue_log_count < 400) {
                                ++wp_hc_glue_log_count;
                                const ggml_tensor * qs = cgraph->nodes[qn]->src[0];
                                fprintf(stderr, "[hc-glue] node %d: quant fold declined: first FP8_QUANT_ROT after the MUL is node %d "
                                                "reading '%s' (%s); alias chain or shape/window/overlap check failed\n", i, qn,
                                        qs ? ggml_get_name(qs) : "?", qs ? ggml_op_name(qs->op) : "?");
                            } else {
                                hc_dec(i, "quant fold declined: no FP8_QUANT_ROT after the MUL");
                            }
                        }
                        if (q >= 0) {
                            ggml_tensor * qr = cgraph->nodes[q];
                            const ggml_tensor * ins[] = { x, res, lg, nw, hp, mul };
                            for (const ggml_tensor * t : ins) {
                                if (overlaps(qr, t)) {
                                    q = -1;
                                    break;
                                }
                            }
                            if (q >= 0) {
                                ggml_cuda_op_hc_glue_post_rms(*cuda_ctx, pre ? t0 : nullptr, sig_n, cgraph->nodes[sig + 1],
                                        hp, rms, mul, qr, dep_shift);
                                hc_match(i, "glue+quant", { pre ? t0 : nullptr, sig_n, cgraph->nodes[sig + 1], hp, rms, mul, qr });
                                g_fused_qrot_skip.insert(qr);
                                return n_ops - 1;
                            }
                        }
                        ggml_cuda_op_hc_glue_post_rms(*cuda_ctx, pre ? t0 : nullptr, sig_n, cgraph->nodes[sig + 1],
                                hp, rms, mul, nullptr, dep_shift);
                        hc_match(i, "glue", { pre ? t0 : nullptr, sig_n, cgraph->nodes[sig + 1], hp, rms, mul });
                        return n_ops - 1;
                    }
                }
            }

            // (b2) SCALE -> UNARY(SILU|SIGMOID|TANH) -> FP8_QUANT_ROT G=32 (the real site: 97 per graph, e.g. the
            // hc_ffn_up / shared-expert input). The UNARY output is read only by the quant.
            if ((wp_hc_glue_mask & 2) && t0->op == GGML_OP_SCALE && i + 2 < n) {
                const ggml_tensor * u = cgraph->nodes[i + 1];
                const bool uop_ok = u->op == GGML_OP_UNARY && (ggml_get_unary_op(u) == GGML_UNARY_OP_SILU ||
                                    ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(u) == GGML_UNARY_OP_TANH);
                if (uop_ok && t0->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 && t0->src[0] != nullptr &&
                    t0->src[0]->type == GGML_TYPE_F32 && t0->src[0]->nb[0] == sizeof(float) && u->ne[0] % 32 == 0 &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { i + 1 }) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}}) && ggml_is_contiguous(u)) {
                    const int64_t K  = u->ne[0];
                    const int64_t nt = ggml_nrows(u);
                    const ggml_tensor * qc = ggml_cuda_find_qrot_consumer(cgraph, i + 1);
                    int q = -1;
                    for (int j = i + 2; qc != nullptr && j < n; ++j) {
                        if (cgraph->nodes[j] == qc) {
                            q = j;
                            break;
                        }
                    }
                    if (q >= 0) {
                        ggml_tensor * qr = cgraph->nodes[q];
                        const int32_t * pp = (const int32_t *) qr->op_params;
                        if (qr->type == GGML_TYPE_I8 && ggml_is_contiguous(qr) && pp[2] == GGML_FP8_QUANT_ROT_KIND_NONE &&
                            pp[3] == 32 && qr->src[1] == nullptr && qr->src[2] == nullptr && qr->src[0] == u &&
                            qr->ne[0] == K + (K / 32) * (int64_t) sizeof(float) && ggml_nrows(qr) == nt &&
                            ggml_cuda_qrot_ext_window_clear(cgraph, i + 1, q, qr) && !overlaps(qr, t0->src[0]) &&
                            ggml_get_op_params_i32(qr, ML8_QROT_OP_PARAM_FLAGS) == 0) {
                            ggml_cuda_op_hcg_scale_unary_qrot(*cuda_ctx, t0, u, nullptr, qr);
                            hc_match(i, "scale-unary-qrot", { t0, u, qr });
                            g_fused_qrot_skip.insert(qr);
                            return 1;
                        }
                    }
                }
            }

            // (b) SCALE -> UNARY(SILU|SIGMOID|TANH) -> SCALE -> FP8_QUANT_ROT G=32
            if ((wp_hc_glue_mask & 2) && t0->op == GGML_OP_SCALE && i + 3 < n) {
                const ggml_tensor * u  = cgraph->nodes[i + 1];
                const ggml_tensor * s2 = cgraph->nodes[i + 2];
                const bool uop_ok = u->op == GGML_OP_UNARY && (ggml_get_unary_op(u) == GGML_UNARY_OP_SILU ||
                                    ggml_get_unary_op(u) == GGML_UNARY_OP_SIGMOID || ggml_get_unary_op(u) == GGML_UNARY_OP_TANH);
                if (uop_ok && s2->op == GGML_OP_SCALE && t0->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 &&
                    s2->type == GGML_TYPE_F32 && t0->src[0] != nullptr && t0->src[0]->type == GGML_TYPE_F32 &&
                    t0->src[0]->nb[0] == sizeof(float) && s2->ne[0] % 32 == 0 &&
                    ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { i + 2 }) &&
                    ggml_check_edges(cgraph, i, {{1, 0, 0}, {2, 0, 1}}) && ggml_is_contiguous(s2)) {
                    const int64_t K  = s2->ne[0];
                    const int64_t nt = ggml_nrows(s2);
                    // the quant reads exactly the scale2 output (single reader)
                    const ggml_tensor * qc = ggml_cuda_find_qrot_consumer(cgraph, i + 2);
                    int q = -1;
                    for (int j = i + 3; qc != nullptr && j < n; ++j) {
                        if (cgraph->nodes[j] == qc) {
                            q = j;
                            break;
                        }
                    }
                    if (q >= 0) {
                        ggml_tensor * qr = cgraph->nodes[q];
                        const int32_t * pp = (const int32_t *) qr->op_params;
                        if (qr->type == GGML_TYPE_I8 && ggml_is_contiguous(qr) && pp[2] == GGML_FP8_QUANT_ROT_KIND_NONE &&
                            pp[3] == 32 && qr->src[1] == nullptr && qr->src[2] == nullptr && qr->src[0] == s2 &&
                            qr->ne[0] == K + (K / 32) * (int64_t) sizeof(float) && ggml_nrows(qr) == nt &&
                            ggml_cuda_qrot_ext_window_clear(cgraph, i + 2, q, qr) && ggml_get_op_params_i32(qr, ML8_QROT_OP_PARAM_FLAGS) == 0 &&
                            !overlaps(qr, t0->src[0])) {
                            ggml_cuda_op_hcg_scale_unary_qrot(*cuda_ctx, t0, u, s2, qr);
                            hc_match(i, "scale-unary-scale-qrot", { t0, u, s2, qr });
                            g_fused_qrot_skip.insert(qr);
                            return 2;
                        }
                    }
                }
            }
            return 0;
        };

        if (wp_hc_glue_mask & 3) {
            if (const int n_skip = hc_glue_try()) {
                return n_skip;
            }
        }
    }
    // END HC-GLUE-FUSE

    // BEGIN MOE-GLUE-FUSE
    // WP_HC_GLUE_FUSE=1 (default off): the MoE shared-expert issue gate (shexp_after_issue / graph_dispatcher::after_issue):
    //   gated = SCALE(cur, 1) -> [VIEW] -> zero = SCALE(VIEW_1d(issued), 0) -> ACC_inplace(gated, zero, offset 0)
    // is one launch instead of scale_f32_vec16 + scale_f32 + acc_f32_inplace_one. Kernel: dsv4-hc.cu moe_shexp_scale_acc_f32.
    {
        // WP_HC_GLUE_FUSE bit 4 (same env as the HC block above)
        static const int wp_moe_glue_mask = [] {
            const char * e = getenv("WP_HC_GLUE_FUSE");
            return e == nullptr ? 0 : (int) strtol(e, nullptr, 0);
        }();
        void ggml_cuda_op_moe_shexp_scale_acc(ggml_backend_cuda_context & ctx, const ggml_tensor * gated,
                const ggml_tensor * gate_scale, ggml_tensor * acc);
        auto moe_try = [&]() -> int {
            const int           n = cgraph->n_nodes;
            const ggml_tensor * g = cgraph->nodes[i];
            if (g->op != GGML_OP_SCALE || g->type != GGML_TYPE_F32 || g->src[0] == nullptr || g->src[0]->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(g) || !ggml_is_contiguous(g->src[0]) || !ggml_are_same_shape(g, g->src[0])) {
                return 0;
            }
            int j = i + 1;
            while (j < n && cgraph->nodes[j]->op == GGML_OP_VIEW) {
                ++j;
            }
            if (j >= n) {
                return 0;
            }
            const ggml_tensor * z = cgraph->nodes[j];
            if (z->op != GGML_OP_SCALE || z->type != GGML_TYPE_F32 || z->src[0] == nullptr || z->src[0]->op != GGML_OP_VIEW ||
                z->src[0]->type != GGML_TYPE_F32 || ggml_nelements(z->src[0]) != 1 || ggml_nelements(z) != 1) {
                return 0;
            }
            int k = j + 1;
            while (k < n && cgraph->nodes[k]->op == GGML_OP_VIEW) {
                ++k;
            }
            if (k >= n) {
                return 0;
            }
            ggml_tensor * acc = cgraph->nodes[k];
            if (acc->op != GGML_OP_ACC || acc->type != GGML_TYPE_F32 || acc->src[0] != g || acc->src[1] != z ||
                acc->data != g->data || !ggml_are_same_shape(acc, g) || ggml_get_op_params_i32(acc, 3) != 0) {
                return 0;
            }
            // g and z have no readers outside the window; the skipped views are read only inside it
            for (int m = 0; m < n; ++m) {
                if (m == i || m == j || m == k) {
                    continue;
                }
                const ggml_tensor * t = cgraph->nodes[m];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    const ggml_tensor * src = t->src[s];
                    if (src == nullptr) {
                        continue;
                    }
                    if (src == g || src == z) {
                        return 0;
                    }
                    // skipped views (between i and k) may only be read inside the window
                    if (m < i || m > k) {
                        for (int q = i + 1; q < k; ++q) {
                            if (src == cgraph->nodes[q] && cgraph->nodes[q]->op == GGML_OP_VIEW) {
                                return 0;
                            }
                        }
                    }
                }
            }
            // the gate element must not live inside the output
            if (ggml_nbytes(z->src[0]) > 0 && acc->data != nullptr) {
                const char * a0 = (const char *) acc->data;
                const char * b0 = (const char *) z->src[0]->data;
                if (b0 < a0 + ggml_nbytes(acc) && a0 < b0 + ggml_nbytes(z->src[0])) {
                    return 0;
                }
            }
            ggml_cuda_op_moe_shexp_scale_acc(*cuda_ctx, g, z, acc);
            return k - i;
        };
        if (wp_moe_glue_mask & 4) {
            if (const int n_skip = moe_try()) {
                return n_skip;
            }
        }
    }
    // END MOE-GLUE-FUSE

    // HC combine + next mix's norm + its G=32 quant (GGML_CUDA_HC_NORM_QROT_FUSE=1), and [SCALE ->] SILU + G=32

    // HC combine + next mix's norm + its G=32 quant (GGML_CUDA_HC_NORM_QROT_FUSE=1), and [SCALE ->] SILU + G=32
    // quant (GGML_CUDA_QROT_SILU_FUSE=1); both default off, checked before the scale/unary/hc_post matchers below
    if (ggml_cuda_hc_norm_qrot_fuse_enabled()) {
        if (const int n_skip = ggml_cuda_try_hc_norm_qrot(cuda_ctx, cgraph, i)) {
            return n_skip;
        }
    }
    if (ggml_cuda_qrot_silu_fuse_enabled()) {
        const size_t skip_before = g_fused_qrot_skip.size();
        const int    n_skip      = ggml_cuda_try_qrot_silu(cuda_ctx, cgraph, i);
        if (n_skip != 0 || g_fused_qrot_skip.size() != skip_before) {
            return n_skip;
        }
    }

    // escape hatch for the scale + unary [+ scale] fusion only, for A/B without a rebuild
    static const bool disable_scale_unary_fusion =
        getenv("GGML_CUDA_DISABLE_SCALE_UNARY_FUSION") != nullptr &&
        std::atoi(getenv("GGML_CUDA_DISABLE_SCALE_UNARY_FUSION"));

    ggml_tensor * node = cgraph->nodes[i];

    // the ML8 fusions all end in gfx1201-only kernels
    const bool ml8_rdna4 = !ggml_cuda_ml8_4_use_generic(cuda_ctx->device);

    if (const int grp_skip = ml8_rdna4 ? ggml_cuda_try_ml8_group_fuse(cuda_ctx, cgraph, i) : 0) {
        return grp_skip;
    }

    // MT_ML8_4_GEMM_LOG=2: one-shot graph-shape dump, independent of whether
    // the fuse itself is enabled (diagnostic only).
    if (node->op == GGML_OP_ML8_MUL_MAT) {
        ml8_4_radiance_maybe_dump_graph_shape(cgraph, i);
    }

    // MT_ML8_4_RADIANCE_FUSE (default 0), only when MT_ML8_4_PREFILL_RADIANCE!=0
    // (this fusion only ever feeds that GEMM path) -- see the doc comment above
    // ggml_cuda_try_ml8_radiance_pattern_a for the full contract. Checked
    // ahead of every other pattern below that could also match GGML_OP_ADD,
    // GGML_OP_RMS_NORM or GGML_OP_GLU (the existing RMS_NORM/MUL/FP8_QUANT_ROT
    // and RMS_NORM/MUL fusions further down) so it gets first refusal;
    // declining (env off, M<=32 decode, or any shape mismatch -- always
    // logged under MT_ML8_4_GEMM_LOG=1, see the pattern bodies) falls
    // straight through to those, unchanged. Bitmask: 1=pattern A (both the
    // ADD and no-add/RMS_NORM forms), 4=pattern B(split), 8=pattern C; bit 2
    // (the fused, non-split gate_up form) is dead -- the graph never
    // produces it, so pattern B (combined) was removed entirely.
    //
    // Chain-227 execution-model rework: these patterns only DETECT and
    // register a deferred plan at the chain's HEAD (see
    // ggml_cuda_try_ml8_radiance_pattern_a/_c/_b_split's own comments for
    // why -- ggml's graph allocator assumes in-order execution, so running
    // the fused kernel this early, before every node between the head and
    // the qrot has actually run, can read/write memory a still-live
    // intermediate in that span also owns). A nonzero return here means
    // only "this pattern's detection fired" -- we return a literal 0 to OUR
    // OWN caller (the main graph-walk loop), which then finds `node` (the
    // head) in g_fused_qrot_skip (inserted by the pattern function itself,
    // see ml8_radiance_mark_chain_skipped) via the check right after that
    // loop's own call to this function, and skips its normal dispatch that
    // way. The deferred kernel itself runs later, at the qrot's own normal
    // turn -- see the GGML_OP_FP8_QUANT_ROT branch below.
    if (ml8_rdna4 && ml8_4_radiance_fuse_enabled() && ml8_4_prefill_radiance_active()) {
        // Any node's own normal turn where a deferred COPY plan was
        // registered for IT specifically (by pattern A/C's own detection,
        // at the chain's head) -- the qrot's own copy (A_tiled+a_scale,
        // also sets ML8_QROT_FLAG_TILED) AND, for a y_out-bearing chain,
        // the multi-use MUL's/mul_gate's own y_out copy (chain 243 item 1)
        // -- are both serviced here, keyed by `node`'s own tensor pointer,
        // regardless of its op. A cheap, usually-empty map lookup; always
        // returns 0, but inserts `node` into g_fused_qrot_skip on a hit so
        // the main loop skips just this one node's own (now-redundant)
        // dispatch, in place, without touching whatever sits after it in
        // cgraph order (chain 242: a literal skip-count would have skipped
        // the qrot's own consumer ML8_MUL_MAT -- garbage).
        (void) ggml_cuda_try_ml8_radiance_exec_copy(cuda_ctx, node, cgraph, i);
        if (g_fused_qrot_skip.count(node)) {
            return 0;
        }
        // MT_ML8_4_RADIANCE_VERIFY=1: same idiom, but for the verify plan
        // map instead -- this ACTUALLY RUNS the qrot's own plain dispatch
        // itself (ggml_cuda_compute_node_now) before comparing, then marks
        // it skipped so the main loop doesn't dispatch it a second time.
        if (ml8_4_radiance_verify_enabled()) {
            (void) ggml_cuda_try_ml8_radiance_exec_verify(cuda_ctx, node);
            if (g_fused_qrot_skip.count(node)) {
                return 0;
            }
        }
        // the radiance patterns are prefill-only (each declines for M <= the decode band, but only after
        // walking the graph for consumers); decide once per graph from its ML8 GEMM row count
        const bool radiance_prefill_graph = ml8_4_radiance_graph_is_prefill(cgraph);
        if (radiance_prefill_graph && (ml8_4_radiance_fuse_mask() & 1) && (node->op == GGML_OP_ADD || node->op == GGML_OP_RMS_NORM)) {
            if (ggml_cuda_try_ml8_radiance_pattern_a(cuda_ctx, cgraph, i) != 0) {
                return 0;
            }
        }
        // Pattern C: the GDN output gated RMSNorm feeding ssm_out -- same
        // RMS_NORM anchor as pattern A (this site has no residual-add form),
        // tried after A declines for it (A's own hop 3 hands off here
        // silently when it detects the gdn gate MUL -- see pattern A's own
        // hop 3 comment -- instead of logging a decline).
        if (radiance_prefill_graph && (ml8_4_radiance_fuse_mask() & 8) && node->op == GGML_OP_RMS_NORM) {
            if (ggml_cuda_try_ml8_radiance_pattern_c(cuda_ctx, cgraph, i) != 0) {
                return 0;
            }
        }
        // ggml_glu_split form -- no single gate_up ML8_MUL_MAT to anchor on
        // (that's the dead, removed combined form), so this triggers off
        // the GLU node itself; gate/up (earlier indices) run normally.
        if (radiance_prefill_graph && (ml8_4_radiance_fuse_mask() & 4) && node->op == GGML_OP_GLU) {
            if (ggml_cuda_try_ml8_radiance_pattern_b_split(cuda_ctx, cgraph, i) != 0) {
                return 0;
            }
        }
    }

    // MAD-406 follow-up (chain 313): GDN concat elision, gated internally by MAD_USE_R4D_GDN and
    // MAD_USE_R4D_GDN_CONV. Must run at GGML_OP_CONCAT's OWN turn -- earlier in cgraph->nodes than
    // the SSM_CONV hook below, since identity-skip cannot retroactively un-execute an
    // already-dispatched node. See ggml_cuda_try_gdn_concat_elide's own comment (mt_gdn_r4d.cuh)
    // for the full design.
    if (node->op == GGML_OP_CONCAT) {
        if (ggml_cuda_try_gdn_concat_elide(cgraph, i, *cuda_ctx) != 0) {
            return 0;
        }
    }

    // GDN conv input: a CONCAT read only by its SSM_CONV is skipped here and read by that SSM_CONV
    if (node->op == GGML_OP_CONCAT && ggml_cuda_ssm_conv_try_elide_concat(*cuda_ctx, cgraph, i)) {
        g_fused_qrot_skip.insert(node);
        // decode: the conv kernel also writes the new conv state, so its deferred CPY is skipped too
        if (const auto * wcpys = ggml_cuda_ssm_conv_wb_cpys(node)) {
            for (const ggml_tensor * wcpy : *wcpys) {
                g_fused_qrot_skip.insert(wcpy);
            }
        }
        return 0;
    }

    // MAD-406 follow-up: GDN conv-prep fusion, gated internally by
    // MAD_USE_R4D_GDN_CONV=1. Matched producers are skipped by identity
    // (g_fused_qrot_skip), not a contiguous index range. Placed before the
    // existing SSM_CONV+SILU fusion checks so it gets first refusal.
    if (node->op == GGML_OP_SSM_CONV) {
        // Nonzero = fired. Matched nodes are already in g_fused_qrot_skip
        // (identity skip, not a contiguous range -- same as the radiance
        // patterns above). Return 0 so the main loop skips this SSM_CONV
        // via that set instead of i += N.
        if (ggml_cuda_try_gdn_conv_prep_fusion(cgraph, i, *cuda_ctx) != 0) {
            return 0;
        }
    }


    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;

        if (can_fuse) {
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                // WP_DSV4_ROUTER_FUSE (default off): DeepSeek-V4.1 sqrtsoftplus router tail with
                // exp_probs_b and norm. Uses the bit-exact kernel in topk-moe.cu. The generic
                // ggml_cuda_should_use_topk_moe whitelist rejects 384 experts, so this branch
                // bypasses it only when the knob is set.
                if (args.sqrt_softplus && args.prob_bias && args.norm && clamp != nullptr &&
                        ggml_cuda_dsv4_router_fuse_enabled()) {
                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_dsv4_router_exact_match(logits, weights, ids, clamp, scale, bias) &&
                            ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                        if (ggml_cuda_dsv4_router_fuse_diff_enabled()) {
                            // debug: run the unfused chain, then compare the fused result against it
                            for (int j = i; j < i + (int) ops.size(); ++j) {
                                ggml_tensor * n = cgraph->nodes[j];
                                if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                    continue;
                                }
                                ggml_cuda_compute_forward(*cuda_ctx, n);
                            }
                            ggml_cuda_op_topk_moe_dsv4_exact_diff(*cuda_ctx, logits, weights, ids, clamp, scale, bias);
                        } else {
                            ggml_cuda_op_topk_moe_dsv4_exact(*cuda_ctx, logits, weights, ids, clamp, scale, bias);
                        }
                        return ops.size() - 1;
                    }
                } else if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    // ml8: rotation → mul_mat (G.6.d). The FWHT + H_a^T fold into the GEMM's
    // activation-quantize prologue, eliding the rotation node entirely.
    if (node->op == GGML_OP_ML8_APPLY_ROTATION &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ML8_APPLY_ROTATION, GGML_OP_ML8_MUL_MAT }, { i + 1 }) &&
        ggml_cuda_ml8_can_fuse_rot_mm(cgraph->nodes[i], cgraph->nodes[i + 1])) {
        ggml_cuda_op_ml8_mul_mat_fused(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 1]);
        return 1;
    }

    // ml8: FFN {gate mul_mat, up mul_mat, swiglu} -> one fused GEMM whose
    // epilogue computes silu(gate)*up and stores it once (MAD-305 fused-FFN
    // task). Only the pattern shape is matched here (both node[i]/node[i+1]
    // being ML8_MUL_MAT feeding node[i+2]'s GLU, with no other consumer of
    // either mul_mat's output -- ggml_can_fuse_subgraph enforces that);
    // every actual eligibility check (same shared x, same N/K, RDNA4_TRFEED
    // layout, M>32 prefill-only, SWIGLU not swapped, matching lut_group_off,
    // etc.) lives in ggml_cuda_ml8_can_fuse_ffn_swiglu (ml8.cu) so it stays
    // in one place. glu->src[0] is always the SiLU'd operand and src[1] the
    // multiplied one (ggml_swiglu(a,b) never swaps them), but the GRAPH may
    // emit the gate/up ML8_MUL_MAT nodes in either index order, so try both
    // assignments of {node[i], node[i+1]} to {gate, up} rather than assuming
    // node[i] is gate.
    if (node->op == GGML_OP_ML8_MUL_MAT && i + 2 < cgraph->n_nodes &&
        cgraph->nodes[i + 1]->op == GGML_OP_ML8_MUL_MAT &&
        cgraph->nodes[i + 2]->op == GGML_OP_GLU &&
        ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ML8_MUL_MAT, GGML_OP_ML8_MUL_MAT, GGML_OP_GLU }, { i + 2 })) {
        ggml_tensor * mm0 = cgraph->nodes[i];
        ggml_tensor * mm1 = cgraph->nodes[i + 1];
        ggml_tensor * glu = cgraph->nodes[i + 2];
        ggml_tensor * mm_gate = (glu->src[0] == mm0) ? mm0 : mm1;
        ggml_tensor * mm_up   = (glu->src[0] == mm0) ? mm1 : mm0;
        if (ggml_cuda_ml8_can_fuse_ffn_swiglu(mm_gate, mm_up, glu)) {
            ggml_cuda_op_ml8_ffn_gate_up_swiglu(*cuda_ctx, mm_gate, mm_up, glu);
            return 2;
        }
    }

    // ml8: two adjacent ML8_MUL_MAT nodes on the same quantized activation
    // (e.g. FFN gate/up when the swiglu fusion above did not take them) as one
    // decode-v2 m64 launch. See ggml_cuda_try_ml8_pair_gemm.
    if (ml8_rdna4 && node->op == GGML_OP_ML8_MUL_MAT) {
        if (const int pair_skip = ggml_cuda_try_ml8_pair_gemm(cuda_ctx, cgraph, i)) {
            return pair_skip;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (node->op == GGML_OP_MUL && ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // broadcast multiply-add: {REPEAT(_4D), MUL, ADD} and {MUL, ADD}
    if (node->op == GGML_OP_REPEAT || node->op == GGML_OP_MUL) {
        const int n_skip = ggml_cuda_try_fuse_bcast_mul_add(cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    // MAD-88 (A2): the fused-mmvq paths below bundle gate + up into a
    // single mmvq call with fusion.gate set. When routing is active, the
    // gate and up consolidated parents have placeholder data; honoring
    // routing for both vx AND vgate would require a parallel expert_ptrs
    // array for the gate weight. Out of scope for tonight — let the op
    // fall through to the unfused dispatcher path which already routes
    // correctly via Phase A2.
    const bool routing_active_for_fusion = ggml_cuda_has_routed_expert_ptrs() ||
        (node->op == GGML_OP_MUL_MAT_ID && ggml_mul_mat_id_get_expert_ptrs_n_as(node) > 0);

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        if (node->op != op) continue;
        if (routing_active_for_fusion && op == GGML_OP_MUL_MAT_ID) continue;
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = ggml_cuda_get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], /*force_mm_id =*/ false, &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], /*force_mm_id =*/ false, &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, /*force_mm_id =*/ false, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        if (node->op != op) continue;
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = ggml_cuda_get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (!with_bias && src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool is_id = op == GGML_OP_MUL_MAT_ID;
                const int64_t ncols = is_id ? src1->ne[2] : src1->ne[1];
                const bool use_mmvq = is_id ? ncols <= get_mmvq_mmid_max_batch(src0->type, cc) :
                                            ggml_cuda_should_use_mmvq(src0->type, cc, ncols);
                const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                               ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                               src0->view_src;
                if (!use_mmvq && !bad_padding_clear &&
                        ggml_cuda_should_use_mmq(src0->type, cc, ncols, /*n_experts =*/ is_id ? src0->ne[2] : 0)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(mm_node, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, out_node, /*force_mm_id =*/ false, &fusion_data);
                    return n_ops - 1;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        if (node->op != op) continue;
        if (routing_active_for_fusion && op == GGML_OP_MUL_MAT_ID) continue;
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    // residual ADD -> RMS_NORM -> MUL -> FP8_QUANT_ROT: the ADD (whose sum other nodes still read) is folded
    // into the fused-norm quant kernel
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM &&
        cgraph->nodes[i + 1]->src[0] == node && ggml_can_fuse(cgraph, i + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }) &&
        ggml_node_has_n_uses(cgraph, i + 2, 1)) {  // the normed row must have no reader but the quant
        ggml_tensor * qrot = (i + 3 < cgraph->n_nodes && cgraph->nodes[i + 3]->op == GGML_OP_FP8_QUANT_ROT &&
                              cgraph->nodes[i + 3]->src[0] == cgraph->nodes[i + 2])
                                 ? cgraph->nodes[i + 3]
                                 : ggml_cuda_find_qrot_consumer(cgraph, i + 2);
        if (qrot && ggml_cuda_op_fp8_quant_rot_fused_add_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], qrot)) {
            if (qrot == cgraph->nodes[i + 3]) {
                return 3;
            }
            g_fused_qrot_skip.insert(qrot);
            return 2;
        }
    }

    // MT_ML8_QROT_PROLOGUE_EXT (default off): elementwise producers of a G=32 FP8_QUANT_ROT folded into its LDS prologue
    if (ggml_cuda_ml8_qrot_prologue_ext_enabled()) {
        // SILU -> FP8_QUANT_ROT (hc gate: silu(w_down) feeding the hc_up FP8 matmul)
        if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SILU) {
            if (const int n_skip = ggml_cuda_try_qrot_ext(*cuda_ctx, cgraph, i, i, ML8_QROT_EXT_SILU, node->src[0], nullptr)) {
                return n_skip;
            }
        }
        // MUL -> FP8_QUANT_ROT (attention output gate operand product feeding wo)
        if (node->op == GGML_OP_MUL) {
            if (const int n_skip = ggml_cuda_try_qrot_ext(*cuda_ctx, cgraph, i, i, ML8_QROT_EXT_MUL, node->src[0], node->src[1])) {
                return n_skip;
            }
        }
        // SIGMOID -> MUL -> FP8_QUANT_ROT (attn gate: attn * sigmoid(gate)); the sigmoid must have the MUL as its only reader
        if (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL && ggml_node_has_n_uses(cgraph, i, 1)) {
            const ggml_tensor * mul = cgraph->nodes[i + 1];
            const bool sig_is_src0 = mul->src[0] == node;
            const bool sig_is_src1 = mul->src[1] == node;
            if (sig_is_src0 != sig_is_src1) {
                const ggml_tensor * other = sig_is_src0 ? mul->src[1] : mul->src[0];
                if (const int n_skip = ggml_cuda_try_qrot_ext(*cuda_ctx, cgraph, i, i + 1, ML8_QROT_EXT_MUL_SIGMOID,
                                                              other, node->src[0])) {
                    return n_skip;
                }
            }
        }
    }

    // SwiGLU split -> FP8_QUANT_ROT (FFN down input, GDN output gate): the GLU folded into the quant
    if (node->op == GGML_OP_GLU) {
        ggml_tensor * qrot = ggml_cuda_find_qrot_consumer(cgraph, i);  // requires the GLU's single reader
        if (qrot == nullptr && ggml_node_has_n_uses(cgraph, i, 1)) {
            // or through one single-reader RESHAPE/VIEW (the GDN output gate: [head, n_head] -> [n_embd_v])
            for (int j = i + 1; j < cgraph->n_nodes && qrot == nullptr; ++j) {
                ggml_tensor * v = cgraph->nodes[j];
                if ((v->op == GGML_OP_RESHAPE || v->op == GGML_OP_VIEW) && v->src[0] == node) {
                    ggml_tensor * q = ggml_node_has_n_uses(cgraph, j, 1) ? ggml_cuda_find_qrot_consumer(cgraph, j) : nullptr;
                    if (q != nullptr) {
                        qrot = q;
                    }
                    break;
                }
            }
        }
        if (qrot && ggml_cuda_op_fp8_quant_rot_fused_glu(*cuda_ctx, node, qrot)) {
            if (i + 1 < cgraph->n_nodes && qrot == cgraph->nodes[i + 1]) {
                return 1;
            }
            g_fused_qrot_skip.insert(qrot);
            g_fused_qrot_skip.insert(node);
            return 0;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_FP8_QUANT_ROT }, {}) &&
        ggml_cuda_op_fp8_quant_rot_fused_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
        return 2;
    }

    // qwen35 expands attn_norm (RMS+MUL) before QKV creates QUANT_ROT, so the
    // 3-op pattern is often not consecutive. MUL still has a single QUANT consumer.
    if (ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
        ggml_tensor * qrot = ggml_cuda_find_qrot_consumer(cgraph, i + 1);
        const bool already_tried_consecutive = (i + 2 < cgraph->n_nodes && qrot == cgraph->nodes[i + 2]);
        if (qrot && !already_tried_consecutive &&
            ggml_cuda_op_fp8_quant_rot_fused_norm(*cuda_ctx, node, cgraph->nodes[i + 1], qrot)) {
            g_fused_qrot_skip.insert(qrot);
            return 1;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // RMS_NORM -> SCALE (the delta-net q/k L2-normalize, models.h build_gdn_l2_norm):
    // one launch instead of two, bit-identical (see ggml_cuda_op_rms_norm_fused_scale).
    if (ggml_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }) &&
        cgraph->nodes[i + 1]->src[0] == node &&
        ggml_cuda_op_rms_norm_fused_scale(*cuda_ctx, node, cgraph->nodes[i + 1])) {
        return 1;
    }

    if (node->op == GGML_OP_SSM_CONV && ggml_cuda_try_ssm_conv_l2_fuse(cuda_ctx, cgraph, i)) {
        return 1;
    }

    if (node->op == GGML_OP_CONT) {
        if (const int n_skip = ggml_cuda_try_gdn_gate_fuse(cuda_ctx, cgraph, i)) {
            return n_skip;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    // GGML_CUDA_HC_DECODE_FUSE=1: hc_combine + the next rms_norm/mul in one launch (default off).
    // Checked before the SIGMOID -> SCALE -> HC_POST match below, which would otherwise take the sigmoid node.
    if (ggml_cuda_hc_decode_fuse_enabled() && ggml_cuda_can_fuse_hc_post_rms(cgraph, i)) {
        ggml_cuda_op_dsv4_hc_post_sigmoid_rms(*cuda_ctx, cgraph->nodes[i + 2], node, cgraph->nodes[i + 1],
                cgraph->nodes[i + 3], cgraph->nodes[i + 4]);
        return 4;
    }

    // GGML_CUDA_HC_POST_GATE_FUSE=0 turns off the SIGMOID -> SCALE -> HC_POST fusion (default on)
    static const bool hc_post_gate_fuse = [] {
        const char * e = getenv("GGML_CUDA_HC_POST_GATE_FUSE");
        return e == nullptr || strcmp(e, "0") != 0;
    }();

    if (hc_post_gate_fuse && ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post_sigmoid(*cuda_ctx, cgraph->nodes[i + 2], node, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // scale + unary [+ scale] for the remaining unary ops (softcap above keeps the tanh 3-node case).
    // GGML_CUDA_DISABLE_SCALE_UNARY_FUSION=1 turns this off without a rebuild.
    if (node->op == GGML_OP_SCALE && !disable_scale_unary_fusion) {
        for (ggml_unary_op uop : { GGML_UNARY_OP_SILU, GGML_UNARY_OP_SIGMOID, GGML_UNARY_OP_TANH }) {
            if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { uop })) {
                ggml_cuda_op_scale_unary_scale(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
                return 2;
            }

            if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY }, { uop })) {
                ggml_cuda_op_scale_unary_scale(*cuda_ctx, node, cgraph->nodes[i + 1], nullptr);
                return 1;
            }
        }
    }

    return 0;
}

#ifdef USE_CUDA_GRAPH
// vram-budget: per-device cap on ggml_cuda_wp_graph_counters::exec_bytes_live
// (the sum of measured hipGraphInstantiate deltas for execs currently alive
// on this device). MB, read once via getenv (called from the hot instantiate
// path -- see ggml_cuda_wp_hip_graphs_enabled() above for why a live getenv()
// per call is unacceptable here). 0 disables the budget (pre-existing
// unbounded behavior). Default 512 MiB.
static size_t ggml_cuda_graph_vram_budget_bytes() {
    static const size_t budget_bytes = [] {
        const char * e = getenv("GGML_CUDA_GRAPH_VRAM_BUDGET_MB");
        long mb = 512;
        if (e != nullptr) {
            mb = atol(e);
            if (mb < 0) {
                mb = 512;
            }
        }
        return (size_t) mb * 1024ull * 1024ull;
    }();
    return budget_bytes;
}

// vram-budget: floor charge (MiB) applied to graph->exec_bytes when the
// measured cudaMemGetInfo delta around cudaGraphInstantiate reads exactly 0
// -- i.e. when the runtime doesn't expose this device's real per-exec cost
// (see the instantiate site's else-if below and the device-1 note in the
// GGML_CUDA_GRAPH_VRAM_BUDGET_MB comment above). Default 2 MiB, matching the
// smallest real charge measured on gfx1201. GGML_CUDA_GRAPH_EXEC_FLOOR_MB=0
// restores the old (blind) behavior for that case.
static size_t ggml_cuda_graph_exec_floor_bytes() {
    static const size_t floor_bytes = [] {
        const char * e = getenv("GGML_CUDA_GRAPH_EXEC_FLOOR_MB");
        long mb = 2;
        if (e != nullptr) {
            mb = atol(e);
            if (mb < 0) {
                mb = 2;
            }
        }
        return (size_t) mb * 1024ull * 1024ull;
    }();
    return floor_bytes;
}

// vram-budget: called right after a successful hipGraphInstantiate for
// `keep_key`'s graph. While this DEVICE's exec_bytes_live total exceeds the
// configured budget, evict the globally-oldest cache entry among every
// context registered on this device (never the entry we just captured/are
// about to replay) through the existing retire_fn path
// (ggml_backend_cuda_context::ggml_cuda_graph_retire(), common.cuh) -- the
// same deferred-destroy machinery TTL/cap eviction already use, so there is
// no second erase path and no extra synchronization beyond what retire
// already does.
//
// 2026-09-20: this used to call ggml_cuda_graph_cache_evict_lru() on
// cuda_ctx->cuda_graphs alone. That is correct only when a device hosts a
// single context. With several contexts sharing a device (see the registry
// comment above ggml_backend_cuda_context::~ggml_backend_cuda_context()),
// the instantiating context can run out of its OWN entries
// (cuda_graphs.size() <= 1) while sibling contexts still hold the bulk of
// exec_bytes_live -- the old loop then broke out having evicted nothing,
// silently leaving the device over budget for the rest of the run.
static void ggml_cuda_graph_enforce_vram_budget(ggml_backend_cuda_context * cuda_ctx, const void * keep_key) {
    const size_t budget_bytes = ggml_cuda_graph_vram_budget_bytes();
    if (budget_bytes == 0) {
        return; // 0 = disabled
    }
    ggml_cuda_graph_register_ctx(cuda_ctx);

    std::vector<ggml_backend_cuda_context *> ctxs;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_wp_ctx_registry_mtx);
        ctxs = ggml_cuda_wp_ctx_registry[cuda_ctx->device]; // handful of pointers, rare copy
    }

    auto & counts = ggml_cuda_wp_graph_counts[cuda_ctx->device];
    while (counts.exec_bytes_live.load(std::memory_order_relaxed) > budget_bytes) {
        ggml_backend_cuda_context * victim_ctx = nullptr;
        const void *                victim_key = nullptr;
        int64_t                     oldest     = 0;
        for (ggml_backend_cuda_context * c : ctxs) {
            for (auto & kv : c->cuda_graphs) {
                if (c == cuda_ctx && kv.first == keep_key) {
                    continue; // never evict the entry we just instantiated
                }
                if (victim_ctx == nullptr || kv.second->last_used_time < oldest) {
                    victim_ctx = c;
                    victim_key = kv.first;
                    oldest     = kv.second->last_used_time;
                }
            }
        }
        if (victim_ctx == nullptr) {
            break; // nothing evictable left anywhere on this device
        }
        auto it = victim_ctx->cuda_graphs.find(victim_key);
        if (it == victim_ctx->cuda_graphs.end()) {
            break; // defensive; should not happen (single decode thread)
        }
        static std::atomic<int> wp_budget_evict_log_budget{100};
        if (ggml_cuda_wp_hip_graphs_log_enabled() && wp_budget_evict_log_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
            fprintf(stderr, GGML_CUDA_NAME " vram-budget: budget_evict device %d cross_ctx=%d exec_mb_live=%.1f budget_mb=%.1f\n",
                    cuda_ctx->device, victim_ctx != cuda_ctx,
                    counts.exec_bytes_live.load(std::memory_order_relaxed) / 1048576.0,
                    budget_bytes / 1048576.0);
        }
        std::unique_ptr<ggml_cuda_graph> victim = std::move(it->second);
        victim_ctx->cuda_graphs.erase(it);
        victim_ctx->ggml_cuda_graph_retire(std::move(victim));
        counts.budget_evicted.fetch_add(1, std::memory_order_relaxed);
    }
}
#endif // USE_CUDA_GRAPH

// WP_NODE_TRACE_LIVE=1: print one line per graph node to stderr, flushed
// immediately, BEFORE that node's kernel(s) launch. Diagnostic for
// synchronous crashes -- run with AMD_SERIALIZE_KERNEL=3 (or
// HIP_LAUNCH_BLOCKING=1) so the fault is synchronous, and the last line
// printed names the faulting node.
//
// Deliberately a DIFFERENT env var from the pre-existing WP_NODE_TRACE
// (wp-node-trace.cu/.cuh): that one only records each node into an
// in-memory ring buffer -- it never writes to stderr at launch time -- and
// is dumped only by the all-reduce watchdog thread (allreduce.cu) on a
// stall it detects, which a single-GPU (or non-allreduce-stalled) fault
// like this one would never trigger before the process dies. Its one
// "before execution" call site in this same loop (ggml_cuda_is_view_or_noop
// branch, a few lines below) only fires for skipped view/no-op nodes, never
// for a node that actually launches a kernel -- so it could not have named
// this node either way. This is a separate, always-immediate,
// always-flushed print, positioned before ggml_cuda_try_fuse (which may
// itself execute a fused kernel sequence without ever reaching the normal
// ggml_cuda_compute_forward call below), so every node that launches
// anything gets its line printed first, whichever path ends up running it.
//
// Default off; a single memoized getenv check is the only cost when unset.
static bool wp_node_trace_live_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("WP_NODE_TRACE_LIVE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return enabled;
}

// One compact line: node index, op, name, type, and ne[] for the node and
// every non-null src. fprintf+fflush, not a GGML_LOG macro -- the log
// macros are not confirmed to flush unconditionally, and flushing is the
// entire point here (buffered output would lose exactly the line the crash
// needs).
static void wp_node_trace_live_print(int i, const ggml_tensor * node) {
    if (node == nullptr) {
        return;
    }
    fprintf(stderr, "wp node-trace-live i=%d op=%s name=%s type=%s ne=[%lld,%lld,%lld,%lld]",
            i, ggml_op_name(node->op), node->name, ggml_type_name(node->type),
            (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3]);
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * src = node->src[j];
        if (src == nullptr) {
            continue;
        }
        fprintf(stderr, " src%d=%s:%s:ne=[%lld,%lld,%lld,%lld]", j, src->name, ggml_type_name(src->type),
                (long long) src->ne[0], (long long) src->ne[1], (long long) src->ne[2], (long long) src->ne[3]);
    }
    fprintf(stderr, "\n");
    fflush(stderr);
}

// WP_HIP_GRAPH_NODE_HASH=2: additionally, on EAGER execution of FILL-containing
// fragments, hash each node right after it executes ("imm") and verify the FILL
// output ("fillcheck"). g_wp_nodehash_launch != 0 only while such a fragment runs.
static thread_local uint64_t g_wp_nodehash_launch = 0;

// WP_HIP_GRAPH_CAPTURE_PREFIX=<k>: for FILL-containing fragments only, capture
// nodes [0,k) into the graph and run [k,n) eagerly afterwards on the same stream.
// g_wp_prefix_k   : >=0 while a prefix capture pass is active (node loop stops at
//                   the first fusion-group boundary i >= k and records it in _eff)
// g_wp_prefix_start: first node index of the eager tail pass (0 normally)
static thread_local int g_wp_prefix_k     = -1;
static thread_local int g_wp_prefix_eff   = -1;
static thread_local int g_wp_prefix_start = 0;
static int ggml_cuda_wp_capture_prefix() {
    static const int k = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_CAPTURE_PREFIX");
        if (e == nullptr || e[0] == '\0') { return -1; }
        const long v = std::strtol(e, nullptr, 10);
        return v >= 0 ? (int) v : -1;
    }();
    return k;
}
static bool ggml_cuda_wp_tensor_hash(cudaStream_t stream, const ggml_tensor * t, uint64_t * out);

static void ggml_cuda_wp_fillcheck(cudaStream_t stream, const ggml_tensor * n, uint64_t launch, const char * tag) {
    if (n->type != GGML_TYPE_F32 || n->data == nullptr) { return; }
    const size_t cnt = ggml_nelements(n);
    float fv;
    memcpy(&fv, n->op_params, sizeof(fv));
    std::vector<float> buf(cnt);
    if (cnt == 0) { return; }
    if (n->buffer != nullptr && ggml_backend_buffer_is_host(n->buffer)) {
        memcpy(buf.data(), n->data, cnt * sizeof(float));
    } else if (cudaMemcpyAsync(buf.data(), n->data, cnt * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
               cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    long long first_bad = -1;
    for (size_t k = 0; k < cnt; ++k) {
        if (memcmp(&buf[k], &fv, sizeof(float)) != 0) { first_bad = (long long) k; break; }
    }
    fprintf(stderr, "NODEH %llu fillcheck%s%s name=%s ok=%d first_bad=%lld val=%g\n",
            (unsigned long long) launch, tag[0] ? " " : "", tag, n->name, first_bad < 0 ? 1 : 0, first_bad,
            first_bad < 0 ? (double) fv : (double) buf[first_bad]);
}

static void ggml_cuda_wp_node_hash_imm(cudaStream_t stream, const ggml_tensor * n, int i) {
    const uint64_t launch = g_wp_nodehash_launch;
    if (launch == 0 || ggml_cuda_is_view_or_noop(n)) { return; }
    (void) cudaStreamSynchronize(stream);
    uint64_t h = 0;
    if (ggml_cuda_wp_tensor_hash(stream, n, &h)) {
        fprintf(stderr, "NODEH %llu imm i=%d op=%s name=%s ne=[%lld,%lld,%lld,%lld] hash=%016llx\n",
                (unsigned long long) launch, i, ggml_op_desc(n), n->name,
                (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                (unsigned long long) h);
    }
    if (n->op == GGML_OP_FILL) {
        ggml_cuda_wp_fillcheck(stream, n, launch, "");
    }
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    const ggml_host_phase_scope host_phase(GGML_HOST_PHASE_CUDA_NODES);
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph * graph      = use_cuda_graph ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    const int         chunk_size = ggml_cuda_graph_chunk_size();
    int               chunk_end  = chunk_size;
    size_t            n_chunks   = 0;
#endif // USE_CUDA_GRAPH

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;
            g_fused_qrot_skip.clear();
            ggml_cuda_ssm_conv_clear_elided();
            // Chain-227: deferred ml8-4 radiance plans (pattern A/C/B_SPLIT)
            // are registered at a chain's head and consumed at its qrot's
            // own turn WITHIN one graph compute -- nothing should ever
            // survive across compute calls, but clear defensively anyway
            // (a decline between head and qrot detection, or a qrot that
            // never gets visited for some reason, must not leak a stale
            // plan into the next graph).
            //
            // Chain 269 fix 3: a plan surviving to here means SOMETHING
            // upstream (fix 1's pre-skip exec_copy call and fix 2's
            // sibling backstop should now make this unreachable in
            // practice, but this is the last line of defense) never
            // consumed it and never released its scratch-slot reference --
            // silently clearing the map without releasing the slot would
            // leave it permanently marked in_use, which is exactly how the
            // 4-slot ring was seen to exhaust itself by ~layer 9 (chain 269
            // journal). Release every leaked plan's slot reference and log
            // once, by name, so a recurrence is loud instead of a slow
            // "no free scratch slot" decline several layers later.
            ml8_radiance_redirect_restore_all(); // a prior compute that exited early
            if (!g_ml8_radiance_plans.empty()) {
                std::string names;
                for (const auto & [dst, plan] : g_ml8_radiance_plans) {
                    if (!names.empty()) names += ", ";
                    names += ml8_radiance_tname(dst);
                    ml8_radiance_release_scratch_slot(plan.slot);
                }
                ml8_4_radiance_fuse_log_once("bug-plans-leaked",
                    "ml8-4 radiance BUG (chain 269): " + std::to_string(g_ml8_radiance_plans.size()) +
                    " plan(s) leaked across graph computes -- released their scratch-slot refs and cleared: " + names);
                g_ml8_radiance_plans.clear();
            }
            g_ml8_radiance_verify_plans.clear(); // MT_ML8_4_RADIANCE_VERIFY=1 -- same lifetime reasoning
            // Chain 271 belt-and-braces: g_ml8_radiance_plans is now fully
            // empty (either it always was, or it was just swept above), so
            // NOTHING references any slot anymore. Any slot still marked
            // in_use at this point is orphaned no matter how it got that
            // way -- a refcount that over-counted at claim time (chain 271:
            // "y_out present => refcount 2" even when qrot was direct and
            // only one plan ever existed to decrement it, so the slot never
            // reached refcount 0 despite every plan firing correctly) is
            // exactly this shape: no leaked plan to sweep above, just a
            // slot stuck in_use forever. Force it back onto the free list
            // and log once with its state so a recurrence is unambiguous.
            for (int si = 0; si < (int) ML8_RADIANCE_SLOT_COUNT; ++si) {
                ml8_radiance_scratch_slot & s = ml8_radiance_slot(si);
                if (s.in_use) {
                    ml8_4_radiance_fuse_log_once("bug-slot-orphaned-" + std::to_string(si),
                        "ml8-4 radiance BUG (chain 271): scratch slot " + std::to_string(si) +
                        " was still in_use with no pending plan referencing it (refcount=" +
                        std::to_string(s.refcount) + " capacity=" + std::to_string(s.capacity) +
                        ") at the start of a graph compute -- a refcount/plan-count mismatch at claim time, "
                        "not a genuinely leaked plan. Forcing it back onto the free list.");
                    s.in_use   = false;
                    s.refcount = 0;
                }
            }

            // ml8-4 radiance pattern C raw-out follow-up (MAD_USE_R4D_GDN_RAW_OUT=1): a whole-
            // cgraph PLAN prepass, run once per graph compute BEFORE any node's own turn. Needed
            // because the r4d GDN adapter's own turn (mt_gdn_r4d.cu's ggml_cuda_gdn_r4d_prefix,
            // called from GGML_OP_GATED_DELTA_NET's dispatch) sits EARLIER in cgraph order than
            // the RMS_NORM node pattern C detects on -- the adapter has to know, before it runs,
            // whether pattern C will end up consuming its output raw, in order to (maybe) skip
            // its fp32 un-permute write. ggml_cuda_try_ml8_radiance_pattern_c's own detection
            // reads only tensor ne/nb/type/op_params (never data), so running the whole walk here
            // -- before the graph has executed at all -- is safe. Reset first: tensor pointers
            // are only stable within one cgraph build, so marks/records from a PREVIOUS compute
            // must never survive into this one (cheap no-op when the feature is off).
            ggml_cuda_gdn_r4d_reset_raw_out_state();
            if (r4d_gdn_raw_out_enabled() && ml8_4_radiance_fuse_enabled() && ml8_4_prefill_radiance_active() &&
                (ml8_4_radiance_fuse_mask() & 8)) {
                for (int plan_i = 0; plan_i < cgraph->n_nodes; ++plan_i) {
                    if (cgraph->nodes[plan_i]->op == GGML_OP_RMS_NORM) {
                        (void) ggml_cuda_try_ml8_radiance_pattern_c(cuda_ctx, cgraph, plan_i, /*plan_only=*/true);
                    }
                }
            }

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            const ggml_cuda_qrot_index_scope qrot_index_scope(cgraph);
            // WP_DECODE_LAUNCH_OPT: per-(uid,node) memo of try_fuse declines, decode widths only.
            ggml_cuda_wp_split_cache * wp_fuse_cache = nullptr;
            if (ggml_cuda_wp_decode_launch_opt() && g_wp_prefix_start == 0 && g_wp_prefix_k < 0) {
                const int32_t hint = g_ggml_cuda_wp_ubatch_width_hint.load(std::memory_order_relaxed);
                if (hint > 0 && hint <= ggml_cuda_graph_max_decode_width()) {
                    wp_fuse_cache = ggml_cuda_wp_split_cache_get(cgraph);
                }
            }
            struct wp_fuse_pass_done {
                ggml_cuda_wp_split_cache * c;
                ~wp_fuse_pass_done() { if (c != nullptr && c->fuse_seen < 2) { ++c->fuse_seen; } }
            } wp_fuse_pass_done_guard{wp_fuse_cache};
            for (int i = g_wp_prefix_start; i < cgraph->n_nodes; i++) {
                // WP_HIP_GRAPH_CAPTURE_PREFIX: stop capturing at a fusion-group
                // boundary (top of iteration) at or after k; the tail runs eager.
                if (g_wp_prefix_k >= 0 && use_cuda_graph && cuda_graph_update_required &&
                    !is_concurrent_event_active && i >= g_wp_prefix_k) {
                    g_wp_prefix_eff = i;
                    break;
                }
                ggml_tensor * node = cgraph->nodes[i];
                // Chain 269 fix 1: service any pending deferred copy plan
                // for `node` BEFORE the skip check below, not only from
                // inside ggml_cuda_try_fuse (which this same skip check
                // would prevent from ever being called for a node that is
                // -- for whatever reason -- already in g_fused_qrot_skip by
                // the time its own turn comes around). A plan left unfired
                // never releases its half of its scratch slot's refcount,
                // and the 4-slot ring silently fills up over the run (chain
                // 269 journal: "no free scratch slot" by ~layer 9). Cheap
                // (usually-empty map lookup) and idempotent -- ggml_cuda_
                // try_fuse's own call further down simply finds nothing.
                if (ml8_4_radiance_fuse_enabled() && ml8_4_prefill_radiance_active()) {
                    (void) ggml_cuda_try_ml8_radiance_exec_copy(cuda_ctx, node, cgraph, i);
                }
                if (g_fused_qrot_skip.count(node)) {
                    prev_i = i;
                    continue;
                }
#ifdef USE_CUDA_GRAPH
                // fused nodes are skipped together, so a cut never splits a fusion
                // a concurrent region must join before its capture can end
                if (use_cuda_graph && chunk_size > 0 && i >= chunk_end && !is_concurrent_event_active) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
                    ggml_cuda_wp_phase_join_all(cuda_ctx);   // a capture chunk must not end with a side stream open
#endif
                    ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    chunk_end = i + chunk_size;
                }
#endif // USE_CUDA_GRAPH
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    if (wp_node_trace_enabled()) {
                        // Log skipped nodes too (no event) so the ring shows the full node sequence.
                        wp_node_trace_record(cuda_ctx->device, cuda_ctx->stream(), node, i, /*in_capture=*/true);
                    }
                    continue;
                }

#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
                // WP_LOCAL_PHASED_FORK: join a phased node's side stream right before its first reader.
                ggml_cuda_wp_phase_join_for(cuda_ctx, cgraph, i);
#endif
                const bool wp_prof_capture = use_cuda_graph && cuda_graph_update_required;
                wp_op_profile_begin_node(cuda_ctx->device, cuda_ctx->stream(), wp_prof_capture);

                if (wp_node_trace_live_enabled()) {
                    // Before ggml_cuda_try_fuse, not after: a fused chain can
                    // execute entirely inside that call and never reach the
                    // ggml_cuda_compute_forward call below at all, so this is
                    // the one place upstream of every possible kernel launch
                    // for this node.
                    wp_node_trace_live_print(i, node);
                }

                int nodes_to_skip = 0;
                {
                    const ggml_host_phase_scope fuse_phase(GGML_HOST_PHASE_CUDA_FUSE);
                    if (wp_fuse_cache != nullptr && wp_fuse_cache->fuse_seen >= 1 && wp_fuse_cache->fuse_none[i]) {
                        nodes_to_skip = 0;   // WP_DECODE_LAUNCH_OPT: declined last pass, no side effect
                    } else {
                        const size_t skip_before = g_fused_qrot_skip.size();
                        nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i);
                        if (wp_fuse_cache != nullptr && nodes_to_skip == 0 &&
                            g_fused_qrot_skip.size() == skip_before &&
                            g_ml8_radiance_plans.empty() && g_ml8_radiance_verify_plans.empty() &&
                            g_ml8_radiance_redirects.empty()) {
                            wp_fuse_cache->fuse_none[i] = 1;
                        }
                    }
                }

                if (nodes_to_skip != 0) {
                    wp_op_profile_end_node(cuda_ctx->device, cuda_ctx->stream(), node, nodes_to_skip + 1, wp_prof_capture);
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
                if (g_fused_qrot_skip.count(node)) {
                    // ggml_cuda_try_fuse returned 0 (no CONTIGUOUS range to
                    // skip) but may have already fully computed `node` itself
                    // via one of the ml8-4 radiance patterns (A/B/B-split/C),
                    // which register every matched tensor -- anchor included
                    // -- in this set instead of relying on a contiguous
                    // index range (production graphs interleave unrelated
                    // real nodes at arbitrary indices between an anchor and
                    // its qrot). Same skip idiom as the top-of-loop check
                    // above, just re-checked here since `node` may have only
                    // just been inserted during THIS iteration's own
                    // ggml_cuda_try_fuse call.
                    prev_i = i;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(ggml_cuda_buft_on_device(node->buffer->buft, cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(ggml_cuda_buft_on_device(node->src[j]->buffer->buft, cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                // WP_HOST_STALL_LOG=<us>: report any node whose HOST-side launch
                // (not GPU time) exceeds the threshold -- a launch that spins in
                // the runtime shows up here with the op that triggered it.
                static const int64_t wp_host_stall_us = [] {
                    const char * e = getenv("WP_HOST_STALL_LOG");
                    return e ? (int64_t) atoll(e) : (int64_t) 0;
                }();
                const int64_t wp_hs_t0 = wp_host_stall_us > 0 ? ggml_time_us() : 0;
                // Chain 267/268 diagnostic: `node` is about to run its own
                // normal dispatch -- verify it isn't secretly one of ours
                // (a lazily-skipped multi-use mul/mul_gate with a still-
                // pending deferred copy plan, or one still awaiting its
                // verify-mode plan). Both g_fused_qrot_skip checks above
                // this point (top-of-loop and post-try_fuse) already say
                // "no" for this node, so reaching here with an outstanding
                // plan would mean exec_copy/exec_verify never actually
                // fired for it this turn -- exactly the failure mode the
                // coordinator's chain 267/268 rocprof evidence describes
                // (RMS_NORM/MUL/ADD dispatched normally IN ADDITION to the
                // fused kernel). Log once per tensor name so a recurrence
                // is unambiguous instead of being buried in a launch count.
                if (ml8_4_radiance_fuse_enabled() && ml8_4_prefill_radiance_active() &&
                    (g_ml8_radiance_plans.count(node) || g_ml8_radiance_verify_plans.count(node))) {
                    ml8_4_radiance_fuse_log_once(
                        std::string("bug-stale-plan-") + ml8_radiance_tname(node),
                        "ml8-4 radiance BUG: '" + std::string(ml8_radiance_tname(node)) + "' (" +
                        std::string(ggml_op_name(node->op)) + ") reached normal dispatch with a still-pending "
                        "deferred plan -- exec_copy/exec_verify did not consume it this turn; this node is about "
                        "to be computed a second time (double-dispatch)");
                }
                wp_gnh_after_node(*cuda_ctx, node, /*pre=*/true);
                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                wp_gnh_after_node(*cuda_ctx, node);
                if (!g_ml8_radiance_redirects.empty()) {
                    ml8_radiance_redirect_note_consumer(node);
                }
                if (wp_host_stall_us > 0) {
                    const int64_t dt = ggml_time_us() - wp_hs_t0;
                    if (dt > wp_host_stall_us) {
                        fprintf(stderr, "wp host-stall dev=%d %lld us op=%s name=%s ne=[%lld,%lld,%lld] src0=%s\n",
                                cuda_ctx->device, (long long) dt, ggml_op_name(node->op), node->name,
                                (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                                node->src[0] ? ggml_op_name(node->src[0]->op) : "-");
                    }
                }
                wp_op_profile_end_node(cuda_ctx->device, cuda_ctx->stream(), node, 1, wp_prof_capture);

                if (g_wp_nodehash_launch != 0 && !use_cuda_graph) {
                    ggml_cuda_wp_node_hash_imm(cuda_ctx->stream(), node, i);
                }

                if (wp_node_trace_enabled()) {
                    // In capture iff this pass is being captured into a
                    // CUDA/HIP graph -- see ggml_backend_cuda_graph_compute()
                    // (cudaStreamBeginCapture is called there exactly when
                    // use_cuda_graph && cuda_graph_update_required, right
                    // before this function runs the same node loop).
                    const bool in_capture = use_cuda_graph && cuda_graph_update_required;
                    wp_node_trace_record(cuda_ctx->device, cuda_ctx->stream(), node, i, in_capture);
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
        ggml_cuda_wp_phase_join_all(cuda_ctx);   // WP_LOCAL_PHASED_FORK: nothing stays forked past the graph
#endif
        ml8_radiance_redirect_restore_all();

#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (chunk_size > 0) {
                ggml_cuda_graph_launch_chunk(cuda_ctx, graph, n_chunks++);

                // drop the chunks left over from a longer graph
                for (size_t i = n_chunks; i < graph->instances.size(); ++i) {
                    CUDA_CHECK(cudaGraphExecDestroy(graph->instances[i]));
                }
                graph->instances.resize(n_chunks);
            } else {
                // EndCapture first. Destroying the live graph/exec while the
                // stream is still capturing, then hipGraphExecUpdate on the stale
                // instance, is the 2026-08-20 s0 SIGSEGV (SEGV_MAPERR inside
                // hipGraphExecUpdate <- compute_batch). HIP's GraphExec is not
                // independent of the Graph it was instantiated from.
                cudaGraph_t captured = nullptr;
                CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &captured));
    #if defined(GGML_USE_HIP)
                if (!graph->instances.empty()) {
                    // vram-budget: this destroy bypasses ~ggml_cuda_graph; measure it here.
                    size_t wp_fb = 0, wp_fa = 0, wp_tot = 0;
                    (void) cudaMemGetInfo(&wp_fb, &wp_tot);
                    for (ggml_cuda_graph_instance & inst : graph->instances) {
                        CUDA_CHECK(cudaGraphExecDestroy(inst.handle));
                    }
                    graph->instances.clear();
                    (void) cudaMemGetInfo(&wp_fa, &wp_tot);
                    if (ggml_cuda_wp_hip_graphs_log_enabled()) {
                        fprintf(stderr, GGML_CUDA_NAME " vram-budget: graph_exec_destroy(recapture) freed %.1f MiB on device %d (free after %.1f MiB)\n",
                                (wp_fa > wp_fb ? wp_fa - wp_fb : 0) / 1048576.0, cuda_ctx->device, wp_fa / 1048576.0);
                        fflush(stderr);
                    }
                    // vram-budget: this exec is gone -- return its tracked share of
                    // exec_bytes_live now, and zero exec_bytes so ~ggml_cuda_graph()
                    // (which will run later, whenever this cache entry is eventually
                    // evicted/replaced) does not subtract it a second time.
                    if (graph->exec_bytes != 0) {
                        ggml_cuda_graph_wp_exec_bytes_sub(cuda_ctx->device, graph->exec_bytes);
                        graph->exec_bytes = 0;
                    }
                }
    #endif
                if (graph->graph != nullptr) {
                    CUDA_CHECK(cudaGraphDestroy(graph->graph));
                }
                graph->graph = captured;
            }
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            if (ggml_cuda_wp_hip_graphs_enabled()) {
                ggml_cuda_wp_graph_count_init();
                auto & c = ggml_cuda_wp_graph_counts[cuda_ctx->device];
                c.captures.fetch_add(1, std::memory_order_relaxed);
                if (wp_alloc_log_enabled()) {
                    int64_t max_ne1_2d = 0; int n_mm = 0, n_mmid = 0; const ggml_tensor * widest = nullptr;
                    int64_t max_ne1_2d_op = 0; const ggml_tensor * widest_op = nullptr;
                    for (int i = 0; i < cgraph->n_nodes; ++i) {
                        const ggml_tensor * t = cgraph->nodes[i];
                        if (t->op == GGML_OP_MUL_MAT) { ++n_mm; }
                        if (t->op == GGML_OP_MUL_MAT_ID) { ++n_mmid; }
                        if (t->ne[2] == 1 && t->ne[3] == 1 && t->ne[1] > max_ne1_2d) { max_ne1_2d = t->ne[1]; widest = t; }
                        if (!ggml_cuda_is_view_or_noop(t) && t->ne[2] == 1 && t->ne[3] == 1 && t->ne[1] > max_ne1_2d_op) { max_ne1_2d_op = t->ne[1]; widest_op = t; }
                    }
                    wp_alloc_log("graph_capture", cuda_ctx->device, (size_t) cgraph->n_nodes, (size_t) max_ne1_2d);
                    fprintf(stderr, "wp alloc-log   capture detail: n_nodes=%d n_mul_mat=%d n_mul_mat_id=%d max_ne1_2d=%lld op=%s name=%s | widest non-view: %lld op=%s name=%s ne0=%lld\n",
                            cgraph->n_nodes, n_mm, n_mmid, (long long) max_ne1_2d,
                            widest ? ggml_op_name(widest->op) : "-", widest ? widest->name : "-",
                            (long long) max_ne1_2d_op, widest_op ? ggml_op_name(widest_op->op) : "-",
                            widest_op ? widest_op->name : "-", widest_op ? (long long) widest_op->ne[0] : 0);
                }
                // Consume the reason: it is assigned on INSERT and must be
                // counted exactly once, by the capture that the insert caused.
                const auto reason = graph->capture_reason;
                graph->capture_reason = ggml_cuda_graph::CAPTURE_OTHER;
                switch (reason) {
                    case ggml_cuda_graph::CAPTURE_LRU:
                        c.cap_lru.fetch_add(1, std::memory_order_relaxed); break;
                    case ggml_cuda_graph::CAPTURE_TTL:
                        c.cap_ttl.fetch_add(1, std::memory_order_relaxed); break;
                    case ggml_cuda_graph::CAPTURE_OTHER:
                        c.cap_recapture.fetch_add(1, std::memory_order_relaxed); break;
                    default:
                        c.cap_newkey.fetch_add(1, std::memory_order_relaxed); break;
                }
                // vram-budget: live_graphs is no longer set here. Two contexts
                // (e.g. main model + DFlash draft) can share one device, and this
                // per-context cuda_graph_count() used to clobber whatever the
                // other context's capture had just stored. It is now true
                // per-device accounting: fetch_add on cache insert
                // (ggml_backend_cuda_context::cuda_graph(), common.cuh) and
                // fetch_sub on every erase (ggml_cuda_graph_retire(), common.cuh).
            }

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph && chunk_size > 0) {
        // the chunks were launched during capture, otherwise launch them here
        if (!cuda_graph_update_required) {
            for (const ggml_cuda_graph_instance & inst : graph->instances) {
                CUDA_CHECK(cudaGraphLaunch(inst, cuda_ctx->stream()));
            }
            // see the single-exec path below: lets the evictor tell when this replay has finished
            if (graph->last_launch_event == nullptr) {
                CUDA_CHECK(cudaEventCreateWithFlags(&graph->last_launch_event, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(graph->last_launch_event, cuda_ctx->stream()));
        }
    } else if (use_cuda_graph) {
        // single-exec mode (GGML_CUDA_GRAPH_CHUNK_SIZE=0, the HIP default): one exec per cache entry
        if (graph->instances.empty()) { // Create executable graph from captured graph.
            // vram-budget: hipGraphInstantiate consumes device memory outside ggml's
            // pools (kernel-arg buffers); measure every instantiate unconditionally.
            size_t wp_free_before = 0, wp_total_dummy = 0;
            CUDA_CHECK(cudaMemGetInfo(&wp_free_before, &wp_total_dummy));
            graph->instances.emplace_back();
            CUDA_CHECK(cudaGraphInstantiate(&graph->instances[0].handle, graph->graph, NULL, NULL, 0));
            {
                size_t wp_free_after = 0;
                CUDA_CHECK(cudaMemGetInfo(&wp_free_after, &wp_total_dummy));
                const size_t wp_used = wp_free_before > wp_free_after ? wp_free_before - wp_free_after : 0;
                // journald rate-limits the router child (10000 msgs / 30 s): a
                // two-slot rep instantiates ~150k graphs and floods everything
                // else out. Print the first 300 only; exec_mb in the stats line
                // carries the running total.
                static std::atomic<int> wp_inst_print_budget{300};
                if (ggml_cuda_wp_hip_graphs_log_enabled() && wp_used > 0 &&
                    wp_inst_print_budget.fetch_sub(1, std::memory_order_relaxed) > 0) {
                    fprintf(stderr, GGML_CUDA_NAME " vram-budget: graph_instantiate %.1f MiB on device %d (free after %.1f MiB of %.1f MiB, n_nodes=%d)\n",
                            wp_used / 1048576.0, cuda_ctx->device, wp_free_after / 1048576.0, wp_total_dummy / 1048576.0, (int) cgraph->n_nodes);
                    fflush(stderr);
                }
                if (wp_alloc_log_enabled()) {
                    wp_alloc_log("graph_instantiate", cuda_ctx->device, wp_used, wp_free_after);
                }

                // vram-budget: record this exec's measured cost and enforce the
                // per-device budget (GGML_CUDA_GRAPH_VRAM_BUDGET_MB) by evicting
                // this context's coldest cache entries, if configured. graph is
                // the entry we just instantiated -- never evict it here.
                // The delta is a free-memory difference around the instantiate
                // call, so an unrelated pool/device allocation on another
                // thread that lands inside the window gets attributed here
                // (seen: 94 MiB on gfx1030, where an exec otherwise costs 0).
                // Real exec costs measured so far are 2.0 MiB (gfx1201); cap
                // the charge so a coincidence cannot poison the budget.
                const size_t wp_exec_charge_cap = 32u * 1024u * 1024u;
                size_t wp_charge = wp_used;
                if (wp_charge > wp_exec_charge_cap) {
                    if (ggml_cuda_wp_hip_graphs_log_enabled()) {
                        fprintf(stderr, GGML_CUDA_NAME " vram-budget: graph_instantiate delta %.1f MiB on device %d exceeds exec charge cap; not charged to graph budget\n",
                                wp_used / 1048576.0, cuda_ctx->device);
                    }
                    wp_charge = 0;
                } else if (wp_charge == 0) {
                    // vram-budget: on some devices (observed: a gfx1201 part)
                    // cudaMemGetInfo's free-memory delta around
                    // cudaGraphInstantiate reads exactly 0 for every exec, even
                    // though the identical architecture on another device shows a
                    // consistent ~2 MiB/exec. Charging 0 there makes
                    // exec_bytes_live -- and therefore the whole budget -- blind
                    // on that device: graphs pile up with nothing ever crossing
                    // GGML_CUDA_GRAPH_VRAM_BUDGET_MB to trigger eviction. Apply a
                    // floor charge instead of trusting the measured delta alone,
                    // so the budget always has *some* signal even when the
                    // runtime doesn't expose the real cost.
                    wp_charge = ggml_cuda_graph_exec_floor_bytes();
                }
                graph->exec_bytes = wp_charge;
                if (wp_charge != 0) {
                    ggml_cuda_wp_graph_counts[cuda_ctx->device].exec_bytes_live.fetch_add(wp_charge, std::memory_order_relaxed);
                }
                ggml_cuda_graph_enforce_vram_budget(cuda_ctx, graph_key);
            }
        }
        // CUDA: ExecUpdate patches kernel params in the existing exec.
        // HIP: never. hipGraphExecUpdate SIGSEGV'd on this path (s0 2026-08-20);
        // recapture already replaced graph->graph and dropped the exec above,
        // so Instantiate is the whole update.
#if !defined(GGML_USE_HIP)
        if (cuda_graph_update_required) {
            ggml_cuda_graph_update_executable(graph->instances[0], graph->graph, cuda_ctx->device);
        }
#endif
        // Launch graph
        wp_op_profile_begin_replay(cuda_ctx->device, cuda_ctx->stream());
        static const int wp_presync_mode = []() {
            const char * e = getenv("WP_HIP_GRAPH_PRESYNC");
            return e ? atoi(e) : 0;
        }();
        if (wp_presync_mode) {
            static std::atomic<unsigned long long> wp_presync_n{0};
            if (wp_presync_mode == 2) {
                CUDA_CHECK(cudaDeviceSynchronize());
            } else {
                CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
            }
            const unsigned long long n = ++wp_presync_n;
            if (n % 1000 == 0) {
                fprintf(stderr, "WP_HIP_GRAPH_PRESYNC mode=%d launches=%llu\n", wp_presync_mode, n);
            }
        }
        CUDA_CHECK(cudaGraphLaunch(graph->instances[0], cuda_ctx->stream()));
        if (wp_presync_mode == 2) {
            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        }
        wp_op_profile_end_replay(cuda_ctx->device, cuda_ctx->stream());
        // Record right after launch (async, no host sync) so a later TTL/LRU
        // eviction of THIS graph can tell whether this replay has finished
        // before it retires/frees the graph -- see ggml_cuda_graph_retire()/
        // drain_retired() in common.cuh and the race they close.
        if (graph->last_launch_event == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&graph->last_launch_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(graph->last_launch_event, cuda_ctx->stream()));
        if (ggml_cuda_wp_hip_graphs_enabled() && !cuda_graph_update_required) {
            ggml_cuda_wp_graph_count_init();
            auto & c = ggml_cuda_wp_graph_counts[cuda_ctx->device];
            c.replays.fetch_add(1, std::memory_order_relaxed);
            c.retired.store(cuda_ctx->retired_graphs.size(), std::memory_order_relaxed);
            c.retired_freed.store(cuda_ctx->retired_freed, std::memory_order_relaxed);
            c.retired_synced.store(cuda_ctx->retired_synced, std::memory_order_relaxed);
        }
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
// 2026-09-06: PAGED_ATTN_MT's decode branch (mt_pagedattn.cu,
// ggml_cuda_op_paged_attn_mt) allocates its partials scratch from
// ctx.pool(), and ggml_cuda_pool_leg::alloc() does a raw cudaMalloc on a
// cache miss -- illegal while the stream is mid HIP/CUDA-graph capture.
// That's normally safe because the same bucketed size is already warm in
// the pool from earlier eager calls before a key is ever captured -- but
// under WP_HIP_GRAPHS the FIRST visit of a graph key is captured directly
// (see the warmup_complete handling below), with no prior eager pass. If
// that first visit is also the very first time this process has ever
// evaluated this exact decode shape (e.g. a brand-new turbo4/draft-MTP
// shape hit at server startup), the pool has nothing cached for that
// bucket and the in-capture alloc is a guaranteed miss, which poisons the
// capture ("operation failed due to a previous error during capture").
// Used to force one eager warm-up visit (below) for graphs containing this
// op, same as the pre-WP two-visit warmup, without touching the WP fast
// path for every other op.
static bool ggml_cuda_graph_has_paged_attn_mt(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_PAGED_ATTN_MT) {
            return true;
        }
    }
    return false;
}

// 2026-09-07 (MAD-LAB): attribute an eager fallback.
//
// The wp hip-graphs counter reports "interval(hits=192 captures=0 fallbacks=64)"
// -- a permanent, per-decode-step eager split -- with no way to tell WHICH split
// or WHY. The churn diagnostic cannot help: a graph vetoed by
// ggml_cuda_graph_check_compability() / is_prefill_shaped() never reaches
// ggml_cuda_graph_update_required(), which is where churn logging lives. So log
// it here instead, once per distinct (key, reason), bounded by
// WP_HIP_GRAPHS_FALLBACK_BUDGET (default 32; 0 disables).
static void ggml_cuda_wp_graph_log_fallback(
        const void * graph_key, const ggml_cgraph * cgraph,
        const ggml_tensor * blocker, const char * reason,
        const ggml_cuda_graph * graph) {
    if (!ggml_cuda_wp_hip_graphs_log_enabled()) {
        return;
    }
    static const int budget_max = [] {
        const char * e = std::getenv("WP_HIP_GRAPHS_FALLBACK_BUDGET");
        if (e == nullptr) { return 32; }
        const long v = std::strtol(e, nullptr, 10);
        return (v >= 0 && v < 1000000) ? (int) v : 32;
    }();
    static std::atomic<int> budget{budget_max};

    if (budget.load(std::memory_order_relaxed) <= 0) {
        return;
    }

    // Only the FIRST fallback of each distinct key is interesting: a permanent
    // fallback repeats the same reason every step and would drown the journal.
    static std::mutex               seen_mutex;
    static std::set<const void *>   seen;
    {
        std::lock_guard<std::mutex> lock(seen_mutex);
        if (!seen.insert(graph_key).second) {
            return;
        }
    }
    if (budget.fetch_sub(1, std::memory_order_relaxed) <= 0) {
        return;
    }

    if (reason == nullptr) {
        // Compatible graph whose capture was declined for a non-structural
        // reason (upstream warmup pass, properties still churning).
        reason = "capture declined (warmup / properties churning)";
    }
    GGML_UNUSED(graph);

    if (blocker != nullptr) {
        fprintf(stderr,
                "wp hip-graphs fallback: key=%p n_nodes=%d reason='%s' "
                "node op=%s name='%s' ne=[%lld,%lld,%lld,%lld]\n",
                graph_key, cgraph->n_nodes, reason,
                ggml_op_name(blocker->op), blocker->name,
                (long long) blocker->ne[0], (long long) blocker->ne[1],
                (long long) blocker->ne[2], (long long) blocker->ne[3]);
    } else {
        fprintf(stderr, "wp hip-graphs fallback: key=%p n_nodes=%d reason='%s'\n",
                graph_key, cgraph->n_nodes, reason);
    }
}

// WP_HIP_GRAPH_LIST_OPS=1: on each newly captured fragment, print the distinct
// ggml_op_desc names it holds, once per distinct set.
static void ggml_cuda_wp_graph_list_ops(const ggml_cgraph * cgraph) {
    static const bool enabled = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_LIST_OPS");
        return e != nullptr && e[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    std::set<std::string> ops;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(n)) { continue; }
        ops.insert(ggml_op_desc(n));
    }
    std::string joined;
    for (const std::string & o : ops) {
        if (!joined.empty()) { joined += ","; }
        joined += o;
    }
    static std::mutex m;
    static std::set<std::string> seen;
    {
        std::lock_guard<std::mutex> lock(m);
        if (!seen.insert(joined).second) { return; }
    }
    fprintf(stderr, "wp hip-graphs captured ops: n_nodes=%d ops=[%s]\n", cgraph->n_nodes, joined.c_str());
}

static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->instances.empty()) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA &&
                !ggml_cuda_wp_persistent_graphs_enabled()) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// WP_HIP_GRAPH_NODE_HASH=1: for fragments containing a GGML_OP_FILL node, hash
// the fragment's external inputs before the launch and every node output after
// it (captured or eager alike), to compare eager vs captured runs.
static int ggml_cuda_wp_node_hash_mode() {
    static const int mode = [] {
        const char * e = std::getenv("WP_HIP_GRAPH_NODE_HASH");
        return (e != nullptr && (e[0] == '1' || e[0] == '2')) ? e[0] - '0' : 0;
    }();
    return mode;
}
static bool ggml_cuda_wp_node_hash_enabled() { return ggml_cuda_wp_node_hash_mode() >= 1; }

static bool ggml_cuda_wp_node_hash_frag(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op == GGML_OP_FILL) { return true; }
    }
    return false;
}

static bool ggml_cuda_wp_tensor_hash(cudaStream_t stream, const ggml_tensor * t, uint64_t * out) {
    if (t->data == nullptr) { return false; }
    const size_t n = ggml_nbytes(t);
    uint64_t h = 1469598103934665603ULL;
    if (n == 0) { *out = h; return true; }
    std::vector<uint8_t> buf(n);
    if (t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer)) {
        memcpy(buf.data(), t->data, n);
    } else if (cudaMemcpyAsync(buf.data(), t->data, n, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
               cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (size_t i = 0; i < n; ++i) { h = (h ^ buf[i]) * 1099511628211ULL; }
    *out = h;
    return true;
}

static void ggml_cuda_wp_node_hash_pre(cudaStream_t stream, const ggml_cgraph * cgraph, uint64_t launch,
                                       const void * key, bool captured) {
    fprintf(stderr, "NODEH %llu BEGIN key=%p n_nodes=%d captured=%d\n",
            (unsigned long long) launch, key, cgraph->n_nodes, (int) captured);
    (void) cudaStreamSynchronize(stream);
    std::set<const ggml_tensor *> produced, seen;
    for (int i = 0; i < cgraph->n_nodes; ++i) { produced.insert(cgraph->nodes[i]); }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * s = cgraph->nodes[i]->src[j];
            if (s == nullptr || produced.count(s) || !seen.insert(s).second) { continue; }
            uint64_t h = 0;
            if (!ggml_cuda_wp_tensor_hash(stream, s, &h)) { continue; }
            fprintf(stderr, "NODEH %llu pre src=%s op=%s ne=[%lld,%lld,%lld,%lld] hash=%016llx\n",
                    (unsigned long long) launch, s->name, s->op == GGML_OP_NONE ? "LEAF" : ggml_op_name(s->op),
                    (long long) s->ne[0], (long long) s->ne[1], (long long) s->ne[2], (long long) s->ne[3],
                    (unsigned long long) h);
        }
    }
}

static void ggml_cuda_wp_node_hash_post(cudaStream_t stream, const ggml_cgraph * cgraph, uint64_t launch) {
    (void) cudaStreamSynchronize(stream);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(n)) { continue; }
        uint64_t h = 0;
        if (!ggml_cuda_wp_tensor_hash(stream, n, &h)) { continue; }
        fprintf(stderr, "NODEH %llu i=%d op=%s name=%s ne=[%lld,%lld,%lld,%lld] hash=%016llx\n",
                (unsigned long long) launch, i, ggml_op_desc(n), n->name,
                (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], (long long) n->ne[3],
                (unsigned long long) h);
    }
    fflush(stderr);
}

static enum ggml_status ggml_backend_cuda_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph);

// WP_GPU_TIME=1: unprofiled GPU timeline per graph_compute call. Events bracket each
// call on the compute stream; completed pairs are harvested lazily (no sync) and
// aggregated by n_nodes: mean GPU span of the call and mean GPU idle gap before it
// (previous call's end -> this call's start, i.e. host-induced idle). Printed every
// WP_GPU_TIME_EVERY calls (default 1024).
struct wp_gpu_time_rec { cudaEvent_t s, e; int n_nodes; };
static bool wp_gpu_time_enabled() {
    static const bool on = [] { const char * e = std::getenv("WP_GPU_TIME"); return e && atoi(e) != 0; }();
    return on;
}
struct wp_gpu_time_agg { uint64_t n = 0; double span = 0, gap = 0; uint64_t ngap = 0; };
struct wp_gpu_time_state {
    std::vector<wp_gpu_time_rec> pool;
    std::deque<wp_gpu_time_rec>  pending;
    cudaEvent_t                  last_end  = nullptr;
    bool                         have_last = false;
    std::map<int, wp_gpu_time_agg> stats;
    uint64_t                     calls = 0;
    wp_gpu_time_rec              cur{};
};
static void wp_gpu_time_call(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, bool begin) {
    // One state per device: events are device-bound, and under --split-mode tensor every device's
    // context runs through here. A single shared pool recorded an event of one device on another device's stream
    // (hipErrorInvalidResourceHandle, sticky -- the next kernel launch's error check aborted).
    static wp_gpu_time_state states[GGML_CUDA_MAX_DEVICES];
    wp_gpu_time_state & S = states[cuda_ctx->device];
    auto & pool      = S.pool;
    auto & pending   = S.pending;
    auto & last_end  = S.last_end;
    auto & have_last = S.have_last;
    auto & stats     = S.stats;
    auto & calls     = S.calls;
    auto & cur       = S.cur;
    static const uint64_t every = [] { const char * e = std::getenv("WP_GPU_TIME_EVERY"); return e ? (uint64_t) atoll(e) : (uint64_t) 1024; }();
    cudaStream_t st = cuda_ctx->stream();
    if (begin) {
        // harvest finished records (in order)
        while (!pending.empty() && cudaEventQuery(pending.front().e) == cudaSuccess) {
            wp_gpu_time_rec r = pending.front(); pending.pop_front();
            float ms = 0; cudaEventElapsedTime(&ms, r.s, r.e);
            wp_gpu_time_agg & a = stats[r.n_nodes]; a.n++; a.span += ms;
            if (have_last) { float g = 0; if (cudaEventElapsedTime(&g, last_end, r.s) == cudaSuccess && g >= 0 && g < 50) { a.gap += g; a.ngap++; } }
            if (last_end == nullptr) { cudaEventCreate(&last_end); }
            // copy r.e timing into last_end slot by swapping handles
            std::swap(last_end, r.e); have_last = true;
            pool.push_back(r);
        }
        if (pool.empty()) { wp_gpu_time_rec r; cudaEventCreate(&r.s); cudaEventCreate(&r.e); pool.push_back(r); }
        cur = pool.back(); pool.pop_back();
        cur.n_nodes = cgraph->n_nodes;
        cudaEventRecord(cur.s, st);
        if (++calls % every == 0) {
            std::string line;
            for (auto & kv : stats) {
                char b[160];
                snprintf(b, sizeof(b), " [n=%d x%llu span=%.3f gap=%.3f]", kv.first, (unsigned long long) kv.second.n,
                    kv.second.span / kv.second.n, kv.second.ngap ? kv.second.gap / kv.second.ngap : 0.0);
                line += b;
            }
            fprintf(stderr, "wp gpu-time dev%d (ms):%s\n", cuda_ctx->device, line.c_str());
            stats.clear();
        }
    } else {
        cudaEventRecord(cur.e, st);
        pending.push_back(cur);
    }
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (!wp_gpu_time_enabled()) {
        return ggml_backend_cuda_graph_compute_impl(backend, cgraph);
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    wp_gpu_time_call(cuda_ctx, cgraph, true);
    const ggml_status r = ggml_backend_cuda_graph_compute_impl(backend, cgraph);
    wp_gpu_time_call(cuda_ctx, cgraph, false);
    return r;
}

static enum ggml_status ggml_backend_cuda_graph_compute_impl(ggml_backend_t backend, ggml_cgraph * cgraph) {
    const ggml_host_phase_scope host_phase(GGML_HOST_PHASE_CUDA_GRAPH);
#if defined(GGML_USE_HIP)
    // Complete any deferred multi-input cross-device stages before kernels run.
    hip_xdev_batch_flush();
#endif
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    ggml_cuda_set_device(cuda_ctx->device);

    wp_op_profile_begin_graph(cuda_ctx->device, cgraph);
    if (wp_node_trace_enabled() && cgraph->n_nodes > 0) {
        // Marker entry: an event recorded on the compute stream BEFORE any node of
        // this graph, so the ring can tell "stream never reached this graph" from
        // "stream is stuck inside it".
        wp_node_trace_record(cuda_ctx->device, cuda_ctx->stream(), cgraph->nodes[0], -1, false);
    }

    // See ggml_cuda_wp_graph_count_tick(): the atexit dump never runs under this
    // harness's SIGKILL teardown, so the counters are reported periodically from
    // here (once per backend graph_compute call) instead.
    if (ggml_cuda_wp_hip_graphs_enabled()) {
        ggml_cuda_wp_graph_count_tick();
    }

    if (cuda_ctx->wp_copy_enabled && cuda_ctx->wp_copy_pending) {
        ggml_cuda_wp_copy_note("COMPUTE_WAIT_LATEST", 0, nullptr, "graph_compute", cuda_ctx->wp_copy_latest_event, 0);
    }
    if (cuda_ctx->wp_copy_enabled && cuda_ctx->wp_copy_pending &&
        cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->wp_copy_latest_event, 0) != cudaSuccess) {
        ggml_cuda_wp_copy_disarm(cuda_ctx);
    }
    cuda_ctx->wp_copy_pending = false;

    // MAD-230: publish the compute stream to the weight-pager eval_cb
    // side channel so its hipMemcpyAsync(stream) for the expert-pointer
    // array is correctly stream-ordered with the MMQ kernels that read
    // it. The eval_cb fires before each op compute, so the stream must
    // be set before we enter the per-op loop below.
    ggml_cuda_set_wp_compute_stream(cuda_ctx->device, (void *) cuda_ctx->stream());

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    if (ggml_cuda_wp_hip_graphs_enabled()) {
        graph_key = ggml_cuda_graph_select_variant(cuda_ctx, cgraph, graph_key);
    }
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    if (graph->is_enabled()) {
        // HIP graph capture is per-thread/per-stream. The worker's one-node
        // keepalive graph is built before its device executor exists, so keep
        // it eager instead of replaying it from a different thread.
        const ggml_tensor * fb_node   = nullptr;
        const char        * fb_reason = nullptr;
        // WP_DECODE_LAUNCH_OPT: a reused split (same uid, same published width) already passed both walks.
        ggml_cuda_wp_split_cache * wp_sc = nullptr;
        bool wp_compat_cached = false;
        if (ggml_cuda_wp_decode_launch_opt() && ggml_cuda_wp_hip_graphs_enabled()) {
            const int32_t hint = g_ggml_cuda_wp_ubatch_width_hint.load(std::memory_order_relaxed);
            if (hint > 0 && hint <= ggml_cuda_graph_max_decode_width()) {
                wp_sc = ggml_cuda_wp_split_cache_get(cgraph);
                if (wp_sc != nullptr) {
                    if (wp_sc->width_hint != hint) {
                        wp_sc->width_hint = hint;
                        wp_sc->compat_ok  = false;
                    }
                    wp_compat_cached = wp_sc->compat_ok;
                }
            }
        }
        const bool node_compatible = wp_compat_cached ? true : ggml_cuda_graph_check_compability(cgraph, &fb_node, &fb_reason);
        if (node_compatible && !wp_compat_cached) {
            if (const ggml_tensor * pf = ggml_cuda_graph_prefill_shaped_node(cgraph)) {
                fb_node   = pf;
                fb_reason = "prefill-shaped node (token width > 32)";
            } else if (ggml_cuda_wp_hip_graphs_enabled() && cgraph->n_nodes < 2) {
                fb_node   = cgraph->n_nodes > 0 ? cgraph->nodes[0] : nullptr;
                fb_reason = "fragment has < 2 nodes";
            }
        }
        const bool graph_compatible = node_compatible && fb_reason == nullptr;
        if (wp_sc != nullptr && graph_compatible) {
            wp_sc->compat_ok = true;
        }
        if (graph_compatible) {
            bool properties_src_data_ptrs_only = false;
            const bool properties_changed = ggml_cuda_graph_update_required(
                cuda_ctx, cgraph, graph_key, &properties_src_data_ptrs_only);

            if (ggml_cuda_wp_hip_graphs_enabled()) {
                // Key is (topo, device addrs). First visit of that identity is
                // enough to capture — the 2-call warmup existed because the
                // key was an ephemeral nodes[0] pointer that never repeated.
                // Do NOT take the src-ptrs-only ExecUpdate path: that is the
                // crash (hipGraphExecUpdate SEGV_MAPERR) and the decode
                // regression (recapture+Update every expert instead of replay).
                //
                // Exception: a graph containing PAGED_ATTN_MT still needs one
                // eager visit before its first capture, to warm the decode
                // partials pool bucket outside of capture (see the comment on
                // ggml_cuda_graph_has_paged_attn_mt above). Scoped to graphs
                // carrying that op so every other op keeps the first-visit
                // capture fast path.
                if (ggml_cuda_wp_eager_first_all_enabled() &&
                        cuda_ctx->wp_eager_first_seen.insert(graph_key).second) {
                    // WP_HIP_GRAPH_EAGER_FIRST_ALL: first visit of this key runs eager (use_cuda_graph
                    // stays false, same per-node path as GGML_CUDA_DISABLE_GRAPHS=1). The seen set is
                    // per context and outlives TTL/LRU eviction of the graph object, so only a truly
                    // new key gets an eager visit; the next visit captures.
                    graph->warmup_complete = true;
                    use_cuda_graph = false;
                    fb_reason      = "WP_HIP_GRAPH_EAGER_FIRST_ALL first visit (eager, captures next visit)";
                    ggml_cuda_wp_graph_count_init();
                    ggml_cuda_wp_graph_counts[cuda_ctx->device].eager_first.fetch_add(1, std::memory_order_relaxed);
                } else if (!graph->warmup_complete && ggml_cuda_graph_has_paged_attn_mt(cgraph)) {
                    graph->warmup_complete = true; // next visit captures
                    use_cuda_graph = false;
                    fb_reason      = "PAGED_ATTN_MT warm-up (one eager visit, then captures)";
                } else {
                    graph->warmup_complete = true;
                    use_cuda_graph = true;
                    cuda_graph_update_required =
                        graph->instances.empty() || properties_changed;
                }
            } else if (!graph->warmup_complete) {
                // Warmup: the first visit of a key always looks like a size
                // change (empty -> N). The second visit of the SAME structural
                // key is enough to arm capture — including the case where only
                // resolved device addresses moved. Requiring a bitwise-identical
                // ggml_tensor (the old rule) can never complete on scheduler
                // split subgraphs, because src[] object pointers are rebuilt
                // every compute.
                const bool stable_enough = !properties_changed || properties_src_data_ptrs_only;
                if (stable_enough && graph->node_props.size() == (size_t) cgraph->n_nodes) {
                    graph->warmup_complete = true;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    graph->warmup_complete = false;
                    if (ggml_cuda_graph_debug_enabled()) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instances.empty();
                }
            }
        }
        if (!use_cuda_graph && ggml_cuda_wp_hip_graphs_enabled()) {
            ggml_cuda_wp_graph_count_init();
            ggml_cuda_wp_graph_counts[cuda_ctx->device].fallbacks.fetch_add(1, std::memory_order_relaxed);
            ggml_cuda_wp_graph_log_fallback(graph_key, cgraph, fb_node, fb_reason, graph);
        }
    }
#endif // USE_CUDA_GRAPH

    // WP_HIP_GRAPH_CAPTURE_PREFIX: only FILL-containing fragments, only when a
    // real prefix split exists (0 <= k < n). k == 0 means fully eager.
    int prefix_k = -1;
    if (use_cuda_graph && ggml_cuda_wp_capture_prefix() >= 0 &&
        ggml_cuda_wp_capture_prefix() < cgraph->n_nodes && ggml_cuda_wp_node_hash_frag(cgraph)) {
        prefix_k = ggml_cuda_wp_capture_prefix();
        if (prefix_k == 0) {
            use_cuda_graph = false;
            cuda_graph_update_required = false;
            prefix_k = -1;
            static std::mutex m0; static std::set<const void *> seen0;
            std::lock_guard<std::mutex> lock(m0);
            if (seen0.insert(graph_key).second) {
                fprintf(stderr, "wp hip-graphs capture-prefix key=%p k=0 n=%d\n", graph_key, cgraph->n_nodes);
            }
        }
    }

    uint64_t node_hash_launch = 0;
    const bool node_hash = ggml_cuda_wp_node_hash_enabled() && ggml_cuda_wp_node_hash_frag(cgraph);
    if (node_hash) {
        static std::atomic<uint64_t> launch_counter{0};
        node_hash_launch = launch_counter.fetch_add(1, std::memory_order_relaxed) + 1;
        ggml_cuda_wp_node_hash_pre(cuda_ctx->stream(), cgraph, node_hash_launch, graph_key, use_cuda_graph);
        if (ggml_cuda_wp_node_hash_mode() >= 2 && !use_cuda_graph) {
            g_wp_nodehash_launch = node_hash_launch;
        }
    }

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::unique_lock<std::mutex> lock(ggml_cuda_lock);
            // In-process expert engine gate: a spine capture must not open while
            // an external job is in flight. Exempt contexts (the engine's own
            // worker backends) never wait here -- their capture is the job.
            if (!cuda_ctx->capture_exempt) {
                ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_external_work == 0; });
            }
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        // Warm per-(device,stream) ML8 decode scratch while the stream is still eager (it
        // cannot be allocated mid-capture; the capture-time fallback kernel differs).
        // Only ML8_4 weights use that scratch (~240 MiB); ML8_3's decode GEMM keeps none.
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if ((n->op == GGML_OP_ML8_MUL_MAT || n->op == GGML_OP_ML8_MUL_MAT_ID) && n->src[0] != nullptr &&
                (n->src[0]->type == GGML_TYPE_ML8_4 || n->src[0]->type == GGML_TYPE_ML8_4_SOA)) {
                ggml_cuda_ml8_prewarm_for_capture(cuda_ctx->device, cuda_ctx->stream());
                break;
            }
        }
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
#ifdef USE_CUDA_GRAPH
        ggml_cuda_wp_graph_list_ops(cgraph);
#endif
    }

    try {
        if (prefix_k >= 0) {
            static std::mutex pm;
            static std::map<const void *, int> eff_by_key;
            g_wp_prefix_k = prefix_k; g_wp_prefix_eff = -1; g_wp_prefix_start = 0;
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
            g_wp_prefix_k = -1;
            int eff = cgraph->n_nodes;
            {
                std::lock_guard<std::mutex> lock(pm);
                if (cuda_graph_update_required) {
                    eff = g_wp_prefix_eff < 0 ? cgraph->n_nodes : g_wp_prefix_eff;
                    if (eff_by_key.emplace(graph_key, eff).second || eff_by_key[graph_key] != eff) {
                        eff_by_key[graph_key] = eff;
                        fprintf(stderr, "wp hip-graphs capture-prefix key=%p k=%d n=%d\n", graph_key, eff, cgraph->n_nodes);
                    }
                } else {
                    auto it = eff_by_key.find(graph_key);
                    if (it != eff_by_key.end()) { eff = it->second; }
                }
            }
            if (eff < cgraph->n_nodes) {
                // prefix graph has been launched; run the tail eagerly on the same stream
                if (node_hash && ggml_cuda_wp_node_hash_mode() >= 2) {
                    g_wp_nodehash_launch = node_hash_launch;
                }
                g_wp_prefix_start = eff;
                ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, false, false, graph_key);
                g_wp_prefix_start = 0;
            }
        } else {
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
        }
    } catch (const ggml_cuda_pool_oom & e) {
        g_wp_prefix_k = -1; g_wp_prefix_start = 0;
        // MAD-LAB: a device allocation was refused by the VRAM reserve mid-graph.
        // Unwind an in-progress stream capture (discard the partial graph) and the
        // capture lock the begin above took, then fail this compute so llama_decode
        // returns an error and the server fails the request instead of the process
        // dying or the driver evicting it.
        if (use_cuda_graph && cuda_graph_update_required) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cuda_ctx->stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
                cudaGraph_t discarded = nullptr;
                (void)cudaStreamEndCapture(cuda_ctx->stream(), &discarded);
                if (discarded != nullptr) {
                    (void)cudaGraphDestroy(discarded);
                }
            }
            (void)cudaGetLastError();
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        }
        GGML_LOG_ERROR("%s: device %d: allocation of %.1f MiB refused (free was %.1f MiB) -- returning GGML_STATUS_ALLOC_FAILED\n",
                       __func__, e.device, e.requested / 1048576.0, e.free_before / 1048576.0);
        return GGML_STATUS_ALLOC_FAILED;
    }

    if (node_hash) {
        g_wp_nodehash_launch = 0;
        ggml_cuda_wp_node_hash_post(cuda_ctx->stream(), cgraph, node_hash_launch);
        if (ggml_cuda_wp_node_hash_mode() >= 2 && (!use_cuda_graph || prefix_k >= 0)) {
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                if (cgraph->nodes[i]->op == GGML_OP_FILL) {
                    ggml_cuda_wp_fillcheck(cuda_ctx->stream(), cgraph->nodes[i], node_hash_launch, "end");
                }
            }
        }
    }

    return GGML_STATUS_SUCCESS;
}

#ifdef USE_CUDA_GRAPH
// WP_SKIP_REPLAY_DRAIN: side-effect-free prediction used by the scheduler before it drains the stream ahead of a
// WAIT_ADD-led split. True only when ggml_backend_cuda_graph_compute() on this cgraph would REPLAY an already
// captured exec without capturing: same uid as a cached variant (the uid shortcut in update_required => no property
// change), exec present, warmup complete, graphs enabled, capture-compatible, and no capture-prefix mode active.
// Any doubt returns false (the caller then keeps the drain). Does not touch the LRU/TTL clock, create cache
// entries, retire variants, or enqueue anything.
static bool ggml_backend_cuda_wp_split_will_replay(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (backend == nullptr || cgraph == nullptr || !ggml_backend_is_cuda(backend) || backend->context == nullptr ||
            !ggml_cuda_wp_hip_graphs_enabled() || cgraph->uid == 0 || cgraph->n_nodes < 2 ||
            ggml_cuda_wp_capture_prefix() >= 0) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    bool replay = false;
    {
        const void * base_key = ggml_cuda_graph_get_key(cgraph);
        const int    n_var    = ggml_cuda_graph_variants();
        for (int v = 0; v < n_var; ++v) {
            const auto it = cuda_ctx->cuda_graphs.find(ggml_cuda_graph_variant_key(base_key, v));
            if (it == cuda_ctx->cuda_graphs.end()) {
                continue;
            }
            const ggml_cuda_graph * g = it->second.get();
            if (g->uid == cgraph->uid && g->node_props.size() == (size_t) cgraph->n_nodes &&
                    !g->instances.empty() && g->warmup_complete && g->is_enabled()) {
                replay = true;
            }
            if (replay) {
                break;
            }
        }
    }
    if (replay) {
        // same compatibility verdict graph_compute would reach (cheap O(n) walk, host only)
        const ggml_tensor * fb_node = nullptr; const char * fb_reason = nullptr;
        replay = ggml_cuda_graph_check_compability(cgraph, &fb_node, &fb_reason) && fb_reason == nullptr &&
                 ggml_cuda_graph_prefill_shaped_node(cgraph) == nullptr;
    }
    ggml_cuda_wp_graph_count_init();
    auto & c = ggml_cuda_wp_graph_counts[cuda_ctx->device];
    (replay ? c.drain_skipped : c.drain_taken).fetch_add(1, std::memory_order_relaxed);
    return replay;
}
#endif // USE_CUDA_GRAPH

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
    ggml_cuda_wp_ev_mark(event->context, 2);   // diag: recorded on a ggml context stream (not the WP copy stream)
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        ggml_cuda_ar_wait_logged(cuda_ctx->stream(), (cudaEvent_t)event->context, "backend_event_wait", 0, cuda_ctx->device);
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    // upstream: record allocation dependencies for the fused MoE weighted reduction
    const bool disable_fusion = ggml_cuda_fusion_disabled();

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
            // Same with the NVFP4 scales: MUL_MAT(gate), MUL(gate scale), MUL_MAT(up), MUL(up scale), GLU.
            if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 4];
                ggml_tensor * gate_scale = cgraph->nodes[i + 1];
                ggml_tensor * up_scale   = cgraph->nodes[i + 3];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 2], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_scale(gate_scale, cgraph->nodes[i]) && ggml_cuda_get_mul_mat_scale(up_scale, cgraph->nodes[i + 2])) {
                    add_alloc_deps(i, i + 4);
                    i += 4;
                    continue;
                }
            }
            // Same with per-expert NVFP4 scales: MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS, MUL for gate and for up, GLU.
            if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 10];
                ggml_tensor * gate_scale = cgraph->nodes[i + 4];
                ggml_tensor * up_scale   = cgraph->nodes[i + 9];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 5], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], gate_scale, cgraph->nodes[i]) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 6], cgraph->nodes[i + 7], cgraph->nodes[i + 8], up_scale, cgraph->nodes[i + 5])) {
                    add_alloc_deps(i, i + 10);
                    i += 10;
                    continue;
                }
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    // Bail BEFORE hashing. ggml_cuda_graph_get_key() is an O(n_nodes * n_src)
    // structural hash of the whole subgraph, and the scheduler calls
    // graph_optimize once per split per token (ggml-backend.cpp:1587). With
    // GGML_CUDA_GRAPH_OPT unset (the default) every byte of that hash was
    // thrown away. ggml_cuda_graph_set_enabled() is redundant here too: it only
    // latches disable_due_to_gpu_arch, and graph_compute() calls it on the same
    // key immediately afterwards.
    if (!enable_graph_optimization) {
        return;
    }

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    std::mutex device_mutex;
    int active_count = 0;
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static void ggml_backend_cuda_device_active_count_inc(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    std::lock_guard<std::mutex> lock(dev_ctx->device_mutex);
    dev_ctx->active_count++;
}

static void ggml_backend_cuda_device_active_count_dec(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    std::lock_guard<std::mutex> lock(dev_ctx->device_mutex);
    dev_ctx->active_count--;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    std::lock_guard<std::mutex> lock(ctx->device_mutex);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // If no backends or buffers are active, the cudaMemGetInfo call above lazily created a CUDA
    // context that permanently consumes VRAM. Reset the device to free it.
    if (ctx->active_count == 0) {
        CUDA_CHECK(cudaDeviceReset());
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

// prop.integrated for a PHYSICAL device, cached per ordinal. ggml_backend_dev_type() is called from
// the scheduler's per-split/per-node loops (ggml-backend.cpp), so an uncached cudaGetDeviceProperties
// here was issued once per node per graph. GGML_CUDA_NO_PROP_CACHE=1 restores the uncached query.
// Cache states: 0 = unknown, 1 = not integrated, 2 = integrated (racing first callers store the same value).
static bool ggml_cuda_physical_device_integrated(int physical_id) {
    static const bool no_cache = [] {
        const char * v = getenv("GGML_CUDA_NO_PROP_CACHE");
        return v != nullptr && v[0] != '\0' && strcmp(v, "0") != 0;
    }();

    auto query = [physical_id]() {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));
        return prop.integrated != 0;
    };

    if (no_cache || physical_id < 0 || physical_id >= GGML_CUDA_MAX_DEVICES) {
        return query();
    }

    static std::atomic<int> cache[GGML_CUDA_MAX_DEVICES];
    const int state = cache[physical_id].load(std::memory_order_acquire);
    if (state != 0) {
        return state == 2;
    }
    const bool integrated = query();
    cache[physical_id].store(integrated ? 2 : 1, std::memory_order_release);
    return integrated;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ggml_cuda_physical_device_integrated(ggml_cuda_get_physical_device(ctx->device))
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
        /* .fast_async_host_input = */ true,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    // ML8_FP8 MoE radiance blobs (flagged) are read only by ML8FP8 MUL_MAT_ID (ml8fp8-moe.cu): decline every other op.
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != nullptr && ggml_cuda_is_ml8_fp8_moe(op->src[i]) && op->op != GGML_OP_MUL_MAT_ID) {
            return false;
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            // The GLU kernels (unary.cu ggml_cuda_op_unary_gated) require
            // dst, src0 and src1 to share one element type (F32/F16/BF16).
            // Decline mixed types so they fall back instead of aborting.
            if (op->type != op->src[0]->type ||
                (op->src[1] != nullptr && op->src[1]->type != op->src[0]->type)) {
                return false;
            }
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->type == GGML_TYPE_MXFP4 && (a->flags & GGML_TENSOR_FLAG_MXFP4_RADIANCE)) {
                    return ggml_cuda_mxfp4_radiance_supports_op(op, ggml_cuda_info().devices[dev_ctx->device].cc);
                }
                if (ggml_cuda_is_nvfp4_radiance(a)) {
                    return ggml_cuda_nvfp4_radiance_supports_op(op, ggml_cuda_info().devices[dev_ctx->device].cc);
                }
                if (ggml_cuda_is_ml8_fp8_moe(a)) {
                    return ggml_cuda_ml8fp8_moe_supports_op(op, ggml_cuda_info().devices[dev_ctx->device].cc);
                }
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 && !ggml_cuda_op_mul_mat_use_fwht(op)) {
                    return false;
                }
                // fork: BF16 src1 matmul kernels (#32533) are not taken, so a BF16 src1 MUL_MAT_ID is not supported
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32) {
                    return false;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2]);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_TQ4_1S:
                    case GGML_TYPE_TQ3_1S:
                        return true;
                    // FP8_B128 phase 2: no dedicated GEMM kernel yet (that lands
                    // with the HIP AITER preshuffle work) -- covered here only so
                    // the generic dequant(to_fp32)+cuBLAS fallback in
                    // ggml_cuda_op_mul_mat can serve it as a correctness path,
                    // same as the dequant fallback exercised by test-backend-ops'
                    // MUL_MAT/GET_ROWS "all types" sweep.
                    case GGML_TYPE_FP8_B128:
                        return b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
                    // MAD Task 11: scaled-fp8 (ml8-fp8) weights are a real
                    // MUL_MAT weight type — routed to the no-LUT FP8-WMMA path
                    // (WEIGHT_FORMAT=0) in ggml_cuda_mul_mat. Requires fp32
                    // activations + fp32 output, K a multiple of QK_ML8_FP8 (32)
                    // and N a multiple of MT_ML8_BLOCK_SIZE_N (16). The dispatch
                    // aborts loudly if ggml-hip was built without AITER.
                    case GGML_TYPE_ML8_FP8: {
                        // The no-LUT FP8-WMMA GEMM runs on the AITER Triton
                        // kernel, which targets RDNA4 (gfx1201). On a mixed-arch
                        // build (e.g. gfx1201 + gfx1030) only the RDNA4 device
                        // can serve it — gate here so non-RDNA4 devices report
                        // "not supported" instead of aborting at dispatch.
                        const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                        return GGML_CUDA_CC_IS_RDNA4(cc)
                            && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32
                            && a->ne[0] % 32 == 0   // QK_ML8_FP8
                            && a->ne[1] % 16 == 0;  // MT_ML8_BLOCK_SIZE_N
                    }
                    // F8_E4M3 (handled above): also keeps the ml8-4 centroid sidecar (MAD-223)
                    // on the same HIP buffer as its ml8_4 weight (the loader probes it with MUL_MAT).
                    default:
                        return false;
                }
            } break;
        case GGML_OP_ML8_MUL_MAT:
            {
                // MAD-223 G.4.f: ml8-4 dense GEMM via mt_ml8_gemm. Requires
                // ml8_4 weights + f8_e4m3 centroid LUT + fp32 output.
                // mt_ml8_gemm wraps the kernel for any shape where N is a
                // multiple of MT_ML8_BLOCK_SIZE_N (16) and K is a multiple of
                // QK_ML8 (64). M is padded internally.
                //
                // MAD-3xx activation fusion: x is EITHER GGML_TYPE_F32 [K, M]
                // (legacy, the GEMM quantizes internally) OR GGML_TYPE_I8
                // [K+4, M] — pre-quantized per-row, the packed output of
                // ggml_fp8_quant_rot(..., G=0) (see ggml-ml8.h). The GEMM
                // consumes a_fp8/a_scale straight from that buffer, skipping
                // its own quantize pass.
                const ggml_tensor * w    = op->src[0];
                const ggml_tensor * cent = op->src[1];
                const ggml_tensor * x    = op->src[2];
                if (!w || !cent || !x) return false;
                // ML8_3 (8-entry LUT, gfx1201 only): own predicate in ml8_3_common.cu.
                if (w->type == GGML_TYPE_ML8_3) return ggml_cuda_ml8_3_supports_op(dev_ctx->device, op);
                if (w->type    != GGML_TYPE_ML8_4)    return false;
                if (cent->type != GGML_TYPE_F8_E4M3)  return false;
                if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_I8) return false;
                if (x->type == GGML_TYPE_I8 && x->ne[0] != w->ne[0] + 4) return false;
                // generic (non-RDNA4) path: F32 activations, F32 output only
                if (ggml_cuda_ml8_4_use_generic(dev_ctx->device) &&
                    (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32)) return false;
                // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 dst is only wired
                // for the ML8_4 RDNA4_TRFEED prefill tile (M>32); see
                // ggml_cuda_ml8_4_mul_mat_supports_bf16_out (ml8.cu) — the
                // M<=32 decode split-K kernel writes fp32 only.
                if (op->type != GGML_TYPE_F32 &&
                    !(op->type == GGML_TYPE_BF16 &&
                      ggml_cuda_ml8_4_mul_mat_supports_bf16_out(w->ne[1], x->ne[1] * x->ne[2] * x->ne[3]))) {
                    return false;
                }
                if (w->ne[0] % 64 != 0)               return false;
                if (w->ne[1] % 16 != 0)               return false;
                // lut_group_off (op_params[0]): under tensor parallelism w
                // holds only a K-slice while cent is mirrored in full, so
                // cent->ne[1] may exceed w->ne[0]/QK_ML8 — see ggml.h.
                const int32_t off = ggml_get_op_params_i32(op, 0);
                if (cent->ne[0] != 16 || off < 0 || off + w->ne[0] / 64 > cent->ne[1]) return false;
                return true;
            } break;
        case GGML_OP_ML8_APPLY_ROTATION:
            {
                // MAD-223 G.4.g: per-token Kronecker rotation H_a^T @ X @ H_b.
                // MAD-266: h_a == NULL selects block_hadamard (Q = I_a ⊗ H_b,
                // no H_a leg) — no a_dim limit in that case, unlike kronecker
                // whose a_dim must fit ml8_h_a_left_multiply_kernel's register
                // array (see ml8.cu). One CUDA block per token; blockDim.x =
                // b_dim, so b_dim must fit the device block-size limit.
                const ggml_tensor * x   = op->src[0];
                const ggml_tensor * h_a = op->src[1];
                if (!x) return false;
                if (x->type   != GGML_TYPE_F32) return false;
                if (h_a != nullptr && h_a->type != GGML_TYPE_F32) return false;
                if (op->type  != GGML_TYPE_F32) return false;
                const int32_t * pp    = (const int32_t *) op->op_params;
                const int32_t   a_dim = pp[0];
                const int32_t   b_dim = pp[1];
                if (h_a != nullptr && (a_dim <= 0 || a_dim > 16)) return false;
                if (b_dim <= 0 || (b_dim & (b_dim - 1)) != 0) return false;
                if (b_dim < 16 || b_dim > 1024) return false;
                return true;
            } break;
        case GGML_OP_ML8_MUL_MAT_ID:
            {
                // MAD-223 G.7: ml8-4 MoE GEMM via mt_ml8_moe_gemm. Same type
                // contract as the dense ML8_MUL_MAT (ml8_4 weights, f8_e4m3
                // centroid LUT, fp32 activation, fp32 output) plus i32 ids,
                // with an extra n_experts dim on w/centroids.
                const ggml_tensor * w    = op->src[0];
                const ggml_tensor * cent = op->src[1];
                const ggml_tensor * x    = op->src[2];
                const ggml_tensor * ids  = op->src[3];
                if (!w || !cent || !x || !ids) return false;
                if (w->type != GGML_TYPE_ML8_4 && w->type != GGML_TYPE_ML8_4_SOA) return false;
                if (cent->type != GGML_TYPE_F8_E4M3)  return false;
                if (x->type    != GGML_TYPE_F32)      return false;
                if (ids->type  != GGML_TYPE_I32)      return false;
                if (op->type   != GGML_TYPE_F32)      return false;
                if (w->ne[0] % 64 != 0)               return false;
                if (w->ne[1] % 16 != 0)               return false;
                if (w->ne[2] <= 0)                    return false;
                return true;
            } break;
        case GGML_OP_ML8_MOE_FFN:
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
            return ggml_cuda_ml8_moe_ffn_supported(op);
#else
            return false;
#endif // GGML_USE_HIP
        case GGML_OP_ML8_GET_ROWS:
            {
                // MAD-256 ml8-4 native token-embedding gather. Pure dequant
                // gather (no AITER GEMM) — ml8_4 weight, f8_e4m3 centroid LUT,
                // i32 ids, fp32 output. K must be a multiple of QK_ML8=64.
                const ggml_tensor * w    = op->src[0];
                const ggml_tensor * cent = op->src[1];
                const ggml_tensor * ids  = op->src[2];
                if (!w || !cent || !ids) return false;
                // ML8_3 (8-entry LUT, gfx1201 only): accepted by the ML8_3 predicate.
                if (w->type == GGML_TYPE_ML8_3) return ggml_cuda_ml8_3_supports_op(dev_ctx->device, op);
                if (w->type    != GGML_TYPE_ML8_4)   return false;
                if (cent->type != GGML_TYPE_F8_E4M3) return false;
                if (ids->type  != GGML_TYPE_I32)     return false;
                if (op->type   != GGML_TYPE_F32)     return false;
                if (w->ne[0] % 64 != 0)              return false;
                if (cent->ne[0] != 16)               return false;
                if (cent->ne[1] != w->ne[0] / 64)    return false;
                return true;
            } break;
        case GGML_OP_FP8_QUANT_ROT:
            {
                // FP8_B128 phase 2 design section 3(a)/4(c): fused rotate +
                // block-128 quantize. Runs on any HIP device (the FWHT/H_a^T
                // primitives it reuses from ML8_FP8/ML8_4 rotation are not
                // RDNA4-specific); only the paired FP8_MUL_MAT is gated to
                // gfx1201+AITER, so a mixed-arch build can still run
                // FP8_QUANT_ROT everywhere but only dispatch the GEMM on the
                // RDNA4 device (falls back to CPU mul_mat elsewhere).
                const ggml_tensor * x   = op->src[0];
                const ggml_tensor * h_a = op->src[1];
                if (!x) return false;
                // LLAMA_ACT_BF16 (2026-09-18 phase 2): the V3/V4 per-row
                // kernels are templated on the input element type (see
                // ml8_fp8_qrot_v3_kernel / ml8_fp8_qrot_v4_kernel in ml8.cu),
                // so a bf16 residual/activation row can be quantized directly
                // without an f32 round-trip.
                if (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) return false;
                if (op->type  != GGML_TYPE_I8)  return false;
                if (!ggml_is_contiguous(x))     return false;
                if (op->src[2] != nullptr) {
                    // gated variant (ggml_fp8_quant_rot_gated): f32 x, per-row, rotated only
                    const ggml_tensor * gate = op->src[2];
                    if (x->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32) return false;
                    if (gate->nb[0] != sizeof(float)) return false;
                    if (((const int32_t *) op->op_params)[3] != 0) return false;
                    if (((const int32_t *) op->op_params)[2] == GGML_FP8_QUANT_ROT_KIND_NONE) return false;
                }
                if (x->nb[1] != (size_t) x->ne[0] * ggml_type_size(x->type)) return false;
                {
                    // MAD-305 Phase 5 (round 3): op_params[3] == 0 is now a
                    // genuine "per-row" mode (a single scale for the whole
                    // row, not an alias of G=128) -- only K%32==0 is needed,
                    // there is no scale-group alignment requirement.
                    const int32_t G_raw = ((const int32_t *) op->op_params)[3];
                    if (G_raw == 0) {
                        if (x->ne[0] % 32 != 0) return false;
                    } else {
                        if (G_raw != 32 && G_raw != 128) return false;
                        if (x->ne[0] % G_raw != 0)       return false;
                    }
                }
                const int32_t * pp    = (const int32_t *) op->op_params;
                const int32_t   a_dim = pp[0];
                const int32_t   b_dim = pp[1];
                const int32_t   kind  = pp[2];
                if (kind == GGML_FP8_QUANT_ROT_KIND_NONE) {
                    return h_a == nullptr && x->type == GGML_TYPE_F32;
                }
                if (b_dim < 16 || b_dim > 1024 || (b_dim & (b_dim - 1)) != 0) return false;
                if (a_dim <= 0 || (int64_t) a_dim * (int64_t) b_dim != x->ne[0]) return false;
                // LLAMA_ACT_BF16 (2026-09-18 phase 2): a bf16 src is only
                // dispatched through ml8_launch_qrot_v4/v3 (ml8.cu), which are
                // the only kernels templated on the input type. Rather than
                // duplicate their full internal shape-coverage tables (V3's
                // b_dim==128 path in particular chooses among several
                // NW/per_wave instantiations at runtime, incl. via the
                // MT_FP8_QROT_V3_NW env override), gate bf16 to the exact
                // shapes qwen35's activation stream uses (KRONECKER a<=5,
                // b_dim=1024; BLOCK_HADAMARD b_dim=128) plus a generous a_dim
                // margin under V3's b=128 register-array bound; ml8.cu's
                // ggml_cuda_op_fp8_quant_rot GGML_ABORTs defensively if a
                // shape ever slips through without a matching instantiation.
                if (x->type == GGML_TYPE_BF16) {
                    if (((const int32_t *) op->op_params)[3] != 0) return false;  // per-row (G=0) only
                    if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER) {
                        if (b_dim != 1024 || a_dim > 5) return false;
                    } else if (kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD) {
                        if (b_dim != 128 || a_dim > 160) return false;
                    } else {
                        return false;
                    }
                }
                if (kind == GGML_FP8_QUANT_ROT_KIND_KRONECKER) {
                    if (h_a == nullptr || h_a->type != GGML_TYPE_F32) return false;
                    if (a_dim > 16) return false;  // ml8_h_a_left_multiply_kernel register array
                    return h_a->ne[0] == a_dim && h_a->ne[1] == a_dim;
                }
                if (kind == GGML_FP8_QUANT_ROT_KIND_BLOCK_HADAMARD) {
                    return h_a == nullptr;
                }
                return false;
            } break;
        case GGML_OP_FP8_MUL_MAT:
            {
                // FP8_B128 phase 2 design section 4(b): AITER preshuffle
                // GEMM, RDNA4 + AITER only. N must be a multiple of 128 —
                // tighter than the design note's "N%16==0": the packed
                // weight's [K/128, N/128] scale table is only meaningful in
                // whole 128-row N tiles (the design's own CONVERTER
                // INVARIANT for FP8_B128 storage), so an N that isn't
                // %128 has nowhere consistent to source a tile scale from.
                // Such shapes (e.g. test-backend-ops' N=16 case) fall back
                // to the CPU reference instead of aborting.
#ifdef GGML_HIP_AITER
                const ggml_tensor * w = op->src[0];
                const ggml_tensor * a = op->src[1];
                // a refused FP8 matmul runs on the CPU (fp8 dequant per element), which is orders of magnitude
                // slower: name each refused weight once, with the failing condition
                auto refuse = [&](int line) {
                    static std::mutex mu;
                    static std::set<std::string> seen;
                    std::lock_guard<std::mutex> lock(mu);
                    const std::string key = std::string(w ? w->name : "?") + "#" + std::to_string(line);
                    if (seen.insert(key).second) {
                        GGML_LOG_WARN("%s: FP8_MUL_MAT refused on ROCm (line %d): w=%s type=%s ne=[%lld,%lld] a=%s type=%s ne=[%lld,%lld,%lld] dst=%s\n",
                            __func__, line, w ? w->name : "?", w ? ggml_type_name(w->type) : "?",
                            w ? (long long) w->ne[0] : 0LL, w ? (long long) w->ne[1] : 0LL,
                            a ? a->name : "?", a ? ggml_type_name(a->type) : "?",
                            a ? (long long) a->ne[0] : 0LL, a ? (long long) a->ne[1] : 0LL, a ? (long long) a->ne[2] : 0LL,
                            ggml_type_name(op->type));
                    }
                    return false;
                };
                if (!w || !a) return refuse(__LINE__);
                if (a->type   != GGML_TYPE_I8)       return refuse(__LINE__);
                if (w->ne[2] != 1 || w->ne[3] != 1)  return refuse(__LINE__);
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (w->type == GGML_TYPE_FP8_B128) {
                    // K%32==0 covers both activation contracts below; the
                    // block-packing one additionally self-asserts K%128==0
                    // in ggml_cuda_op_fp8_mul_mat (needed for its n_groups=
                    // K/128 to be exact) -- true for every production shape.
                    if (w->ne[0] % 32 != 0)              return refuse(__LINE__);
                    if (w->ne[1] % 128 != 0)             return refuse(__LINE__);
                    // MAD-305 Phase 5 (round 3, default): src1->ne[0] ==
                    // K + 4 is the per-row (G=0) contract, dispatched to the
                    // frozen rdna4 trfeed kernel. K + K/32 is the legacy
                    // block-packing (G=128, K/128 groups * 4 bytes) contract
                    // the Triton generic/preshuffle/rdna4-tile layouts serve.
                    const bool per_row = (a->ne[0] == w->ne[0] + 4);
                    const bool block   = (a->ne[0] == w->ne[0] + w->ne[0] / 32);
                    if (!per_row && !block)              return refuse(__LINE__);
                    // LLAMA_ACT_BF16 (2026-09-18 phase 2): bf16 dst is only
                    // wired for the per-row trfeed epilogue, and only for
                    // M>32 (prefill) — see rdna4_gemm_fp8_trfeed_bf16's
                    // caller in ggml_cuda_op_fp8_mul_mat.
                    if (op->type != GGML_TYPE_F32 &&
                        !(op->type == GGML_TYPE_BF16 && per_row && a->ne[1] * a->ne[2] * a->ne[3] > 32)) {
                        return refuse(__LINE__);
                    }
                    // The packed weight layout is fixed at load (MT_FP8_B128_LAYOUT):
                    // the trfeed layout carries one scale per row and serves only
                    // the per-row activation contract; the Triton layouts carry the
                    // [K/128,N/128] table and serve only the block contract. A
                    // mismatch (e.g. test-backend-ops running both) goes to CPU.
                    // The trfeed pack also needs K >= 256 to fit in place (N*K+4N
                    // <= 130*N*K/128) -- the cache-copy path covers smaller K, but
                    // keep it out of the kernel path entirely.
                    if (ggml_cuda_fp8_b128_layout_is_per_row()) {
                        if (!per_row)                    return refuse(__LINE__);
                        if (w->ne[0] < 256)              return refuse(__LINE__);
                    } else {
                        if (!block)                      return refuse(__LINE__);
                    }
                    return GGML_CUDA_CC_IS_RDNA4(cc);
                }
                // ML8_FP8 weight (G=32 scale groups): same gating as the
                // existing ML8_FP8 MUL_MAT path (RDNA4 + AITER, K%32==0,
                // N%16==0) -- see deliverable (2) in the FP8_B128 phase 2 design.
                // src1 (the FP8_QUANT_ROT output) must carry exactly K raw
                // e4m3 bytes plus K/32 fp32 per-group scales per row (MAD-305
                // Phase 5 production-integration contract).
                if (w->type == GGML_TYPE_ML8_FP8) {
                    // LLAMA_ACT_BF16 does not extend to this weight type.
                    if (op->type != GGML_TYPE_F32)       return refuse(__LINE__);
                    if (w->ne[0] % 32 != 0)              return refuse(__LINE__);
                    // N % 16 != 0 runs the small-N kernel (ml8_fp8_mul_mat_small_n_kernel), up to 16 rows
                    if (w->ne[1] % 16 != 0 && w->ne[1] > 16) return refuse(__LINE__);
                    if (a->ne[0] != w->ne[0] + w->ne[0] / 8) return refuse(__LINE__);
                    return GGML_CUDA_CC_IS_RDNA4(cc);
                }
                return refuse(__LINE__);
#else
                return false;
#endif
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_TQ4_1S:
                    case GGML_TYPE_TQ3_1S:
                    case GGML_TYPE_ML8_FP8:
                    case GGML_TYPE_FP8_B128:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    case GGML_TYPE_TURBO4_0:
                        // 128-element blocks; a partial trailing block would read past it
                        return op->src[0]->ne[0] % QK_TURBO4 == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                // turbo types require head_dim divisible by appropriate group size
                if ((op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO2_0) && op->src[0]->ne[0] % 64 != 0) {
                    return false;
                }
                // turbo4 block size is 128, so head_dim must be divisible by 128
                if (op->type == GGML_TYPE_TURBO4_0 && op->src[0]->ne[0] % 128 != 0) {
                    return false;
                }
                // MAD-214: turbo-FP8 BS=256 requires head_dim divisible by 256
                if (op->type == GGML_TYPE_TURBO4_FP8_BS256 && op->src[0]->ne[0] % 256 != 0) {
                    return false;
                }
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL) &&
                               (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16)
                           ) || (
                               // fork: turbo KV dst types are f32-source only (no BF16 src)
                               (op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO2_0 ||
                               op->type == GGML_TYPE_TURBO4_0 || op->type == GGML_TYPE_TURBO4_FP8_BS256) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TP_ALLREDUCE:
            return ggml_cuda_tp_allreduce_supported(op);
        case GGML_OP_ML8_WIRE_PACK:
            {
                // GPU-only ml8_4 wire pack (WP_ISSUE_GPU_PACK): contiguous f32 source on this device, whole
                // 32-value blocks per row, and the 18-byte-per-block I8 carrier that ggml_ml8_wire_pack() makes.
                const ggml_tensor * src = op->src[0];
                // No src->buffer test: the scheduler assigns backends before compute tensors are allocated
                // (buffer == nullptr then), and a host-resident src is copied in by the scheduler.
                // op_params[0] selects the wire: ml8_4 (18 bytes per 32 values) or bf16 (2 bytes per value).
                const int32_t mode = ((const int32_t *) op->op_params)[0];
                if (mode == GGML_ML8_WIRE_MODE_FP8) {
#if defined(GGML_USE_HIP) && defined(GGML_HIP_ML8_MOE)
                    // Link codec fp8 (ggml_fp8_wire_pack): f32 [2560, T] -> planar aq + scales carrier, KRON or none.
                    const int32_t rot_kind = ((const int32_t *) op->op_params)[1];
                    const ggml_tensor * h_a = op->src[1];
                    const bool rot_ok = rot_kind == 0 ? h_a == nullptr :
                        (rot_kind == 1 && h_a != nullptr && h_a->type == GGML_TYPE_F32 &&
                         h_a->ne[0] == 5 && h_a->ne[1] == 5 && h_a->nb[0] == sizeof(float));
                    return src != nullptr && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
                           src->ne[0] == 2560 && src->ne[2] == 1 && src->ne[3] == 1 && rot_ok &&
                           op->type == GGML_TYPE_I8 && ggml_is_contiguous(op) &&
                           op->ne[0] == src->ne[0] + 4 * (src->ne[0] / 128) && op->ne[1] == src->ne[1];
#else
                    return false;
#endif
                }
                const int64_t row_bytes =
                    mode == GGML_ML8_WIRE_MODE_BF16  ? src->ne[0] * 2 :
                    mode == GGML_ML8_WIRE_MODE_ML8_4 ? src->ne[0] / 32 * 18 : -1;
                return src != nullptr &&
                       src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && src->ne[0] % 32 == 0 &&
                       src->ne[2] == 1 && src->ne[3] == 1 && row_bytes > 0 &&
                       op->type == GGML_TYPE_I8 && ggml_is_contiguous(op) &&
                       op->ne[0] == row_bytes && op->ne[1] == src->ne[1];
            }
        case GGML_OP_WAIT_ADD:
#if defined(GGML_USE_HIP)
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op);
#else
            return false;
#endif
        case GGML_OP_WP_ISSUE_PUBLISH:
#if defined(GGML_USE_HIP)
            return op->type == GGML_TYPE_F32 && op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I8 &&
                   ggml_is_contiguous(op->src[0]);
#else
            return false;
#endif
        case GGML_OP_WP_FLAG_GATE:
#if defined(GGML_USE_HIP)
            // mode SIGNAL: src is any tensor (ordering only), dst is I32 [1]. mode GATE: contiguous 4-byte copy.
            if (ggml_get_op_params_i32(op, 0) == 1) {
                return op->type == GGML_TYPE_I32;
            }
            return op->src[0] != nullptr && op->type == op->src[0]->type && ggml_is_contiguous(op) &&
                   ggml_nbytes(op) % 4 == 0 && ggml_nbytes(op) > 0;
#else
            return false;
#endif
        case GGML_OP_SINKHORN_NORM:
            // stricter than the norms above: the kernel holds the whole n*n
            // matrix per thread, so it needs FULL contiguity (not just rows),
            // a square leading pair, and n within the instantiated set.
            return op->src[0]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op) &&
                   op->src[0]->ne[0] == op->src[0]->ne[1] &&
                   (op->src[0]->ne[0] == 2 || op->src[0]->ne[0] == 4 ||
                    op->src[0]->ne[0] == 8);
        case GGML_OP_RMS_NORM:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_TURBO_WHT:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] % 32 == 0;  // supports 32, 64, and 128 WHT groups
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->type == op->src[0]->type && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]) && (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                // fork: BF16 activation coverage (2026-09-18) adds bf16 src0 into an f32 dst
                return op->src[0]->type == GGML_TYPE_BF16 && (
                    (op->type == GGML_TYPE_BF16 && (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32)) ||
                    (op->type == GGML_TYPE_F32  &&  op->src[1]->type == GGML_TYPE_F32));
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_BF16) &&
                   op->type == op->src[0]->type &&
                   op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
            return true;
        case GGML_OP_LEAKY_RELU:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_LINEAR_ATTN:
            return ggml_cuda_gla_supported(op);
        case GGML_OP_GATED_DELTA_NET:
            // upstream's replay form (#31669: pending k/v/gb in src[6..9]) is not implemented by the fork kernels
            return op->src[6] == nullptr && ggml_are_same_stride(op->src[0], op->src[1]);
        case GGML_OP_GDN_MIX:
            return ggml_cuda_gdn_mix_supported(op);
        case GGML_OP_MOE_ROUTE_POST:
            return ggml_cuda_moe_route_post_supported(op);
        case GGML_OP_MOE_TAIL:
            return ggml_cuda_moe_tail_supported(op);
        case GGML_OP_QSA_POOL_QPREP:
        case GGML_OP_QSA_SCORE:
        case GGML_OP_QSA_SELECT_MASK:
        case GGML_OP_QSA_PROLOGUE:
        case GGML_OP_QSA_EPILOGUE:
            return ggml_cuda_qsa_supported(op);
        case GGML_OP_DFLASH_CONV:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_HC_READ_DOWN:
        case GGML_OP_HC_READ_MIX:
            return ggml_cuda_hc_read_supported(op);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_PAGED_ATTN_MT:
            // K/V cache may be quantized; mt::ggml_cuda_op_paged_attn_mt
            // dispatch checks for a specialized paged_cache_ops<TYPE> and
            // aborts with a clear message if unsupported. Currently
            // F16 + Q8_0 + TURBO4_0 + TURBO3_0 are wired (MAD-116).
            return op->type == GGML_TYPE_F16
                && op->src[0]->type == GGML_TYPE_F16   // q
                && op->src[1]->type == op->src[2]->type  // k/v cache same type
                && (op->src[1]->type == GGML_TYPE_F16
                    || op->src[1]->type == GGML_TYPE_Q8_0
                    || op->src[1]->type == GGML_TYPE_TURBO4_0
                    || op->src[1]->type == GGML_TYPE_TURBO3_0
                    || op->src[1]->type == GGML_TYPE_TURBO4_FP8_BS256   // MAD-214
                    || op->src[1]->type == GGML_TYPE_TURBO4_64          // MAD-301C Lever B
                    || op->src[1]->type == GGML_TYPE_TURBO4_64_OL      // SP2.5 fixed-outlier-channel
                    || op->src[1]->type == GGML_TYPE_TURBO4_64_OL8     // outlier-matrix sweep
                    || op->src[1]->type == GGML_TYPE_TURBO4_64_OL12    // outlier-matrix sweep
                    || op->src[1]->type == GGML_TYPE_R4D_FP8_KV)       // libr4d paged fp8 KV
                && op->src[6]                          // k_cur (fused scatter)
                && op->src[6]->type == GGML_TYPE_F16
                && op->src[7]                          // v_cur (fused scatter)
                && op->src[7]->type == GGML_TYPE_F16
                && op->src[8]                          // slot_mapping (fused scatter)
                && op->src[8]->type == GGML_TYPE_I32;
        case GGML_OP_SPARSE_ATTN_DSV4:
            // HIP + kernel-present only (mt::ggml_cuda_sparse_attn_dsv4_supported
            // compiles to `return false` entirely when GGML_HIP_AITER is off),
            // gated by the WP_DSV41_SPARSE_ATTN knob and the fixed baked
            // shape (head_dim=512, n_heads=64) -- see mt_sparse_attn_dsv4.cuh.
            // The CPU backend never reaches this op: this function only runs
            // for the CUDA/HIP backend's own device-support query.
            return mt::ggml_cuda_sparse_attn_dsv4_supported(op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
            return true;
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_FILL:
            return ggml_is_contiguous(op) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16);
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
        case GGML_OP_SLEEP:
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            return false;
#else
            return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    ggml_cuda_wp_ev_forget(event->context);
    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// WP_META_SLOT_STREAMS: select which of this device's compute streams (see
// ggml_backend_cuda_context::stream(device, curr_stream_no) in common.cuh) subsequent work on
// `backend` is dispatched to -- cublas handle, cuda_pool()/scratch, and cuda_ctx->stream() (which
// is what AllReduce's `cs` and ggml_backend_cuda_event_record/_wait resolve to) all key off
// curr_stream_no already, per-[device][stream], so flipping this one field is sufficient; nothing
// else needs to change per stream. Used exclusively by the meta backend
// (ggml-backend-meta.cpp) to give each rolling tensor-parallel overlap slot (0 = "sched", 1 =
// "sched_overlap" in llama_context) its own stream per device instead of both slots funneling
// through stream 0, which is the actual cause of the AR_END_WAIT stall documented at the
// WP_META_SLOT_STREAMS call sites: the two slots' AllReduce end-wait/unpack used to be FIFO-
// ordered against the OTHER slot's kernels purely because they shared one stream, not because of
// a real dependency.
static void ggml_backend_cuda_set_stream_no(ggml_backend_t backend, int stream_no) {
    GGML_ASSERT(ggml_backend_is_cuda(backend));
    GGML_ASSERT(stream_no >= 0 && stream_no < GGML_CUDA_MAX_STREAMS);
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    cuda_ctx->curr_stream_no = stream_no;
}

// nullptr (or a non-CUDA backend) restores the synchronous upload path.
static void ggml_backend_cuda_set_input_backend(ggml_backend_t backend) {
    if (backend == nullptr || !ggml_backend_is_cuda(backend)) {
        g_cuda_input_stage_cur = nullptr;
        g_cuda_input_stream    = nullptr;
        g_cuda_input_device    = -1;
        return;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    g_cuda_input_stream = cuda_ctx->stream();
    g_cuda_input_device = cuda_ctx->device;
    ggml_cuda_set_device(cuda_ctx->device);
    g_cuda_input_stage_cur = &ggml_cuda_input_stage_for(g_cuda_input_stream);
    ggml_cuda_input_stage_begin(*g_cuda_input_stage_cur);
}

#ifdef GGML_HIP_INKLING
extern "C" void * ikf_proc_address(const char * name);
extern "C" void * rfp_proc_address(const char * name);
extern "C" void * dspark_fast_proc_address(const char * name);
extern "C" void * dflash2_fast_proc_address(const char * name);
#endif

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
#ifdef GGML_HIP_INKLING
    if (void * p = ikf_proc_address(name)) {
        return p;
    }
    if (void * p = rfp_proc_address(name)) {
        return p;
    }
    if (void * p = dspark_fast_proc_address(name)) {
        return p;
    }
    if (void * p = dflash2_fast_proc_address(name)) {
        return p;
    }
#endif
#ifdef USE_CUDA_GRAPH
    if (strcmp(name, "ggml_backend_cuda_wp_split_will_replay") == 0) {
        return (void *)ggml_backend_cuda_wp_split_will_replay;
    }
#endif
    if (strcmp(name, "ggml_backend_cuda_set_input_backend") == 0) {
        return (void *)ggml_backend_cuda_set_input_backend;
    }
    if (strcmp(name, "ggml_backend_cuda_mxfp4_radiance_repack") == 0) {
        return (void *)ggml_backend_cuda_mxfp4_radiance_repack;
    }
    if (strcmp(name, "ggml_backend_cuda_mxfp4_radiance_packed_bytes") == 0) {
        return (void *)ggml_backend_cuda_mxfp4_radiance_packed_bytes;
    }
    if (strcmp(name, "ggml_backend_cuda_mxfp4_radiance_unpack") == 0) {
        return (void *)ggml_backend_cuda_mxfp4_radiance_unpack;
    }
    if (strcmp(name, "ggml_backend_cuda_nvfp4_radiance_available") == 0) {
        return (void *)ggml_backend_cuda_nvfp4_radiance_available;
    }
    if (strcmp(name, "ggml_backend_cuda_nvfp4_radiance_repack") == 0) {
        return (void *)ggml_backend_cuda_nvfp4_radiance_repack;
    }
    if (strcmp(name, "ggml_backend_cuda_nvfp4_radiance_packed_bytes") == 0) {
        return (void *)ggml_backend_cuda_nvfp4_radiance_packed_bytes;
    }
    if (strcmp(name, "ggml_backend_cuda_ml8fp8_moe_available") == 0) {
        return (void *)ggml_backend_cuda_ml8fp8_moe_available;
    }
    if (strcmp(name, "ggml_backend_cuda_ml8fp8_moe_repack") == 0) {
        return (void *)ggml_backend_cuda_ml8fp8_moe_repack;
    }
    if (strcmp(name, "ggml_backend_cuda_ml8fp8_moe_packed_bytes") == 0) {
        return (void *)ggml_backend_cuda_ml8fp8_moe_packed_bytes;
    }
    if (strcmp(name, "ggml_backend_cuda_wp_mxfp4_radiance_stage_reader") == 0) {
        return (void *)ggml_backend_cuda_wp_mxfp4_radiance_stage_reader;
    }
    if (strcmp(name, "ggml_backend_cuda_wp_mxfp4_radiance_unstage") == 0) {
        return (void *)ggml_backend_cuda_wp_mxfp4_radiance_unstage;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_begin") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_begin;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_end") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_end;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_set_stream_no") == 0) {
        return (void *)ggml_backend_cuda_set_stream_no;
    }
    if (strcmp(name, "ggml_backend_cuda_tp_ar_set_deferred") == 0) {
        return (void *)ggml_backend_cuda_tp_ar_set_deferred;
    }
    if (strcmp(name, "ggml_backend_cuda_tp_ar_finish") == 0) {
        return (void *)ggml_backend_cuda_tp_ar_finish;
    }
    // WP_TP_TRACE_FILE: proc-address bridges into wp-tp-trace.cu for
    // ggml-backend-meta.cpp, which is backend-agnostic and cannot link CUDA
    // directly -- resolved once per backend_config, same pattern as
    // ggml_backend_set_stream_no above.
    if (strcmp(name, "wp_tp_trace_mark") == 0) {
        return (void *)wp_tp_trace_mark;
    }
    if (strcmp(name, "wp_tp_trace_mark_global") == 0) {
        return (void *)wp_tp_trace_mark_global;
    }
    if (strcmp(name, "wp_tp_trace_gpu_mark") == 0) {
        return (void *)wp_tp_trace_gpu_mark;
    }
    // mad-lab: MAD_META_GPUTIME -- ggml-backend-meta.cpp is backend-agnostic
    // (see the header comment on mad_meta_gputime_mark in allreduce.cuh) and
    // reaches this file's implementation (allreduce.cu) purely through this
    // proc-address, the same mechanism already used for
    // ggml_backend_set_stream_no and wp_tp_trace_mark/_gpu_mark above.
    if (strcmp(name, "mad_meta_gputime_mark") == 0) {
        return (void *)mad_meta_gputime_mark;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    (void) wp_gnh();   // WP_GPU_NODE_HASH: allocate before any graph capture can start
    wp_wait_ts_init(); // WP_WAIT_TS_FILE: same, for the k_wait_add timestamp ring
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

#if defined(GGML_USE_HIP) && defined(USE_CUDA_GRAPH)
    ggml_cuda_hipblaslt_warmup(*ctx);
#endif

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_backend_cuda_device_active_count_inc(cuda_backend->device);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
