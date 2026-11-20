// hc-fuse.cuh -- ggml adapter for GGML_OP_HC_READ_DOWN / GGML_OP_HC_READ_MIX (see hc-fuse.cu).
#pragma once

#include "../common.cuh"
#include "ggml.h"

// ml8.cu entry points (MT_ML8_FP8_RADIANCE). Non-HIP / no-radiance builds return false.
bool ggml_cuda_ml8_fp8_radiance_enabled(void);
bool ggml_cuda_ml8_fp8_radiance_eligible(const ggml_tensor * w);
bool ggml_cuda_ml8_fp8_radiance_lookup(const ggml_tensor * w, const uint8_t ** wq, const uint8_t ** ws);
bool ggml_cuda_ml8_fp8_radiance_ensure(ggml_backend_cuda_context & ctx, const ggml_tensor * w,
                                       const uint8_t ** wq, const uint8_t ** ws);

// supports_op for GGML_OP_HC_READ_DOWN / GGML_OP_HC_READ_MIX. Deterministic (env, types, shapes).
bool ggml_cuda_hc_read_supported(const ggml_tensor * op);
// false if the op's radiance weight is not converted yet (converting needs eager execution).
bool ggml_cuda_hc_read_capture_ok(const ggml_tensor * op);

void ggml_cuda_op_hc_read_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_hc_read_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// radiance PF2 HC read (WP_HC_FUSE_IMPL=radiance), defined in radiance/hc_radiance.hip (GGML_HIP_R4D_HC only).
namespace hc_rad {
bool   shape_ok(long rows, long n, long hc, long lr);
size_t down_scratch_bytes(long rows, long n, long hc, long lr);
size_t mix_scratch_bytes(long rows, long n, long hc, long lr);
bool   decode_ml8(cudaStream_t s, const uint8_t * canon_dev, long K, long N, uint16_t * out);
bool   read_down(cudaStream_t s, char * scratch, const float * res, long nb1, long nb2, const float * nw,
                 long n, long hc, long rows, long lr, float eps,
                 const uint16_t * wd, const uint16_t * wi, float * dst);
bool   read_mix(cudaStream_t s, char * scratch, const float * down, long O_d, const float * res, long nb1, long nb2,
                const float * nw, long n, long hc, long rows, long lr, float eps,
                const uint16_t * wu, float * dst);
}  // namespace hc_rad
