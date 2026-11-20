// hc_prequant.cuh -- launchers for the fused elementwise ops around the HC low-rank GEMMs (see hc_prequant.cu).
// Self-contained (no ggml headers) so it can be checked standalone.
#pragma once
#include <cstdint>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
using hc_stream_t = hipStream_t;
#else
#include <cuda_runtime.h>
using hc_stream_t = cudaStream_t;
#endif

namespace hc_prequant {
// down [T][O] f32 -> out [T][lr + 4*lr/32] bytes in the FP8_QUANT_ROT(G=32) layout (lr % 32 == 0, lr/32 <= 1024).
void hc_silu_quant_up(const float * down, int O, int lr, int T, float inv_hc, uint8_t * out, hc_stream_t st);
}  // namespace hc_prequant
