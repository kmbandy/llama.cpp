// Opt-in loader support for rdna4 radiance-packed MXFP4 expert tensors (gfx1201 only).
//
// Enabled only when RDNA4_MXFP4_RADIANCE=1 is set in the environment, and only for tensors that are
//   - GGML_TYPE_MXFP4, 3-D (ne[2] = n_expert), named *ffn_gate_up_exps* or *ffn_down_exps*,
//   - allocated in the default buffer of a CUDA/HIP device that reports radiance support (gfx1201),
//   - of a shape the radiance kernels accept (N % 16 == 0, K % 128 == 0 per packed matrix).
// Everything else, and every run with the env unset, takes the stock path unchanged.
//
// Layout (same arithmetic as ggml-cuda's radiance kernels; see gemm_mxfp4_radiance.h):
//   packed matrix of [N, K] = N*K/2 (e2m1) + (K/32)*N (E8M0, transposed) + N (Wref)  bytes
//   ffn_gate_up_exps (ne = [K, 2N, E]): GGML_TENSOR_FLAG_MXFP4_RADIANCE | _PAIR, op_params[0] = mat_off = P,
//                                       per-expert stride nb[2] = 2P (gate at +0, up at +P)
//   ffn_down_exps    (ne = [K, N, E]):  GGML_TENSOR_FLAG_MXFP4_RADIANCE, nb[2] = P
// The stock bytes are read per matrix from the file and repacked on the device into the padded layout
// through the backend proc address "ggml_backend_cuda_mxfp4_radiance_repack" (staging buffer, one matrix at a time).
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>

// Reads `size` bytes at tensor-relative offset `offs` of the stock tensor into `buf` (or returns a pointer into a mapping).
using llama_mxfp4_radiance_reader = std::function<const void * (size_t offs, size_t size, void * buf)>;

// Packed bytes of one [N, K] matrix, or 0 if the shape is not accepted by the radiance kernels.
size_t llama_mxfp4_radiance_packed_bytes(int64_t N, int64_t K);

struct llama_mxfp4_radiance_layout {
    bool    pair   = false; // fused gate;up
    int64_t N      = 0;     // rows of one packed matrix
    int64_t K      = 0;
    int64_t n_mats = 0;     // 1 or 2
    int64_t E      = 0;     // ne[2]
    size_t  packed = 0;     // P, bytes of one packed matrix
    size_t  mat_off = 0;    // pair: offset of the second matrix inside an expert
    size_t  nb2    = 0;     // per-expert stride (packed footprint of one expert)
};

// Pure arithmetic: layout for an MXFP4 tensor with ne = [ne0, ne1, ne2], as a fused pair if `pair`.
bool llama_mxfp4_radiance_make_layout(int64_t ne0, int64_t ne1, int64_t ne2, bool pair, llama_mxfp4_radiance_layout & out);

// Create-time hook (llama-model-loader create_tensor): flags/strides `t` when it qualifies. Returns true if flagged.
// `t` must be a fresh tensor (not yet allocated) with its name set.
bool llama_mxfp4_radiance_prepare(ggml_tensor * t, ggml_backend_buffer_type_t buft);

// True for a tensor flagged by llama_mxfp4_radiance_prepare: its bytes come from llama_mxfp4_radiance_load.
bool llama_mxfp4_radiance_claimed(const ggml_tensor * t);

// Stock (file) byte count of a flagged tensor: n_expert * rows * row_size(MXFP4, K).
size_t llama_mxfp4_radiance_stock_nbytes(const ggml_tensor * t);

// Load-time hook: reads the stock bytes matrix by matrix and repacks them into `t`'s device buffer. Once per tensor.
bool llama_mxfp4_radiance_load(ggml_tensor * t, const llama_mxfp4_radiance_reader & read_range);

// CPU-only self-test of the size/stride arithmetic for the Inkling expert shapes. Prints one line per check
// when verbose. Returns the number of failed checks (0 = pass). Touches no device.
int llama_mxfp4_radiance_selftest(bool verbose);
