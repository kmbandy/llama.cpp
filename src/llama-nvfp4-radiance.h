// Opt-in loader support for rdna4 radiance-packed NVFP4 expert tensors (gfx1201 only).
//
// Enabled only when RDNA4_NVFP4_RADIANCE=1 is set in the environment, and only for tensors that are
//   - GGML_TYPE_NVFP4, 3-D (ne[3] = 1, ne[2] = n_expert), named *ffn_gate_up_exps* or *ffn_down_exps*,
//   - allocated in the default buffer of a CUDA/HIP device that reports radiance support (gfx1201),
//   - of a shape the radiance kernels accept (N % 16 == 0, K % 64 == 0 per expert matrix).
// Everything else, and every run with the env unset, takes the stock path unchanged.
//
// Layout: per-expert blob of an [N, K] matrix = N*K/2 (fragment-order e2m1 codes)
//   + (K/16)*N (e4m3 scales, [K/16][N]) + 4*N (fp32 multiplier G[n] = scale2[e]), each part 256-aligned.
//   ffn_gate_up_exps (ne = [K, N, E]) and ffn_down_exps (ne = [K, N, E]) are single matrices (no PAIR):
//       flag GGML_TENSOR_FLAG_NVFP4_RADIANCE, nb[2] = P, nb[3] = E*P, nb[1] stays the stock row stride.
//   Expert e blob lives at data + e*nb[2].
// The stock bytes are read per expert from the file, staged, and repacked on the device into the padded layout
// through the backend proc address "ggml_backend_cuda_nvfp4_radiance_repack". Per-expert scale2 is read from the
// tensor "<base>.scale" (F32 [n_expert]) through the caller's read_scale callback.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>

// Reads `size` bytes at tensor-relative offset `offs` of the stock tensor into `buf` (or returns a pointer into a mapping).
using llama_nvfp4_radiance_reader = std::function<const void * (size_t offs, size_t size, void * buf)>;

// Reads `n` consecutive F32 values of the "<base>.scale" tensor into `out`. Returns false on failure.
using llama_nvfp4_radiance_scale_reader = std::function<bool (float * out, int64_t n)>;

// Packed bytes P of one [N, K] matrix, or 0 if the shape is not accepted by the radiance kernels.
size_t llama_nvfp4_radiance_packed_bytes(int64_t N, int64_t K);

struct llama_nvfp4_radiance_layout {
    int64_t N      = 0;     // rows of one packed matrix (ne[1])
    int64_t K      = 0;     // ne[0]
    int64_t E      = 0;     // ne[2]
    size_t  packed = 0;     // P, bytes of one packed expert matrix
    size_t  nb2    = 0;     // per-expert stride (== P)
};

// Pure arithmetic: layout for an NVFP4 tensor with ne = [ne0, ne1, ne2]. Returns false if the shape is unsupported.
bool llama_nvfp4_radiance_make_layout(int64_t ne0, int64_t ne1, int64_t ne2, llama_nvfp4_radiance_layout & out);

// Create-time hook (llama-model-loader create_tensor): flags/strides `t` when it qualifies. Returns true if flagged.
// `t` must be a fresh tensor (not yet allocated) with its name set.
bool llama_nvfp4_radiance_prepare(ggml_tensor * t, ggml_backend_buffer_type_t buft);

// True for a tensor flagged by llama_nvfp4_radiance_prepare: its bytes come from llama_nvfp4_radiance_load.
bool llama_nvfp4_radiance_claimed(const ggml_tensor * t);

// Stock (file) byte count of a flagged tensor: n_expert * rows * row_size(NVFP4, K).
size_t llama_nvfp4_radiance_stock_nbytes(const ggml_tensor * t);

// Load-time hook: reads the stock bytes expert by expert and repacks them into `t`'s device buffer, with per-expert
// scale2 from read_scale (n = n_expert floats). Once per physical tensor (loop slots alias; repeats are rejected).
bool llama_nvfp4_radiance_load(ggml_tensor * t,
                               const llama_nvfp4_radiance_reader & read_range,
                               const llama_nvfp4_radiance_scale_reader & read_scale);

// CPU-only self-test of the size/stride arithmetic for the Inkling expert shapes. Prints one line per check
// when verbose. Returns the number of failed checks (0 = pass). Touches no device.
int llama_nvfp4_radiance_selftest(bool verbose);
