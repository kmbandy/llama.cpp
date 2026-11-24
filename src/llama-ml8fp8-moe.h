// Opt-in loader support for rdna4 radiance-packed ML8_FP8 expert tensors (gfx1201 only). Radiance-style MoE path
// modelled on llama-nvfp4-radiance.{h,cpp}; contracts M1-M4 of /home/kmbandy/scratch/inkling/ML8FP8_MOE_PLAN.txt.
//
// Enabled only when RDNA4_ML8FP8_MOE=1 is set in the environment, and only for tensors that are
//   - GGML_TYPE_ML8_FP8, 3-D (ne[3] = 1, ne[2] = n_expert), named *ffn_gate_up_exps* or *ffn_down_exps*,
//   - allocated in the default buffer of a CUDA/HIP device that reports ML8_FP8 MoE support (gfx1201),
//   - of a shape the radiance kernels accept (N % 16 == 0, K % 64 == 0 per expert matrix).
// Everything else, and every run with the env unset, takes the stock path unchanged.
//
// Layout (M1): per-expert blob of an [N, K] matrix = W (N*K e4m3 bytes, WMMA B-fragment order) at offset 0,
//   then S (fp32 block scales [K/32][N]) at off_s = al256(N*K); each region 256-aligned; packed = al256(off_s + 4*(K/32)*N).
//   ffn_gate_up_exps (ne = [K, N, E]) and ffn_down_exps (ne = [K, N, E]) are single matrices (no PAIR):
//       flag GGML_TENSOR_FLAG_ML8_FP8_MOE, nb[2] = P, nb[3] = E*P, nb[1] stays the stock row stride.
//   Expert e blob lives at data + e*nb[2]. There is no per-expert scale2 for ML8_FP8 (no .scale reader).
// The stock bytes are read per expert from the file, staged, and repacked on the device into the padded layout
// through the backend proc address "ggml_backend_cuda_ml8fp8_moe_repack".
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <functional>

// Reads `size` bytes at tensor-relative offset `offs` of the stock tensor into `buf` (or returns a pointer into a mapping).
using llama_ml8fp8_moe_reader = std::function<const void * (size_t offs, size_t size, void * buf)>;

// Packed bytes P of one [N, K] matrix, or 0 if the shape is not accepted by the radiance kernels.
size_t llama_ml8fp8_moe_packed_bytes(int64_t N, int64_t K);

struct llama_ml8fp8_moe_layout {
    int64_t N      = 0;     // rows of one packed matrix (ne[1])
    int64_t K      = 0;     // ne[0]
    int64_t E      = 0;     // ne[2]
    size_t  packed = 0;     // P, bytes of one packed expert matrix
    size_t  nb2    = 0;     // per-expert stride (== P)
};

// Pure arithmetic: layout for an ML8_FP8 tensor with ne = [ne0, ne1, ne2]. Returns false if the shape is unsupported.
bool llama_ml8fp8_moe_make_layout(int64_t ne0, int64_t ne1, int64_t ne2, llama_ml8fp8_moe_layout & out);

// Create-time hook (llama-model-loader create_tensor): flags/strides `t` when it qualifies. Returns true if flagged.
// `t` must be a fresh tensor (not yet allocated) with its name set.
bool llama_ml8fp8_moe_prepare(ggml_tensor * t, ggml_backend_buffer_type_t buft);

// True for a tensor flagged by llama_ml8fp8_moe_prepare: its bytes come from llama_ml8fp8_moe_load.
bool llama_ml8fp8_moe_claimed(const ggml_tensor * t);

// Stock (file) byte count of a flagged tensor: n_expert * rows * row_size(ML8_FP8, K).
size_t llama_ml8fp8_moe_stock_nbytes(const ggml_tensor * t);

// Load-time hook: reads the stock bytes expert by expert and repacks them into `t`'s device buffer.
// Once per physical tensor (loop slots alias; repeats are rejected).
bool llama_ml8fp8_moe_load(ggml_tensor * t, const llama_ml8fp8_moe_reader & read_range);

// CPU-only self-test of the size/stride arithmetic for the Inkling expert shapes. Prints one line per check
// when verbose. Returns the number of failed checks (0 = pass). Touches no device.
int llama_ml8fp8_moe_selftest(bool verbose);
