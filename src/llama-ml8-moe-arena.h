// llama-ml8-moe-arena.h - "moe_v1" expert arenas for the fused ml8-4 MoE op (GGML_OP_ML8_MOE_FFN).
//
// At model load, for each resident ML8_4 routed-expert layer on a GPU device whose backend
// reports GGML_OP_ML8_MOE_FFN as supported, the per-expert gate/up/down weights are repacked
// with ml8_moe_v1_pack (ggml/src/ml8-moe-layout.h) into ONE new device buffer per layer. The
// buffer also holds the three I64 [n_expert] byte-offset tables. build_moe_ffn_ml8 then emits a
// single ggml_ml8_moe_ffn node instead of the unfused ml8_mul_mat_id chain.
//
// Gate: env LLAMA_ML8_MOE_FUSED=0 forces off; otherwise on iff the device supports the op.
#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>

struct llama_model;

struct llama_ml8_moe_v1 {
    struct ggml_tensor * arena     = nullptr; // I8 [bytes]: moe_v1 blobs, each 256-B aligned
    struct ggml_tensor * off_gate  = nullptr; // I64 [n_expert]: byte offset of each expert's gate blob
    struct ggml_tensor * off_up    = nullptr; // I64 [n_expert]
    struct ggml_tensor * off_down  = nullptr; // I64 [n_expert]
    int32_t              n_embd    = 0;
    int32_t              n_ff      = 0;
    int32_t              n_expert  = 0;
    // Rotation a/b dims come from rotation_meta; kind is kron (h_a present) or none. The h_a
    // tensors themselves are the layer's existing ffn_{gate,down}_exps_rotation_h_a sidecars.
    int32_t              rot_a_gu  = 0;
    int32_t              rot_b_gu  = 0;
    int32_t              rot_a_dn  = 0;
    int32_t              rot_b_dn  = 0;

    bool active() const { return arena != nullptr; }
};

// True when the fused op should be used on a buffer of type `buft`: env not "0" and the device
// of `buft` is a GPU that reports GGML_OP_ML8_MOE_FFN as supported.
bool llama_ml8_moe_fused_enabled(ggml_backend_buffer_type_t buft);

// Post-load pass (after load_all_data). Builds llama_ml8_moe_v1 for every eligible layer.
// Original expert tensors are NOT freed (they share the model's weight buffers).
void llama_model_build_ml8_moe_arenas(llama_model & model);
