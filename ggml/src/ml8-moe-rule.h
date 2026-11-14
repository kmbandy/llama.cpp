// ml8-moe-rule.h -- activation-path rule for GGML_OP_ML8_MOE_FFN, shared by the CPU reference
// (ggml-cpu/ops.cpp, via ml8-moe-ref.h) and the HIP op (ggml-cuda/ml8-moe/ml8-moe-op.cu).
// Header-only, plain C++, no ggml or HIP dependencies.
//
// act_mode (op_params[12]): 0 = auto (bf16 activations when S <= 10*n_as, else fp8 E4M3 with
// per-128 scales), 1 = force fp8, 2 = force bf16. S = T * top_k, n_as = number of experts.
#pragma once

#include <cstdint>

// Auto-mode activation precision. Rationale (from benchmarks): bf16 activations cost within 1-2%
// of fp8 throughput up to T=512 at n_as=512, and are ~10x more accurate than fp8 E4M3. So bf16
// is kept while the slot count S = T * top_k is at most 10 slots per expert (S <= 10*n_as), and
// fp8 takes over above that. Example: n_as=512, top_k=10 -> bf16 through T=512, fp8 from T=513.
static inline bool ml8_moe_use_bf16_act(int64_t S, int64_t n_as) {
    return S <= 10 * n_as;
}

// True when the bf16 activation path is used for this op.
static inline bool ml8_moe_pick_bf16_act(int act_mode, int64_t S, int64_t n_as) {
    if (act_mode == 2) {
        return true;
    }
    if (act_mode == 1) {
        return false;
    }
    return ml8_moe_use_bf16_act(S, n_as);
}
