#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0 (a half * when type == GGML_TYPE_F16)
    int64_t slot_stride; // between rollback slots (0 when K==1)
    ggml_type type = GGML_TYPE_F32; // recurrent cache storage type
    void * base = nullptr;  // LLAMA_GDN_REPLAY: group-1 row (base state, cache type) written from the replayed input state
    // LLAMA_GDN_REPLAY log puts (k, v, g, beta of the last log_L tokens) written by the kernel;
    // element (i, head, j, seq) of each sits at ptr + i + head*ne0 floats + j*log_nb2 + seq*log_nb3 bytes
    float * log_k = nullptr;
    float * log_v = nullptr;
    float * log_g = nullptr;
    float * log_b = nullptr;
    int64_t log_nb2 = 0;
    int64_t log_nb3 = 0;
    int     log_L   = 0;
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// LLAMA_GDN_REPLAY op that the autoregressive kernel runs with the replay (and fused writes) folded in
bool ggml_cuda_gdn_replay_foldable(const ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);
