#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    10
#define RPC_PROTO_MINOR_VERSION    0
// fork patch version 4: 109 + FP8_B128 phase 2's 2 new ops (FP8_QUANT_ROT, FP8_MUL_MAT) = 111
// fork patch version 5: 111 + WP_DSV41_SPARSE_ATTN's GGML_OP_SPARSE_ATTN_DSV4 = 112
// fork patch version 6: 112 + WP_WAIT_ZEROCOPY/GPU_FLAG's GGML_OP_WAIT_ADD = 113
// fork patch version 7: 113 + GGML_OP_DFLASH_CONV = 114
// fork patch version 8: 114 + GGML_OP_TP_ALLREDUCE = 115
// fork patch version 9: 115 - ADD1/DIAG_MASK_INF/DIAG_MASK_ZERO (removed upstream) + TOP_K_MASK = 113
// fork patch version 10: 113 + GGML_OP_ML8_MOE_FFN = 114
// fork patch version 11: 114 + GGML_OP_ML8_WIRE_PACK = 115
// fork patch version 12: GGML_OP_ML8_MOE_FFN may carry an expert mask in src[9] (ggml_ml8_moe_ffn_masked);
//                        an older peer would silently ignore it and compute all experts. Op count unchanged.
// fork patch version 13: 115 + GGML_OP_WP_FLAG_GATE (ring pager flag gate/signal, device-side) = 116
// fork patch version 14: 116 + GGML_OP_WP_ISSUE_PUBLISH (remote-issue publish to host ring, device epoch) = 117
// fork patch version 15: 117 + GGML_OP_HC_READ_DOWN + GGML_OP_HC_READ_MIX (qwen4exp HC fuse) = 119
// fork patch version 16: 119 + GGML_OP_GDN_MIX (fused qwen4exp GatedDeltaNet token mixer) = 120
// fork patch version 17: 120 + GGML_OP_MOE_ROUTE_POST + GGML_OP_MOE_TAIL (fused qwen4exp MoE routing and tail) = 122
// fork patch version 18: 122 + GGML_OP_QSA_POOL_QPREP/SCORE/SELECT_MASK/PROLOGUE/EPILOGUE (fused qwen4exp QSA) = 127
// fork patch version 19: 127 + GGML_OP_SLEEP + GGML_OP_SIGMOID_BACK (upstream ops, appended after all fork ops so fork op ids are unchanged) = 129
#define RPC_PROTO_PATCH_VERSION    19

#ifdef  __cplusplus
static_assert(GGML_OP_COUNT == 129, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
