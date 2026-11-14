// ml8_4_kv (TURBO4_FP8_BS256) CUDA flash attention vec kernel instantiation

#include "../fattn-vec.cuh"

DECL_FATTN_VEC_CASE(256, GGML_TYPE_TURBO4_FP8_BS256, GGML_TYPE_TURBO4_FP8_BS256);
