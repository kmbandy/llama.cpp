// ml8_3_generic.cu — ML8_3 generic (non-specialized) route and GET_ROWS. STUBS.
//
// Both decline for now; a later agent implements them. The dispatcher
// (ggml_cuda_ml8_3_mul_mat in ml8_3_common.cu) aborts when every route declines, and the
// ML8_GET_ROWS dispatch (ml8.cu) aborts when ggml_cuda_ml8_3_get_rows declines.

#include "ml8_3.cuh"

bool ggml_cuda_ml8_3_generic(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_tensor * x) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst); GGML_UNUSED(x);
    return false;
}

bool ggml_cuda_ml8_3_get_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(dst);
    return false;
}
