// checks that the CPU backend only claims FLASH_ATTN_EXT when the kernel has the K/V traits it needs
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>

static int n_failed = 0;

static void check(ggml_backend_dev_t dev, ggml_type k_type, ggml_type v_type, bool expected) {
    const int64_t DK = 256;
    const int64_t DV = 256;
    const int64_t KV = 256;

    ggml_init_params params = { /*.mem_size =*/ 16*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, 1, 1, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, k_type,        DK, KV, 1, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, v_type,        DV, KV, 1, 1);

    ggml_tensor * fa = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);

    const bool got = ggml_backend_dev_supports_op(dev, fa);
    const bool ok  = got == expected;
    if (!ok) {
        n_failed++;
    }
    printf("  %-4s K=%-20s V=%-12s supports_op=%d expected=%d %s\n", ok ? "ok" : "FAIL",
           ggml_type_name(k_type), ggml_type_name(v_type), got, expected, ok ? "" : "<-- mismatch");

    ggml_free(ctx);
}

int main() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (dev == nullptr) {
        printf("no CPU backend device\n");
        return 1;
    }

    printf("FLASH_ATTN_EXT supports_op on %s:\n", ggml_backend_dev_name(dev));

    check(dev, GGML_TYPE_F16,                  GGML_TYPE_F16, true);
    check(dev, GGML_TYPE_Q8_0,                 GGML_TYPE_F16, true);
    check(dev, GGML_TYPE_TURBO4_FP8_BS256,     GGML_TYPE_F16, false);
    check(dev, GGML_TYPE_F16,                  GGML_TYPE_TURBO4_FP8_BS256, true);

    if (n_failed > 0) {
        printf("%d check(s) failed\n", n_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
