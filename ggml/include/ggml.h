#pragma once

#ifdef GGML_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BUILD
#            define GGML_API __declspec(dllexport) extern
#        else
#            define GGML_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_API __attribute__ ((visibility ("default")))
#    endif
#else
#    define GGML_API extern
#endif

// TODO: support for clang
#ifdef __GNUC__
#    define GGML_DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define GGML_DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define GGML_DEPRECATED(func, hint) func
#endif

#ifndef __GNUC__
#    define GGML_ATTRIBUTE_FORMAT(...)
#elif defined(__MINGW32__) && !defined(__clang__)
#    define GGML_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#    define GGML_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define GGML_FILE_MAGIC         0x67676d6c // "ggml"
#define GGML_FILE_VERSION       2

#define GGML_QNT_VERSION        2    // bump this on quantization format changes
#define GGML_QNT_VERSION_FACTOR 1000 // do not change this

#define GGML_MAX_DIMS           4
#define GGML_MAX_PARAMS         2048
#define GGML_MAX_SRC            10
#define GGML_MAX_N_THREADS      512
#define GGML_MAX_OP_PARAMS      64

#ifndef GGML_MAX_NAME
#   define GGML_MAX_NAME        64
#endif

#define GGML_DEFAULT_N_THREADS  4
#define GGML_DEFAULT_GRAPH_SIZE 2048

#if UINTPTR_MAX == 0xFFFFFFFF
    #define GGML_MEM_ALIGN 4
#elif defined(__EMSCRIPTEN__)
// emscripten uses max_align_t == 8, so we need GGML_MEM_ALIGN == 8 for 64-bit wasm.
// (for 32-bit wasm, the first conditional is true and GGML_MEM_ALIGN stays 4.)
// ref: https://github.com/ggml-org/llama.cpp/pull/18628
    #define GGML_MEM_ALIGN 8
#else
    #define GGML_MEM_ALIGN 16
#endif

#define GGML_EXIT_SUCCESS 0
#define GGML_EXIT_ABORTED 1

// TODO: convert to enum https://github.com/ggml-org/llama.cpp/pull/16187#discussion_r2388538726
#define GGML_ROPE_TYPE_NORMAL 0
#define GGML_ROPE_TYPE_NEOX   2
#define GGML_ROPE_TYPE_MROPE  8
#define GGML_ROPE_TYPE_VISION 24
#define GGML_ROPE_TYPE_IMROPE 40 // binary: 101000

#define GGML_MROPE_SECTIONS   4

#define GGML_UNUSED(x) (void)(x)
#ifdef __CUDACC__
template<typename... Args>
__host__ __device__ constexpr inline void ggml_unused_vars_impl(Args&&...) noexcept {}
#define GGML_UNUSED_VARS(...) ggml_unused_vars_impl(__VA_ARGS__)
#else
#define GGML_UNUSED_VARS(...) do { (void)sizeof((__VA_ARGS__, 0)); } while(0)
#endif // __CUDACC__

#define GGML_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

#ifndef NDEBUG
#   define GGML_UNREACHABLE() do { fprintf(stderr, "statement should be unreachable\n"); abort(); } while(0)
#elif defined(__GNUC__)
#   define GGML_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#   define GGML_UNREACHABLE() __assume(0)
#else
#   define GGML_UNREACHABLE() ((void) 0)
#endif

#ifdef __cplusplus
#   define GGML_NORETURN [[noreturn]]
#elif defined(_MSC_VER)
#   define GGML_NORETURN __declspec(noreturn)
#else
#   define GGML_NORETURN _Noreturn
#endif

#define GGML_ABORT(...) ggml_abort(__FILE__, __LINE__, __VA_ARGS__)
#define GGML_ASSERT(x) if (!(x)) GGML_ABORT("GGML_ASSERT(%s) failed", #x)

// used to copy the number of elements and stride in bytes of tensors into local variables.
// main purpose is to reduce code duplication and improve readability.
//
// example:
//
//    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
//    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb);
//
#define GGML_TENSOR_LOCALS_1(type, prefix, pointer, array) \
    const type prefix##0 = (pointer) ? (pointer)->array[0] : 0; \
    GGML_UNUSED(prefix##0);
#define GGML_TENSOR_LOCALS_2(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_1    (type, prefix, pointer, array) \
    const type prefix##1 = (pointer) ? (pointer)->array[1] : 0; \
    GGML_UNUSED(prefix##1);
#define GGML_TENSOR_LOCALS_3(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_2    (type, prefix, pointer, array) \
    const type prefix##2 = (pointer) ? (pointer)->array[2] : 0; \
    GGML_UNUSED(prefix##2);
#define GGML_TENSOR_LOCALS(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_3  (type, prefix, pointer, array) \
    const type prefix##3 = (pointer) ? (pointer)->array[3] : 0; \
    GGML_UNUSED(prefix##3);

#define GGML_TENSOR_UNARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_BINARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_TERNARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne2, src2, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb2, src2, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_BINARY_OP_LOCALS01 \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

#ifdef  __cplusplus
extern "C" {
#endif

    // Function type used in fatal error callbacks
    typedef void (*ggml_abort_callback_t)(const char * error_message);

    // Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
    // Returns the old callback for chaining
    GGML_API ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t callback);

    GGML_NORETURN GGML_ATTRIBUTE_FORMAT(3, 4)
    GGML_API void ggml_abort(const char * file, int line, const char * fmt, ...);

    enum ggml_status {
        GGML_STATUS_ALLOC_FAILED = -2,
        GGML_STATUS_FAILED = -1,
        GGML_STATUS_SUCCESS = 0,
        GGML_STATUS_ABORTED = 1,
    };

    // get ggml_status name string
    GGML_API const char * ggml_status_to_string(enum ggml_status status);

    // ieee 754-2008 half-precision float16
    // todo: make this not an integral type
    typedef uint16_t ggml_fp16_t;
    GGML_API float       ggml_fp16_to_fp32(ggml_fp16_t);
    GGML_API ggml_fp16_t ggml_fp32_to_fp16(float);
    GGML_API void        ggml_fp16_to_fp32_row(const ggml_fp16_t *, float *, int64_t);
    GGML_API void        ggml_fp32_to_fp16_row(const float *, ggml_fp16_t *, int64_t);

    // google brain half-precision bfloat16
    typedef struct { uint16_t bits; } ggml_bf16_t;
    GGML_API ggml_bf16_t ggml_fp32_to_bf16(float);
    GGML_API float       ggml_bf16_to_fp32(ggml_bf16_t);  // consider just doing << 16
    GGML_API void        ggml_bf16_to_fp32_row(const ggml_bf16_t *, float *, int64_t);
    GGML_API void        ggml_fp32_to_bf16_row_ref(const float *, ggml_bf16_t *, int64_t);
    GGML_API void        ggml_fp32_to_bf16_row(const float *, ggml_bf16_t *, int64_t);

    typedef struct { uint8_t bits; } ggml_fp8_e4m3_t;

    struct ggml_object;
    struct ggml_context;
    struct ggml_cgraph;

    // note: always add types at the end of the enum to keep backward compatibility
    enum ggml_type {
        GGML_TYPE_F32     = 0,
        GGML_TYPE_F16     = 1,
        GGML_TYPE_Q4_0    = 2,
        GGML_TYPE_Q4_1    = 3,
        // GGML_TYPE_Q4_2 = 4, support has been removed
        // GGML_TYPE_Q4_3 = 5, support has been removed
        GGML_TYPE_Q5_0    = 6,
        GGML_TYPE_Q5_1    = 7,
        GGML_TYPE_Q8_0    = 8,
        GGML_TYPE_Q8_1    = 9,
        GGML_TYPE_Q2_K    = 10,
        GGML_TYPE_Q3_K    = 11,
        GGML_TYPE_Q4_K    = 12,
        GGML_TYPE_Q5_K    = 13,
        GGML_TYPE_Q6_K    = 14,
        GGML_TYPE_Q8_K    = 15,
        GGML_TYPE_IQ2_XXS = 16,
        GGML_TYPE_IQ2_XS  = 17,
        GGML_TYPE_IQ3_XXS = 18,
        GGML_TYPE_IQ1_S   = 19,
        GGML_TYPE_IQ4_NL  = 20,
        GGML_TYPE_IQ3_S   = 21,
        GGML_TYPE_IQ2_S   = 22,
        GGML_TYPE_IQ4_XS  = 23,
        GGML_TYPE_I8      = 24,
        GGML_TYPE_I16     = 25,
        GGML_TYPE_I32     = 26,
        GGML_TYPE_I64     = 27,
        GGML_TYPE_F64     = 28,
        GGML_TYPE_IQ1_M   = 29,
        GGML_TYPE_BF16    = 30,
        // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
        // GGML_TYPE_Q4_0_4_8 = 32,
        // GGML_TYPE_Q4_0_8_8 = 33,
        GGML_TYPE_TQ1_0   = 34,
        GGML_TYPE_TQ2_0   = 35,
        // GGML_TYPE_IQ4_NL_4_4 = 36,
        // GGML_TYPE_IQ4_NL_4_8 = 37,
        // GGML_TYPE_IQ4_NL_8_8 = 38,
        GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
        GGML_TYPE_Q1_0    = 41,
        GGML_TYPE_TURBO3_0 = 42, // TurboQuant 3-bit KV cache: 2-bit PolarQuant + 1-bit QJL
        GGML_TYPE_TURBO4_0 = 43, // TurboQuant 4-bit KV cache: 3-bit PolarQuant + 1-bit QJL
        GGML_TYPE_TURBO2_0 = 44, // TurboQuant 2-bit KV cache: 2-bit PolarQuant (no QJL)
        GGML_TYPE_TQ3_1S  = 45, // TurboQuant 3-bit weight: WHT-rotated 8-level Lloyd-Max, block_size=32
        GGML_TYPE_TQ4_1S  = 46, // TurboQuant 4-bit weight: WHT-rotated 16-level Lloyd-Max, block_size=32
        GGML_TYPE_TURBO4_FP8_BS256 = 47, // MAD-214: turbo-FP8 KV cache, 4-bit centroid idx + sign + fp16 scale, BS=256, decoded via E4M3 LUT (per-(kv,layer) runtime LUT)
        GGML_TYPE_ML8_4   = 48, // MAD-223 Phase G: ml8-4 weight quant, 4-bit centroid idx + fp32 scale per 64-element block, centroid LUT in per-K-group sidecar tensor
        GGML_TYPE_F8_E4M3 = 49, // MAD-223 Phase G: fp8 e4m3 1-byte storage, used as sidecar dtype for ml8 centroids
        GGML_TYPE_ML8_4_SOA = 50, // MAD-223 Phase G.7 / MAD-244: ml8-4 with stored-as-repacked SOA layout (b_packed bytes followed by b_scale fp32 per expert row). Same numerics as ML8_4; eliminates the runtime MoE repack cache.
        GGML_TYPE_ML8_FP8 = 51,  // MAD Task 9: ml8 fp8 weight quant, 32-element blocks, fp16 per-block scale + 32 e4m3 bytes (34 bytes/block). On-disk id=51; matches gguf-py GGML_QUANT_SIZES[ML8_FP8]=(32,34).
        GGML_TYPE_TURBO4_64 = 52, // MAD-301C Lever B: native head_dim-64 turbo4 KV cache, 64-element block (34 bytes), no 64->128 pad. Runtime KV-cache-only type (never serialized to GGUF).
        GGML_TYPE_TURBO4_64_OL = 53, // turbo4_64 with 4 fixed-position "massive activation" channels {53,49,52,20} extracted verbatim at f16 and excluded from the group-norm/centroid quantization of the remaining 60 elements (40 bytes/block). Runtime KV-cache-only type (never serialized to GGUF).
        GGML_TYPE_TURBO4_64_OL8 = 54, // turbo4_64_ol variant with 8 fixed outlier channels {53,49,52,20,21,54,14,15} (46 bytes/block). Runtime KV-cache-only type (never serialized to GGUF).
        GGML_TYPE_TURBO4_64_OL12 = 55, // turbo4_64_ol variant with 12 fixed outlier channels {53,49,52,20,21,54,14,15,51,26,24,23} (52 bytes/block). Runtime KV-cache-only type (never serialized to GGUF).
        // NOTE(fork): upstream numbers Q2_0 as 42, which this fork already uses for TURBO3_0.
        // GGUF type ids are on-disk values, so our 42..55 stay pinned and upstream's
        // Q2_0 is appended here instead. Consequence: an upstream-produced Q2_0 GGUF
        // will not load as-is on this fork (it would be read as TURBO3_0); reconvert.
        GGML_TYPE_Q2_0    = 56,
        GGML_TYPE_FP8_B128 = 57, // FP8_B128 phase 2: e4m3 weight quant, 128-element blocks, fp16 per-block scale + 128 e4m3 bytes (130 bytes/block). Converter enforces a 128x128-tile-shared scale invariant (not checked by the type itself). See scripts/calibration/convert_fp8_rotated.py --format fp8_b128.
        GGML_TYPE_R4D_FP8_KV = 58, // libr4d paged fp8 KV cache: K|V interleaved per slot, raw OCP e4m3fn bytes (no scale, descale=1.0). Block covers one head's 256-elt K row but type_size is the full 512-byte K|V slot, so k_cache alone (sized by llama-kv-cache-paged.cpp's row math) holds both K and V; v_cache of the same type is allocated but unused. Runtime KV-cache-only type (never serialized to GGUF); fill goes through mt_r4d_scatter_kv (ggml-cuda/mt_pagedattn_r4d_scatter.cu).
        GGML_TYPE_ML8_3   = 59, // ml8-3 weight quant: 3-bit centroid idx (2-bit lo plane + 1-bit hi plane) + fp32 scale per 64-element block, 8-entry F8_E4M3 centroid LUT in per-K-group sidecar tensor (3.5 bpv)
        GGML_TYPE_COUNT   = 60,
    };

    // [TAG_GGML_PREC]
    // this enum is used to declare the allowed numerical precision/data-types types that can be used during the compute of an op
    // the declared types can be:
    //  - result accumulation type
    //  - source tensor data representation type
    //  - etc.
    // the precision parameters are stored as ggml_tensor.op_params to the respective ops
    enum ggml_prec {
        GGML_PREC_UNDEFINED = 0,
        GGML_PREC_F32       = 10,
        GGML_PREC_BF16      = 15,
        GGML_PREC_F16       = 20,
        GGML_PREC_Q8        = 30,
        GGML_PREC_Q4        = 40,
    };

    // op hint
    enum ggml_op_hint {
        GGML_HINT_NONE             = 0,
        GGML_HINT_SRC0_IS_HADAMARD = 1,
        GGML_HINT_MUL_MAT_PIN      = 2,
    };

    // model file types
    // [DEPRECATED] will be removed in v2 [TAG_GGML_VERSION_MAJOR_UPDATE]
    enum ggml_ftype {
        GGML_FTYPE_UNKNOWN        = -1,
        GGML_FTYPE_ALL_F32        = 0,
        GGML_FTYPE_MOSTLY_F16     = 1,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_0    = 2,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_1    = 3,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4, // tok_embeddings.weight and output.weight are F16
        GGML_FTYPE_MOSTLY_Q8_0    = 7,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_0    = 8,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_1    = 9,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q2_K    = 10, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q3_K    = 11, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_K    = 12, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_K    = 13, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q6_K    = 14, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_XXS = 15, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_XS  = 16, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ3_XXS = 17, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ1_S   = 18, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ4_NL  = 19, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ3_S   = 20, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_S   = 21, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ4_XS  = 22, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ1_M   = 23, // except 1d tensors
        GGML_FTYPE_MOSTLY_BF16    = 24, // except 1d tensors
        GGML_FTYPE_MOSTLY_MXFP4   = 25, // except 1d tensors
        GGML_FTYPE_MOSTLY_NVFP4   = 26, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q1_0    = 27, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q2_0    = 28, // except 1d tensors
        GGML_FTYPE_MOSTLY_F8_E4M3 = 29, // except 1d tensors
    };

    // available tensor operations:
    // note: add new entries at the end of the enum. reorder (if needed) upon major version bumps [TAG_GGML_VERSION_MAJOR_UPDATE]
    enum ggml_op {
        GGML_OP_NONE = 0,

        GGML_OP_DUP,
        GGML_OP_ADD,
        GGML_OP_ADD_ID,
        GGML_OP_ACC,
        GGML_OP_SUB,
        GGML_OP_MUL,
        GGML_OP_DIV,
        GGML_OP_SQR,
        GGML_OP_SQRT,
        GGML_OP_LOG,
        GGML_OP_SIN,
        GGML_OP_COS,
        GGML_OP_SUM,
        GGML_OP_SUM_ROWS,
        GGML_OP_CUMSUM,
        GGML_OP_MEAN,
        GGML_OP_ARGMAX,
        GGML_OP_COUNT_EQUAL,
        GGML_OP_REPEAT,
        GGML_OP_REPEAT_BACK,
        GGML_OP_CONCAT,
        GGML_OP_SILU_BACK,
        GGML_OP_NORM, // normalize
        GGML_OP_RMS_NORM,
        GGML_OP_RMS_NORM_BACK,
        GGML_OP_GROUP_NORM,
        GGML_OP_L2_NORM,

        GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT_ID,
        GGML_OP_OUT_PROD,

        GGML_OP_SCALE,
        GGML_OP_SET,
        GGML_OP_CPY,
        GGML_OP_CONT,
        GGML_OP_RESHAPE,
        GGML_OP_VIEW,
        GGML_OP_PERMUTE,
        GGML_OP_TRANSPOSE,
        GGML_OP_GET_ROWS,
        GGML_OP_GET_ROWS_BACK,
        GGML_OP_SET_ROWS,
        GGML_OP_DIAG,
        GGML_OP_SOFT_MAX,
        GGML_OP_SOFT_MAX_BACK,
        GGML_OP_ROPE,
        GGML_OP_ROPE_BACK,
        GGML_OP_CLAMP,
        GGML_OP_CONV_TRANSPOSE_1D,
        GGML_OP_IM2COL,
        GGML_OP_IM2COL_BACK,
        GGML_OP_IM2COL_3D,
        GGML_OP_COL2IM_1D,
        GGML_OP_CONV_2D,
        GGML_OP_CONV_3D,
        GGML_OP_CONV_2D_DW,
        GGML_OP_CONV_TRANSPOSE_2D,
        GGML_OP_POOL_1D,
        GGML_OP_POOL_2D,
        GGML_OP_POOL_2D_BACK,
        GGML_OP_UPSCALE,
        GGML_OP_PAD,
        GGML_OP_PAD_REFLECT_1D,
        GGML_OP_ROLL,
        GGML_OP_ARANGE,
        GGML_OP_TIMESTEP_EMBEDDING,
        GGML_OP_ARGSORT,
        GGML_OP_TOP_K,
        GGML_OP_LEAKY_RELU,
        GGML_OP_TRI,
        GGML_OP_FILL,

        GGML_OP_FLASH_ATTN_EXT,
        GGML_OP_FLASH_ATTN_BACK,
        GGML_OP_PAGED_ATTN_MT,    // mt:: paged attention (block-table indirected K/V)
        GGML_OP_PAGED_KV_UPDATE_MT, // mt:: paged K/V scatter (writes K_cur/V_cur into block-indexed cache)
        GGML_OP_SPARSE_ATTN_DSV4, // AITER native sparse DSv4 attention (window + indexer top-k gather), HIP-only
        GGML_OP_SSM_CONV,
        GGML_OP_SSM_SCAN,
        GGML_OP_WIN_PART,
        GGML_OP_WIN_UNPART,
        GGML_OP_GET_REL_POS,
        GGML_OP_ADD_REL_POS,
        GGML_OP_RWKV_WKV6,
        GGML_OP_GATED_LINEAR_ATTN,
        GGML_OP_RWKV_WKV7,
        GGML_OP_SOLVE_TRI,
        GGML_OP_GATED_DELTA_NET,
        GGML_OP_GDN_MIX,
        GGML_OP_MOE_ROUTE_POST,
        GGML_OP_MOE_TAIL,
        GGML_OP_QSA_POOL_QPREP,
        GGML_OP_QSA_SCORE,
        GGML_OP_QSA_SELECT_MASK,
        GGML_OP_QSA_PROLOGUE,
        GGML_OP_QSA_EPILOGUE,
        GGML_OP_TURBO_WHT,
        GGML_OP_LIGHTNING_INDEXER,
        GGML_OP_DSV4_HC_COMB,
        GGML_OP_DSV4_HC_PRE,
        GGML_OP_DSV4_HC_POST,
        GGML_OP_TOP_K_MASK,

        GGML_OP_UNARY,

        GGML_OP_MAP_CUSTOM1,
        GGML_OP_MAP_CUSTOM2,
        GGML_OP_MAP_CUSTOM3,

        GGML_OP_CUSTOM,

        GGML_OP_CROSS_ENTROPY_LOSS,
        GGML_OP_CROSS_ENTROPY_LOSS_BACK,
        GGML_OP_OPT_STEP_ADAMW,
        GGML_OP_OPT_STEP_SGD,

        GGML_OP_GLU,

        // MAD-223 G.4.b — ml8-4 quantized matmul with separate fp8 centroid LUT.
        //   src[0] = w (GGML_TYPE_ML8_4, [K, N])
        //   src[1] = centroids (GGML_TYPE_F8_E4M3, [16, K/QK_ML8])
        //   src[2] = x EITHER (GGML_TYPE_F32, [K, M])   legacy, raw activations
        //             OR      (GGML_TYPE_I8,  [K+4, M]) MAD-3xx pre-quantized
        //             per-row activation -- the packed output of
        //             ggml_fp8_quant_rot(..., G=0) (see ggml-ml8.h and the
        //             GGML_OP_FP8_QUANT_ROT doc comment below for the exact
        //             byte layout). Default path: the GEMM skips its
        //             internal quantize pass and consumes a_fp8/a_scale
        //             straight from this tensor.
        //   dst    = y (GGML_TYPE_F32, [N, M])
        //   op_params[0] = lut_group_off (int32, default 0): first centroid
        //     K-group to use; the meta backend sets this per device for a
        //     K-split weight whose LUT is mirrored in full. centroids ne[1]
        //     must be >= lut_group_off + K/QK_ML8.
        // CPU backend dequantizes block-by-block (dequantizing the I8 x
        // first, when pre-quantized); HIP backend (G.4.f) dispatches to
        // mt_ml8_gemm / the RDNA4_TRFEED GEMM on the native fp8 WMMA path.
        GGML_OP_ML8_MUL_MAT,
        // ml8-4 Kronecker rotation (MAD-223 Phase G.4.g). Applies the
        // Hadamard rotation Q = H_a ⊗ H_b to the leading dim of an
        // activation. H_b is the Sylvester Hadamard of size b_dim,
        // built deterministically — only H_a needs to be supplied.
        //   op_params[0] = a_dim (int32)
        //   op_params[1] = b_dim (int32, power of 2)
        //   src[0]  = x (GGML_TYPE_F32, [d=a*b, n_tokens])
        //   src[1]  = h_a (GGML_TYPE_F32, [a, a])
        //   dst     = y (GGML_TYPE_F32, [d, n_tokens])
        GGML_OP_ML8_APPLY_ROTATION,
        // MAD-223 G.7 — ml8-4 quantized MoE matmul, sibling of ML8_MUL_MAT
        // but with per-expert weights/centroids and a token→expert routing
        // tensor. Mirrors GGML_OP_MUL_MAT_ID's shape contract.
        //   src[0] = w (GGML_TYPE_ML8_4, [K, N, n_experts])
        //   src[1] = centroids (GGML_TYPE_F8_E4M3, [16, K/QK_ML8, n_experts])
        //   src[2] = x (GGML_TYPE_F32, [K, n_expert_used, n_tokens])
        //   src[3] = ids (GGML_TYPE_I32, [n_expert_used, n_tokens])
        //   dst    = y (GGML_TYPE_F32, [N, n_expert_used, n_tokens])
        // HIP backend dispatches to mt_ml8_moe_gemm; CPU fallback dequantizes
        // each routed expert block-by-block.
        GGML_OP_ML8_MUL_MAT_ID,
        // ml8-4 fused MoE FFN (CPU reference first; GPU kernels later). Per token:
        // rotate + e4m3-quantize x, gate/up expert GEMV, swiglu (clamped), rotate +
        // quantize h, down GEMV, then route-weighted sum over slots. Expert weights
        // live in one arena tensor, layout "moe_v1" (see ggml/src/ml8-moe-layout.h).
        // Each expert's blob starts at arena->data + off_*[e]; blobs are 256-B aligned and
        // every blob must lie inside the arena. Offsets, not addresses, so the tensor
        // contents are backend-agnostic. Constructor: ggml_ml8_moe_ffn (ggml-ml8.h).
        //   src[0] = x        (F32 or BF16, [n_embd, T])
        //   src[1] = ids      (I32, [top_k, T])
        //   src[2] = route_w  (F32, [top_k, T])
        //   src[3] = arena    (any contiguous tensor; only ->data and ggml_nbytes are used)
        //   src[4] = off_gate (I64, [n_as]) - byte offset of each expert's gate blob in arena
        //   src[5] = off_up   (I64, [n_as]) - byte offset of each expert's up blob in arena
        //   src[6] = off_down (I64, [n_as]) - byte offset of each expert's down blob in arena
        //   src[7] = h_a_gu   (F32, [a,a]) or NULL (no rotation)
        //   src[8] = h_a_dn   (F32, [a,a]) or NULL (no rotation)
        //   op_params i32: [0]=layout version (1), [1]=n_embd, [2]=n_ff, [3]=n_as,
        //                  [4]=top_k, [5]=rot_a_gu, [6]=rot_b_gu, [7]=rot_a_dn, [8]=rot_b_dn,
        //                  [10]=rot_kind_gu, [11]=rot_kind_dn
        //                  (rot kind: 0 none, 1 kron Q=H_a(x)H_b, 2 block-hadamard Q=I_a(x)H_b)
        //                  [12]=act_mode (0 auto: bf16 activations when S <= 10*n_as, else fp8
        //                  E4M3 with per-128 scales; 1 force fp8; 2 force bf16; S = T*top_k).
        //                  Rule and shared helpers: ggml/src/ml8-moe-rule.h.
        //   op_params f32: [9]=swiglu_clamp (> 0 enables clamp)
        //   dst = y (BF16, [n_embd, T])
        GGML_OP_ML8_MOE_FFN,
        // ml8-4 native row gather (token-embedding lookup for an ml8-4
        // token_embd). Unlike GGML_OP_GET_ROWS, the row data is ML8_4 and is
        // dequantized via the per-K-group centroid LUT sidecar — kept native
        // 4-bit (no inline bf16 dequant of the whole table).
        //   src[0] = w (GGML_TYPE_ML8_4, [K, N])  — embedding rows (N = vocab)
        //   src[1] = centroids (GGML_TYPE_F8_E4M3, [16, K/QK_ML8])
        //   src[2] = ids (GGML_TYPE_I32, [n_rows, ...])
        //   dst    = y (GGML_TYPE_F32, [K, n_rows, ...])
        GGML_OP_ML8_GET_ROWS,

        // FP8_B128 phase 2 — fused activation rotate + block-G fp8 quantize.
        // Computed ONCE per input tensor and shared by all GEMMs of the input
        // group (rotation is per input-group, not per weight).
        //   src[0] = x   (GGML_TYPE_F32, [K, n1, n2, n3]; rows contiguous, nb[1]==K*4)
        //   src[1] = h_a (GGML_TYPE_F32, [a_dim, a_dim]) or NULL
        //   op_params[0] = a_dim (int32)
        //   op_params[1] = b_dim (int32)
        //   op_params[2] = kind  (int32: 0 = no rotation, 1 = kronecker
        //                  (h_a required, K == a_dim*b_dim), 2 = block_hadamard
        //                  (h_a NULL, K % b_dim == 0))
        //   op_params[3] = G (int32: activation scale-group width: 32 or 128
        //                  (grouped), or 0 = PER-ROW (one scale per row, the
        //                  RDNA4 gfx1201 GEMM kernel's contract). G must be
        //                  passed explicitly now -- 0 no longer aliases 128;
        //                  every existing 32/128 caller/test is unaffected
        //                  since they already pass that value explicitly.)
        //
        //   Grouped (G == 32 or 128):
        //     dst = y (GGML_TYPE_I8, [K + 4*K/G, n1, n2, n3]). Row m layout
        //     (bytes), each row CONTIGUOUS at row stride K + 4*K/G:
        //       [0, K)         = e4m3 of rotated x[m], quantized per G-wide K group
        //       [K, K+4*K/G)   = K/G fp32 scales (4-byte aligned; K%G==0),
        //                        scale g = absmax(group g)/448, eps-clamped (>=1e-12)
        //     Constraint: K % G == 0.
        //
        //   Per-row (G == 0):
        //     dst = y (GGML_TYPE_I8, [K + 4, n1, n2, n3]) sized to match
        //     (K+4)*M_total bytes (M_total = n1*n2*n3), but the BYTE LAYOUT is
        //     NOT the row-contiguous [K bytes][scale] pattern above -- it
        //     matches the frozen gfx1201 GEMM kernel's fixed contract (A fp8
        //     [M,K] contiguous with row stride exactly K, a_scale fp32 [M]):
        //       all A rows first: e4m3 A[m][k] at byte m*K + k, for flattened
        //         row index m over M_total = n1*n2*n3, k in [0, K)
        //       then all scales: fp32 a_scale[m] at byte M_total*K + 4*m
        //     scale m = absmax(row m)/448, eps-clamped (>=1e-12) -- same
        //     e4m3 codec/eps as the grouped modes, just one scale per whole
        //     row instead of per G-wide group. No K%G constraint (any K).
        //   Rotation math (kinds 1/2) is unchanged by G and is bit-identical
        //   to GGML_OP_ML8_APPLY_ROTATION (FWHT with 1/sqrt(b) normalize;
        //   kronecker H_a^T left multiply); the packing described above is
        //   applied to the rotated row.
        GGML_OP_FP8_QUANT_ROT,
        // FP8_B128 phase 2 — block-fp8 weight x packed-fp8 activation matmul.
        //   src[0] = w (GGML_TYPE_FP8_B128 [K, N], G=128, 130-byte blocks, or
        //            GGML_TYPE_ML8_FP8 [K, N], G=32, 34-byte blocks)
        //   src[1] = a (GGML_TYPE_I8, [K + 4*K/G, n1, n2, n3] grouped, or
        //            [K + 4, n1, n2, n3] per-row) — produced by
        //            GGML_OP_FP8_QUANT_ROT with the SAME G as src[0]'s type
        //            implies, OR with G == 0 (per-row; a's row width is then
        //            K + 4 regardless of src[0]'s implied G, and the weight
        //            side still dequantizes per its own native block size)
        //   dst    = y (GGML_TYPE_F32, [N, n1, n2, n3])
        //   out[m,n] = sum_g ( a_scale[m,g] * w_scale[n/G,g] *
        //              sum_{k in g} a_q[m,k] * w_q[n,k] ), g = G-wide K
        //   groups, fp32 accumulate.
        //   supports_op on CUDA: only when w is 2D, K%128==0, N%16==0, device
        //   is RDNA4 (gfx1201) with GGML_HIP_AITER; else CPU handles it
        //   (correctness fallback) — for now CPU always handles it.
        GGML_OP_FP8_MUL_MAT,

        // Fused Sinkhorn normalization for the DeepSeek-V4 hyper-connection
        // mixer. Replaces ~139 tiny ggml nodes per call (39 sum_rows + 40 add
        // + 39 div + 20 cont) with one dispatch. src[0] is a contiguous
        // [n, n, n_tokens] f32 tensor, n in {2,4,8}.
        //   op_params[0] = eps   (float)
        //   op_params[1] = iters (int32, >= 1)
        GGML_OP_SINKHORN_NORM,

        // dst = src[0] + <host-published F32 partial> (expert-dispatch wait
        // consume). The partial lives in a persistent pinned slot referenced by
        // pointer from op_params, NOT by a src tensor, so no H2D copy exists.
        // See ggml_wait_add().
        GGML_OP_WAIT_ADD,

        // DFlash2 block-causal dynamic depthwise conv, see ggml_dflash_conv()
        GGML_OP_DFLASH_CONV,

        // Tensor-parallel 2-rank allreduce (sum of the two processes' partials),
        // see ggml_tp_allreduce(). CUDA/HIP only.
        GGML_OP_TP_ALLREDUCE,

        // ml8_4 wire pack of an f32 activation matrix, on the GPU, see ggml_ml8_wire_pack(). CUDA/HIP only.
        GGML_OP_ML8_WIRE_PACK,

        // Device-side flag gate / signal for the ring pager (HIP only), see ggml_wp_flag_gate() and
        // ggml_wp_flag_signal(). mode GATE: read the expected generation from *gen_done at run time, spin until
        // *flag >= expect, then pass src through. mode SIGNAL: atomically add 1 to a host-visible consumed counter
        // and, if present, to a host-visible gen_done counter. Appended last so existing op ids are unchanged.
        GGML_OP_WP_FLAG_GATE,

        // Remote-issue publish (HIP only), see ggml_wp_issue_publish(). Appended after WP_FLAG_GATE.
        GGML_OP_WP_ISSUE_PUBLISH,

        // Hyper-connection read, qwen4exp (WP_QWEN4EXP_HC_FUSE), see ggml_hc_read_down() / ggml_hc_read_mix().
        // CPU reference only until the CUDA/HIP kernels land; both appended after WP_ISSUE_PUBLISH.
        GGML_OP_HC_READ_DOWN,
        GGML_OP_HC_READ_MIX,

        GGML_OP_SLEEP,

        GGML_OP_SIGMOID_BACK,

        GGML_OP_COUNT,
    };

    enum ggml_unary_op {
        GGML_UNARY_OP_ABS,
        GGML_UNARY_OP_SGN,
        GGML_UNARY_OP_NEG,
        GGML_UNARY_OP_STEP,
        GGML_UNARY_OP_TANH,
        GGML_UNARY_OP_ELU,
        GGML_UNARY_OP_RELU,
        GGML_UNARY_OP_SIGMOID,
        GGML_UNARY_OP_GELU,
        GGML_UNARY_OP_GELU_QUICK,
        GGML_UNARY_OP_SILU,
        GGML_UNARY_OP_HARDSWISH,
        GGML_UNARY_OP_HARDSIGMOID,
        GGML_UNARY_OP_EXP,
        GGML_UNARY_OP_EXPM1,
        GGML_UNARY_OP_SOFTPLUS,
        GGML_UNARY_OP_GELU_ERF,
        GGML_UNARY_OP_XIELU,
        GGML_UNARY_OP_FLOOR,
        GGML_UNARY_OP_CEIL,
        GGML_UNARY_OP_ROUND,
        GGML_UNARY_OP_TRUNC,

        GGML_UNARY_OP_COUNT,
    };

    enum ggml_glu_op {
        GGML_GLU_OP_REGLU,
        GGML_GLU_OP_GEGLU,
        GGML_GLU_OP_SWIGLU,
        GGML_GLU_OP_SWIGLU_OAI,
        GGML_GLU_OP_GEGLU_ERF,
        GGML_GLU_OP_GEGLU_QUICK,
        GGML_GLU_OP_SWIGLU_CLAMP,

        GGML_GLU_OP_COUNT,
    };

    enum ggml_object_type {
        GGML_OBJECT_TYPE_TENSOR,
        GGML_OBJECT_TYPE_GRAPH,
        GGML_OBJECT_TYPE_WORK_BUFFER
    };

    enum ggml_log_level {
        GGML_LOG_LEVEL_NONE  = 0,
        GGML_LOG_LEVEL_DEBUG = 1,
        GGML_LOG_LEVEL_INFO  = 2,
        GGML_LOG_LEVEL_WARN  = 3,
        GGML_LOG_LEVEL_ERROR = 4,
        GGML_LOG_LEVEL_CONT  = 5, // continue previous log
    };

    // this tensor...
    enum ggml_tensor_flag {
        GGML_TENSOR_FLAG_INPUT   =  1, // ...is an input for the GGML compute graph
        GGML_TENSOR_FLAG_OUTPUT  =  2, // ...is an output for the GGML compute graph
        GGML_TENSOR_FLAG_PARAM   =  4, // ...contains trainable parameters
        GGML_TENSOR_FLAG_LOSS    =  8, // ...defines loss for numerical optimization (multiple loss tensors add up)
        GGML_TENSOR_FLAG_COMPUTE = 16, // ...must be computed
        GGML_TENSOR_FLAG_ML8_PACKED = 32, // ...GGML_TYPE_ML8_4 bytes already in the device GEMM layout (packed nibbles, then fp32 scales)
        // ...GGML_TYPE_MXFP4 bytes are the rdna4 radiance packed layout (gemm_mxfp4_radiance.h), not block_mxfp4.
        //    Type stays GGML_TYPE_MXFP4. Each [N rows, K] matrix is packed as ggml_row_size(MXFP4,K)*N + N bytes
        //    (the +N is the Wref tail), starting at the matrix base, so whoever allocates must reserve the N extra
        //    bytes. For 3D (MUL_MAT_ID) weights, expert e's matrix starts at data + e*nb[2], and nb[2] must be >= the
        //    packed size. Only meaningful to ggml-cuda on gfx1201; other backends must not see this flag.
        GGML_TENSOR_FLAG_MXFP4_RADIANCE = 64,
        // ...with MXFP4_RADIANCE: a fused gate;up pair. ne[1] = 2*n rows hold TWO packed matrices of n rows each (every
        //    expert, for 3D weights): the second starts op_params[0] bytes after the first (>= packed size of n x K).
        //    A MUL_MAT / MUL_MAT_ID with such a src0 produces dst rows [first n | second n] (what a stock [gate;up]
        //    matrix would), quantizing the activations only once.
        GGML_TENSOR_FLAG_MXFP4_RADIANCE_PAIR = 128,
        // ...GGML_TYPE_ML8_FP8 bytes already in radiance fp8a8 layout (wq, then ws; see ml8-radiance-convert).
        //    Uploaded raw (no trfeed pack) and registered as converted by ggml-cuda; needs MT_ML8_FP8_RADIANCE=1.
        GGML_TENSOR_FLAG_ML8_RADIANCE_PRE = 256,
        // ...GGML_TYPE_NVFP4 bytes are the rdna4 radiance packed layout (nvfp4_radiance_layout.h, contract C1), not
        //    block_nvfp4. Type stays GGML_TYPE_NVFP4 with ne = [K, N, E]. For 3D (MUL_MAT_ID) weights, expert e's blob
        //    starts at data + e*nb[2], and nb[2] = packed bytes per expert (nb[3] = E*nb[2]). The per-expert scale2 is
        //    folded into the blob, so the graph must not multiply by it. Only MUL_MAT_ID is supported, and only
        //    ggml-cuda on gfx1201 reads it; other backends and the stock NVFP4 paths must not see this flag.
        GGML_TENSOR_FLAG_NVFP4_RADIANCE = 512,
        // ...GGML_TYPE_ML8_FP8 bytes are the rdna4 radiance MoE layout (ml8fp8_moe_layout.h, contract M1), not block_ml8_fp8.
        //    Type stays GGML_TYPE_ML8_FP8 with ne = [K, N, E]. For 3D (MUL_MAT_ID) weights, expert e's blob starts at
        //    data + e*nb[2] (nb[2] = packed bytes per expert, nb[3] = E*nb[2]). No per-expert scale multiplier exists, so
        //    the graph must not apply any extra scale. Only MUL_MAT_ID is supported, and only ggml-cuda on gfx1201 reads it;
        //    other backends and the stock ML8_FP8 paths must not see this flag.
        GGML_TENSOR_FLAG_ML8_FP8_MOE = 1024,
    };

    enum ggml_tri_type {
        GGML_TRI_TYPE_UPPER_DIAG = 0,
        GGML_TRI_TYPE_UPPER      = 1,
        GGML_TRI_TYPE_LOWER_DIAG = 2,
        GGML_TRI_TYPE_LOWER      = 3,
    };

    struct ggml_init_params {
        // memory pool
        size_t mem_size;   // bytes
        void * mem_buffer; // if NULL, memory will be allocated internally
        bool   no_alloc;   // don't allocate memory for the tensor data
    };

    // n-dimensional tensor
    struct ggml_tensor {
        enum ggml_type type;

        struct ggml_backend_buffer * buffer;

        int64_t ne[GGML_MAX_DIMS]; // number of elements
        size_t  nb[GGML_MAX_DIMS]; // stride in bytes:
                                   // nb[0] = ggml_type_size(type)
                                   // nb[1] = nb[0]   * (ne[0] / ggml_blck_size(type)) + padding
                                   // nb[i] = nb[i-1] * ne[i-1]

        // compute data
        enum ggml_op op;

        // op params - allocated as int32_t for alignment
        int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];

        int32_t flags;

        struct ggml_tensor * src[GGML_MAX_SRC];

        // source tensor and offset for views
        struct ggml_tensor * view_src;
        size_t               view_offs;

        void * data;

        char name[GGML_MAX_NAME];

        void * extra; // extra things e.g. for ggml-cuda.cu

        char padding[8];
    };

    static const size_t GGML_TENSOR_SIZE = sizeof(struct ggml_tensor);

    typedef struct ggml_tensor * ggml_tensor_t;

    // Abort callback
    // If not NULL, called before ggml computation
    // If it returns true, the computation is aborted
    typedef bool (*ggml_abort_callback)(void * data);


    //
    // GUID
    //

    // GUID types
    typedef uint8_t ggml_guid[16];
    typedef ggml_guid * ggml_guid_t;

    GGML_API bool ggml_guid_matches(ggml_guid_t guid_a, ggml_guid_t guid_b);

    // misc

    GGML_API const char * ggml_version(void);
    GGML_API const char * ggml_commit(void);

    GGML_API void    ggml_time_init(void); // call this once at the beginning of the program
    GGML_API int64_t ggml_time_ms(void);
    GGML_API int64_t ggml_time_us(void);
    GGML_API int64_t ggml_cycles(void);
    GGML_API int64_t ggml_cycles_per_ms(void);

    // accepts a UTF-8 path, even on Windows
    GGML_API FILE *  ggml_fopen(const char * fname, const char * mode);

    GGML_API void    ggml_print_object (const struct ggml_object * obj);
    GGML_API void    ggml_print_objects(const struct ggml_context * ctx);

    GGML_API int64_t ggml_nelements (const struct ggml_tensor * tensor);
    GGML_API int64_t ggml_nrows     (const struct ggml_tensor * tensor);
    GGML_API size_t  ggml_nbytes    (const struct ggml_tensor * tensor);
    GGML_API size_t  ggml_nbytes_pad(const struct ggml_tensor * tensor); // same as ggml_nbytes() but padded to GGML_MEM_ALIGN

    GGML_API int64_t ggml_blck_size(enum ggml_type type);
    GGML_API size_t  ggml_type_size(enum ggml_type type);             // size in bytes for all elements in a block
    GGML_API size_t  ggml_row_size (enum ggml_type type, int64_t ne); // size in bytes for all elements in a row

    GGML_API const char * ggml_type_name(enum ggml_type type);
    GGML_API const char * ggml_op_name  (enum ggml_op   op);
    GGML_API const char * ggml_op_symbol(enum ggml_op   op);

    GGML_API const char * ggml_unary_op_name(enum ggml_unary_op op);
    GGML_API const char * ggml_glu_op_name(enum ggml_glu_op op);
    GGML_API const char * ggml_op_desc(const struct ggml_tensor * t); // unary or op name

    GGML_API size_t  ggml_element_size(const struct ggml_tensor * tensor);

    GGML_API bool    ggml_is_quantized(enum ggml_type type);
    GGML_API bool    ggml_needs_scale(enum ggml_type type);

    // TODO: temporary until model loading of ggml examples is refactored
    GGML_API enum ggml_type ggml_ftype_to_ggml_type(enum ggml_ftype ftype);

    GGML_API bool ggml_is_transposed(const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_permuted  (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_empty     (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_view      (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_scalar    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_vector    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_matrix    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_3d        (const struct ggml_tensor * tensor);
    GGML_API int  ggml_n_dims       (const struct ggml_tensor * tensor); // returns 1 for scalars

    // returns whether the tensor elements can be iterated over with a flattened index (no gaps, no permutation)
    GGML_API bool ggml_is_contiguous  (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_contiguous_0(const struct ggml_tensor * tensor); // same as ggml_is_contiguous()
    GGML_API bool ggml_is_contiguous_1(const struct ggml_tensor * tensor); // contiguous for dims >= 1
    GGML_API bool ggml_is_contiguous_2(const struct ggml_tensor * tensor); // contiguous for dims >= 2

    GGML_API bool ggml_is_contiguous_to_1(const struct ggml_tensor * tensor); // contiguous for dims < 1
    GGML_API bool ggml_is_contiguous_to_2(const struct ggml_tensor * tensor); // contiguous for dims < 2
    GGML_API bool ggml_is_contiguous_to_3(const struct ggml_tensor * tensor); // contiguous for dims < 3

    // returns whether the tensor elements are allocated as one contiguous block of memory (no gaps, but permutation ok)
    GGML_API bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor);

    // true for tensor that is stored in memory as CxWxHxN and has been permuted to WxHxCxN
    GGML_API bool ggml_is_contiguous_channels(const struct ggml_tensor * tensor);

    // true if the elements in dimension 0 are contiguous, or there is just 1 block of elements
    GGML_API bool ggml_is_contiguous_rows(const struct ggml_tensor * tensor);

    GGML_API bool ggml_are_same_shape (const struct ggml_tensor * t0, const struct ggml_tensor * t1);
    GGML_API bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1);

    GGML_API bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1);

    // use this to compute the memory overhead of a tensor
    GGML_API size_t ggml_tensor_overhead(void);

    GGML_API bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes);

    // main

    GGML_API struct ggml_context * ggml_init (struct ggml_init_params params);
    GGML_API void                  ggml_reset(struct ggml_context * ctx);
    GGML_API void                  ggml_free (struct ggml_context * ctx);

    GGML_API size_t  ggml_used_mem(const struct ggml_context * ctx);

    GGML_API bool    ggml_get_no_alloc(struct ggml_context * ctx);
    GGML_API void    ggml_set_no_alloc(struct ggml_context * ctx, bool no_alloc);

    GGML_API void *  ggml_get_mem_buffer     (const struct ggml_context * ctx);
    GGML_API size_t  ggml_get_mem_size       (const struct ggml_context * ctx);
    GGML_API size_t  ggml_get_max_tensor_size(const struct ggml_context * ctx);

    GGML_API struct ggml_tensor * ggml_new_tensor(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int    n_dims,
            const int64_t *ne);

    GGML_API struct ggml_tensor * ggml_new_tensor_1d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0);

    GGML_API struct ggml_tensor * ggml_new_tensor_2d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1);

    GGML_API struct ggml_tensor * ggml_new_tensor_3d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2);

    GGML_API struct ggml_tensor * ggml_new_tensor_4d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2,
            int64_t ne3);

    GGML_API void * ggml_new_buffer(struct ggml_context * ctx, size_t nbytes);

    GGML_API struct ggml_tensor * ggml_dup_tensor (struct ggml_context * ctx, const struct ggml_tensor * src);
    GGML_API struct ggml_tensor * ggml_view_tensor(struct ggml_context * ctx, struct ggml_tensor * src);

    // Context tensor enumeration and lookup
    GGML_API struct ggml_tensor * ggml_get_first_tensor(const struct ggml_context * ctx);
    GGML_API struct ggml_tensor * ggml_get_next_tensor (const struct ggml_context * ctx, struct ggml_tensor * tensor);
    GGML_API struct ggml_tensor * ggml_get_tensor(struct ggml_context * ctx, const char * name);

    // Converts a flat index into coordinates
    GGML_API void ggml_unravel_index(const struct ggml_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3);

    GGML_API enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor);
    GGML_API enum ggml_glu_op ggml_get_glu_op(const struct ggml_tensor * tensor);

    GGML_API void *  ggml_get_data    (const struct ggml_tensor * tensor);
    GGML_API float * ggml_get_data_f32(const struct ggml_tensor * tensor);

    GGML_API const char *         ggml_get_name   (const struct ggml_tensor * tensor);
    GGML_API struct ggml_tensor * ggml_set_name   (      struct ggml_tensor * tensor, const char * name);
    GGML_ATTRIBUTE_FORMAT(2, 3)
    GGML_API struct ggml_tensor * ggml_format_name(      struct ggml_tensor * tensor, const char * fmt, ...);

    // Tensor flags
    GGML_API void ggml_set_input(struct ggml_tensor * tensor);
    GGML_API void ggml_set_output(struct ggml_tensor * tensor);
    GGML_API void ggml_set_param(struct ggml_tensor * tensor);
    GGML_API void ggml_set_loss(struct ggml_tensor * tensor);

    //
    // operations on tensors with backpropagation
    //

    GGML_API struct ggml_tensor * ggml_dup(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_dup_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_add(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_add_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_add_cast(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            enum   ggml_type      type);

    // dst[i0, i1, i2] = a[i0, i1, i2] + b[i0, ids[i1, i2]]
    // an id of -1 adds nothing: dst[i0, i1, i2] = a[i0, i1, i2]
    GGML_API struct ggml_tensor * ggml_add_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids);

    // dst = a
    // view(dst, nb1, nb2, nb3, offset) += b
    // return dst
    GGML_API struct ggml_tensor * ggml_acc(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_acc_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_sub(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_sub_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_mul(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_mul_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_div(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_div_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_sqr(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqr_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqrt(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqrt_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_log(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_log_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_expm1(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_expm1_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_softplus(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_softplus_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sin(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sin_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cos_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // return scalar
    GGML_API struct ggml_tensor * ggml_sum(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // sums along rows, with input shape [a,b,c,d] return shape [1,b,c,d]
    GGML_API struct ggml_tensor * ggml_sum_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cumsum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a);

    // mean along rows
    GGML_API struct ggml_tensor * ggml_mean(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // argmax along rows
    GGML_API struct ggml_tensor * ggml_argmax(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // count number of equal elements in a and b
    GGML_API struct ggml_tensor * ggml_count_equal(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // if a is the same shape as b, and a is not parameter, return a
    // otherwise, return a new tensor: repeat(a) to fit in b
    GGML_API struct ggml_tensor * ggml_repeat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // repeat a to the specified shape
    GGML_API struct ggml_tensor * ggml_repeat_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
                       int64_t    ne0,
                       int64_t    ne1,
                       int64_t    ne2,
                       int64_t    ne3);

    // sums repetitions in a into shape of b
    GGML_API struct ggml_tensor * ggml_repeat_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b); // sum up values that are adjacent in dims > 0 instead of repeated with same stride

    // concat a and b along dim
    // used in stable-diffusion
    GGML_API struct ggml_tensor * ggml_concat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   dim);

    GGML_API struct ggml_tensor * ggml_abs(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_abs_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sgn(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sgn_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_neg(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_neg_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_step(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_step_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_tanh(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_tanh_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_elu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_elu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_relu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_leaky_relu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a, float negative_slope, bool inplace);

    GGML_API struct ggml_tensor * ggml_relu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sigmoid(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sigmoid_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // GELU using erf (error function) when possible
    // some backends may fallback to approximation based on Abramowitz and Stegun formula
    GGML_API struct ggml_tensor * ggml_gelu_erf(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_erf_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_quick(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_quick_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_silu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_silu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // a - dy
    // b - x
    GGML_API struct ggml_tensor * ggml_silu_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // a - dy
    // b - x
    GGML_API struct ggml_tensor * ggml_sigmoid_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // hardswish(x) = x * relu6(x + 3) / 6
    GGML_API struct ggml_tensor * ggml_hardswish(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // hardsigmoid(x) = relu6(x + 3) / 6
    GGML_API struct ggml_tensor * ggml_hardsigmoid(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_exp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_exp_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_floor(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_floor_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_ceil(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_ceil_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_round(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_round_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

     /**
     * Truncates the fractional part of each element in the tensor (towards zero).
     * For example: trunc(3.7) = 3.0, trunc(-2.9) = -2.0
     * Similar to std::trunc in C/C++.
     */

    GGML_API struct ggml_tensor * ggml_trunc(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_trunc_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);



    // xIELU activation function
    // x = x * (c_a(alpha_n) + c_b(alpha_p, beta) * sigmoid(beta * x)) + eps * (x > 0)
    // where c_a = softplus and c_b(a, b) = softplus(a) + b are constraining functions
    // that constrain the positive and negative source alpha values respectively
    GGML_API struct ggml_tensor * ggml_xielu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float alpha_n,
            float alpha_p,
            float beta,
            float eps);

    // gated linear unit ops
    // A: n columns, r rows,
    // result is n / 2 columns, r rows,
    // expects gate in second half of row, unless swapped is true
    GGML_API struct ggml_tensor * ggml_glu(
            struct ggml_context * ctx,
             struct ggml_tensor * a,
             enum ggml_glu_op     op,
             bool                 swapped);

    GGML_API struct ggml_tensor * ggml_reglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_reglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_swiglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_swiglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_erf(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_erf_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_quick(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_quick_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // A: n columns, r rows,
    // B: n columns, r rows,
    GGML_API struct ggml_tensor * ggml_glu_split(
            struct ggml_context * ctx,
             struct ggml_tensor * a,
             struct ggml_tensor * b,
             enum ggml_glu_op     op);

    GGML_API struct ggml_tensor * ggml_reglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_swiglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_erf_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_quick_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_swiglu_oai(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 alpha,
            float                 limit);

    GGML_API struct ggml_tensor * ggml_swiglu_clamp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 limit);

    // normalize along rows
    GGML_API struct ggml_tensor * ggml_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_rms_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_rms_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    // group normalize along ne0*ne1*n_groups
    // used in stable-diffusion
    GGML_API struct ggml_tensor * ggml_group_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   n_groups,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_group_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   n_groups,
            float                 eps);

    // l2 normalize along rows
    // used in rwkv v7
    GGML_API struct ggml_tensor * ggml_l2_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_l2_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    // fused Sinkhorn normalization over a square [n, n, n_tokens] tensor.
    // a must be contiguous with a->ne[0] == a->ne[1], n in {2,4,8}.
    // Semantics (mirrors the DS4 graph form exactly):
    //   A  = softmax over ne0, per src column
    //   A += eps
    //   norm_cols()                                  // one unconditional pass
    //   repeat (iters-1): norm_rows(); norm_cols()
    // where norm_cols divides each dst row by (sum over src)+eps and norm_rows
    // divides each src column by (sum over dst)+eps.
    GGML_API struct ggml_tensor * ggml_sinkhorn_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps,
            int32_t               iters);

    // Host->GPU handshake word block for GGML_OP_WAIT_ADD. Lives in coherent
    // host-pinned memory (hipHostMalloc Mapped|Coherent). One per slot, 64 B.
    //   expect: written by the host BEFORE the consuming op is launched; the
    //           epoch the op must observe in `flag`.
    //   flag:   release-stored by the host (after the slot data and a release
    //           fence) with the value of `expect` once the partial is complete.
    //   fail:   written (1) by the device if the spin timed out; the host checks
    //           it after the step and aborts.
    struct ggml_wait_ctrl {
        uint64_t expect;
        uint64_t flag;
        uint64_t fail;
        uint64_t pad[5];
    };

    // dst = a + slot, element-wise F32 (a is src0, slot is the addend, i.e.
    // exactly ggml_add(a, slot)'s arithmetic). `slot` is a contiguous F32
    // buffer with the same number of elements as `a`, in memory the consuming
    // backend can read directly (mapped host-pinned). If `ctrl` is non-NULL the
    // op first spins (on the device) until ctrl->flag == ctrl->expect, timing
    // out after timeout_ms (-> ctrl->fail = 1). With ctrl == NULL there is no
    // wait: the host guarantees the slot is complete before the op runs.
    // `dep` (may be NULL) is a pure ordering edge: it becomes src[1], is never
    // read, and the scheduler does not copy it to the consuming backend.
    GGML_API struct ggml_tensor * ggml_wait_add(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * dep,
            float               * slot,
            struct ggml_wait_ctrl * ctrl,
            int32_t               timeout_ms);

    // GGML_OP_WP_FLAG_GATE, GATE mode: returns a tensor with src's type and shape (src must be contiguous,
    // 4-byte element types, nbytes % 4 == 0). At run time the device computes expect = (system-scope acquire
    // load of *gen_done) + 1, then spins until the uint64 at `flag` (device memory, written by the copy stream)
    // is >= expect, then copies src into dst. gen_done is host-pinned coherent memory, one word per layer, and
    // is NOT baked into the graph: the gate reads its generation when it executes, so a graph holding this node
    // may be replayed/reused across executions. On timeout the device stores 1 into *fail (if non-NULL,
    // host-pinned) and copies anyway. HIP only. gen_done must be non-NULL.
    GGML_API struct ggml_tensor * ggml_wp_flag_gate(
            struct ggml_context * ctx,
            struct ggml_tensor  * src,
            uint64_t            * flag,
            uint64_t            * gen_done,
            int32_t               timeout_ms,
            uint64_t            * fail);

    // GGML_OP_WP_FLAG_GATE, SIGNAL mode: dep is a pure ordering edge (src[0], never read). The device atomically
    // adds 1 to the host-pinned uint64 `consumed` (system scope). If gen_done is non-NULL, it then atomically adds
    // 1 to the host-pinned uint64 `gen_done` (system-scope release, after the consumed increment), so gen_done
    // counts completed executions of the layer. Pass gen_done only on the LAST consumer of a layer in a graph
    // execution. Returns an I32 [1] tensor that nothing reads; callers must ggml_build_forward_expand() it. HIP only.
    GGML_API struct ggml_tensor * ggml_wp_flag_signal(
            struct ggml_context * ctx,
            struct ggml_tensor  * dep,
            uint64_t            * consumed,
            uint64_t            * gen_done);

    // GGML_OP_WP_ISSUE_PUBLISH (HIP only): copies packed (I8 [row bytes, n_tokens]), ids (I32) and weights (F32)
    // into host-mapped ring memory, then bumps the device epoch and release-stores it in the ready word.
    // Returns F32 [n_embd, packed->ne[1]]; only dst[0] is zeroed by the op. ring_params points at seven
    // pointer-sized words (56 B):
    //   words 0..5: ring_packed, ring_ids, ring_wts, dev_seq (device u64), ready (host u64), ctrl (ggml_wait_ctrl).
    //   word 6:     uint64 tag, stored by value in a pointer-sized slot. If tag != 0 the device release-stores
    //               tag into ctrl->pad[3] and n_tokens (packed->ne[1]) into ctrl->pad[4] before it bumps the
    //               epoch and writes ready, so a poller that sees ready == epoch also sees the header.
    //               tag == 0 publishes no header (ctrl->pad[3]/[4] untouched).
    GGML_API struct ggml_tensor * ggml_wp_issue_publish(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * wts,
            int64_t               n_embd,
            const void          * ring_params);

    // a - x
    // b - dy
    GGML_API struct ggml_tensor * ggml_rms_norm_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 eps);

    // [TAG_GGML_PREC]
    // set the minimum required accumulator type for the implementation to use during the compute
    // for example:
    //  - GGML_PREC_F32  - requires accumulation of the results in F32
    //  - GGML_PREC_BF16 - can accumulate the results in BF16, F32
    //  - GGML_PREC_F16  - can accumulate the results in F16, F32
    //  - GGML_PREC_Q8   - not allowed
    //  - GGML_PREC_Q4   - not allowed
    //
    // return false on faliure
    GGML_API bool ggml_prec_set_acc(
            struct ggml_tensor * a,
            enum ggml_prec       prec);

    // [TAG_GGML_PREC]
    // set the smallest rank that the implementation can use to internally convert the src[idx] data to
    // ranks in decreasing order:
    //  - GGML_PREC_F32  - GGML_TYPE_F32
    //  - GGML_PREC_BF16 - GGML_TYPE_BF16
    //  - GGML_PREC_F16  - GGML_TYPE_F16,
    //  - GGML_PREC_Q8   - GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K, etc.
    //  - GGML_PREC_Q4   - GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, etc.
    //
    // for example:
    //   - ggml_prec_set_src(a, GGML_PREC_Q8, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to GGML_TYPE_Q8_0
    //     - cannot quantize it down to GGML_TYPE_Q4_0 or GGML_TYPE_NVFP4
    //   - ggml_prec_set_src(a, GGML_PREC_Q4, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to 4-bit datatypes such as GGML_TYPE_Q4_K, GGML_TYPE_NVFP4 etc.
    //
    // return false on faliure
    GGML_API bool ggml_prec_set_src(
            struct ggml_tensor * a,
            enum ggml_prec       prec,
            int                  idx);

    // [TAG_GGML_PREC]
    // get the accumulator / src[idx] precision set by the functions above
    // return GGML_PREC_UNDEFINED when the op does not carry the requested precision
    GGML_API enum ggml_prec ggml_prec_get_acc(
            const struct ggml_tensor * a);

    GGML_API enum ggml_prec ggml_prec_get_src(
            const struct ggml_tensor * a,
            int                        idx);

    // A: k columns, n rows => [ne03, ne02, n, k]
    // B: k columns, m rows  (i.e. we transpose it internally) => [ne03 * x, ne02 * y, m, k]
    // result is n columns, m rows => [ne03 * x, ne02 * y, m, n]
    GGML_API struct ggml_tensor * ggml_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // scale_weight is F32, either a scalar or one value per output channel.
    // scale_activations is an optional F32 scalar for activation quantization.
    // Divide activations by the scale before quantization, then multiply the matmul result by the scale.
    GGML_API struct ggml_tensor * ggml_mul_mat_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * scale_weight,
            struct ggml_tensor  * scale_activations);

    // change the hint of a matrix multiplication
    GGML_API void ggml_mul_mat_set_hint(
            struct ggml_tensor * a,
            enum ggml_op_hint    hint);

    // same op-hint slot for GGML_OP_MUL_MAT_ID (GGML_HINT_MUL_MAT_PIN pins the kernel choice)
    GGML_API void ggml_mul_mat_id_set_hint(
            struct ggml_tensor * a,
            enum ggml_op_hint    hint);

    // Bind an expert-pointer array to a MUL_MAT_ID node.
    // op_params[2] = n_as (>0 means the backend must have the array).
    // op_params[4..5] = the pointer (device for CUDA/HIP, host for CPU).
    // Missing array on CUDA/HIP -> GGML_ABORT, not a GPU fault.
    GGML_API void ggml_mul_mat_id_set_expert_ptrs(
            struct ggml_tensor * a,
            const void         * ptrs,
            int32_t              n_as);
    GGML_API const void * ggml_mul_mat_id_get_expert_ptrs(const struct ggml_tensor * a);
    GGML_API int32_t      ggml_mul_mat_id_get_expert_ptrs_n_as(const struct ggml_tensor * a);

    // indirect matrix multiplication
    // an id of -1 skips the slot and zeroes the matching row of the result
    GGML_API struct ggml_tensor * ggml_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * as,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids);

    // scale_weight:      [1], [n_as] or [n_out, n_as], selected by ids
    // scale_activations: [1] or [n_as], selected by ids
    GGML_API struct ggml_tensor * ggml_mul_mat_id_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * as,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * scale_weight,
            struct ggml_tensor  * scale_activations);

    // A: m columns, n rows,
    // B: p columns, n rows,
    // result is m columns, p rows
    GGML_API struct ggml_tensor * ggml_out_prod(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    //
    // operations on tensors without backpropagation
    //

    GGML_API struct ggml_tensor * ggml_scale(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 s);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_scale_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 s);

    // x = s * a + b
    GGML_API struct ggml_tensor * ggml_scale_bias(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b);

    GGML_API struct ggml_tensor * ggml_scale_bias_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b);

    // b -> view(a,offset,nb1,nb2,3), return modified a
    GGML_API struct ggml_tensor * ggml_set(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    GGML_API struct ggml_tensor * ggml_set_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    GGML_API struct ggml_tensor * ggml_set_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                offset); // in bytes

    GGML_API struct ggml_tensor * ggml_set_1d_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return modified a
    GGML_API struct ggml_tensor * ggml_set_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    GGML_API struct ggml_tensor * ggml_set_2d_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // a -> b, return view(b)
    GGML_API struct ggml_tensor * ggml_cpy(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // note: casting from f32 to i32 will discard the fractional part
    GGML_API struct ggml_tensor * ggml_cast(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum   ggml_type      type);

    // make contiguous
    GGML_API struct ggml_tensor * ggml_cont(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // make contiguous, with new shape
    GGML_API struct ggml_tensor * ggml_cont_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0);

    GGML_API struct ggml_tensor * ggml_cont_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    GGML_API struct ggml_tensor * ggml_cont_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    GGML_API struct ggml_tensor * ggml_cont_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // return view(a), b specifies the new shape
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0);

    GGML_API struct ggml_tensor * ggml_reshape_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    GGML_API struct ggml_tensor * ggml_reshape_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // offset in bytes
    GGML_API struct ggml_tensor * ggml_view_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            size_t                nb1, // row stride in bytes
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_permute(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   axis0,
            int                   axis1,
            int                   axis2,
            int                   axis3);

    // alias for ggml_permute(ctx, a, 1, 0, 2, 3)
    GGML_API struct ggml_tensor * ggml_transpose(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // supports 4D a:
    // a     [n_embd, ne1, ne2, ne3]
    // b I32 [n_rows, ne2, ne3, 1]
    //
    // return [n_embd, n_rows, ne2, ne3]
    GGML_API struct ggml_tensor * ggml_get_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // data
            struct ggml_tensor  * b); // row indices

    GGML_API struct ggml_tensor * ggml_get_rows_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // gradients of ggml_get_rows result
            struct ggml_tensor  * b,  // row indices
            struct ggml_tensor  * c); // data for ggml_get_rows, only used for its shape

    // a TD  [n_embd, ne1,    ne2,    ne3]
    // b TS  [n_embd, n_rows, ne02,   ne03] | ne02 == ne2, ne03 == ne3
    // c I64 [n_rows, ne11,   ne12,   1]    | c[i] in [0, ne1)
    //
    // undefined behavior if destination rows overlap
    //
    // broadcast:
    //   ne2 % ne11 == 0
    //   ne3 % ne12 == 0
    //
    // return view(a)
    GGML_API struct ggml_tensor * ggml_set_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // destination
            struct ggml_tensor  * b,  // source
            struct ggml_tensor  * c); // row indices

    GGML_API struct ggml_tensor * ggml_diag(
        struct ggml_context     * ctx,
        struct ggml_tensor      * a);

    GGML_API struct ggml_tensor * ggml_clamp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 min,
            float                 max);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_clamp_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 min,
            float                 max);

    GGML_API struct ggml_tensor * ggml_soft_max(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_soft_max_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // a    [ne0, ne01, ne02, ne03]
    // mask [ne0, ne11, ne12, ne13] | ne11 >= ne01, F16 or F32, optional
    //
    // broadcast:
    //   ne02 % ne12 == 0
    //   ne03 % ne13 == 0
    //
    // fused soft_max(a*scale + mask*(ALiBi slope))
    // max_bias = 0.0f for no ALiBi
    GGML_API struct ggml_tensor * ggml_soft_max_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias);

    GGML_API struct ggml_tensor * ggml_soft_max_ext_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias);

    GGML_API void ggml_soft_max_add_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks);

    GGML_API struct ggml_tensor * ggml_soft_max_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale,
            float                 max_bias);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_soft_max_ext_back_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale,
            float                 max_bias);

    // rotary position embedding
    // if (mode & 1) - skip n_past elements (NOT SUPPORTED)
    // if (mode & GGML_ROPE_TYPE_NEOX) - GPT-NeoX style
    //
    // b is an int32 vector with size a->ne[2], it contains the positions
    GGML_API struct ggml_tensor * ggml_rope(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   n_dims,
            int                   mode);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_rope_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   n_dims,
            int                   mode);

    // RoPE operations with extended options
    // a is the input tensor to apply RoPE to, shape [n_embd, n_head, n_token]
    // b is an int32 vector with size n_token
    // c is freq factors (e.g. phi3-128k), (optional)
    // mode can be GGML_ROPE_TYPE_NORMAL or NEOX; for MROPE and VISION mode, use ggml_rope_multi
    //
    // pseudo-code for computing theta:
    //   for i in [0, n_dims/2):
    //     theta[i] = b[i] * powf(freq_base, -2.0 * i / n_dims);
    //     theta[i] = theta[i] / c[i];  # if c is provided, divide theta by c
    //     theta[i] = rope_yarn(theta[i], ...);  # note: theta = theta * freq_scale is applied here
    //
    // other params are used by YaRN RoPE scaling, these default values will disable YaRN:
    //   freq_scale  = 1.0f
    //   ext_factor  = 0.0f
    //   attn_factor = 1.0f
    //   beta_fast   = 0.0f
    //   beta_slow   = 0.0f
    //
    // example:
    //   (marking: c = cos, s = sin, 0 = unrotated)
    //   given a single head with size = 8 --> [00000000]
    //   GGML_ROPE_TYPE_NORMAL  n_dims = 4 --> [cscs0000]
    //   GGML_ROPE_TYPE_NORMAL  n_dims = 8 --> [cscscscs]
    //   GGML_ROPE_TYPE_NEOX    n_dims = 4 --> [ccss0000]
    //   GGML_ROPE_TYPE_NEOX    n_dims = 8 --> [ccccssss]
    GGML_API struct ggml_tensor * ggml_rope_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // multi-dimensional RoPE, for Qwen-VL and similar vision models
    // mode can be either VISION, MROPE, IMROPE, cannot be combined with NORMAL or NEOX
    // sections specify how many dimensions to rotate in each section:
    //   section length is equivalent to number of cos/sin pairs, NOT the number of dims
    //   (i.e. sum of 4 sections are expected to be n_dims/2)
    //   last sections can be 0, means ignored
    // all other options are identical to ggml_rope_ext
    //
    // important note:
    //   - NEOX ordering is automatically applied and cannot be disabled for MROPE and VISION
    //     if you need normal ordering, there are 2 methods:
    //     (1) split the tensor manually using ggml_view
    //     (2) permute the weight upon conversion
    //   - for VISION, n_dims must be head_size/2
    //
    // example M-RoPE:
    //  given sections = [t=4, y=2, x=2, 0]
    //  given a single head with size = 18 --> [000000000000000000]
    //  GGML_ROPE_TYPE_MROPE   n_dims = 16 --> [ttttyyxxttttyyxx00] (cos/sin are applied in NEOX ordering)
    //  GGML_ROPE_TYPE_IMROPE  n_dims = 16 --> [ttyxttyxttyxttyx00] (interleaved M-RoPE, still NEOX ordering)
    //  note: the theta for each dim is computed the same way as ggml_rope_ext, no matter the section
    //        in other words, idx used for theta: [0123456789... until n_dims/2], not reset for each section
    //
    // example vision RoPE:
    //  given sections = [y=4, x=4, 0, 0] (last 2 sections are ignored)
    //  given a single head with size = 8 --> [00000000]
    //  GGML_ROPE_TYPE_VISION  n_dims = 4 --> [yyyyxxxx]
    //  other values of n_dims are untested and is undefined behavior
    //  note: unlike MROPE, the theta for each dim is computed differently for each section
    //        in other words, idx used for theta: [0123] for y section, then [0123] for x section
    GGML_API struct ggml_tensor * ggml_rope_multi(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[GGML_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_rope_ext_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    GGML_API struct ggml_tensor * ggml_rope_multi_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[GGML_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // rotary position embedding backward, i.e compute dx from dy
    // a - dy
    GGML_API struct ggml_tensor * ggml_rope_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a, // gradients of ggml_rope result
            struct ggml_tensor  * b, // positions
            struct ggml_tensor  * c, // freq factors
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    GGML_API struct ggml_tensor * ggml_rope_multi_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[4],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // set the offset dims for RoPE
    // a must be GGML_OP_ROPE or GGML_OP_ROPE_BACK
    // vision RoPE is not supported
    // example: (marking: x = rotated, 0 = unrotated)
    //     n_embd = 10, n_dims = 4, offset = 2 --> [00xxxx0000]
    GGML_API struct ggml_tensor * ggml_rope_set_offset(
            struct ggml_tensor  * a,
            int                   n_offs);

    // control rounding of YaRN correction bounds (default: true)
    GGML_API struct ggml_tensor * ggml_rope_set_truncate(
            struct ggml_tensor * a,
            bool                 truncate);

    // im2col
    // converts data into a format that effectively results in a convolution when combined with matrix multiplication
    GGML_API struct ggml_tensor * ggml_im2col(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                   s0, // stride dimension 0
            int                   s1, // stride dimension 1
            int                   p0, // padding dimension 0
            int                   p1, // padding dimension 1
            int                   d0, // dilation dimension 0
            int                   d1, // dilation dimension 1
            bool                  is_2D,
            enum ggml_type        dst_type);

    GGML_API struct ggml_tensor * ggml_im2col_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,  // convolution kernel
        struct ggml_tensor  * b,  // gradient of im2col output
        int64_t             * ne, // shape of im2col input
        int                   s0, // stride dimension 0
        int                   s1, // stride dimension 1
        int                   p0, // padding dimension 0
        int                   p1, // padding dimension 1
        int                   d0, // dilation dimension 0
        int                   d1, // dilation dimension 1
        bool                  is_2D);

    // col2im_1d: scatter-add GEMM columns back to 1D signal
    // a: [K*OC, T_in]  (columns from matmul, K = a->ne[0]/OC)
    // result: [T_out, OC]  where T_out = (T_in - 1)*s0 + K - 2*p0
    GGML_API struct ggml_tensor * ggml_col2im_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,   // columns [K*OC, T_in]
        int                   s0,  // stride
        int                   oc,  // output channels
        int                   p0); // padding to crop from both sides

    GGML_API struct ggml_tensor * ggml_conv_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    // conv_1d with padding = half
    // alias for ggml_conv_1d(a, b, s, a->ne[0]/2, d)
    GGML_API struct ggml_tensor* ggml_conv_1d_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                   s,  // stride
            int                   d); // dilation

    // depthwise
    // TODO: this is very likely wrong for some cases! - needs more testing
    GGML_API struct ggml_tensor * ggml_conv_1d_dw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_1d_dw_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_transpose_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    GGML_API struct ggml_tensor * ggml_im2col_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int64_t               IC,
            int                   s0, // stride width
            int                   s1, // stride height
            int                   s2, // stride depth
            int                   p0, // padding width
            int                   p1, // padding height
            int                   p2, // padding depth
            int                   d0, // dilation width
            int                   d1, // dilation height
            int                   d2, // dilation depth
            enum ggml_type        dst_type);

    // a: [OC*IC, KD, KH, KW]
    // b: [N*IC, ID, IH, IW]
    // result: [N*OC, OD, OH, OW]
    GGML_API struct ggml_tensor * ggml_conv_3d(
                struct ggml_context * ctx,
                struct ggml_tensor  * a,
                struct ggml_tensor  * b,
                int64_t               IC,
                int                   s0, // stride width
                int                   s1, // stride height
                int                   s2, // stride depth
                int                   p0, // padding width
                int                   p1, // padding height
                int                   p2, // padding depth
                int                   d0, // dilation width
                int                   d1, // dilation height
                int                   d2  // dilation depth
        );

    // kernel size is a->ne[0] x a->ne[1]
    // stride is equal to kernel size
    // padding is zero
    // example:
    // a:     16   16    3  768
    // b:   1024 1024    3    1
    // res:   64   64  768    1
    // used in sam
    GGML_API struct ggml_tensor * ggml_conv_2d_sk_p0(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // kernel size is a->ne[0] x a->ne[1]
    // stride is 1
    // padding is half
    // example:
    // a:      3    3    256  256
    // b:     64   64    256    1
    // res:   64   64    256    1
    // used in sam
    GGML_API struct ggml_tensor * ggml_conv_2d_s1_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // depthwise (via im2col and mul_mat)
    GGML_API struct ggml_tensor * ggml_conv_2d_dw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                  s0,  // stride dimension 0
            int                  s1,  // stride dimension 1
            int                  p0,  // padding dimension 0
            int                  p1,  // padding dimension 1
            int                  d0,  // dilation dimension 0
            int                  d1); // dilation dimension 1

    // Depthwise 2D convolution
    // may be faster than ggml_conv_2d_dw, but not available in all backends
    // a:   KW    KH    1    C    convolution kernel
    // b:   W     H     C    N    input data
    // res: W_out H_out C    N
    GGML_API struct ggml_tensor * ggml_conv_2d_dw_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   stride0,
            int                   stride1,
            int                   pad0,
            int                   pad1,
            int                   dilation0,
            int                   dilation1);

    GGML_API struct ggml_tensor * ggml_conv_transpose_2d_p0(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   stride);

    GGML_API struct ggml_tensor * ggml_conv_2d_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
            struct ggml_tensor  * b,   // input data [W, H, C, N]
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    GGML_API struct ggml_tensor * ggml_conv_3d_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // kernel [KW, KH, KD, IC * OC]
            struct ggml_tensor  * b,   // input  [W, H, D, C * N]
            int                   s0,  // stride
            int                   s1,
            int                   s2,
            int                   p0,  // padding
            int                   p1,
            int                   p2,
            int                   d0,  // dilation
            int                   d1,
            int                   d2,
            int                   n_channels,
            int                   n_batch,
            int                   n_channels_out);

    enum ggml_op_pool {
        GGML_OP_POOL_MAX,
        GGML_OP_POOL_AVG,
        GGML_OP_POOL_COUNT,
    };

    GGML_API struct ggml_tensor * ggml_pool_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_op_pool     op,
            int                   k0, // kernel size
            int                   s0, // stride
            int                   p0); // padding

    // the result will have 2*p0 padding for the first dimension
    // and 2*p1 padding for the second dimension
    GGML_API struct ggml_tensor * ggml_pool_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    GGML_API struct ggml_tensor * ggml_pool_2d_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * af, // "a"/input used in forward pass
            enum ggml_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    enum ggml_scale_mode {
        GGML_SCALE_MODE_NEAREST  = 0,
        GGML_SCALE_MODE_BILINEAR = 1,
        GGML_SCALE_MODE_BICUBIC  = 2,

        GGML_SCALE_MODE_COUNT = 3
    };

    enum ggml_scale_flag {
        GGML_SCALE_FLAG_ALIGN_CORNERS = (1 << 8),
        GGML_SCALE_FLAG_ANTIALIAS     = (1 << 9),
    };

    // interpolate
    // multiplies ne0 and ne1 by scale factor
    GGML_API struct ggml_tensor * ggml_upscale(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   scale_factor,
            enum ggml_scale_mode  mode);

    // Up- or downsamples the input to the specified size.
    // 2D scale modes (eg. bilinear) are applied to the first two dimensions.
    GGML_API struct ggml_tensor * ggml_interpolate(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            uint32_t              mode); // ggml_scale_mode [ | ggml_scale_flag...]

    // pad each dimension with zeros: [x, ..., x] -> [x, ..., x, 0, ..., 0]
    GGML_API struct ggml_tensor * ggml_pad(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  p0,
            int                  p1,
            int                  p2,
            int                  p3);

    // pad each dimension with values on the other side of the torus (looping around)
    GGML_API struct ggml_tensor * ggml_pad_circular(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   p0,
            int                   p1,
            int                   p2,
            int                   p3);

    GGML_API struct ggml_tensor * ggml_pad_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            );

    // pad each dimension with values on the other side of the torus (looping around)
    GGML_API struct ggml_tensor * ggml_pad_ext_circular(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   lp0,
            int                   rp0,
            int                   lp1,
            int                   rp1,
            int                   lp2,
            int                   rp2,
            int                   lp3,
            int                   rp3);

    // pad each dimension with reflection: [a, b, c, d] -> [b, a, b, c, d, c]
    GGML_API struct ggml_tensor * ggml_pad_reflect_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   p0,
            int                   p1);

    // Move tensor elements by an offset given for each dimension. Elements that
    // are shifted beyond the last position are wrapped around to the beginning.
    GGML_API struct ggml_tensor * ggml_roll(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   shift0,
            int                   shift1,
            int                   shift2,
            int                   shift3);

    // Convert matrix into a triangular one (upper, strict upper, lower or strict lower) by writing
    // zeroes everywhere outside the masked area
    GGML_API struct ggml_tensor * ggml_tri(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_tri_type    type);

    // Fill tensor a with constant c
    GGML_API struct ggml_tensor * ggml_fill(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 c);

    GGML_API struct ggml_tensor * ggml_fill_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 c);

    // Ref: https://github.com/CompVis/stable-diffusion/blob/main/ldm/modules/diffusionmodules/util.py#L151
    // timesteps: [N,]
    // return: [N, dim]
    GGML_API struct ggml_tensor * ggml_timestep_embedding(
            struct ggml_context * ctx,
            struct ggml_tensor  * timesteps,
            int                   dim,
            int                   max_period);

    // sort rows
    enum ggml_sort_order {
        GGML_SORT_ORDER_ASC,
        GGML_SORT_ORDER_DESC,
    };

    GGML_API struct ggml_tensor * ggml_argsort(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_sort_order  order);

    // similar to ggml_top_k but implemented as `argsort` + `view`
    GGML_API struct ggml_tensor * ggml_argsort_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // top k elements per row
    // note: the resulting top k indices are in no particular order
    GGML_API struct ggml_tensor * ggml_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    GGML_API struct ggml_tensor * ggml_arange(
            struct ggml_context * ctx,
            float                 start,
            float                 stop,
            float                 step);

    // q:    [n_embd_k, n_batch, n_head,    ne3 ]
    // k:    [n_embd_k, n_kv,    n_head_kv, ne3 ]
    // v:    [n_embd_v, n_kv,    n_head_kv, ne3 ] !! not transposed !!
    // mask: [n_kv,     n_batch, ne32,      ne33]
    // res:  [n_embd_v, n_head,  n_batch,   ne3 ] !! permuted !!
    //
    // broadcast:
    //   n_head % n_head_kv == 0
    //   n_head % ne32      == 0
    //   ne3    % ne33      == 0
    //
    GGML_API struct ggml_tensor * ggml_flash_attn_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // same as ggml_flash_attn_ext, but each q slice attends to its own list of K/V rows
    // q:       [n_embd_k, n_batch, n_head,    ne3]
    // k:       [n_embd_k, n_rows,  n_head_kv, 1  ] shared by all q slices
    // v:       [n_embd_v, n_rows,  n_head_kv, 1  ]
    // mask:    [n_kv,     n_batch, ne32,      ne3]
    // kv_rows: [n_kv,     ne3] I32, mask column i of slice i3 uses row kv_rows[i, i3] of k and v
    // negative rows are padding, their mask entries must be -inf
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * kv_rows,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // same as ggml_flash_attn_ext, but each query attends to its own selected set of K/V cells and
    // there is no mask: qwen4exp QSA sparse attention, one table row per query (radiance's design)
    // q:   [n_embd_k, n_batch, n_head,    ne3]
    // k:   [n_embd_k, n_kv,    n_head_kv, ne3]
    // v:   [n_embd_v, n_kv,    n_head_kv, ne3]
    // sel: [n_sel,    n_batch*ne3] I32, the cells (of the query's stream ne3) the query attends to;
    //      entries < 0 or >= n_kv are dead and skipped. Order does not matter, duplicates do.
    // op_params i32 12 is 1 for this mode (GGML_FLASH_ATTN_EXT_SEL); only backends that implement it
    // may claim the node.
    #define GGML_FLASH_ATTN_EXT_SEL_PARAM 12
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_sel(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * sel,
            float                 scale);

    GGML_API bool ggml_flash_attn_ext_is_sel(const struct ggml_tensor * a);

    GGML_API enum ggml_prec ggml_flash_attn_ext_get_prec(
            const struct ggml_tensor * a);

    // Use finite mask entries as a sparse K/V set. Set 0 to disable.
    // n_kv_max must bound the number of finite entries in every mask row.
    GGML_API void ggml_flash_attn_ext_set_n_kv_max(
            struct ggml_tensor * a,
            int32_t              n_kv_max);

    GGML_API void ggml_flash_attn_ext_set_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks);

    GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks),
            "use ggml_flash_attn_ext_set_sinks instead");

    // Add bias[bias_idxs[key, query], head, query] to the mask, in F32.
    // The bias is added after the KQ scaling.
    // Queries from all streams are flattened in stream order. Indices must be in [0, bias->ne[0]).
    // If bias_idxs is NULL, bias is a dense K*Q bias with shape [n_kv, n_batch, n_head_kv, n_stream].
    GGML_API void ggml_flash_attn_ext_set_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * bias,
            struct ggml_tensor * bias_idxs);

    GGML_DEPRECATED(GGML_API bool ggml_flash_attn_ext_has_indexed_bias(const struct ggml_tensor * a),
            "use ggml_flash_attn_ext_bias_is_indexed instead");

    GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_indexed_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * bias,
            struct ggml_tensor * bias_idxs),
            "use ggml_flash_attn_ext_set_bias instead");

    // mt:: paged attention. Reads K/V from a block-indexed buffer
    // rather than a contiguous KV cache. See
    // ggml-cuda/mt_pagedattn.cuh for the layout contract.
    //   q             [head_dim, n_heads,    sum(q_lens), 1]    f16
    //   k_cache       [num_blocks, n_kv_heads, head_dim/x, block_size, x]  f16 (interleaved)
    //   v_cache       [num_blocks, n_kv_heads, head_dim, block_size]       f16 (transposed)
    //   block_tables  [max_blocks_per_seq, num_seqs]                       i32
    //   context_lens  [num_seqs]                                            i32
    //   q_lens        [num_seqs]                                            i32
    // returns a tensor with q's shape (head_dim, n_heads, sum(q_lens), 1).
    //   k_cur, v_cur   [head_dim, n_kv_heads, n_tokens]    f16  ← fused scatter inputs
    //   slot_mapping   [n_tokens]                          i32  ← fused scatter inputs
    //
    // The op fuses the K/V scatter into the attention kernel: phase 1
    // writes K_cur/V_cur into k_cache/v_cache at slot_mapping positions,
    // intra-block __syncthreads(), phase 2 runs the attention math against
    // the just-updated cache. Avoids inter-kernel ordering issues on HIP/RDNA
    // where same-stream submission ordering isn't reliably enforced
    // (ROCm/hip#3882, #3887). See MAD-114.
    GGML_API struct ggml_tensor * ggml_paged_attn_mt(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k_cache,
            struct ggml_tensor  * v_cache,
            struct ggml_tensor  * block_tables,
            struct ggml_tensor  * context_lens,
            struct ggml_tensor  * q_lens,
            struct ggml_tensor  * k_cur,
            struct ggml_tensor  * v_cur,
            struct ggml_tensor  * slot_mapping,
            int                   block_size,
            int                   n_kv_heads,
            float                 scale);

    // AITER native sparse DSv4 attention (HIP-only; ggml_cuda_supports_op
    // gates it to HIP builds with the AOT kernel present -- CPU/Vulkan never
    // reach this op). Gathers a fixed-width per-query index set (the SWA
    // window + the indexer's top-k picks) out of a unified [D, 1, NKV] K==V
    // pool instead of scanning every column, matching DS4.1's real attention
    // pattern. Baked (AOT-compile-time) shape assumptions: head_dim==512,
    // n_heads==64 -- the graph builder (build_attention_v41) checks these
    // against DS4.1's own hparams before ever emitting this op and falls
    // back to the dense ggml_flash_attn_ext path otherwise, so a mismatch
    // here is a "should never happen" defensive GGML_ASSERT, not a runtime
    // fallback path.
    //   q            [head_dim, n_heads, n_tokens, 1]         f16
    //   k_all        [head_dim, 1,       n_kv,     1]         f16  (K==V, latent MQA; raw window rows first, then compressed rows -- ggml_concat(raw_k, comp_k, 2)'s own layout)
    //   kv_indices   [n_idx, n_tokens]                        i32  (per-query flat index list into k_all's dim-2 axis; -1 = skip/pad)
    //   attn_sink    [n_heads]                                f32  (per-head softmax-denom bias)
    // returns q's shape (head_dim, n_heads, n_tokens, 1), f16.
    GGML_API struct ggml_tensor * ggml_sparse_attn_dsv4(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k_all,
            struct ggml_tensor  * kv_indices,
            struct ggml_tensor  * kv_indptr,   // I32 [n_tokens+1], row offsets into kv_indices (built in-graph: no host sync, graph-capture safe)
            struct ggml_tensor  * attn_sink,
            float                  scale);

    // TODO: needs to be adapted to ggml_flash_attn_ext
    GGML_API struct ggml_tensor * ggml_flash_attn_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * d,
            bool                  masked);

    GGML_API struct ggml_tensor * ggml_ssm_conv(
            struct ggml_context * ctx,
            struct ggml_tensor  * sx,
            struct ggml_tensor  * c);

    GGML_API struct ggml_tensor * ggml_ssm_scan(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * x,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * A,
            struct ggml_tensor  * B,
            struct ggml_tensor  * C,
            struct ggml_tensor  * ids,
            int64_t               K);

    // partition into non-overlapping windows with padding if needed
    // example:
    // a:   768   64   64    1
    // w:    14
    // res: 768   14   14    25
    // used in sam
    GGML_API struct ggml_tensor * ggml_win_part(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   w);

    // reverse of ggml_win_part
    // used in sam
    GGML_API struct ggml_tensor * ggml_win_unpart(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   w0,
            int                   h0,
            int                   w);

    GGML_API struct ggml_tensor * ggml_unary(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_unary_op    op);

    GGML_API struct ggml_tensor * ggml_unary_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_unary_op    op);

    // used in sam
    GGML_API struct ggml_tensor * ggml_get_rel_pos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   qh,
            int                   kh);

    // used in sam
    GGML_API struct ggml_tensor * ggml_add_rel_pos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * pw,
            struct ggml_tensor  * ph);

    GGML_API struct ggml_tensor * ggml_add_rel_pos_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * pw,
            struct ggml_tensor  * ph);

    GGML_API struct ggml_tensor * ggml_rwkv_wkv6(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * r,
            struct ggml_tensor  * tf,
            struct ggml_tensor  * td,
            struct ggml_tensor  * state);

    GGML_API struct ggml_tensor * ggml_gated_linear_attn(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * q,
            struct ggml_tensor  * g,
            struct ggml_tensor  * state,
            float scale);

    GGML_API struct ggml_tensor * ggml_rwkv_wkv7(
            struct ggml_context * ctx,
            struct ggml_tensor  * r,
            struct ggml_tensor  * w,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * state);

    /* Solves a specific equation of the form Ax=B, where A is a triangular matrix
    *  without zeroes on the diagonal (i.e. invertible).
    *  B can have any number of columns, but must have the same number of rows as A
    *  If A is [n, n] and B is [n, m], then the result will be [n, m] as well
    *  Has O(n^3) complexity (unlike most matrix ops out there), so use on cases
    *  where n > 100 sparingly, pre-chunk if necessary.
    *
    *  If left = false, solves xA=B instead
    *  If lower = false, assumes upper triangular instead
    *  If uni = true, assumes diagonal of A to be all ones (will override actual values)
    *
    *  TODO: currently only lower, right, non-unitriangular variant is implemented
    */
    GGML_API struct ggml_tensor * ggml_solve_tri(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            bool                  left,
            bool                  lower,
            bool                  uni);

    // TODO: add ggml_gated_delta_net_set_bcast() to be able to configure Q, K broadcast type: tiled vs interleaved [TAG_GGML_GDN_BCAST]
    // ref: https://github.com/ggml-org/llama.cpp/pull/19468#discussion_r2786394306
    //
    // tensor shapes (S_k == S_v, H_v % H_k == 0):
    //   q, k  : [S_k, H_k, n_tokens, n_seqs]
    //   v     : [S_v, H_v, n_tokens, n_seqs]
    //   g     : [1, H_v, n_tokens, n_seqs] (scalar gate) or [S_v, H_v, n_tokens, n_seqs] (KDA)
    //   beta  : [1, H_v, n_tokens, n_seqs]
    //   state : [S_v, S_v, H_v, n_seqs] -- initial recurrent state s0
    //
    // the output packs the attention scores [S_v, H_v, n_tokens, n_seqs] followed by the final state [S_v, S_v, H_v, n_seqs]
    //
    // replay (optional, set all of pend_k, pend_v, pend_gb and n_rep, or none): first runs the pending tokens of the
    // previous ubatch, so that a rollback only drops pending tokens instead of restoring a snapshot
    //   pend_k  : [S_k, H_k, n_pend, n_seqs]
    //   pend_v  : [S_v, H_v, n_pend, n_seqs]
    //   pend_gb : [g0, H_v, 2*n_pend, n_seqs], the gates of the n_pend tokens, then their betas (in element 0)
    //   n_rep   : I32 [n_seqs], number of pending tokens to replay (<= n_pend)
    // the state output is the state after the replay if keep is true, else the final state.
    // op param 1 is n_pend (0 without replay): backends that do not implement the replay reject the op when it is set
    GGML_API struct ggml_tensor * ggml_gated_delta_net_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * g,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * state,
            struct ggml_tensor  * pend_k,
            struct ggml_tensor  * pend_v,
            struct ggml_tensor  * pend_gb,
            struct ggml_tensor  * n_rep,
            bool                  keep);

    // the output packs the attention scores followed by K state snapshots, most-recent first (slot 0 = final state,
    // slot s = state s tokens back). when n_tokens < K only slots 0..n_tokens-1 are written. when n_tokens > K only
    // slot 0 is guaranteed; backends may leave slots 1..K-1 unwritten.
    GGML_DEPRECATED(GGML_API struct ggml_tensor * ggml_gated_delta_net(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * g,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * state,
            int64_t               K),
        "use ggml_gated_delta_net_ext instead");

    // fused qwen4exp GatedDeltaNet token mixer (decode), replaces the ggml op chain between the
    // qkv/z/beta/alpha projections and the ssm_out matmul (gate/beta, conv + conv-state gather, q/k l2 norm,
    // delta-rule scan on the gathered recurrent state, gated rmsnorm and output gate). Gated by LLAMA_GDN_MIX_FUSED.
    //   qkv        [C,   n_seq_tokens, n_seqs] f32  (row stride nb[1], token stride nb[2])
    //   z          [VD,  n_seq_tokens*n_seqs]  f32  (row stride nb[1]);  VD = HV*NVH
    //   beta_raw   [1,   NVH, n_seq_tokens, n_seqs] f32 (pre-sigmoid)
    //   alpha      [NVH, n_seq_tokens, n_seqs] f32 (pre-bias, pre-softplus)
    //   conv_w     [CK, C] f32;  dt [NVH] f32;  ssm_a [NVH] f32;  norm_w [HV] f32
    //   conv_state [(CK-1)*C, n_seqs] f32 gathered conv rows (nb[1] row stride)
    //   ssm_state  [HK*HK*NVH, n_seqs] f32 gathered recurrent rows (nb[1] row stride)
    // dst is a flat F32 [ out | conv_state_new | ssm_state_new ]:
    //   out [VD, n_seq_tokens*n_seqs], then n_seqs rows of (CK-1)*C, then n_seqs rows of HK*HK*NVH.
    // op params: i32 [0] n_seq_tokens, [1] n_kh (ssm_n_group), [2] hk (ssm_d_state), [3] hv; f32 [4] eps.
    GGML_API struct ggml_tensor * ggml_gdn_mix(
            struct ggml_context * ctx,
            struct ggml_tensor  * qkv,
            struct ggml_tensor  * z,
            struct ggml_tensor  * beta_raw,
            struct ggml_tensor  * alpha,
            struct ggml_tensor  * conv_w,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * ssm_a,
            struct ggml_tensor  * norm_w,
            struct ggml_tensor  * conv_state,
            struct ggml_tensor  * ssm_state,
            int32_t               n_seq_tokens,
            int32_t               n_kh,
            int32_t               hk,
            float                 eps);

    // GGML_OP_GDN_MIX, speculative-decode replay (LLAMA_GDN_REPLAY, cparams.n_rs_seq > 0). Two nodes per layer:
    //
    // (1) ggml_gdn_mix_replay_state: re-applies each seq's first n_replay[s] logged tokens of its previous ubatch to
    //     the gathered input state (the scan of ggml_gdn_mix, no conv/output). op params: i32 [1] n_kh, [2] hk,
    //     [5] k_log (log rows per seq), [6] = 1 (mode).
    //       state    [HK*HK*NVH, n_seqs] f32 gathered recurrent rows
    //       log      [row, k_log*n_seqs] f32 gathered log rows (row = HK*n_kh + HK*NVH + 2*NVH; row s*k_log + t)
    //       n_replay [n_seqs] i32
    //     dst: [HK*HK*NVH, n_seqs] f32, the replayed state.
    //
    // (2) ggml_gdn_mix_replay: ggml_gdn_mix with the replay outputs. op params: [5] = k_log (K conv slots and
    //     K_log snapshot slots), [6] = 0. ssm_state is the output of (1). dst is a flat F32
    //       [ out VD*T*n_seqs | conv slots K*n_seqs*(CS*C) (slot-major: slot s, seq i at (s*n_seqs+i)*CS*C) |
    //         group0 n_seqs*D | group1 n_seqs*D | log n_seqs*L*row ]
    //     with K = k_log, L = min(T, K), D = HK*HV*NVH. group0 = final state; group1 = the state K tokens back
    //     when T > K (otherwise unused: the graph uses the output of (1)). Conv slot s = conv_input columns
    //     [max(0, T - s), +CS) with conv_input = [old state | tokens]. log rows hold, per seq and token of the last
    //     L tokens, k (n_kh heads of HK, post l2 norm), v (HV*NVH, post silu), g (NVH), beta (NVH, post sigmoid).
    //     The replay (1) must read the log before the log rows of (2) are written (they are a data dependency).
    GGML_API struct ggml_tensor * ggml_gdn_mix_replay_state(
            struct ggml_context * ctx,
            struct ggml_tensor  * state,
            struct ggml_tensor  * log,
            struct ggml_tensor  * n_replay,
            int32_t               n_kh,
            int32_t               hk,
            int32_t               k_log);

    GGML_API struct ggml_tensor * ggml_gdn_mix_replay(
            struct ggml_context * ctx,
            struct ggml_tensor  * qkv,
            struct ggml_tensor  * z,
            struct ggml_tensor  * beta_raw,
            struct ggml_tensor  * alpha,
            struct ggml_tensor  * conv_w,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * ssm_a,
            struct ggml_tensor  * norm_w,
            struct ggml_tensor  * conv_state,
            struct ggml_tensor  * ssm_state,
            int32_t               n_seq_tokens,
            int32_t               n_kh,
            int32_t               hk,
            float                 eps,
            int32_t               k_log);

    // fused qwen4exp MoE routing (ML8 decode path), replaces soft_max -> top_k -> get_rows -> sum_rows -> clamp -> div
    // and the shared-expert gate sigmoid. Gated by LLAMA_MOE_ROUTE_FUSED. The router logits are the router mul_mat
    // output, so the router weights are not re-read here.
    //   logits [E, T] f32 (row-contiguous);  shlog [1, T] f32 (shared gate logit, element stride nb[0] = 4)
    // dst is a flat F32 tensor of 2*K*T + T words: [ ids (K*T i32) | weights (K*T f32) | sg (T f32) ]. ids[t][k] is
    // the k-th expert in descending softmax order (ggml argsort DESC tie order), weights[t][k] the normalised route
    // weights, sg[t] = sigmoid(shlog[t]). Read the three parts with the views below.
    // op params: i32 [0] n_expert_used (K), [1] T. The CUDA backend supports E == 512 and K == 10 only.
    GGML_API struct ggml_tensor * ggml_moe_route_post(
            struct ggml_context * ctx,
            struct ggml_tensor  * logits,
            struct ggml_tensor  * shlog,
            int32_t               n_expert_used);

    GGML_API struct ggml_tensor * ggml_moe_route_post_ids(
            struct ggml_context * ctx,
            struct ggml_tensor  * route);     // I32 [K, T] view

    GGML_API struct ggml_tensor * ggml_moe_route_post_weights(
            struct ggml_context * ctx,
            struct ggml_tensor  * route);     // F32 [K, T] view

    GGML_API struct ggml_tensor * ggml_moe_route_post_shgate(
            struct ggml_context * ctx,
            struct ggml_tensor  * route);     // F32 [1, T] view

    // fused qwen4exp MoE tail (decode): out = shexp * sg + float(moe), sg broadcast over the embedding. Gated by
    // LLAMA_MOE_ROUTE_FUSED. Replaces cast(bf16 -> f32), mul(shexp, sg) and add(shexp, moe).
    //   moe [N, T] bf16 (or f32);  shexp [N, T] f32;  sg [1, T] f32 (sigmoid already applied)
    GGML_API struct ggml_tensor * ggml_moe_tail(
            struct ggml_context * ctx,
            struct ggml_tensor  * moe,
            struct ggml_tensor  * shexp,
            struct ggml_tensor  * sg);

    // Fused qwen4exp QSA (k-pool lightning indexer and attention prologue/epilogue), decode. Replaces the op chains
    // described in ggml-cuda/qsa-fused.cuh and scratch INTEGRATION.txt. Gated by LLAMA_QSA_FUSED.
    // Pool-query path, in order: qprep (writes the index K cache rows in place and returns the indexer queries),
    // then score, then select_mask. The score op takes qprep's output as a src, which keeps the order.
    //   qprep: kproj [128, T] f32; qproj [128, 4, T] f32; cache [128, N] f16 (written in place, row = cell);
    //          k_idxs [T] i64; pos4 [4*T] i32 (section-major); mem_tok [5*n_new] i32: [0, 4*n_new) new-token index of
    //          each member (-1 for old cells), then [4*n_new, 5*n_new) the rep cell of each entry (-1 for a pad entry);
    //          mem_cell [4*n_new] i32; ppos4 [4*ppos_stride] i32 (section-major, stride ppos_stride); wk, wq [128] f32.
    //          (GGML_MAX_SRC is 10: the rep cells travel inside mem_tok.)
    //          dst: qout f32 [128, 4, T].  op params: i32 [0] n_new, [1] n_rot, [2..5] sections, [6] ppos_stride;
    //          f32 [7] freq_base, [8] eps.
    //   score: cache [128, N] f16; pool_cells [n_pool] i32; qout [128, 4, T]; pool_vis [2T] f32 (starts, then ends);
    //          dst f32 [n_pool, T], -inf where not visible.  op params: i32 [0] n_pool.
    //   select_mask: score [n_pool, T] f32; pool_idxs [4, n_pool] i32; tail [3, T] i32;
    //          dst f16 [n_kv, T]: 0 on kept cells, -inf elsewhere.  op params: i32 [0] n_kv.
    //   prologue: qfull [12288, T] f32 (wq output); kfull [512, T] f32 (wk output); wqn, wkn [256] f32; pos4 [4*T] i32;
    //          dst: one flat f32 [12800*T]: qrot [256, 24, T] | gate [6144, T] | krot [256, 2, T] (sections contiguous).
    //          op params: i32 [0] n_rot, [1..4] sections; f32 [5] freq_base, [6] eps.
    //   epilogue: attn [6144, T] f32 (contiguous), gate [6144, T] f32 (contiguous); dst f32 [6144, T] = attn * sigmoid(gate).
    GGML_API struct ggml_tensor * ggml_qsa_pool_qprep(
            struct ggml_context * ctx,
            struct ggml_tensor  * kproj,
            struct ggml_tensor  * qproj,
            struct ggml_tensor  * cache,
            struct ggml_tensor  * k_idxs,
            struct ggml_tensor  * pos4,
            struct ggml_tensor  * mem_tok,
            struct ggml_tensor  * mem_cell,
            struct ggml_tensor  * ppos4,
            struct ggml_tensor  * wk,
            struct ggml_tensor  * wq,
            int32_t               n_new,
            int32_t               ppos_stride,
            float                 freq_base,
            int32_t               n_rot,
            const int32_t         sections[4],
            float                 eps);

    GGML_API struct ggml_tensor * ggml_qsa_score(
            struct ggml_context * ctx,
            struct ggml_tensor  * cache,
            struct ggml_tensor  * pool_cells,
            struct ggml_tensor  * qout,
            struct ggml_tensor  * pool_vis,
            int32_t               n_pool);

    GGML_API struct ggml_tensor * ggml_qsa_select_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * score,
            struct ggml_tensor  * pool_idxs,
            struct ggml_tensor  * tail_idxs,
            int32_t               n_kv);

    // returns the packed f32 [12800*T]; views: qrot = [0, 6144*T), gate = [6144*T, 12288*T), krot = [12288*T, 12800*T)
    GGML_API struct ggml_tensor * ggml_qsa_prologue(
            struct ggml_context * ctx,
            struct ggml_tensor  * qfull,
            struct ggml_tensor  * kfull,
            struct ggml_tensor  * wqn,
            struct ggml_tensor  * wkn,
            struct ggml_tensor  * pos4,
            int32_t               n_rot,
            const int32_t         sections[4],
            float                 freq_base,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_qsa_epilogue(
            struct ggml_context * ctx,
            struct ggml_tensor  * attn,
            struct ggml_tensor  * gate);

    // DFlash2 block-causal dynamic depthwise conv (one op for the draft's mul/add/pad chain):
    //   hidden  [H, T]            T = block_size * n_blocks, contiguous
    //   dynamic [n_groups*ks*2, T] per-token coefficients, layout [n_groups, ks, 2, T]
    //   base    [H, ks, 2]        static part of the taps
    // out[c, t] = sum_{tap < min(ks, block_size), tap <= t % block_size}
    //             (dynamic[c / group_size, tap, side, t] + base[c, tap, side]) * hidden[c, t - tap]
    GGML_API struct ggml_tensor * ggml_dflash_conv(
            struct ggml_context * ctx,
            struct ggml_tensor  * hidden,
            struct ggml_tensor  * dynamic,
            struct ggml_tensor  * base,
            int                   side,
            int                   group_size,
            int                   block_size);

    // Tensor-parallel allreduce between exactly two processes (rank 0 / rank 1),
    // each holding one partial sum of a row-parallel projection. Result has the
    // same type/shape as a: out = a_rank0 + a_rank1 (bf16 on the wire, summed in
    // rank order so both ranks are bit-identical). Runs on the GPU; the peer
    // exchange goes through host shared memory configured by the GGML_TP_* env
    // vars (see ggml-cuda/tp-allreduce.cu). Supported only by the CUDA/HIP backend.
    GGML_API struct ggml_tensor * ggml_tp_allreduce(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // ml8_4 wire pack (the expert-dispatch wire format, 18 bytes per 32 values, bit-identical to the
    // spine's CPU/GPU expert pack), run on the backend that holds `a`. a is contiguous f32 [n_embd, n_tokens]
    // with n_embd % 32 == 0; the result is GGML_TYPE_I8 [n_embd/32*18, n_tokens]: one packed row per token,
    // row-major, no padding. CUDA/HIP only (no CPU implementation: the CPU backend reports it unsupported).
    // GGML_OP_ML8_WIRE_PACK mode, op_params[0] (int32). 0 = ml8_4 blocks (ggml_ml8_wire_pack), 1 = bf16 values.
    // GGML_ML8_WIRE_MODE_FP8 (2): ggml_fp8_wire_pack(). op_params[1] = rot kind (0 none, 1 Kronecker), src[1] = h_a (F32 5x5 or NULL).
    enum ggml_ml8_wire_mode {
        GGML_ML8_WIRE_MODE_ML8_4 = 0,
        GGML_ML8_WIRE_MODE_BF16  = 1,
        GGML_ML8_WIRE_MODE_FP8   = 2,
    };

    GGML_API struct ggml_tensor * ggml_ml8_wire_pack(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // Same as ggml_ml8_wire_pack() for the bf16 expert wire (PIPE_HIDDEN_BF16): the result is GGML_TYPE_I8
    // [n_embd*2, n_tokens], row r = n_embd little-endian bf16 values, round-to-nearest-even with NaN quieting,
    // bit-identical to ggml_fp32_to_bf16_row(). CUDA/HIP only, like ggml_ml8_wire_pack().
    GGML_API struct ggml_tensor * ggml_bf16_wire_pack(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // Link codec fp8 (WP_LINK_CODEC_A=fp8): the MoE op's own x rotation + per-128 E4M3 quantisation (ml8moe::rot_quant_x),
    // run on the backend that holds `a`. a is contiguous f32 [2560, T]; h_a is F32 [5,5] (KRON) or NULL (rot_kind 0).
    // Result: GGML_TYPE_I8 [n + 4*(n/128), T], planar over the tensor: [T*n aq bytes | T*(n/128) f32 scales]. CUDA/HIP
    // (gfx12) only. GGML_OP_ML8_MOE_FFN accepts this carrier as x (bit-exact vs. the op rotating x itself).
    GGML_API struct ggml_tensor * ggml_fp8_wire_pack(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * h_a,
            int                   rot_kind);

    // TurboQuant Walsh-Hadamard Transform (O(d log d) rotation for KV cache compression)
    // Applies WHT rotation to 128-element groups along ne[0]: sign1 → butterfly → sign2 → normalize
    // direction: 0 = forward (signs1 → WHT → signs2), 1 = inverse (signs2 → WHT → signs1)
    GGML_API struct ggml_tensor * ggml_turbo_wht(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   direction,
            int                   group_size,    // 0 = auto (64 or 128 from ne[0])
            struct ggml_tensor  * scale);        // NULL = no InnerQ scaling

    // DSA lightning indexer
    //
    // q:       [n_embd_idx, n_head_idx, n_batch, ne3 ]
    // k:       [n_embd_idx, 1,          n_kv,    ne3 ]
    // weights: [n_head_idx, n_batch,    1,       ne3 ] !! prescaled !!
    // mask:    [n_kv,       n_batch,    1,       ne33] !! f16 !!
    //      or  [1,          n_batch,    1,       ne33] i32: keys visible to each token
    //          (keys below it are added 0, the rest -inf -- a causal mask without the n_kv width)
    // res:     [n_kv,       n_batch,    1,       ne3 ]
    //
    // broadcast:
    //   ne3 % ne33 == 0
    //
    GGML_API struct ggml_tensor * ggml_lightning_indexer(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * weights,
            struct ggml_tensor  * mask);

    // DeepSeek V4 hyper-connections (ref. https://arxiv.org/pdf/2512.24880)
    // In short these operations are replacements for the original residual connection (x = transformer(x) + x)
    // using a richer representation through streams.
    //
    // hc_comb: mixes [(2 + hc)*hc, n_tokens], scale [3], base [(2 + hc)*hc]
    //          -> [dst_hc, src_hc, n_tokens]
    // logits[dst, src, t] = mixes[2*hc + dst + hc*src, t]*scale[2]
    //                         + base[2*hc + dst + hc*src]
    // Softmax over dst, add eps, normalize over src, then repeat normalization
    // over dst followed by src for iterations 1 through n_iter - 1.
    GGML_API struct ggml_tensor * ggml_dsv4_hc_comb(
            struct ggml_context * ctx,
            struct ggml_tensor  * mixes,
            struct ggml_tensor  * scale,
            struct ggml_tensor  * base,
            float                 eps,
            int32_t               n_iter);

    // hc_pre: x [n_embd, hc, n_tokens], weights [hc, n_tokens] -> [n_embd, n_tokens]
    //   result[i, t] = sum_h x[i, h, t]*weights[h, t]
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * weights);

    // hc_pre with a per-element gate (Qwen3.8-Flash-Next): gate [n_embd, hc, n_tokens]
    //   result[i, t] = scale*sum_h x[i, h, t]*sigmoid(gate[i, h, t])
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre_gated(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * gate,
            float                 scale);

    // Hyper-connection read split in two (qwen4exp WP_QWEN4EXP_HC_FUSE). Per token t, with n = res->ne[0],
    // hc = res->ne[1], HN = n*hc, lr = w_down->ne[1]:
    //   xn = norm_w * res / rms_per_stream(res, eps)  (flat index k = s*n + i, all hc streams)
    //   dst[j] = silu((1/hc) * w_down^T xn) for j < lr; dst[lr + c] = (1/hc) * w_inject^T xn for c < hc.
    //   inject_activated: dst[lr + c] = 2 * sigmoid((1/hc) * w_inject^T xn) instead (the graph then skips its own
    //   sigmoid and scale-2 on the inject). Set by qwen4exp when WP_HC_FUSE_IMPL=radiance.
    // res: f32 [n, hc, T] (views ok); norm_w: f32 [n, hc]; w_down: [HN, lr]; w_inject: [HN, hc] (any dequant type).
    // Returns f32 [lr + hc, T].
    GGML_API struct ggml_tensor * ggml_hc_read_down(
            struct ggml_context * ctx,
            struct ggml_tensor  * res,
            struct ggml_tensor  * norm_w,
            struct ggml_tensor  * w_down,
            struct ggml_tensor  * w_inject,
            float                 eps,
            bool                  inject_activated);

    // Second half: mixed[i] = (1/hc) * sum_s sigmoid(w_up^T d)[s*n+i] * xn[s*n+i], with d = down[0:lr] (silu applied).
    // down: f32 [lr + hc, T] from ggml_hc_read_down; res, norm_w as above; w_up: [lr, HN]. Returns f32 [n, T].
    GGML_API struct ggml_tensor * ggml_hc_read_mix(
            struct ggml_context * ctx,
            struct ggml_tensor  * down,
            struct ggml_tensor  * res,
            struct ggml_tensor  * norm_w,
            struct ggml_tensor  * w_up,
            float                 eps);

    // hc_post: x [n_embd, n_tokens], residual [n_embd, hc, n_tokens],
    //          post [hc, n_tokens], comb [dst_hc, src_hc, n_tokens]
    //          -> [n_embd, hc, n_tokens]
    //   result[i, dst, t] = x[i, t]*post[dst, t]
    //                       + sum_src residual[i, src, t]*comb[dst, src, t]
    //   comb == NULL uses the identity: result[i, dst, t] = x[i, t]*post[dst, t] + residual[i, dst, t]
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_post(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * residual,
            struct ggml_tensor  * post,
            struct ggml_tensor  * comb);

    // top-k sparse attention mask: keep the mask cells of the live picks and the extra cells, set the rest to -inf
    //
    // mask:   [n_kv,    m1,  m2,  m3]  f16 or f32, broadcast to the rows of top_k
    // top_k:  [n_top,   ne1, ne2, ne3] i32, picks of each row
    // score:  [n_pick,  ne1, ne2, ne3] f32, can be NULL: a pick is live when its score is above -inf, else every pick is live
    // blocks: [n_blk,   n_pick]        i32, can be NULL: the member cells of each pick, else a pick is a cell
    // extra:  [n_extra, ne1, ne2, ne3] i32, can be NULL: cells of each row kept without a pick
    // res:    [n_kv,    ne1, ne2, ne3] same type as mask
    //
    // res[c, i] = mask[c, i % m] when c is a cell of a live pick of row i or an extra cell of row i, else -inf
    // picks and cells out of range are skipped
    //
    GGML_API struct ggml_tensor * ggml_top_k_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * top_k,
            struct ggml_tensor  * score,
            struct ggml_tensor  * blocks,
            struct ggml_tensor  * extra);

    // custom operators

    typedef void (*ggml_custom1_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, int ith, int nth, void * userdata);
    typedef void (*ggml_custom2_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata);
    typedef void (*ggml_custom3_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, const struct ggml_tensor * b, const struct ggml_tensor * c, int ith, int nth, void * userdata);

#define GGML_N_TASKS_MAX (-1)
    // n_tasks == GGML_N_TASKS_MAX means to use max number of tasks

    GGML_API struct ggml_tensor * ggml_map_custom1(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            ggml_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom1_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            ggml_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom2(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            ggml_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom2_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            ggml_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom3(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            ggml_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom3_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            ggml_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    typedef void (*ggml_custom_op_t)(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    GGML_API struct ggml_tensor * ggml_custom_4d(
            struct ggml_context * ctx,
            enum ggml_type        type,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            struct ggml_tensor ** args,
            int                   n_args,
            ggml_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_custom_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor ** args,
            int                   n_args,
            ggml_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    // Busy-wait operator for scheduling and backend testing.
    GGML_API struct ggml_tensor * ggml_sleep(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // wait after this tensor has executed, return value is simply a full view of this tensor
            int32_t               us); // amount of time to wait in microseconds

    // loss function

    GGML_API struct ggml_tensor * ggml_cross_entropy_loss(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // logits
            struct ggml_tensor  * b); // labels

    GGML_API struct ggml_tensor * ggml_cross_entropy_loss_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // logits
            struct ggml_tensor  * b,  // labels
            struct ggml_tensor  * c); // gradients of cross_entropy_loss result

    // AdamW optimizer step
    // Paper: https://arxiv.org/pdf/1711.05101v3.pdf
    // PyTorch: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    GGML_API struct ggml_tensor * ggml_opt_step_adamw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * m,
            struct ggml_tensor  * v,
            struct ggml_tensor  * adamw_params); // parameters such as the learning rate

    // stochastic gradient descent step (with weight decay)
    GGML_API struct ggml_tensor * ggml_opt_step_sgd(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * sgd_params); // alpha, weight decay

    // build forward multiple tensors and select one of them for computing
    // this is useful for creating graphs that have constant topology but compute different things based on the input
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    //
    // nodes:
    //   | - build forward into the graph but do not compute
    //   c - build forward into the graph and compute
    //
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //   [0  1  ... idx ...  n-1]        <-- ggml_build_forward_select(..., n, idx)
    //               c
    //               c
    //
    // example:
    //   struct ggml_tensor * curs[3];
    //
    //   curs[0]  = compute0(...);
    //   curs[1]  = compute1(...);
    //   curs[2]  = compute2(...);
    //
    //   int idx = select_branch(some_input);
    //
    //   struct ggml_tensor * out = ggml_build_forward_select(cgraph, curs, 3, idx);
    //
    GGML_API struct ggml_tensor * ggml_build_forward_select(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor ** tensors,
            int                   n_tensors,
            int                   idx);

    GGML_API void ggml_build_forward_expand(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor  * tensor);

    // add the tensor and its parents to the graph without marking them for compute
    // the flag is set later, when the tensor is reached from a node that computes
    GGML_API void ggml_build_forward_order(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor  * tensor);

    GGML_API void ggml_build_backward_expand(
            struct ggml_context *  ctx,        // context for gradient computation
            struct ggml_cgraph  *  cgraph,
            struct ggml_tensor  ** grad_accs);

    // graph allocation in a context
    GGML_API struct ggml_cgraph * ggml_new_graph       (struct ggml_context * ctx); // size = GGML_DEFAULT_GRAPH_SIZE, grads = false
    GGML_API struct ggml_cgraph * ggml_new_graph_custom(struct ggml_context * ctx, size_t size, bool grads);
    GGML_API struct ggml_cgraph * ggml_graph_dup       (struct ggml_context * ctx, struct ggml_cgraph * cgraph, bool force_grads);
    GGML_API void                 ggml_graph_cpy       (struct ggml_cgraph * src, struct ggml_cgraph * dst);
    GGML_API void                 ggml_graph_reset     (struct ggml_cgraph * cgraph); // set regular grads + optimizer momenta to 0, set loss grad to 1
    GGML_API void                 ggml_graph_clear     (struct ggml_cgraph * cgraph);

    GGML_API int                   ggml_graph_size   (struct ggml_cgraph * cgraph);
    GGML_API struct ggml_tensor *  ggml_graph_node   (struct ggml_cgraph * cgraph, int i); // if i < 0, returns nodes[n_nodes + i]
    GGML_API struct ggml_tensor ** ggml_graph_nodes  (struct ggml_cgraph * cgraph);
    GGML_API int                   ggml_graph_n_nodes(struct ggml_cgraph * cgraph);

    GGML_API void   ggml_graph_add_node(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor);

    GGML_API size_t ggml_graph_overhead(void);
    GGML_API size_t ggml_graph_overhead_custom(size_t size, bool grads);

    GGML_API struct ggml_tensor * ggml_graph_get_tensor  (const struct ggml_cgraph * cgraph, const char * name);
    GGML_API struct ggml_tensor * ggml_graph_get_grad    (const struct ggml_cgraph * cgraph, const struct ggml_tensor * node);
    GGML_API struct ggml_tensor * ggml_graph_get_grad_acc(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node);

    // print info and performance information for the graph
    GGML_API void ggml_graph_print(const struct ggml_cgraph * cgraph);

    // dump the graph into a file using the dot format
    GGML_API void ggml_graph_dump_dot(const struct ggml_cgraph * gb, const struct ggml_cgraph * cgraph, const char * filename);

    // TODO these functions were sandwiched in the old optimization interface, is there a better place for them?
    typedef void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    GGML_API void ggml_log_get(ggml_log_callback * log_callback, void ** user_data);
    GGML_API void ggml_log_set(ggml_log_callback   log_callback, void *  user_data);

    GGML_API struct ggml_tensor * ggml_set_zero(struct ggml_tensor * tensor);

    //
    // quantization
    //

    // - ggml_quantize_init can be called multiple times with the same type
    //   it will only initialize the quantization tables for the first call or after ggml_quantize_free
    //   automatically called by ggml_quantize_chunk for convenience
    //
    // - ggml_quantize_free will free any memory allocated by ggml_quantize_init
    //   call this at the end of the program to avoid memory leaks
    //
    // note: these are thread-safe
    //
    GGML_API void ggml_quantize_init(enum ggml_type type);
    GGML_API void ggml_quantize_free(void);

    // some quantization type cannot be used without an importance matrix
    GGML_API bool ggml_quantize_requires_imatrix(enum ggml_type type);

    // calls ggml_quantize_init internally (i.e. can allocate memory)
    GGML_API size_t ggml_quantize_chunk(
            enum ggml_type   type,
               const float * src,
                      void * dst,
                   int64_t   start,
                   int64_t   nrows,
                   int64_t   n_per_row,
               const float * imatrix);

#ifdef __cplusplus
    // restrict not standard in C++
#    if defined(__GNUC__)
#        define GGML_RESTRICT __restrict__
#    elif defined(__clang__)
#        define GGML_RESTRICT __restrict
#    elif defined(_MSC_VER)
#        define GGML_RESTRICT __restrict
#    else
#        define GGML_RESTRICT
#    endif
#else
#    if defined (_MSC_VER) && (__STDC_VERSION__ < 201112L)
#        define GGML_RESTRICT __restrict
#    else
#        define GGML_RESTRICT restrict
#    endif
#endif
    typedef void (*ggml_to_float_t)  (const void  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
    typedef void (*ggml_from_float_t)(const float * GGML_RESTRICT x, void  * GGML_RESTRICT y, int64_t k);

    // TODO: deprecate struct definition from the public API, replace with functions [TAG_GGML_AVOID_PUBLIC_STRUCTS]
    struct ggml_type_traits {
        const char             * type_name;
        int64_t                  blck_size;
        int64_t                  blck_size_interleave; // interleave elements in blocks
        size_t                   type_size;
        bool                     is_quantized; // whether it's a block-quantized data-type
        //bool                     needs_scale; // add this flag in the next update [TAG_GGML_VERSION_MAJOR_UPDATE]
        ggml_to_float_t          to_float;
        ggml_from_float_t        from_float_ref;
    };

    GGML_API const struct ggml_type_traits * ggml_get_type_traits(enum ggml_type type);

    // ggml threadpool
    // TODO: currently, only a few functions are in the base ggml API, while the rest are in the CPU backend
    // the goal should be to create an API that other backends can use move everything to the ggml base

    // scheduling priorities
    enum ggml_sched_priority {
        GGML_SCHED_PRIO_LOW = -1,
        GGML_SCHED_PRIO_NORMAL,
        GGML_SCHED_PRIO_MEDIUM,
        GGML_SCHED_PRIO_HIGH,
        GGML_SCHED_PRIO_REALTIME
    };

    // threadpool params
    // Use ggml_threadpool_params_default() or ggml_threadpool_params_init() to populate the defaults
    // TODO: deprecate struct definition from the public API, replace with functions [TAG_GGML_AVOID_PUBLIC_STRUCTS]
    struct ggml_threadpool_params {
        bool                cpumask[GGML_MAX_N_THREADS]; // mask of cpu cores (all-zeros means use default affinity settings)
        int                 n_threads;                   // number of threads
        enum ggml_sched_priority prio;                   // thread priority
        uint32_t            poll;                        // polling level (0 - no polling, 100 - aggressive polling)
        bool                strict_cpu;                  // strict cpu placement
        bool                paused;                      // start in paused state
    };

    struct ggml_threadpool;     // forward declaration, see ggml.c

    typedef struct ggml_threadpool * ggml_threadpool_t;

    GGML_API struct ggml_threadpool_params ggml_threadpool_params_default(int n_threads);
    GGML_API void                          ggml_threadpool_params_init   (struct ggml_threadpool_params * p, int n_threads);
    GGML_API bool                          ggml_threadpool_params_match  (const struct ggml_threadpool_params * p0, const struct ggml_threadpool_params * p1);

#ifdef  __cplusplus
}
#endif
