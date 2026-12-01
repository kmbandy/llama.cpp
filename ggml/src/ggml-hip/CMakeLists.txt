if (NOT EXISTS $ENV{ROCM_PATH})
    if (NOT EXISTS /opt/rocm)
        set(ROCM_PATH /usr)
    else()
        set(ROCM_PATH /opt/rocm)
    endif()
else()
    set(ROCM_PATH $ENV{ROCM_PATH})
endif()

list(APPEND CMAKE_PREFIX_PATH  ${ROCM_PATH})
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib64/cmake")

if (NOT DEFINED CMAKE_HIP_FLAGS_DEBUG)
    set(CMAKE_HIP_FLAGS_DEBUG "-g -Xarch_device -O2 -Xarch_host -O0")
endif()

# CMake on Windows doesn't support the HIP language yet
if (WIN32)
    set(CXX_IS_HIPCC TRUE)
else()
    string(REGEX MATCH "hipcc(\.bat)?$" CXX_IS_HIPCC "${CMAKE_CXX_COMPILER}")
endif()

if (CXX_IS_HIPCC)
    if (LINUX)
        if (NOT ${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
            message(WARNING "Only LLVM is supported for HIP, hint: CXX=/opt/rocm/llvm/bin/clang++")
        endif()

        message(WARNING "Setting hipcc as the C++ compiler is legacy behavior."
                " Prefer setting the HIP compiler directly. See README for details.")
    endif()
else()
    # Forward (AMD)GPU_TARGETS to CMAKE_HIP_ARCHITECTURES.
    if(AMDGPU_TARGETS AND NOT GPU_TARGETS)
        set(GPU_TARGETS ${AMDGPU_TARGETS})
    endif()
    if(GPU_TARGETS AND NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    endif()
    cmake_minimum_required(VERSION 3.21)
    enable_language(HIP)
endif()

# Guard: HIP host code MUST be compiled with the ROCm-bundled clang++. Building
# with GCC silently produces a binary that runs ~40% slower on the host hot path
# (kernel dispatch, batch prep, server loop). See the 2026-05-18 build-config
# drift incident in mad-lab notes.
if (NOT CXX_IS_HIPCC)
    if (NOT "${CMAKE_CXX_COMPILER_ID}" STREQUAL "Clang")
        message(FATAL_ERROR
            "GGML_HIP=ON requires a Clang C++ compiler (got '${CMAKE_CXX_COMPILER_ID}' "
            "at '${CMAKE_CXX_COMPILER}'). Reconfigure with "
            "-DCMAKE_CXX_COMPILER=${ROCM_PATH}/llvm/bin/clang++.")
    endif()
    get_filename_component(_ggml_hip_cxx_real "${CMAKE_CXX_COMPILER}" REALPATH)
    string(FIND "${_ggml_hip_cxx_real}" "${ROCM_PATH}" _ggml_hip_cxx_match)
    if (_ggml_hip_cxx_match EQUAL -1)
        message(FATAL_ERROR
            "GGML_HIP=ON requires the ROCm-bundled clang++; got "
            "'${CMAKE_CXX_COMPILER}' (resolved '${_ggml_hip_cxx_real}') which is "
            "not under ROCM_PATH '${ROCM_PATH}'. Reconfigure with "
            "-DCMAKE_CXX_COMPILER=${ROCM_PATH}/llvm/bin/clang++.")
    endif()
endif()

find_package(hip     REQUIRED)
find_package(hipblas REQUIRED)
find_package(rocblas REQUIRED)

if (GGML_HIP_RCCL)
    find_package(rccl REQUIRED)
endif()

if (${hip_VERSION} VERSION_LESS 6.3)
    message(FATAL_ERROR "At least ROCM/HIP V6.3 is required")
endif()

message(STATUS "HIP and hipBLAS found")

file(GLOB   GGML_HEADERS_ROCM "../ggml-cuda/*.cuh")
list(APPEND GGML_HEADERS_ROCM "../../include/ggml-cuda.h")

file(GLOB   GGML_SOURCES_ROCM "../ggml-cuda/*.cu")
# hc-fuse/: GGML_OP_HC_READ_DOWN / _MIX (self-contained kernels + adapter, shared with the CUDA build).
file(GLOB   GGML_SOURCES_ROCM_HC_FUSE "../ggml-cuda/hc-fuse/*.cu")
list(APPEND GGML_SOURCES_ROCM ${GGML_SOURCES_ROCM_HC_FUSE})
# The Inkling/RDNA4 fast-path kernels (inkling/, rdna4-fast/, dspark-fast/, dflash2-fast/) use gfx12 WMMA and
# fp8-conversion builtins with no other-arch fallback, so -- like the ml8-4 MoE kernels below -- they are built
# only when EVERY requested offload arch is gfx12xx. Otherwise GGML_HIP_INKLING stays undefined, the proc tables
# in ggml-cuda.cu are compiled out and the engine (RDNA4_INKLING_FAST=1) fails closed with "kernel missing".
set(_inkling_targets ${AMDGPU_TARGETS} ${GPU_TARGETS})
set(GGML_HIP_INKLING_DEFAULT OFF)
if (_inkling_targets)
    set(GGML_HIP_INKLING_DEFAULT ON)
    foreach(_t IN LISTS _inkling_targets)
        if (NOT _t MATCHES "^gfx12")
            set(GGML_HIP_INKLING_DEFAULT OFF)
        endif()
    endforeach()
endif()
option(GGML_HIP_INKLING "Build the Inkling/RDNA4 fast-path kernels (gfx12 only)" ${GGML_HIP_INKLING_DEFAULT})
if (GGML_HIP_INKLING)
    # inkling/: Inkling-2 fast path kernels (ik-*.cu) and the engine's kernel/runtime proc table (ik-engine-misc.cu).
    # Exposed to libllama through ggml_backend_reg_get_proc_address (see ik_proc_address in ggml-cuda.cu).
    file(GLOB   GGML_SOURCES_ROCM_INKLING "../ggml-cuda/inkling/*.cu")
    list(APPEND GGML_SOURCES_ROCM ${GGML_SOURCES_ROCM_INKLING})
    # rdna4-fast/: model-independent RDNA4 fast-path kernel library (rfp_*: WMMA GEMV, ML8 repack, grouped WMMA MoE),
    # shared by the dedicated model engines; exposed through rfp_proc_address (ggml-cuda.cu).
    file(GLOB   GGML_SOURCES_ROCM_RFP "../ggml-cuda/rdna4-fast/*.cu")
    list(APPEND GGML_SOURCES_ROCM ${GGML_SOURCES_ROCM_RFP})

    # dspark-fast/: DSpark drafter draft step on the inkling/rdna4 engine kernels (DSPARK_FAST=1). Exposed through
    # dspark_fast_proc_address (ggml-cuda.cu). Needs a cmake reconfigure: the file(GLOB) above only runs at configure time.
    file(GLOB   GGML_SOURCES_ROCM_DSPARK_FAST "../ggml-cuda/dspark-fast/*.cu")
    list(APPEND GGML_SOURCES_ROCM ${GGML_SOURCES_ROCM_DSPARK_FAST})

    # dflash2-fast/: DFlash 2 drafter block kernels and whole-step draft / context entry points on the inkling engine
    # GEMV. Exposed through dflash2_fast_proc_address (ggml-cuda.cu). Needs a cmake reconfigure (file(GLOB) at configure time).
    file(GLOB   GGML_SOURCES_ROCM_DFLASH2_FAST "../ggml-cuda/dflash2-fast/*.cu")
    list(APPEND GGML_SOURCES_ROCM ${GGML_SOURCES_ROCM_DFLASH2_FAST})
    add_compile_definitions(GGML_HIP_INKLING=1)
else()
    message(STATUS "GGML_HIP_INKLING: off (needs every offload arch to be gfx12)")
endif()
# ml8-4 fused MoE op kernels (GGML_OP_ML8_MOE_FFN, ggml-cuda/ml8-moe/). HIP-only (hip_runtime.h), so
# they are added here and not to ggml-cuda/CMakeLists.txt, whose CUDA build would not compile them.
# The kernels use gfx12 WMMA and fp8-conversion builtins, so they are built only when EVERY
# requested offload arch is gfx12xx (a mixed list would fail on the non-gfx12 pass). Otherwise the
# op is compiled out and ggml_cuda supports_op reports it unsupported (the expert worker's moe_v1
# arm then fails closed instead of running anything).
set(_ml8_moe_targets ${AMDGPU_TARGETS} ${GPU_TARGETS})
set(GGML_HIP_ML8_MOE_DEFAULT OFF)
if (_ml8_moe_targets)
    set(GGML_HIP_ML8_MOE_DEFAULT ON)
    foreach(_t IN LISTS _ml8_moe_targets)
        if (NOT _t MATCHES "^gfx12")
            set(GGML_HIP_ML8_MOE_DEFAULT OFF)
        endif()
    endforeach()
endif()
option(GGML_HIP_ML8_MOE "Build the fused ml8-4 MoE FFN kernels (gfx12 only)" ${GGML_HIP_ML8_MOE_DEFAULT})
if (GGML_HIP_ML8_MOE)
    file(GLOB   GGML_SOURCES_ROCM_ML8_MOE "../ggml-cuda/ml8-moe/*.cu")
    file(GLOB   GGML_HEADERS_ROCM_ML8_MOE "../ggml-cuda/ml8-moe/*.cuh")
    list(APPEND GGML_SOURCES_ROCM ${GGML_SOURCES_ROCM_ML8_MOE})
    list(APPEND GGML_HEADERS_ROCM ${GGML_HEADERS_ROCM_ML8_MOE})
    add_compile_definitions(GGML_HIP_ML8_MOE)
endif()
# MAD-305 Phase 5: hand-written gfx1201 WMMA "trfeed" block-scale GEMM for
# GGML_TYPE_ML8_FP8 (rdna4_fp8_gemm/RESULT.md). Not picked up by the *.cu glob
# above (lives under aiter-integration/rdna4_fp8_gemm/ with a .hip extension,
# matching this repo's convention for the other hand-written kernels in that
# dir). Compiled unconditionally -- it has no Triton/AITER dependency of its
# own (only ml8.cu's USE of the GEMM dispatch is gated on GGML_HIP_AITER, to
# match the existing FP8_B128 dispatch shape); its production kernel body is
# internally guarded with `#if defined(__gfx1201__)` so other offload-arch
# device-code passes in the same fat binary (e.g. gfx1030) compile it down to
# an inert stub instead of failing on an unknown gfx12 matrix-core intrinsic.
list(APPEND GGML_SOURCES_ROCM
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_blockscale.hip)
# MAD-305 Phase 5 (round 3): production entry point for the FROZEN Phase-1
# "trfeed" kernel (rdna4_gemm_fp8_trfeed, gemm_capi.h) -- the kernel GGML_OP_
# FP8_MUL_MAT's HIP dispatch (ml8.cu) now uses by default; gemm_blockscale.hip
# above stays in the build (its rdna4_[un]preshuffle_b_ml8fp8 byte-shuffle
# helpers are still reused here) but its two in-loop-scale-fold GEMM kernels
# are no longer called from ml8.cu's default dispatch (abandoned, RESULT.md
# Phase 2/gemm_capi.h). Same gfx1201-only / other-arch-stub guard convention.
list(APPEND GGML_SOURCES_ROCM
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_trfeed_prod.hip)
# MAD-305 ML8_4 (4.5 bpw) decode + prefill entry points (gemm_capi.h's
# "ML8_4 decode + prefill" section) -- now the DEFAULT dispatch for dense
# GGML_TYPE_ML8_4 weights on gfx1201 (ml8.cu's ML8_4_LAYOUT_RDNA4_TRFEED,
# MT_ML8_4_LAYOUT=triton opts back into the old Triton path). Same
# gfx1201-only / other-arch-stub guard convention as gemm_trfeed_prod.hip
# above; reuses the UNCHANGED frozen fp8 trfeed kernel (gemm_trfeed_prod.hip,
# already in this list) for its prefill path via rdna4_expand_ml84_to_trfeed.
list(APPEND GGML_SOURCES_ROCM
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_prod.hip)
# ML8_4 decode-band GEMM v2 (task brief: "a new decode-band GEMM for ml8-4
# weights ... replacing gemm_ml84_trfeed_splitk<32,1,*>"). NOT wired into
# ml8.cu by this task -- a separate wiring task substitutes
# rdna4_gemm_ml84_decode_v2 (gemm_ml84_decode_v2.h) for the
# rdna4_gemm_ml84_trfeed_decode_splitk call site. Same gfx1201-only /
# other-arch-stub guard convention as gemm_ml84_prod.hip above; reuses
# bench/trfeed_ml84_kernels.h's ml84_lut_gather4/ml84_expand_frag and
# bench/ml84_trfeed_layout.h's ml84_tile_nib_base UNCHANGED (see
# gemm_ml84_decode_v2.hip's header comment), so it needs the exact same
# `-I` (this directory) gemm_ml84_prod.hip already gets below.
list(APPEND GGML_SOURCES_ROCM
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.hip)
# ML8_4 prefill GEMM ported from radiance's atiled MXFP4xFP8 kernel
# (gemm_ml84_radiance.h/.hip -- see that header's own comment for the port
# provenance and the ml8-4 numerics adaptation). Wired into ml8.cu's prefill
# dispatch behind MT_ML8_4_PREFILL_RADIANCE (default 0 = unused; the
# expand+gemm_fp8_trfeed path above is untouched). Same gfx1201-only /
# other-arch-stub guard convention and `-I` (this directory) requirement as
# gemm_ml84_prod.hip / gemm_ml84_decode_v2.hip above.
list(APPEND GGML_SOURCES_ROCM
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_radiance.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/radiance_quant.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_mxfp4_radiance.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance_moe.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance_prefill.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_repack.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_align.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml8fp8_moe.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_repack.hip)

# ML8_3 (3-bit weight) decode-band and radiance GEMMs (gemm_ml83_decode.h/.hip,
# gemm_ml83_radiance.h/.hip). Same gfx1201-only / other-arch-stub guard convention and
# `-I` (this directory) requirement as the ML8_4 kernels above. Wired into
# ggml-cuda/ml8_3_decode.cu (decode) and ml8_3_prefill.cu (interim prefill).
list(APPEND GGML_SOURCES_ROCM
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml83_decode.hip
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml83_radiance.hip)

# R4D vendored attention kernels (ggml-cuda/r4d/, see r4d/README-ORIGIN.txt for provenance --
# radiance-libr4d commit b9e42ab-rx6). fp8-KV and bf16-KV paged, causal, GQA-6 attention at
# head_dim 256: r4d_attn_{prefill,decode}_h256_gqa6_{fp8kv,bf16kv} plus
# r4d_attn_decode_h256_gqa6_scratch_bytes / r4d_attn_dims. Reachable from other ggml-cuda
# translation units through ggml-cuda/r4d/ggml-r4d.h, which also declares
# ggml_cuda_r4d_available() (true only when this is compiled in AND the current device is
# gfx1201). Compiled ONLY for gfx1201, both because the vendored kernels are hand-tuned for
# exactly that WMMA ISA (they reject anything else at the call site, but there is no reason to
# pay the compile time or fat-binary size for an arch that can never dispatch into them) and
# because gfx1201 is the only arch this vendoring has been validated against.
#
# Default ON iff gfx1201 is one of the requested offload archs (AMDGPU_TARGETS is what the
# CMAKE_HIP_ARCHITECTURES forwarding above reads; GPU_TARGETS is its CMake-native alias -- check
# both, matching the forwarding logic itself). GGML_HIP_R4D can still be forced OFF explicitly, or
# forced ON, but forcing it ON without gfx1201 in the arch list is refused below: r4d_attn_paged_
# h256_gqa6.hip has no other-arch stub (unlike the rdna4_fp8_gemm units above, whose production
# kernel bodies are individually `#if defined(__gfx1201__)`-guarded) and would either fail to
# build or build dead code for an offload target gfx1201-only WMMA intrinsics don't exist on.
set(_r4d_targets "${AMDGPU_TARGETS}${GPU_TARGETS}")
if (_r4d_targets MATCHES "gfx1201")
    set(GGML_HIP_R4D_DEFAULT ON)
else()
    set(GGML_HIP_R4D_DEFAULT OFF)
endif()
option(GGML_HIP_R4D "Enable vendored R4D fp8/bf16-KV paged attention kernels (gfx1201 only)" ${GGML_HIP_R4D_DEFAULT})
if (GGML_HIP_R4D)
    if (NOT _r4d_targets MATCHES "gfx1201")
        message(FATAL_ERROR
            "GGML_HIP_R4D=ON but gfx1201 is not in AMDGPU_TARGETS/GPU_TARGETS "
            "('${AMDGPU_TARGETS}' / '${GPU_TARGETS}'). The vendored R4D kernels are compiled "
            "only for gfx1201 and have no stub for other architectures. Add gfx1201 to the "
            "offload-arch list or reconfigure with -DGGML_HIP_R4D=OFF.")
    endif()
    list(APPEND GGML_SOURCES_ROCM
        ../ggml-cuda/r4d/r4d_attn_paged_h256_gqa6.hip
        # gqa 12, page 1, turbo4kv decode: per-query QSA sparse attention (fattn-r4d-sel.cu)
        ../ggml-cuda/r4d/r4d_attn_paged_h256_gqa12_bs1.hip
        # Gated DeltaNet: the two kernels mt_gdn_r4d.cu (ggml-cuda/, globbed above) actually calls
        # -- kkt_solve (the chunk KKT preamble) and chunk_scan (the WY-transform chunked scan
        # itself). See mt_gdn_r4d.cu's header comment for the ggml<->libr4d ABI mapping and why
        # the conv/gate-prep, gated-rmsnorm and recurrent_update kernels are not vendored here:
        # none of them map 1:1 onto GGML_OP_GATED_DELTA_NET's tensor boundary without graph
        # changes or per-layer weights (A_log/dt_bias) this op's srcs don't carry.
        ../ggml-cuda/r4d/r4d_gdn_kkt_solve_k128_c64_bf16.hip
        ../ggml-cuda/r4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip
        # The remaining libr4d GDN units are vendored as-is too so the whole library is linkable
        # (tests/test-r4d-gdn exercises recurrent_update directly).
        ../ggml-cuda/r4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip
        ../ggml-cuda/r4d/r4d_gdn_conv_w4_h128_bf16.hip
        ../ggml-cuda/r4d/r4d_gdn_gated_rmsnorm_h128_bf16.hip
        ../ggml-cuda/r4d/r4d_gdn_fused_update_w4k128v128.hip)
    add_compile_definitions(GGML_HIP_R4D)
    # Upstream (r4d/build.sh) compiles this unit with:
    #   -O3 -std=c++17 -fPIC --offload-arch=gfx1201 -Wno-unused-result -ffp-contract=off
    # -O3 / -std=c++17 / -fPIC / --offload-arch already match what the rest of ggml-hip's build
    # uses (CMAKE_BUILD_TYPE=Release, CMAKE_CXX_STANDARD 17 set in ggml/CMakeLists.txt, shared
    # libs implying -fPIC, CMAKE_HIP_ARCHITECTURES from AMDGPU_TARGETS) so nothing extra is
    # needed for those. -Wno-unused-result is harmless and applied below for parity.
    # -ffp-contract=off is NOT applied: it exists upstream only for the quantized all-reduce unit
    # (r4d_ar_oneshot_2rank_wht6.hip, not vendored here) whose correctness depends on FMA NOT
    # merging two independently-scaled products; the attention kernels have no such site, so
    # applying it here would just forgo FMA contraction on this TU's ordinary float math for no
    # reason. Left off to match the rest of ggml-hip, which does not set it either.
    # 2026-09-19 (chain 258 rocprof): the comment above assumed CMAKE_BUILD_TYPE=Release, but
    # build-hip is RelWithDebInfo (-O2 -g), so every vendored unit was compiled at -O2 while
    # radiance's r4d.so is -O3 -- and r4d/build.sh builds the chunk_scan unit with -mcumode
    # ("60 KB LDS per workgroup, tuned and validated with one workgroup per CU"), which was
    # never carried over. Identical kernels measured 1.5x (attention) / 2.5x (chunk_scan)
    # slower in our binary than in radiance's trace. Pin the upstream flags explicitly.
    set_source_files_properties(../ggml-cuda/r4d/r4d_attn_paged_h256_gqa6.hip
        PROPERTIES COMPILE_OPTIONS "-O3;-Wno-unused-result")
    set_source_files_properties(
        ../ggml-cuda/r4d/r4d_gdn_kkt_solve_k128_c64_bf16.hip
        ../ggml-cuda/r4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip
        ../ggml-cuda/r4d/r4d_gdn_conv_w4_h128_bf16.hip
        ../ggml-cuda/r4d/r4d_gdn_gated_rmsnorm_h128_bf16.hip
        ../ggml-cuda/r4d/r4d_gdn_fused_update_w4k128v128.hip
        PROPERTIES COMPILE_OPTIONS "-O3;-Wno-unused-result")
    set_source_files_properties(
        ../ggml-cuda/r4d/r4d_gdn_chunk_scan_k128_v128_c64_bf16.hip
        PROPERTIES COMPILE_OPTIONS "-O3;-mcumode;-Wno-unused-result")
    # Our own radiance-derived units were benched at -O3 by hand; build them the same way.
    set_source_files_properties(
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_radiance.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/radiance_quant.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_mxfp4_radiance.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance_moe.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_nvfp4_radiance_prefill.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_repack.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/nvfp4_radiance_align.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml8fp8_moe.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/ml8fp8_moe_repack.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_decode_v2.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml84_prod.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_trfeed_prod.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_blockscale.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml83_decode.hip
        ../ggml-cuda/aiter-integration/rdna4_fp8_gemm/gemm_ml83_radiance.hip
        PROPERTIES COMPILE_OPTIONS "-O3")
endif()

# Radiance ml8_4 ("form 5") routed MoE GEMM for GGML_OP_ML8_MUL_MAT_ID, opt-in at run time with
# MT_ML8_MOE_R4D=1. Vendored copy in ggml-cuda/r4d-moe/ (radiance commit b4c04b6), separate from
# ggml-cuda/r4d/ (another radiance version). Same gfx1201-only rule as GGML_HIP_R4D.
option(GGML_HIP_R4D_MOE "Enable the radiance ml8_4 MoE GEMM (MT_ML8_MOE_R4D=1, gfx1201 only)" ${GGML_HIP_R4D_DEFAULT})
if (GGML_HIP_R4D_MOE)
    if (NOT _r4d_targets MATCHES "gfx1201")
        message(FATAL_ERROR
            "GGML_HIP_R4D_MOE=ON but gfx1201 is not in AMDGPU_TARGETS/GPU_TARGETS "
            "('${AMDGPU_TARGETS}' / '${GPU_TARGETS}'). Add gfx1201 or set -DGGML_HIP_R4D_MOE=OFF.")
    endif()
    list(APPEND GGML_SOURCES_ROCM
        ../ggml-cuda/r4d-moe/r4d_moe.hip
        ../ggml-cuda/r4d-moe/ggml-r4d-moe.cu)
    add_compile_definitions(GGML_HIP_R4D_MOE)
    # Radiance builds this unit with -std=c++20 and -ffp-contract=off (tests/test-r4d-moe-ml8.hip).
    set_source_files_properties(../ggml-cuda/r4d-moe/r4d_moe.hip
        PROPERTIES COMPILE_OPTIONS "-std=c++20;-ffp-contract=off;-O3;-Wno-unused-result")
endif()

# Radiance fp8a8 tiled prefill GEMM for GGML_TYPE_ML8_FP8 (MT_ML8_FP8_RADIANCE=1, default off).
# ggml-cuda/r4d-fp8a8/: r4d_gemm_fp8a8.hip, r4d_quant_act_fp8.hip are radiance b4c04b6 verbatim
# (with their headers); ml8fp8_radiance.hip is our adapter (repack, cast, launch glue). Same
# gfx1201-only rule as GGML_HIP_R4D (the fp8 WMMA builtins are gfx12 only).
option(GGML_HIP_R4D_FP8A8 "Enable the radiance fp8a8 GEMM for ML8_FP8 prefill (MT_ML8_FP8_RADIANCE=1, gfx1201 only)" ${GGML_HIP_R4D_DEFAULT})
if (GGML_HIP_R4D_FP8A8)
    if (NOT _r4d_targets MATCHES "gfx1201")
        message(FATAL_ERROR
            "GGML_HIP_R4D_FP8A8=ON but gfx1201 is not in AMDGPU_TARGETS/GPU_TARGETS "
            "('${AMDGPU_TARGETS}' / '${GPU_TARGETS}'). Add gfx1201 or set -DGGML_HIP_R4D_FP8A8=OFF.")
    endif()
    list(APPEND GGML_SOURCES_ROCM
        ../ggml-cuda/r4d-fp8a8/r4d_gemm_fp8a8.hip
        ../ggml-cuda/r4d-fp8a8/r4d_quant_act_fp8.hip
        ../ggml-cuda/r4d-fp8a8/ml8fp8_radiance.hip)
    add_compile_definitions(GGML_HIP_R4D_FP8A8)
    set_source_files_properties(
        ../ggml-cuda/r4d-fp8a8/r4d_gemm_fp8a8.hip
        ../ggml-cuda/r4d-fp8a8/r4d_quant_act_fp8.hip
        ../ggml-cuda/r4d-fp8a8/ml8fp8_radiance.hip
        PROPERTIES COMPILE_OPTIONS "-O3;-Wno-unused-result")
endif()

# Radiance bf16 PF2 HC read (WP_HC_FUSE_IMPL=radiance, default off). ggml-cuda/hc-fuse/radiance/:
# r4d_hc_bf16.hip is radiance verbatim (with its headers); hc_radiance.hip is our adapter and
# #includes it, so its anonymous-namespace PF2 kernels are visible. Same gfx1201-only rule.
option(GGML_HIP_R4D_HC "Enable the radiance bf16 PF2 HC read for GGML_OP_HC_READ_DOWN/_MIX (WP_HC_FUSE_IMPL=radiance, gfx1201 only)" ${GGML_HIP_R4D_DEFAULT})
if (GGML_HIP_R4D_HC)
    if (NOT _r4d_targets MATCHES "gfx1201")
        message(FATAL_ERROR
            "GGML_HIP_R4D_HC=ON but gfx1201 is not in AMDGPU_TARGETS/GPU_TARGETS "
            "('${AMDGPU_TARGETS}' / '${GPU_TARGETS}'). Add gfx1201 or set -DGGML_HIP_R4D_HC=OFF.")
    endif()
    list(APPEND GGML_SOURCES_ROCM ../ggml-cuda/hc-fuse/radiance/hc_radiance.hip)
    add_compile_definitions(GGML_HIP_R4D_HC)
    set_source_files_properties(
        ../ggml-cuda/hc-fuse/radiance/hc_radiance.hip
        PROPERTIES COMPILE_OPTIONS "-O3;-Wno-unused-result")
endif()

file(GLOB   SRCS "../ggml-cuda/template-instances/mmq*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})
file(GLOB   SRCS "../ggml-cuda/template-instances/mmf*.cu")
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_cuda_fattn_instances(${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda SRCS)
# fork: dkq640 tile kernels exceed HIP local memory limit (67584 > 65536) at ncols=32
list(FILTER SRCS EXCLUDE REGEX "dkq640")
list(APPEND GGML_SOURCES_ROCM ${SRCS})

ggml_add_backend_library(ggml-hip
                         ${GGML_HEADERS_ROCM}
                         ${GGML_SOURCES_ROCM}
                        )

# gemm_ml84_prod.hip (transitively, via bench/trfeed_ml84_kernels.h) includes
# bench/ml84_trfeed_layout.h, whose own `#include "../../../ggml-common.h"`
# resolves relative to ITS directory (rdna4_fp8_gemm/bench/), which only
# reaches ggml/src/ggml-common.h through the compiler's include search path,
# not the literal 3-dot relative path (that lands one directory short, in
# ggml-cuda/, which has no ggml-common.h of its own). ml8.cu ALSO now
# includes this same header directly (for the ML8_4 in-place unpack path),
# so both need this on the include path -- the standalone bench/build.sh has
# always passed the identical `-I"$HERE"` (this same directory) for exactly
# this reason.
target_include_directories(ggml-hip PRIVATE
    ../ggml-cuda/aiter-integration/rdna4_fp8_gemm)

# TODO: do not use CUDA definitions for HIP
if (NOT GGML_BACKEND_DL)
    target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
endif()

add_compile_definitions(GGML_USE_HIP)

if (GGML_CUDA_FORCE_MMQ)
    add_compile_definitions(GGML_CUDA_FORCE_MMQ)
endif()

if (GGML_CUDA_FORCE_CUBLAS)
    add_compile_definitions(GGML_CUDA_FORCE_CUBLAS)
endif()

if (GGML_CUDA_NO_PEER_COPY)
    add_compile_definitions(GGML_CUDA_NO_PEER_COPY)
endif()

if (GGML_HIP_GRAPHS)
    add_compile_definitions(GGML_HIP_GRAPHS)
endif()

if (GGML_HIP_NO_VMM)
    add_compile_definitions(GGML_HIP_NO_VMM)
endif()

if (NOT GGML_HIP_MMQ_MFMA)
    add_compile_definitions(GGML_HIP_NO_MMQ_MFMA)
endif()

if (GGML_HIP_RCCL)
    add_compile_definitions(GGML_USE_NCCL) # RCCL has the same interface as NCCL.
endif()

if (GGML_HIP_EXPORT_METRICS)
    set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} -Rpass-analysis=kernel-resource-usage --save-temps")
endif()

if (NOT GGML_CUDA_FA)
    add_compile_definitions(GGML_CUDA_NO_FA)
endif()

if (CXX_IS_HIPCC)
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE CXX)
    if (WIN32 AND CMAKE_BUILD_TYPE STREQUAL "Debug")
        # CMake on Windows doesn't support the HIP language yet.
        # Therefore we workaround debug build's failure on HIP backend this way.
        set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES COMPILE_FLAGS "-O2 -g")
    endif()
    target_link_libraries(ggml-hip PRIVATE hip::device)
else()
    set_source_files_properties(${GGML_SOURCES_ROCM} PROPERTIES LANGUAGE HIP)
endif()

if (GGML_STATIC)
    message(FATAL_ERROR "Static linking not supported for HIP/ROCm")
endif()

if (GGML_HIP_RCCL)
    target_link_libraries(ggml-hip PRIVATE ggml-base roc::rccl)
endif()

target_link_libraries(ggml-hip PRIVATE ggml-base hip::host roc::rocblas roc::hipblas)
# inkling/ik-xdma.cu (IKF_TP2_PP copy-engine transfers) calls ROCr directly
if (NOT TARGET hsa-runtime64::hsa-runtime64)
    find_package(hsa-runtime64 REQUIRED)
endif()
target_link_libraries(ggml-hip PRIVATE hsa-runtime64::hsa-runtime64)

# NOTE(fork): our -ffast-math was dropped here in the 2026-07-31 upstream sync.
# Upstream now sets -funsafe-math-optimizations above instead, deliberately:
# -ffast-math implies -ffinite-math-only, which breaks ggml's INFINITY masking
# and produces NaNs. Do not reinstate it.

# AITER Triton AOT integration (MAD-188). Off by default; opt in with
# -DGGML_HIP_AITER=ON. Adds AOT-compiled AITER unified_attention kernels plus
# the mt_aiter_unified_attn wrapper to ggml-hip. Source code dispatches on the
# GGML_HIP_AITER compile definition; the runtime call site is further gated by
# the MAD_USE_AITER env var so we can A/B against the existing tile kernel
# without a rebuild.
option(GGML_HIP_AITER "Enable AITER Triton AOT attention kernels (MAD-188)" OFF)
if (GGML_HIP_AITER)
    add_subdirectory(../ggml-cuda/aiter-integration aiter-integration)
    # The aiter-integration subdir only creates the aiter_triton_aot target when
    # Triton AOT is actually available (Python can import triton). If Triton is
    # unavailable it silently skips, leaving no target — and an unconditional
    # `target_link_libraries(ggml-hip PRIVATE aiter_triton_aot)` then degrades to
    # a bare `-laiter_triton_aot` with no search path, which only links if the
    # build dir happens to be on LIBRARY_PATH (the old env-var workaround) and
    # otherwise fails at link time with a confusing error. Guard on the target
    # actually existing, and fail loud at configure with an actionable message
    # otherwise — ml8 GPU inference REQUIRES these kernels (the ml8 ops are
    # #ifdef GGML_HIP_AITER), so a silent AITER-less build would abort at runtime.
    if (TARGET aiter_triton_aot)
        target_link_libraries(ggml-hip PRIVATE aiter_triton_aot)
        # Out-of-tree STATIC target: pin the link search path to the target's own
        # output dir so it resolves with no LIBRARY_PATH env dance, any generator/arch.
        target_link_directories(ggml-hip PRIVATE $<TARGET_FILE_DIR:aiter_triton_aot>)
        target_compile_definitions(ggml-hip PRIVATE GGML_HIP_AITER)
        # The aiter_triton_aot target exposes wrappers/ as PUBLIC includes, but
        # under multi-arch HIP cross-compilation the propagation through PRIVATE
        # linkage does not always reach every per-arch compile pass (gfx1030
        # specifically). Add the include path explicitly so mt_pagedattn_aiter.cu
        # — and any other .cu in ggml-cuda/ that consumes wrappers/ headers —
        # builds for every requested AMDGPU_TARGETS arch.
        target_include_directories(ggml-hip PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../ggml-cuda/aiter-integration/wrappers)
    else()
        message(FATAL_ERROR
            "GGML_HIP_AITER=ON but the aiter_triton_aot target was not created. "
            "The configure log above shows Triton AOT is unavailable (\"cannot "
            "import triton\"). ml8 GPU inference REQUIRES the AITER kernels (the "
            "ml8 ops are #ifdef GGML_HIP_AITER and abort otherwise), so this would "
            "build a broken library. Fix Triton availability — point the build at a "
            "Python that has triton, e.g. -DPython3_EXECUTABLE=/path/to/venv/bin/python "
            "— or, to build an ml8-less HIP backend on purpose, reconfigure with "
            "-DGGML_HIP_AITER=OFF.")
    endif()
endif()

# GGML_HIP_XGATE: XGATE_SCOPE() on-GPU kernel ordering for libxgate.so (clears AQL barrier bits on the TB3 RX 9070 XT)
if (GGML_HIP_XGATE)
    add_compile_definitions(GGML_HIP_XGATE)
    if (GGML_HIP_XGATE_DEBUG)
        add_compile_definitions(XGATE_DEBUG)
    endif()
endif()
