llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")
file(GLOB LLAMA_WEIGHT_PAGER_SOURCES CONFIGURE_DEPENDS "weight-pager/*.cpp")
file(GLOB LLAMA_MEMORY_TIER_SOURCES "memory-tier/*.cpp")

add_library(llama-expert-dispatch STATIC
            pipeline/pipe-channel.cpp
            pipeline/pipe-doorbell.cpp
            pipeline/pipe-dense-segment-client.cpp
            pipeline/pipe-dense-segment-manifest.cpp
            pipeline/pipe-async-issue.cpp
            pipeline/pipe-expert-dispatch-graph.cpp
            pipeline/pipe-local-experts.cpp
            pipeline/pipe-expert-dispatcher.cpp
            pipeline/pipe-expert-shm.cpp
            pipeline/pipe-hash-oracle.cpp
            pipeline/pipe-prefetch-hints.cpp
            pipeline/pipe-protocol.cpp
            pipeline/pipe-reduce-simd.cpp
            pipeline/pipe-tp-comm.cpp
            pipeline/pipe-transport.cpp
            ../vendor/hash/sha256/sha256.c
            )
target_include_directories(llama-expert-dispatch PUBLIC
            .
            pipeline
            ../ggml/include
            )
target_include_directories(llama-expert-dispatch PRIVATE ../vendor ../vendor/hash)
target_compile_features(llama-expert-dispatch PUBLIC cxx_std_17)
target_link_libraries(llama-expert-dispatch PUBLIC ggml)
# pipe-doorbell.cpp registers the shm segment with hipHostRegister (WP_DOORBELL). HIP headers are needed
# only for that file, so the HIP runtime is linked here, not PUBLIC.
if (GGML_HIP)
    find_package(hip REQUIRED)
    target_link_libraries(llama-expert-dispatch PRIVATE hip::host)
endif()
set_target_properties(llama-expert-dispatch PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-tp-lockstep.cpp
    pipeline/pipe-tp-msg.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-impl.cpp
    llama-engram-pin.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-paged.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-ml8-registry.cpp
    llama-ml8-moe-arena.cpp
    llama-mmap.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-ml8fp8-moe.cpp
    llama-mxfp4-radiance.cpp
    llama-nvfp4-radiance.cpp
    llama-inkling-fast.cpp
    llama-dspark-fast.cpp
    llama-dflash2-fast.cpp
    llama-pipeline.cpp
    llama-pipeline-gguf.cpp
    llama-weight-pager.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            ${LLAMA_WEIGHT_PAGER_SOURCES}
            ${LLAMA_MEMORY_TIER_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
# fork: weight-pager and memory-tier sources are not unity-build safe either
set_source_files_properties(${LLAMA_CORE_SOURCES} ${LLAMA_WEIGHT_PAGER_SOURCES} ${LLAMA_MEMORY_TIER_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src)
target_include_directories(llama PUBLIC ../include)
if(GGML_HIP)
    target_include_directories(llama PRIVATE /opt/rocm/include)
    target_compile_definitions(llama PRIVATE __HIP_PLATFORM_AMD__)
endif()
if(GGML_CUDA)
    target_include_directories(llama PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
endif()
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE llama-expert-dispatch Threads::Threads)

# Optional liburing for the weight pager's async file IO path. When found,
# the IoUringAsync FileIOLayer is compiled and selected at runtime when
# --weight-paging-prefetch is on. Without it, the pager falls back to
# SyncPread which serialises all pread()s on the eval-callback thread.
find_package(PkgConfig QUIET)
if (PkgConfig_FOUND)
    pkg_check_modules(LIBURING IMPORTED_TARGET liburing)
    if (LIBURING_FOUND)
        message(STATUS "Found liburing ${LIBURING_VERSION} - enabling async weight-pager IO")
        target_compile_definitions(llama PRIVATE LLAMA_HAVE_IO_URING)
        target_link_libraries(llama PRIVATE PkgConfig::LIBURING)
    else()
        message(STATUS "liburing not found - weight pager will use SyncPread fallback")
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
