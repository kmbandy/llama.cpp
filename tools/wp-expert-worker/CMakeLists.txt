set(TARGET llama-wp-expert-worker-lib)

add_library(${TARGET}
    wp-expert-worker.cpp
    wp-local-provider.cpp
    wp-local-ring.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-router.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-placement.cpp
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256/sha256.c
)
target_include_directories(${TARGET} PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/vendor/hash
)
# llama-expert-dispatch is a STATIC lib that calls llama_pipeline_validate_stages,
# which lives in libllama. Static archives are resolved left-to-right, so it must
# precede llama on the link line or the symbol goes unresolved -- the CPU build
# happened to tolerate the other order, the HIP/CUDA builds do not.
target_link_libraries(${TARGET} PUBLIC llama-common llama-expert-dispatch llama ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PUBLIC cxx_std_17)
# WP_LOCAL_EXPERT_RING pager (wp-local-ring.cpp) calls the HIP runtime directly.
if (GGML_HIP)
    find_package(hip REQUIRED)
    target_link_libraries(${TARGET} PRIVATE hip::host)
    target_compile_definitions(${TARGET} PRIVATE WP_LOCAL_RING_HIP=1)
endif()

set(TARGET llama-wp-expert-worker)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE llama-wp-expert-worker-lib)
target_compile_features(${TARGET} PRIVATE cxx_std_17)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} RUNTIME)
endif()

set(TARGET llama-wp-expert-worker-bench-cpu)

add_executable(${TARGET} bench-cpu.cpp)
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cpu)
target_link_libraries(${TARGET} PRIVATE ggml ggml-cpu ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

# moe_v1 end-to-end check: worker partials vs GGML_OP_ML8_MOE_FFN on CPU. Not registered with ctest.
set(TARGET llama-wp-moe-v1-e2e)

add_executable(${TARGET} wp-moe-v1-e2e.cpp)
target_include_directories(${TARGET} PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/src
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
# Same link order as llama-wp-worker-verify: llama-expert-dispatch needs llama for validate_stages.
target_link_libraries(${TARGET} PRIVATE llama-expert-dispatch llama ggml ggml-cpu ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
