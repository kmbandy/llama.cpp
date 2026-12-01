find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling-fast-topk.cpp  LABEL behavior)
    llama_build_and_test(test-spec-sampling.cpp  LABEL behavior)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    llama_build_and_test(test-cpu-fattn-supports-op.cpp LABEL behavior LINK ggml)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-models-estimate-key.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-server-models-estimate-key PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-models-estimate-key PRIVATE llama-server-impl)
    llama_build_and_test(test-router-probe.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-probe PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-probe PRIVATE llama-server-impl)
    llama_build_and_test(test-router-ledger.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-ledger PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-ledger PRIVATE llama-server-impl)
    llama_build_and_test(test-router-groups.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-groups PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-groups PRIVATE llama-server-impl)
    llama_build_and_test(test-router-group-lifecycle.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-group-lifecycle PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-group-lifecycle PRIVATE llama-server-impl)
    llama_build_and_test(test-router-policy.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-policy PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-policy PRIVATE llama-server-impl)
    llama_build_and_test(test-router-admission.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-admission PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-admission PRIVATE llama-server-impl)
    llama_build_and_test(test-router-board.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-board PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-board PRIVATE llama-server-impl)
    llama_build_and_test(test-router-node.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-node PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-node PRIVATE llama-server-impl)
    llama_build_and_test(test-router-node-link.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-node-link PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-node-link PRIVATE llama-server-impl)
    llama_build_and_test(test-router-node-remote.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-node-remote PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-node-remote PRIVATE llama-server-impl)
    llama_build_and_test(test-router-multimachine.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-multimachine PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-multimachine PRIVATE llama-server-impl)
    llama_build_and_test(test-router-pools.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-pools PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-pools PRIVATE llama-server-impl)
    llama_build_and_test(test-router-hardening.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-hardening PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-hardening PRIVATE llama-server-impl)
    llama_build_and_test(test-slot-store.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-slot-store PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-slot-store PRIVATE llama-server-impl)
    target_link_libraries(test-slot-store PRIVATE llama-common)
    llama_build_and_test(test-router-kv-preserve.cpp WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-router-kv-preserve PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-router-kv-preserve PRIVATE llama-server-impl)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-dsv41-load.cpp)
    llama_build_and_test(test-dsv41-decode.cpp)
    llama_build_and_test(test-dsv41-spine-load.cpp)
    target_include_directories(test-dsv41-spine-load PRIVATE ${PROJECT_SOURCE_DIR}/src)

    llama_build_and_test(test-dsv41-sparse-no-concat.cpp)
    target_include_directories(test-dsv41-sparse-no-concat PRIVATE ${PROJECT_SOURCE_DIR}/src)

    llama_build_and_test(test-sidecar-mmap.cpp)
    target_include_directories(test-sidecar-mmap PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-layer-split.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
if (GGML_HIP)
    # q8_0 chunked-kernel AllReduce wire: bit-exactness vs host reference on two HIP devices.
    # Needs two GPUs; built but not registered with ctest (run by hand, see the source header).
    set(LLAMA_TEST_NAME test-ar-chunk-q8)
    llama_build(test-ar-chunk-q8.hip.cpp LINK ggml ggml-hip)
    unset(LLAMA_TEST_NAME)
endif()
if (GGML_HIP)
    # WP_FLAG_GATE HIP kernel: pass / timeout / fail-word / timeout-cap behaviour. Needs the GPU, so it is built but
    # not registered with ctest: run it by hand (see the source header).
    set(LLAMA_TEST_NAME test-wp-flag-gate)
    llama_build(test-wp-flag-gate.cpp LINK ggml ggml-hip)
    unset(LLAMA_TEST_NAME)
    # WP_FLAG_GATE stress harness (sleep|spin|host, stall injection, copy-queue park, canary latency). Needs the GPU:
    # built but not registered with ctest. Run by hand; see the source header for command lines.
    set(LLAMA_TEST_NAME test-wp-gate-stress)
    llama_build(test-wp-gate-stress.cpp LINK ggml ggml-hip)
    unset(LLAMA_TEST_NAME)
endif()
if (GGML_HIP)
    # rdna4 radiance MXFP4 MUL_MAT / MUL_MAT_ID on the R9700 (gfx1201). Needs the GPU, so it is built but
    # not registered with ctest: run it by hand with HIP_VISIBLE_DEVICES selecting the R9700.
    llama_build(test-mxfp4-radiance.cpp LINK ggml)
    llama_build(test-nvfp4-radiance.cpp LINK ggml)
    # prefill MoE GEMM microbench (entry via the backend registry, HIP runtime for buffers/timing). Needs the GPU: not a ctest.
    llama_build(test-nvfp4-pf-bench.cpp LINK ggml)
    find_package(hip REQUIRED)
    target_link_libraries(test-nvfp4-pf-bench PRIVATE hip::host)
    llama_build(test-ml8fp8-moe.cpp LINK ggml)
endif()
if (GGML_HIP AND GGML_HIP_INKLING)  # Inkling/RDNA4 fast-path kernels: gfx12-only builds
    # rfp WMMA GEMV micro-benchmark (old kernel vs IKF_GEMV_V5) on the Inkling-2 segment shapes. Needs the GPU:
    # built but not registered with ctest. Run by hand (see the source header).
    llama_build(test-rfp-gemv-bench.cpp LINK ggml ggml-hip)
    find_package(hip REQUIRED)
    target_link_libraries(test-rfp-gemv-bench PRIVATE hip::host)
endif()
if (GGML_HIP AND GGML_HIP_INKLING)  # Inkling/RDNA4 fast-path kernels: gfx12-only builds
    # ikf_chain_sample (device top_k/top_p/min_p/temp/Gumbel sampler) vs the llama sampler chain. Needs the GPU:
    # built but not registered with ctest. Run by hand (see the source header).
    llama_build(test-ikf-chain-sample.cpp LINK llama ggml ggml-hip)
    find_package(hip REQUIRED)
    target_link_libraries(test-ikf-chain-sample PRIVATE hip::host)
endif()
if (GGML_HIP AND GGML_HIP_INKLING)  # Inkling/RDNA4 fast-path kernels: gfx12-only builds
    # ML8_4 decode v2 (rdna4_gemm_ml84_decode_v2) vs the engine ML8 GEMV (ikf_gemv_multi) on the Inkling/Qwen decode shapes.
    # Needs the GPU: built but not registered with ctest. Run by hand (see the source header).
    llama_build(bench-ml84-decode-v2.cpp LINK ggml ggml-hip)
    find_package(hip REQUIRED)
    target_link_libraries(bench-ml84-decode-v2 PRIVATE hip::host)
endif()
# LLM_FFN_SITU activation chain (llama-graph.cpp) on the CPU backend vs a scalar fp64 reference.
llama_build_and_test(test-situ.cpp LINK ggml)
llama_build_and_test(test-nvfp4-radiance-layout.cpp LINK ggml)
llama_build_and_test(test-ml8fp8-moe-layout.cpp LINK ggml)
llama_build_and_test(test-wp-mul-mat-pin.cpp)
llama_build_and_test(test-paged-attn-vk.cpp)

# MAD-392: numeric oracle for the paged decode kernels. Compares the flash-decode
# and WMMA-decode paths against the scalar path elementwise. Driven by
# scratchpad/oracle.sh, which supplies the env that selects each kernel arm.
llama_build_and_test(test-paged-decode-oracle.cpp)

llama_build_and_test(test-weight-pager.cpp)
target_include_directories(test-weight-pager PRIVATE ${CMAKE_SOURCE_DIR}/src)

add_executable(
    test-wp-repack
    test-wp-repack.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-repack/wp-repack-lib.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-page-catalog.cpp
)
target_include_directories(test-wp-repack PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tools/wp-repack
)
target_link_libraries(test-wp-repack PRIVATE ggml)
target_compile_features(test-wp-repack PRIVATE cxx_std_17)
llama_test(test-wp-repack)

llama_build_and_test(test-memory-tier.cpp)
target_include_directories(test-memory-tier PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-wp-resident-experts.cpp)
target_include_directories(test-wp-resident-experts PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-wp-multidevice-partition.cpp)
target_include_directories(test-wp-multidevice-partition PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-wp-size-class-slots.cpp)
target_include_directories(test-wp-size-class-slots PRIVATE ${CMAKE_SOURCE_DIR}/src)

# wp-repack blob-set reader + the catalog remap it drives (no model, no GPU)
add_executable(
    test-wp-blob-index
    test-wp-blob-index.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-page-catalog.cpp
)
target_include_directories(test-wp-blob-index PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/weight-pager
    ${CMAKE_SOURCE_DIR}/common
)
target_link_libraries(test-wp-blob-index PRIVATE llama-common)
target_compile_features(test-wp-blob-index PRIVATE cxx_std_17)
llama_test(test-wp-blob-index)

# expert-index shard builder (synthetic blobs, no model, no GPU)
add_executable(
    test-wp-expert-shard
    test-wp-expert-shard.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-shard/wp-expert-shard-lib.cpp
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256/sha256.c
)
target_include_directories(test-wp-expert-shard PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-shard
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/vendor/hash
    ${CMAKE_SOURCE_DIR}/ggml/src
)
target_link_libraries(test-wp-expert-shard PRIVATE llama-common)
target_compile_features(test-wp-expert-shard PRIVATE cxx_std_17)
llama_test(test-wp-expert-shard)

add_executable(
    test-wp-shard-moe-v1
    test-wp-shard-moe-v1.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-shard/wp-expert-shard-lib.cpp
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256/sha256.c
)
target_include_directories(test-wp-shard-moe-v1 PRIVATE
    ${CMAKE_SOURCE_DIR}/common
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-shard
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/vendor/hash
    ${CMAKE_SOURCE_DIR}/ggml/src
)
target_link_libraries(test-wp-shard-moe-v1 PRIVATE llama-common)
target_compile_features(test-wp-shard-moe-v1 PRIVATE cxx_std_17)
llama_test(test-wp-shard-moe-v1)

# expert descriptor: width-sliced + layer-partial (spine-only) manifest
add_executable(
    test-wp-expert-descriptor
    test-wp-expert-descriptor.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-descriptor/wp-expert-descriptor.cpp
)
target_compile_definitions(test-wp-expert-descriptor PRIVATE WP_EXPERT_DESCRIPTOR_NO_MAIN)
target_include_directories(test-wp-expert-descriptor PRIVATE
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-descriptor
    ${CMAKE_SOURCE_DIR}/vendor
)
target_link_libraries(test-wp-expert-descriptor PRIVATE ggml)
target_compile_features(test-wp-expert-descriptor PRIVATE cxx_std_17)
llama_test(test-wp-expert-descriptor)

# CPU-only expert worker service: synthetic O_DIRECT shard, real TCP framing,
# token batching, weighted multi-expert SwiGLU, and ownership rejection.
add_executable(test-wp-expert-worker test-wp-expert-worker.cpp)
target_include_directories(test-wp-expert-worker PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/tools/wp-expert-worker
    ${CMAKE_SOURCE_DIR}/vendor
)
target_link_libraries(test-wp-expert-worker PRIVATE
    llama-wp-expert-worker-lib
)
target_compile_features(test-wp-expert-worker PRIVATE cxx_std_17)
llama_test(test-wp-expert-worker)

# Expert placement file parser and per-worker coverage (CPU only, no shards).
add_executable(test-wp-placement
    test-wp-placement.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-placement.cpp
)
target_include_directories(test-wp-placement PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_features(test-wp-placement PRIVATE cxx_std_17)
llama_test(test-wp-placement)

add_executable(test-wp-host-arena test-wp-host-arena.cpp)
target_include_directories(test-wp-host-arena PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-wp-host-arena PRIVATE llama llama-common ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(test-wp-host-arena PRIVATE cxx_std_17)
llama_test(test-wp-host-arena)

# GGML_OP_WAIT_ADD slot/epoch-flag handshake, CPU reference implementation only
# (links ggml-base + ggml-cpu, never a GPU backend).
add_executable(test-wait-add test-wait-add.cpp)
target_include_directories(test-wait-add PRIVATE ${CMAKE_SOURCE_DIR}/ggml/include)
target_link_libraries(test-wait-add PRIVATE ggml-base ggml-cpu ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(test-wait-add PRIVATE cxx_std_17)
llama_test(test-wait-add)

# POSIX expert shared-memory ring: pure byte-ring and wraparound coverage.
add_executable(
    test-pipe-expert-shm
    test-pipe-expert-shm.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-expert-shm.cpp
)
target_include_directories(test-pipe-expert-shm PRIVATE
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
target_link_libraries(test-pipe-expert-shm PRIVATE ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(test-pipe-expert-shm PRIVATE cxx_std_17)
llama_test(test-pipe-expert-shm)

# CPU-only expert dispatcher: four real worker processes over real TCP, two
# disjoint synthetic shards, issue-before-await instrumentation, reduction,
# balancing, coverage rejection, worker rejection, and worker death.
add_executable(
    test-wp-expert-dispatcher
    test-wp-expert-dispatcher.cpp
)
target_include_directories(test-wp-expert-dispatcher PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/vendor
)
target_link_libraries(test-wp-expert-dispatcher PRIVATE
    llama-wp-expert-dispatcher-lib
)
target_compile_definitions(test-wp-expert-dispatcher PRIVATE
    WP_EXPERT_WORKER_BIN="$<TARGET_FILE:llama-wp-expert-worker>"
    WP_REQ_LOG_TIMELINE_SCRIPT="${CMAKE_SOURCE_DIR}/scripts/wp-req-timeline.py"
)
target_compile_features(test-wp-expert-dispatcher PRIVATE cxx_std_17)
llama_test(test-wp-expert-dispatcher)

# DSV4 state save row counts per compression ratio (CPU only, no model)
add_executable(test-dsv4-state-rows test-dsv4-state-rows.cpp)
target_include_directories(test-dsv4-state-rows PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv4-state-rows PRIVATE llama)
target_compile_features(test-dsv4-state-rows PRIVATE cxx_std_17)
llama_test(test-dsv4-state-rows)

# WP_SPINE_ROW_GROUPS: compressor-plan split equivalence (CPU only, no model)
add_executable(test-dsv4-comp-plan-split test-dsv4-comp-plan-split.cpp)
target_include_directories(test-dsv4-comp-plan-split PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv4-comp-plan-split PRIVATE llama)
target_compile_features(test-dsv4-comp-plan-split PRIVATE cxx_std_17)
llama_test(test-dsv4-comp-plan-split)

# WP_SPINE_ROW_GROUPS: per-group DSv4 graph inputs equal row slices of the whole fill (CPU only)
add_executable(test-dsv4-rowgroup-inputs test-dsv4-rowgroup-inputs.cpp)
target_include_directories(test-dsv4-rowgroup-inputs PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv4-rowgroup-inputs PRIVATE llama)
target_compile_features(test-dsv4-rowgroup-inputs PRIVATE cxx_std_17)
llama_test(test-dsv4-rowgroup-inputs)

# WP_SPINE_ROW_GROUPS (S4): group B's compressor state concat and plan indices match the whole plan (CPU only)
add_executable(test-dsv4-rowgroup-state test-dsv4-rowgroup-state.cpp)
target_include_directories(test-dsv4-rowgroup-state PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv4-rowgroup-state PRIVATE llama)
target_compile_features(test-dsv4-rowgroup-state PRIVATE cxx_std_17)
llama_test(test-dsv4-rowgroup-state)

# WP_SPINE_ROW_GROUPS (S5): ping-pong emission order, executed on the ggml CPU backend with fake dispatch ops
add_executable(test-dsv4-rowgroup-order test-dsv4-rowgroup-order.cpp)
target_include_directories(test-dsv4-rowgroup-order PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv4-rowgroup-order PRIVATE llama)
target_compile_features(test-dsv4-rowgroup-order PRIVATE cxx_std_17)
llama_test(test-dsv4-rowgroup-order)

# WP_SPINE_ROW_GROUPS (S7): engram row slicing -- gather once, per-group slices, production mix helper (CPU)
add_executable(test-dsv4-rowgroup-engram test-dsv4-rowgroup-engram.cpp)
target_include_directories(test-dsv4-rowgroup-engram PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv4-rowgroup-engram PRIVATE llama)
target_compile_features(test-dsv4-rowgroup-engram PRIVATE cxx_std_17)
llama_test(test-dsv4-rowgroup-engram)

# model-agnostic pinned LRU page cache for row-gathered tables (WP_ENGRAM_* / WP_DSV41_ENGRAM_*), CPU only
add_executable(test-engram-pin test-engram-pin.cpp)
target_include_directories(test-engram-pin PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-engram-pin PRIVATE llama)
target_compile_features(test-engram-pin PRIVATE cxx_std_17)
llama_test(test-engram-pin)

# WP_SPINE_ROW_GROUPS=2 end-to-end on CPU: tiny DS4.1 model with the real layer table,
# row groups off vs on (logits + layer-input taps), plus the host-side visibility check.
add_executable(test-dsv41-rowgroup-e2e test-dsv41-rowgroup-e2e.cpp)
target_include_directories(test-dsv41-rowgroup-e2e PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(test-dsv41-rowgroup-e2e PRIVATE llama)
target_compile_features(test-dsv41-rowgroup-e2e PRIVATE cxx_std_17)
llama_test(test-dsv41-rowgroup-e2e)

# WP_WAIT_ZEROCOPY per-(layer, group) pinned wait-slot keys (pure keying logic).
add_executable(test-dsv4-rowgroup-wait-slot test-dsv4-rowgroup-wait-slot.cpp)
target_include_directories(test-dsv4-rowgroup-wait-slot PRIVATE ${CMAKE_SOURCE_DIR}/src/pipeline)
target_compile_features(test-dsv4-rowgroup-wait-slot PRIVATE cxx_std_17)
llama_test(test-dsv4-rowgroup-wait-slot)

# cross-host tensor parallelism: the rank-windowed row split (pure arithmetic, no model, no GPU)
add_executable(
    test-tp-rank-window
    test-tp-rank-window.cpp
)
target_include_directories(test-tp-rank-window PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_features(test-tp-rank-window PRIVATE cxx_std_17)
llama_test(test-tp-rank-window)

# cross-host tensor parallelism: the peer exchange, over a real loopback socket (no ggml, no model)
add_executable(
    test-tp-comm
    test-tp-comm.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-tp-comm.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-transport.cpp
)
target_include_directories(test-tp-comm PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
target_link_libraries(test-tp-comm PRIVATE ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(test-tp-comm PRIVATE cxx_std_17)
llama_test(test-tp-comm)

# cross-host tensor parallelism: the M3 batch-descriptor / control-message codec.
# Pure host code - it includes llama.h only for the plain-old-data llama_batch types and links
# nothing from libllama - so it runs in milliseconds with no model and no GPU.
add_executable(
    test-tp-msg
    test-tp-msg.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-tp-msg.cpp
)
target_include_directories(test-tp-msg PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_compile_features(test-tp-msg PRIVATE cxx_std_17)
llama_test(test-tp-msg)

# cross-host tensor parallelism: the M3 lockstep loop over a real loopback socket - a scripted
# leader and a stand-in follower must produce identical call logs, with the M2 reduce exchanges
# interleaved on the same connection.
add_executable(
    test-tp-lockstep
    test-tp-lockstep.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-tp-msg.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-tp-comm.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-transport.cpp
)
target_include_directories(test-tp-lockstep PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/ggml/include
)
target_link_libraries(test-tp-lockstep PRIVATE ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(test-tp-lockstep PRIVATE cxx_std_17)
llama_test(test-tp-lockstep)

# cross-machine pipeline band helpers (pure, no ggml dependency)
add_executable(
    test-pipeline-band
    test-pipeline-band.cpp
    ${CMAKE_SOURCE_DIR}/src/llama-pipeline.cpp
)
target_include_directories(test-pipeline-band PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_features(test-pipeline-band PRIVATE cxx_std_17)
llama_test(test-pipeline-band)

# wp-stage-split round-trip: synthetic GGUF -> stage files -> re-read
add_executable(
    test-wp-stage-split
    test-wp-stage-split.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-stage-split/wp-stage-split-lib.cpp
    ${CMAKE_SOURCE_DIR}/src/llama-pipeline.cpp
    ${CMAKE_SOURCE_DIR}/src/llama-pipeline-gguf.cpp
)
target_include_directories(test-wp-stage-split PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tools/wp-stage-split
)
target_link_libraries(test-wp-stage-split PRIVATE ggml)
target_compile_features(test-wp-stage-split PRIVATE cxx_std_17)
llama_test(test-wp-stage-split)

# dense spine extraction: synthetic multi-shard GGUF -> one non-expert GGUF
add_executable(
    test-wp-dense-extract
    test-wp-dense-extract.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-dense-extract/wp-dense-extract-lib.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-router.cpp
)
target_include_directories(test-wp-dense-extract PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tools/wp-dense-extract
)
target_link_libraries(test-wp-dense-extract PRIVATE ggml)
target_compile_features(test-wp-dense-extract PRIVATE cxx_std_17)
llama_test(test-wp-dense-extract)

# GLM-DSA dense spine loader: positive external-expert metadata signal,
# missing-dispatch refusal, complete-model regression, and empty pager catalog.
llama_build(
    test-routed-experts-external.cpp
    ${CMAKE_SOURCE_DIR}/tools/wp-dense-extract/wp-dense-extract-lib.cpp
    ${CMAKE_SOURCE_DIR}/src/weight-pager/wp-router.cpp
)
target_include_directories(test-routed-experts-external PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/tools/wp-dense-extract
)
target_compile_features(test-routed-experts-external PRIVATE cxx_std_17)
llama_test(test-routed-experts-external)

# Phase 2 pipeline protocol framing + HELLO mismatch matrix (no model), plus a
# loopback transport check that a closed peer is an ordinary send error.
add_executable(
    test-pipe-protocol
    test-pipe-protocol.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-channel.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-protocol.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-doorbell.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-reduce-simd.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-transport.cpp
    ${CMAKE_SOURCE_DIR}/src/llama-pipeline.cpp
)
target_include_directories(test-pipe-protocol PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
# pipe-protocol.cpp now calls ggml_fp32_to_fp16_row / ggml_fp16_to_fp32_row for
# the WP_EXPERT_PARTIAL_DTYPE=f16 wire path (2026-08-17), and pipe_simd_convert_f16_to_f32
# (pipe-reduce-simd.cpp) for the decode-side f16->f32 convert (2026-08-17).
target_link_libraries(test-pipe-protocol PRIVATE ggml)
if (GGML_HIP)
    # pipe-doorbell.cpp is compiled into this target directly and needs the HIP headers/runtime.
    find_package(hip REQUIRED)
    target_link_libraries(test-pipe-protocol PRIVATE hip::host)
endif()
target_compile_features(test-pipe-protocol PRIVATE cxx_std_17)
llama_test(test-pipe-protocol)

# Standalone CPU benchmark + byte-identity check for the spine-side MoE
# "plan + encode" hot path (2026-09-25 profiling task): WP_EXPERT_PLAN_THREADS
# / WP_EXPERT_ENCODE_THREADS parallelize routing classification and wire
# encoding via the persistent pool in pipe-thread-pool.h. Re-execs itself
# (fork+exec) per thread count since both knobs latch once per process -- see
# the file header. Links pipe-channel/pipe-protocol/pipe-transport/
# pipe-reduce-simd/llama-pipeline the same way test-pipe-protocol does, plus
# the vendored sha256 for the byte-identity hashes.
add_executable(
    test-wp-expert-plan-encode-bench
    test-wp-expert-plan-encode-bench.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-channel.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-protocol.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-doorbell.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-reduce-simd.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-transport.cpp
    ${CMAKE_SOURCE_DIR}/src/llama-pipeline.cpp
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256/sha256.c
)
target_include_directories(test-wp-expert-plan-encode-bench PRIVATE
    ${CMAKE_SOURCE_DIR}/ggml/include
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/vendor/hash/sha256
    ${CMAKE_SOURCE_DIR}/vendor
    ${CMAKE_SOURCE_DIR}/vendor/hash
)
target_link_libraries(test-wp-expert-plan-encode-bench PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
if (GGML_HIP)
    # pipe-doorbell.cpp is compiled into this target directly and needs the HIP headers/runtime.
    find_package(hip REQUIRED)
    target_link_libraries(test-wp-expert-plan-encode-bench PRIVATE hip::host)
endif()
target_compile_features(test-wp-expert-plan-encode-bench PRIVATE cxx_std_17)
llama_test(test-wp-expert-plan-encode-bench)

# Correctness + microbench for the vectorized unpack helpers
# (pipe_simd_accumulate_f32 / pipe_simd_convert_f16_to_f32 /
# pipe_simd_decode_f16_accumulate) used by pipe-protocol.cpp's decode path
# and (at integration) by pipe-expert-dispatcher.cpp's per-partial harvest.
# Self-contained -- no ggml dependency, see file header.
add_executable(
    test-pipe-reduce-simd
    test-pipe-reduce-simd.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-reduce-simd.cpp
)
target_include_directories(test-pipe-reduce-simd PRIVATE
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
target_compile_features(test-pipe-reduce-simd PRIVATE cxx_std_17)
llama_test(test-pipe-reduce-simd)

# Dense-segment manifest validation is pure JSON and filesystem work. Keep it
# independent of a model and GPU so malformed placements fail before launch.
add_executable(
    test-pipe-dense-segment
    test-pipe-dense-segment.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-dense-segment-manifest.cpp
)
target_include_directories(test-pipe-dense-segment PRIVATE
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/vendor
)
target_compile_features(test-pipe-dense-segment PRIVATE cxx_std_17)
llama_test(test-pipe-dense-segment)

add_executable(
    test-pipe-dense-segment-client
    test-pipe-dense-segment-client.cpp
    ${CMAKE_SOURCE_DIR}/src/llama-pipeline.cpp
)
target_include_directories(test-pipe-dense-segment-client PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/vendor
)
target_link_libraries(test-pipe-dense-segment-client PRIVATE llama-expert-dispatch)
target_compile_features(test-pipe-dense-segment-client PRIVATE cxx_std_17)
llama_test(test-pipe-dense-segment-client)

add_executable(test-wp-segment-worker test-wp-segment-worker.cpp)
target_include_directories(test-wp-segment-worker PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
    ${CMAKE_SOURCE_DIR}/tools/pipeline
    ${CMAKE_SOURCE_DIR}/tools/wp-segment-worker
    ${CMAKE_SOURCE_DIR}/vendor
)
target_link_libraries(test-wp-segment-worker PRIVATE llama-wp-segment-worker-lib)
target_compile_features(test-wp-segment-worker PRIVATE cxx_std_17)
llama_test(test-wp-segment-worker)

# Hash-layer expert oracle: token id -> expert ids for the DS4 tid2eid blocks.
# Pure host memory in, expert ids out -- no model, no ggml, no weight pager.
add_executable(
    test-pipe-hash-oracle
    test-pipe-hash-oracle.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-hash-oracle.cpp
)
target_include_directories(test-pipe-hash-oracle PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
target_compile_features(test-pipe-hash-oracle PRIVATE cxx_std_17)
llama_test(test-pipe-hash-oracle)

# Router2 and n-gram hint scoring plus the static n-gram table format.
add_executable(
    test-wp-prefetch-hints
    test-wp-prefetch-hints.cpp
    ${CMAKE_SOURCE_DIR}/src/pipeline/pipe-prefetch-hints.cpp
)
target_include_directories(test-wp-prefetch-hints PRIVATE
    ${CMAKE_SOURCE_DIR}/src/pipeline
)
target_compile_features(test-wp-prefetch-hints PRIVATE cxx_std_17)
llama_test(test-wp-prefetch-hints)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# MAD-135: mt:: int4 quant round-trip tests
llama_build_and_test(test-mt-quant.cpp)
if (GGML_HIP AND GGML_HIP_AITER)
    # MT_PAGED_ATTN_WMMA A/B bench (mt_pagedattn_wmma_fp8.cu vs the AITER
    # oracle) — needs the AITER build (mt_turbo_fp8_lut_registry symbols)
    # and a paged-attn-capable HIP backend, so only registered there.
    llama_build_and_test(test-mt-pagedattn-wmma-bench.cpp)
    # mt_turbo_fp8_lut_registry.h lives under ggml-cuda/, not a public include dir.
    target_include_directories(test-mt-pagedattn-wmma-bench PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cuda)
endif()

# MAD-223 Phase G.2: ml8-4 + f8_e4m3 CPU dequant round-trip tests.
# Needs ggml/src on the include path since ggml-quants.h + ggml-common.h are
# internal (not in the public ggml/include surface).
llama_build_and_test(test-ml8-dequant.cpp)
target_include_directories(test-ml8-dequant PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# OCP e4m3fn (fp8 E4M3) CPU codecs: all 256 decoder bytes and encoder rounding vs an exact reference.
llama_build_and_test(test-e4m3-decoders.cpp)
target_include_directories(test-e4m3-decoders PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# ml8-3 weight type: block layout, index round trip, CPU dequant/mul_mat/get_rows.
llama_build_and_test(test-ml8-3.cpp)
target_include_directories(test-ml8-3 PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# CPU-only numerical audit for the non-paged turbo4 KV representation.
llama_build_and_test(test-turbo4-kv.cpp)
target_include_directories(test-turbo4-kv PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# MAD-223 Phase G.3: ml8 graph-level matmul test (via ggml_ml8_mul_mat helper)
llama_build_and_test(test-ml8-mul-mat.cpp)
target_include_directories(test-ml8-mul-mat PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# ml8-4 fused MoE FFN (GGML_OP_ML8_MOE_FFN, moe_v1 packer): CPU reference vs op.
llama_build_and_test(test-ml8-moe-ffn.cpp)
target_include_directories(test-ml8-moe-ffn PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# ml8-4 fused MoE FFN on REAL Qwen3.8-Flash-Next layer expert weights (CPU + HIP vs NMSE, ideal double ref).
# MANUAL ONLY: built but NOT added to ctest, because it needs the 71 GB GGUF (default
# /mnt/hdd/models/Qwen3.8-Flash-Next-ml8.gguf). Run: build/bin/test-ml8-moe-real [model] [--layer L] [--experts N].
llama_build(test-ml8-moe-real.cpp)
target_include_directories(test-ml8-moe-real PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)

# MAD-223 Phase G.12: ml8 sidecar registry + build_ml8_or_mul_mat dispatch contract.
llama_build_and_test(test-ml8-registry.cpp)
target_include_directories(test-ml8-registry PRIVATE ${CMAKE_SOURCE_DIR}/src)

# ML8_3 dense weights through build_ml8_or_mul_mat: CPU graph vs naive dequant reference.
llama_build_and_test(test-ml8-3-registry.cpp)
target_include_directories(test-ml8-3-registry PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src ${CMAKE_SOURCE_DIR}/src)

# ML8_3 HIP route: in-place repack, exact readback, decode/prefill GEMM vs CPU reference and
# VRAM accounting. HIP only; runs only on the RX 9070 XT (device 0 under HIP_VISIBLE_DEVICES=1).
if (GGML_HIP)
    llama_build_and_test(test-ml8-3-gpu.cpp)
    target_include_directories(test-ml8-3-gpu PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    # ML8_3 decode graph: gate/up pair + swiglu + down under HIP graphs, pair vs single bit-exact.
    llama_build_and_test(test-ml8-3-gpu-decode.cpp)
    target_include_directories(test-ml8-3-gpu-decode PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    # Graph-level radiance fusion (pattern A / B(split) / C, production env) for ML8_4 (control) and ML8_3
    # weights: HIP vs CPU outputs, plus fire counters vs the environment-derived expectation. RX 9070 XT only.
    llama_build_and_test(test-ml8-3-gpu-fuse.cpp)
    target_include_directories(test-ml8-3-gpu-fuse PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-ml8-qrot-g32-exact.cpp)
    # OCP e4m3fn device codecs (verbatim copies of the production __device__ helpers): every decoder over
    # all 256 bytes and every encoder over midpoints/saturation/random vs the exact reference. RX 9070 XT only.
    enable_language(HIP)
    llama_build_and_test(test-e4m3-decoders-gpu.cpp)
    set_source_files_properties(test-e4m3-decoders-gpu.cpp PROPERTIES LANGUAGE HIP)
    if (NOT AMDGPU_TARGETS)
        set(AMDGPU_TARGETS gfx1201)
    endif()
    set_target_properties(test-e4m3-decoders-gpu PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
endif()

# ml8-4 fused MoE op GPU kernels (ggml-cuda/ml8-moe/, HIP only). Each test compiles its kernel .cu
# into the test binary. RX 9070 XT only. Skipped when the kernels are compiled out (non-gfx12 targets).
if (GGML_HIP AND GGML_HIP_ML8_MOE)
    enable_language(HIP)
    if (NOT AMDGPU_TARGETS)
        set(AMDGPU_TARGETS gfx1201)
    endif()
    set(ML8_MOE_DIR ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cuda/ml8-moe)

    # Routing: stable sort and combine vs CPU reference. -ffp-contract=off keeps the combine order.
    llama_build_and_test(test-ml8-moe-route.cpp ${ML8_MOE_DIR}/ml8-moe-route.cu)
    set_source_files_properties(test-ml8-moe-route.cpp ${ML8_MOE_DIR}/ml8-moe-route.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(test-ml8-moe-route PRIVATE ${ML8_MOE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
    target_compile_options(test-ml8-moe-route PRIVATE -ffp-contract=off)
    set_target_properties(test-ml8-moe-route PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # Rotate + per-128 E4M3 quantize vs ml8-moe-ref.h, bitwise. -ffp-contract=off keeps the f32 order.
    llama_build_and_test(test-ml8-moe-quant.cpp ${ML8_MOE_DIR}/ml8-moe-quant.cu)
    set_source_files_properties(test-ml8-moe-quant.cpp ${ML8_MOE_DIR}/ml8-moe-quant.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(test-ml8-moe-quant PRIVATE ${ML8_MOE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
    target_compile_options(test-ml8-moe-quant PRIVATE -ffp-contract=off)
    set_target_properties(test-ml8-moe-quant PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # Grouped WMMA GEMMs (gate_up, down) vs the ml8-moe-ref.h fold.
    llama_build_and_test(test-ml8-moe-gemm.cpp ${ML8_MOE_DIR}/ml8-moe-gemm.cu)
    set_source_files_properties(test-ml8-moe-gemm.cpp ${ML8_MOE_DIR}/ml8-moe-gemm.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(test-ml8-moe-gemm PRIVATE ${ML8_MOE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
    set_target_properties(test-ml8-moe-gemm PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # Full fused pipeline (route -> rot -> gate_up -> rot -> down -> combine): HIP graph capture and
    # replay vs eager, bitwise. Compiles the three kernel .cu files directly.
    llama_build_and_test(test-ml8-moe-capture.cpp ${ML8_MOE_DIR}/ml8-moe-route.cu ${ML8_MOE_DIR}/ml8-moe-quant.cu ${ML8_MOE_DIR}/ml8-moe-gemm.cu)
    set_source_files_properties(test-ml8-moe-capture.cpp ${ML8_MOE_DIR}/ml8-moe-route.cu ${ML8_MOE_DIR}/ml8-moe-quant.cu ${ML8_MOE_DIR}/ml8-moe-gemm.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(test-ml8-moe-capture PRIVATE ${ML8_MOE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
    set_target_properties(test-ml8-moe-capture PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # Standalone HIP benchmark of the fused MoE pipeline: stages and total captured as HIP graphs, timed with
    # hipEvents. NOT a ctest test: run by hand on the GPU with PM4_ALLOW_GPU_TEST=1 and --device-bus
    # (see the header of tests/bench-ml8-moe.cpp).
    llama_build(bench-ml8-moe.cpp ${ML8_MOE_DIR}/ml8-moe-route.cu ${ML8_MOE_DIR}/ml8-moe-quant.cu ${ML8_MOE_DIR}/ml8-moe-gemm.cu LINK ggml ggml-hip)
    set_source_files_properties(bench-ml8-moe.cpp ${ML8_MOE_DIR}/ml8-moe-route.cu ${ML8_MOE_DIR}/ml8-moe-quant.cu ${ML8_MOE_DIR}/ml8-moe-gemm.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(bench-ml8-moe PRIVATE ${ML8_MOE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
    set_target_properties(bench-ml8-moe PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # ml8_4_kv (TURBO4_FP8_BS256) flash attention on the vec kernel vs a decoded-cache host reference, mixed /
    # sparse / dense masks. NOT a ctest test: it refuses to run without PM4_ALLOW_GPU_TEST=1 and
    # PM4_TEST_PCI_BUS=<hex bus of device 0>. Run by hand (see the header of tests/test-ml8kv-fattn.hip).
    llama_build(test-ml8kv-fattn.hip LINK ggml ggml-hip)
    set_source_files_properties(test-ml8kv-fattn.hip PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ml8kv-fattn PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # T5 lookahead expert prefetch: links ggml-hip, which already globs ggml-cuda/ml8-moe/*.cu (the pf .cu files are
    # compiled there). Compiling them into the test too would define the same symbols twice, so they are not listed here.
    # Built but not registered with ctest. Run by hand: build/bin/test-ml8-pf [device].
    llama_build(test-ml8-pf.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ml8-pf.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(test-ml8-pf PRIVATE ${ML8_MOE_DIR} ${CMAKE_SOURCE_DIR}/ggml/src)
    set_target_properties(test-ml8-pf PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
endif()

# NVFP4 grouped MoE (rfp_moe_wmma_v, rdna4-fast/rfp-moe.cu) at the DSpark verify shape: us/call and GB/s over the
# union experts for variants fused / fused-v2 / split. NOT a ctest test: run by hand (see the header of the .cpp).
if (GGML_HIP AND GGML_HIP_INKLING)  # Inkling/RDNA4 fast-path kernels: gfx12-only builds
    llama_build(test-rw-moe-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-rw-moe-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-rw-moe-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # ikf_attn (Inkling decode / verify attention: split-KV + combine) at long context, ML8_4 KV. NOT a ctest test: run by hand.
    llama_build(test-ikf-attn-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-attn-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-attn-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
    llama_build(test-ikf-attn-pf-nkv.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-attn-pf-nkv.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-attn-pf-nkv PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # KV spill (ikf_attn_part1 / part2 / partial, prep c1 routing) vs ikf_attn. NOT a ctest test: run by hand.
    llama_build(test-ikf-attn-spill.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-attn-spill.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-attn-spill PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # cross-device split decode attention (phase 1): two-GPU microbench of ikf_attn_splits / ikf_attn_combine_only. NOT a ctest test.
    llama_build(test-ikf-xdev-attn-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-xdev-attn-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-xdev-attn-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # cross-device head-split decode attention (two kv-head groups, wire codecs on the q pull / output push). NOT a ctest test.
    llama_build(test-ikf-xdev-head-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-xdev-head-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-xdev-head-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # cross-device expert-split MoE (rfp_moe_wmma_v, fused variant): two-GPU microbench of one decode MoE layer. NOT a ctest test.
    llama_build(test-xdev-moe-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-xdev-moe-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-moe-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # P8 TP gate G1: fused decode MoE time vs expert F slice width (single device). NOT a ctest test.
    llama_build(test-tp-fslice-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-tp-fslice-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-tp-fslice-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # per-launch / per-block overhead (fence, atomics) on one device: 9070 (TB3) vs R9700. NOT a ctest test.
    llama_build(test-xdev-ovh-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-xdev-ovh-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-ovh-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # copy-engine peer transfers at IKF_TP=2 exchange sizes (dev0 <-> dev1). NOT a ctest test.
    llama_build(test-xdev-dma-bench.cpp LINK ggml ggml-hip hsa-runtime64::hsa-runtime64)
    # IKF_TP2_PP copy-engine path (ik-xdma.cu): dependency ordering, cross-card producer, overlap with compute. NOT a ctest test.
    llama_build(test-xdev-sdma-dep.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-xdev-sdma-dep.cpp PROPERTIES LANGUAGE HIP)
    # unprofiled per-kernel speed of the engine's small prefill kernels on each card. NOT a ctest test.
    llama_build(test-xdev-kspeed.cpp LINK ggml ggml-hip)
    llama_build(test-ml8-gemm.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ml8-gemm.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ml8-gemm PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
    set_source_files_properties(test-xdev-kspeed.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-kspeed PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
    set_source_files_properties(test-xdev-sdma-dep.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-sdma-dep PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
    set_source_files_properties(test-xdev-dma-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-dma-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
    llama_build(test-xdev-link-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-xdev-link-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-link-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # cross-device handoff transport microbench (flag-in-data mailboxes, device-1 persistent worker). NOT a ctest test.
    llama_build(test-xdev-mailbox-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-xdev-mailbox-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-xdev-mailbox-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # two-GPU decode layer-pass bench (4/4 KV-head split, ml16_12 exchanges, Inkling 2 Mini shapes). NOT a ctest test.
    llama_build(test-ikf-xdev-layer-bench.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-xdev-layer-bench.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-xdev-layer-bench PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # two-card handoff (inkling/ik-xdev.cu): dev0 sends f32 blocks through the mailbox, dev1 receives; bit-exact + timing.
    # NOT a ctest test.
    llama_build(test-ikf-xdev-handoff.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ikf-xdev-handoff.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ikf-xdev-handoff PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")

    # ml16_12 wire codec (inkling/ik-wire.cuh): device encode/decode vs host reference, bit-exact. NOT a ctest test.
    llama_build(test-ik-wire.cpp LINK ggml ggml-hip)
    set_source_files_properties(test-ik-wire.cpp PROPERTIES LANGUAGE HIP)
    set_target_properties(test-ik-wire PROPERTIES HIP_ARCHITECTURES "${AMDGPU_TARGETS}")
endif()

# MAD-137: mt:: tier primitive unit tests
# These compile a small slice of src/memory-tier/ directly into the test
# binary because the classes aren't exported through the public llama
# API. src/ is added to the include path so internal headers (llama-impl.h)
# resolve.
llama_build_and_test(test-mt-block-pool.cpp ../src/memory-tier/mt-block-pool.cpp)
target_include_directories(test-mt-block-pool PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-mt-block-table.cpp
    ../src/memory-tier/mt-block-table.cpp
    ../src/memory-tier/mt-block-pool.cpp)
target_include_directories(test-mt-block-table PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-mt-block-semantic-index.cpp
    ../src/memory-tier/mt-semantic.cpp)
target_include_directories(test-mt-block-semantic-index PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-mt-tiered-thin.cpp
    ../src/memory-tier/mt-semantic.cpp)
target_include_directories(test-mt-tiered-thin PRIVATE ${CMAKE_SOURCE_DIR}/src)

# MAD-137: paged-cache integration test. Needs a real model (skips
# gracefully when LLAMACPP_TEST_MODELFILE / argv[1] are unset). Links
# the full llama lib because llama_kv_cache_paged is part of it.
llama_build_and_test(test-paged-lifecycle.cpp)
target_link_libraries(test-paged-lifecycle PRIVATE llama llama-common)
target_include_directories(test-paged-lifecycle PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/common)

llama_build_and_test(test-dsv4-comp-plan.cpp)
target_link_libraries(test-dsv4-comp-plan PRIVATE llama llama-common)
target_include_directories(test-dsv4-comp-plan PRIVATE ${CMAKE_SOURCE_DIR}/src)

llama_build_and_test(test-cuda-graph-cache.cpp)
target_include_directories(test-cuda-graph-cache PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src/ggml-cuda ${CMAKE_SOURCE_DIR}/ggml/src)

llama_build_and_test(test-paged-semantic.cpp)
target_link_libraries(test-paged-semantic PRIVATE llama llama-common)
target_include_directories(test-paged-semantic PRIVATE ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/common)

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# CPU-tier expert benchmark (mirrors wp-expert-worker cpu_tier_compute_one; not a test)
add_executable(wp-cpu-tier-expert-bench wp-cpu-tier-expert-bench.cpp)
target_link_libraries(wp-cpu-tier-expert-bench PRIVATE ggml ${CMAKE_DL_LIBS})
target_compile_features(wp-cpu-tier-expert-bench PRIVATE cxx_std_17)
