# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
else()
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    add_subdirectory(wp-expert-descriptor)
    add_subdirectory(wp-expert-shard)
    add_subdirectory(wp-expert-worker)
    add_subdirectory(wp-worker-replay)
    add_subdirectory(wp-worker-verify)
    add_subdirectory(wp-expert-dispatcher)
    add_subdirectory(wp-dense-extract)
    add_subdirectory(wp-repack)
    add_subdirectory(ml8-radiance-convert)
    add_subdirectory(wp-stage-split)
    add_subdirectory(pipeline)
    add_subdirectory(wp-wire-bench)
    add_subdirectory(wp-segment-worker)
    if (LLAMA_BUILD_SERVER)
        # the chat app lives in ui/apps/chat, outside tools/
        add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../ui/apps/chat ${CMAKE_BINARY_DIR}/ui/apps/chat)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(system1-rows)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (GGML_HIP)
        find_package(PkgConfig QUIET)
        if (PkgConfig_FOUND)
            pkg_check_modules(WP_PROBE_LIBURING QUIET IMPORTED_TARGET liburing)
            if (WP_PROBE_LIBURING_FOUND)
                add_subdirectory(wp-dmabuf-probe)
            endif()
        endif()
    endif()
    if (LLAMA_CONNECT)
        add_subdirectory(connect)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    add_subdirectory(results)
endif()
