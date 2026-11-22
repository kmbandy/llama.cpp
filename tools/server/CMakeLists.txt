include_directories(${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})

# server-context containing the core server logic, used by llama-server and CLI

set(TARGET server-context)

add_library(${TARGET} STATIC
    server-chat.cpp
    server-chat.h
    server-task.cpp
    server-task.h
    server-queue.cpp
    server-queue.h
    server-common.cpp
    server-common.h
    server-decision.cpp
    server-decision.h
    server-context.cpp
    server-context.h
    server-realtime.cpp
    server-realtime.h
    server-stream.cpp
    server-stream.h
    server-tools.cpp
    server-tools.h
    server-mcp.cpp
    server-mcp.h
    server-schema.cpp
    server-schema.h
    server-slot-sched.cpp
    server-slot-sched.h
)

if (BUILD_SHARED_LIBS)
    set_target_properties(${TARGET} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()

target_include_directories(${TARGET} PRIVATE ../mtmd)
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${PROJECT_SOURCE_DIR}/src)
if(GGML_HIP)
    target_include_directories(${TARGET} PRIVATE /opt/rocm/include)
    target_compile_definitions(${TARGET} PRIVATE __HIP_PLATFORM_AMD__)
endif()
target_link_libraries(${TARGET} PUBLIC llama-common llama-expert-dispatch mtmd ${CMAKE_THREAD_LIBS_INIT})
target_link_libraries(${TARGET} PRIVATE vendor::hash)

# [MAD-445] CPU-only unit test for the cross-request prefix-cache token matching logic.
# No GPU, no model load -- see tools/server/tests-cpp/test-prefix-cache-match.cpp.
if (LLAMA_BUILD_TESTS AND NOT CMAKE_JS_VERSION)
    add_executable(test-prefix-cache-match tests-cpp/test-prefix-cache-match.cpp)
    target_include_directories(test-prefix-cache-match PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/src ../mtmd)
    target_link_libraries(test-prefix-cache-match PRIVATE server-context)
    add_test(NAME test-prefix-cache-match COMMAND test-prefix-cache-match)
endif()

# llama-server-impl: server logic, reusable by app

set(TARGET llama-server-impl)

add_library(${TARGET}
    server.cpp
    server-connect.cpp
    server-connect.h
    server-http.cpp
    server-http.h
    server-models.cpp
    server-models.h
    server-node.cpp
    server-node.h
    server-router-node-client.cpp
    server-router-node-client.h
    server-router-admission.cpp
    server-router-admission.h
    server-router-board.cpp
    server-router-board.h
    server-router-groups.cpp
    server-router-groups.h
    server-router-group-lifecycle.cpp
    server-router-group-lifecycle.h
    server-router-holds.cpp
    server-router-holds.h
    server-router-ledger.cpp
    server-router-ledger.h
    server-router-machines.cpp
    server-router-machines.h
    server-router-policy.cpp
    server-router-policy.h
    server-router-probe.cpp
    server-router-probe.h
    server-slot-store.cpp
    server-slot-store.h
    server-models-sched.cpp
    server-models-sched.h
)
set_target_properties(${TARGET} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ../mtmd ${PROJECT_SOURCE_DIR} ../wp-expert-worker)
target_link_libraries(${TARGET} PUBLIC server-context llama-ui cpp-httplib llama-wp-expert-worker-lib ${CMAKE_THREAD_LIBS_INIT})

add_dependencies(${TARGET} llama-ui-assets)

if(LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} LIBRARY)
endif()

# llama-server executable

set(TARGET llama-server)

add_executable(${TARGET} main.cpp)
install(TARGETS ${TARGET} RUNTIME)

target_link_libraries(${TARGET} PRIVATE llama-server-impl)
if(GGML_HIP)
    target_include_directories(${TARGET} PRIVATE /opt/rocm/include)
    target_compile_definitions(${TARGET} PRIVATE __HIP_PLATFORM_AMD__)
endif()
target_compile_features(${TARGET} PRIVATE cxx_std_17)
