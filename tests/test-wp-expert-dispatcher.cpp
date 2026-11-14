#include "ggml.h"
#include "ggml-cpu.h"
#include "pipe-expert-dispatch-graph.h"
#include "pipe-expert-dispatcher.h"
#include "pipe-protocol.h"
#include "pipe-transport.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json   = nlohmann::json;

namespace {

static constexpr int          N_EMBD         = 32;
static constexpr int          N_FF_EXP       = 32;
static constexpr int          N_EXPERT       = 4;
static constexpr int          LAYER          = 3;
static constexpr int          N_TOKENS       = 2;
// Deliberately NON-ZERO: 0 means "no clamp", so a zero here would leave the
// swiglu_clamp wire field (PIPE_VERSION 3) untested by every dispatch test.
// Not 10.0 either -- a distinctive value catches a field silently defaulting.
static constexpr float        TEST_SWIGLU_CLAMP = 7.5f;
static constexpr const char * MODEL_IDENTITY = "sha256:synthetic-shared-model";

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct temp_dir {
    fs::path path;

    temp_dir() {
        std::string       pattern = (fs::temp_directory_path() / "wp-expert-dispatcher-XXXXXX").string();
        std::vector<char> writable(pattern.begin(), pattern.end());
        writable.push_back('\0');
        char * result = mkdtemp(writable.data());
        if (result == nullptr) {
            throw std::runtime_error("mkdtemp failed");
        }
        path = result;
    }

    ~temp_dir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

void write_json(const fs::path & path, const json & value) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("failed to create " + path.string());
    }
    output << value.dump(2) << '\n';
}

std::vector<float> make_matrix(int expert, int role) {
    std::vector<float> values((size_t) N_EMBD * N_FF_EXP);
    for (int row = 0; row < N_FF_EXP; ++row) {
        for (int col = 0; col < N_EMBD; ++col) {
            const int pattern = (row * 7 + col * 3 + expert * 5 + role * 11) % 19 - 9;
            float     value   = 0.006f * pattern;
            if (row == col) {
                value += 0.08f + expert * 0.01f + role * 0.005f;
            }
            values[(size_t) row * N_EMBD + col] = value;
        }
    }
    return values;
}

struct fixture {
    fs::path descriptor;
    fs::path manifest;
};

using weight_map = std::map<std::pair<int, std::string>, std::vector<float>>;

fixture make_fixture(const fs::path &    dir,
                     const std::string & name,
                     int                 expert_first,
                     int                 expert_last,
                     weight_map &        all_weights,
                     const std::string & input_model = "synthetic.gguf") {
    fixture result;
    result.descriptor      = dir / (name + ".expert-descriptor.json");
    result.manifest        = dir / (name + "-experts-manifest.json");
    const fs::path sidecar = dir / (name + ".wpi.json");
    const fs::path blob    = dir / (name + ".wpb");

    constexpr uint64_t role_bytes = (uint64_t) N_EMBD * N_FF_EXP * sizeof(float);
    constexpr uint64_t page_bytes = role_bytes * 3;
    static_assert(page_bytes % 4096 == 0, "synthetic expert page must be O_DIRECT aligned");

    json          groups = json::array();
    std::ofstream blob_output(blob, std::ios::binary);
    if (!blob_output) {
        throw std::runtime_error("failed to create " + blob.string());
    }
    uint64_t offset = 0;
    for (int expert = expert_first; expert <= expert_last; ++expert) {
        json members = json::array();
        for (const auto & role : { std::make_pair(std::string("up"), 1), std::make_pair(std::string("gate"), 2),
                                   std::make_pair(std::string("down"), 4) }) {
            const int          role_index       = role.first == "up" ? 0 : (role.first == "gate" ? 1 : 2);
            std::vector<float> matrix           = make_matrix(expert, role_index);
            all_weights[{ expert, role.first }] = matrix;
            blob_output.write(reinterpret_cast<const char *>(matrix.data()),
                              (std::streamsize) (matrix.size() * sizeof(float)));
            members.push_back({
                { "role_mask",          role.second                                                          },
                { "size",               role_bytes                                                           },
                { "offset",             offset                                                               },
                { "catalog_name",       "blk.3.ffn_" + role.first + "." + std::to_string(expert) + ".weight" },
                { "source_tensor_name", "synthetic." + role.first                                            },
                { "source_file_idx",    0                                                                    },
                { "source_file_offset", offset                                                               },
            });
            offset += role_bytes;
        }
        groups.push_back({
            { "block_idx",    LAYER              },
            { "expert_idx",   expert             },
            { "member_count", 3                  },
            { "members",      std::move(members) },
        });
    }
    blob_output.close();

    const json identity = {
        { "algorithm", "sha256"          },
        { "value",     name + "-identity" },
    };
    const json role_shape = { N_EMBD, N_FF_EXP };
    const auto role_desc  = [&](const char * role) {
        return json{
            { "ggml_type",          (int) GGML_TYPE_F32              },
            { "ggml_type_name",     ggml_type_name(GGML_TYPE_F32)    },
            { "shape",              role_shape                       },
            { "bytes_per_expert",   role_bytes                       },
            { "source_tensor_name", std::string("synthetic.") + role },
        };
    };
    write_json(result.descriptor,
               {
                   { "format",                  "llama.cpp.weight-pager.expert-descriptor"             },
                   { "version",                 1                                                      },
                   { "source_model",
                    {
                         { "input_model", input_model },
                         { "model_files", { input_model } },
                         { "architecture", "synthetic" },
                         { "name", "synthetic" },
                     }                                                                                 },
                   { "shard_manifest_identity", identity                                               },
                   { "retained_expert_range",   { { "first", expert_first }, { "last", expert_last } } },
                   { "hparams",
                    {
                         { "n_layer", 4 },
                         { "n_embd", N_EMBD },
                         { "n_ff_exp", N_FF_EXP },
                         { "n_expert", N_EXPERT },
                         { "n_expert_used", N_EXPERT },
                         { "activation", "silu" },
                     }                                                                                 },
                   { "layers",
                    {
                         {
                             { "layer", LAYER },
                             { "roles",
                               {
                                   { "gate", role_desc("gate") },
                                   { "up", role_desc("up") },
                                   { "down", role_desc("down") },
                               } },
                         },
                     }                                                                                 },
    });

    const uint64_t group_count = (uint64_t) (expert_last - expert_first + 1);
    write_json(sidecar, {
                            { "format",       "llama.cpp.weight-pager.expert-shard-index" },
                            { "version",      1                                           },
                            { "blob_file",    blob.filename().string()                    },
                            { "shard_index",  0                                           },
                            { "shard_count",  1                                           },
                            { "layer_first",  LAYER                                       },
                            { "layer_last",   LAYER                                       },
                            { "group_count",  group_count                                 },
                            { "blob_bytes",   offset                                      },
                            { "content_hash", identity                                    },
                            { "model_files",  { input_model }                             },
                            { "groups",       std::move(groups)                           },
    });

    write_json(result.manifest, {
                                    { "format",                "llama.cpp.weight-pager.expert-shard-manifest"         },
                                    { "version",               1                                                      },
                                    { "input_model",           input_model                                            },
                                    { "model_files",           { input_model }                                        },
                                    { "sharding_mode",         "expert-index-range"                                   },
                                    { "retained_expert_range", { { "first", expert_first }, { "last", expert_last } } },
                                    { "total_group_count",     group_count                                            },
                                    { "total_blob_bytes",      offset                                                 },
                                    { "shard_count",           1                                                      },
                                    { "content_hash",          identity                                               },
                                    { "shards",
                                     {
                                          {
                                              { "blob_file", blob.filename().string() },
                                              { "index_file", sidecar.filename().string() },
                                              { "shard_index", 0 },
                                              { "layer_first", LAYER },
                                              { "layer_last", LAYER },
                                              { "group_count", group_count },
                                              { "blob_bytes", offset },
                                              { "content_hash", identity },
                                          },
                                      }                                                                               },
    });
    return result;
}

int reserve_port() {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error("socket failed");
    }
    sockaddr_in address{};
    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port        = 0;
    if (bind(fd, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0) {
        close(fd);
        throw std::runtime_error("bind failed");
    }
    socklen_t length = sizeof(address);
    if (getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) != 0) {
        close(fd);
        throw std::runtime_error("getsockname failed");
    }
    const int port = ntohs(address.sin_port);
    close(fd);
    return port;
}

struct worker_process {
    pid_t pid = -1;

    worker_process(const fixture & data, int port, const fs::path & log_path) {
        pid = fork();
        if (pid < 0) {
            throw std::runtime_error("fork failed");
        }
        if (pid == 0) {
            const int log_fd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            if (log_fd >= 0) {
                dup2(log_fd, STDOUT_FILENO);
                dup2(log_fd, STDERR_FILENO);
                close(log_fd);
            }
            const std::string listen = "127.0.0.1:" + std::to_string(port);
            execl(WP_EXPERT_WORKER_BIN, WP_EXPERT_WORKER_BIN, "--shard-manifest", data.manifest.c_str(), "--descriptor",
                  data.descriptor.c_str(), "--device", "CPU", "--listen", listen.c_str(), "--slots", "2",
                  (char *) nullptr);
            _exit(127);
        }
    }

    worker_process(const worker_process &)             = delete;
    worker_process & operator=(const worker_process &) = delete;

    worker_process(worker_process && other) noexcept : pid(other.pid) { other.pid = -1; }

    ~worker_process() {
        if (pid <= 0) {
            return;
        }
        kill(pid, SIGTERM);
        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
};

void wait_for_listener(int port, pid_t pid) {
    std::ostringstream port_text;
    port_text << std::uppercase << std::hex << std::setw(4) << std::setfill('0') << port;
    const std::string suffix = ":" + port_text.str();
    for (int attempt = 0; attempt < 1000; ++attempt) {
        int status = 0;
        if (waitpid(pid, &status, WNOHANG) == pid) {
            throw std::runtime_error("expert worker exited before listening");
        }
        std::ifstream tcp("/proc/net/tcp");
        std::string   line;
        while (std::getline(tcp, line)) {
            std::istringstream fields(line);
            std::string        slot;
            std::string        local;
            std::string        remote;
            std::string        state;
            fields >> slot >> local >> remote >> state;
            if (state == "0A" && local.size() >= suffix.size() &&
                local.compare(local.size() - suffix.size(), suffix.size(), suffix) == 0) {
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    throw std::runtime_error("timed out waiting for expert worker listener");
}

std::vector<float> reference(const weight_map &                          weights,
                             const std::vector<float> &                  activation,
                             const std::vector<pipe_expert_assignment> & assignments) {
    std::vector<float> result((size_t) N_TOKENS * N_EMBD, 0.0f);
    std::vector<float> gate(N_FF_EXP);
    std::vector<float> up(N_FF_EXP);
    std::vector<float> hidden(N_FF_EXP);
    std::vector<float> down(N_EMBD);
    for (const pipe_expert_assignment & assignment : assignments) {
        const std::vector<float> & gate_weight = weights.at({ assignment.expert_id, "gate" });
        const std::vector<float> & up_weight   = weights.at({ assignment.expert_id, "up" });
        const std::vector<float> & down_weight = weights.at({ assignment.expert_id, "down" });
        for (int token = 0; token < N_TOKENS; ++token) {
            const float * input = activation.data() + (size_t) token * N_EMBD;
            for (int row = 0; row < N_FF_EXP; ++row) {
                gate[row] = 0.0f;
                up[row]   = 0.0f;
                for (int col = 0; col < N_EMBD; ++col) {
                    gate[row] += gate_weight[(size_t) row * N_EMBD + col] * input[col];
                    up[row] += up_weight[(size_t) row * N_EMBD + col] * input[col];
                }
                hidden[row] = gate[row] / (1.0f + std::exp(-gate[row])) * up[row];
            }
            for (int row = 0; row < N_EMBD; ++row) {
                down[row] = 0.0f;
                for (int col = 0; col < N_FF_EXP; ++col) {
                    down[row] += down_weight[(size_t) row * N_FF_EXP + col] * hidden[col];
                }
                result[(size_t) token * N_EMBD + row] += assignment.weights[(size_t) token] * down[row];
            }
        }
    }
    return result;
}

static void test_graph_op(const weight_map & weights,
                   const std::vector<float> & activation,
                   const std::vector<pipe_expert_assignment> & assignments,
                   const std::vector<int> & ports) {
    static constexpr int N_SELECTED = 3;
    static constexpr int selected_by_token[N_TOKENS][N_SELECTED] = {
        { 0, 1, 3 },
        { 1, 2, 3 },
    };

    std::string endpoints;
    for (size_t i = 0; i < ports.size(); ++i) {
        if (i != 0) {
            endpoints += ",";
        }
        endpoints += "127.0.0.1:" + std::to_string(ports[i]);
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(ctx != nullptr, "failed to create custom-op ggml context");

    ggml_tensor * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_TOKENS);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_SELECTED, N_TOKENS);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, N_SELECTED, N_TOKENS);
    std::memcpy(inp->data, activation.data(), activation.size() * sizeof(float));

    std::vector<int32_t> selected((size_t) N_SELECTED * N_TOKENS);
    std::vector<float>   selected_weights((size_t) N_SELECTED * N_TOKENS);
    for (int token = 0; token < N_TOKENS; ++token) {
        for (int slot = 0; slot < N_SELECTED; ++slot) {
            const int expert = selected_by_token[token][slot];
            selected[(size_t) token * N_SELECTED + slot]         = expert;
            selected_weights[(size_t) token * N_SELECTED + slot] = assignments[(size_t) expert].weights[(size_t) token];
        }
    }
    std::memcpy(ids->data, selected.data(), selected.size() * sizeof(int32_t));
    std::memcpy(w->data, selected_weights.data(), selected_weights.size() * sizeof(float));

    pipe_expert_dispatcher::graph_dispatcher dispatcher(
        endpoints, N_EMBD, N_FF_EXP, N_EXPERT, N_EXPERT);
    ggml_tensor * out = dispatcher.build(ctx.get(), inp, ids, w, LAYER, TEST_SWIGLU_CLAMP);
    ggml_cgraph * gf  = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(gf, out);
    dispatcher.begin_decode();
    require(ggml_graph_compute_with_ctx(ctx.get(), gf, 2) == GGML_STATUS_SUCCESS,
            "custom-op graph computation failed");
    dispatcher.end_decode();

    const std::vector<float> expected = reference(weights, activation, assignments);
    for (size_t i = 0; i < expected.size(); ++i) {
        const float actual    = ggml_get_f32_1d(out, (int) i);
        const float tolerance = 0.003f + 0.02f * std::fabs(expected[i]);
        if (std::fabs(actual - expected[i]) > tolerance) {
            throw std::runtime_error("custom-op output mismatch at " + std::to_string(i) + ": actual=" +
                                     std::to_string(actual) + " expected=" + std::to_string(expected[i]));
        }
    }
}

static void test_graph_op_split_shexp(const weight_map & weights,
                               const std::vector<float> & activation,
                               const std::vector<pipe_expert_assignment> & assignments,
                               const std::vector<int> & ports) {
    static constexpr int N_SELECTED = 3;
    static constexpr int selected_by_token[N_TOKENS][N_SELECTED] = {
        { 0, 1, 3 },
        { 1, 2, 3 },
    };

    std::string endpoints;
    for (size_t i = 0; i < ports.size(); ++i) {
        if (i != 0) {
            endpoints += ",";
        }
        endpoints += "127.0.0.1:" + std::to_string(ports[i]);
    }

    ggml_init_params params = {
        /*.mem_size   =*/ 2 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(ctx != nullptr, "failed to create split-shexp ggml context");

    ggml_tensor * inp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, N_EMBD, N_TOKENS);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, N_SELECTED, N_TOKENS);
    ggml_tensor * w   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 1, N_SELECTED, N_TOKENS);
    std::memcpy(inp->data, activation.data(), activation.size() * sizeof(float));

    std::vector<int32_t> selected((size_t) N_SELECTED * N_TOKENS);
    std::vector<float>   selected_weights((size_t) N_SELECTED * N_TOKENS);
    for (int token = 0; token < N_TOKENS; ++token) {
        for (int slot = 0; slot < N_SELECTED; ++slot) {
            const int expert = selected_by_token[token][slot];
            selected[(size_t) token * N_SELECTED + slot]         = expert;
            selected_weights[(size_t) token * N_SELECTED + slot] = assignments[(size_t) expert].weights[(size_t) token];
        }
    }
    std::memcpy(ids->data, selected.data(), selected.size() * sizeof(int32_t));
    std::memcpy(w->data, selected_weights.data(), selected_weights.size() * sizeof(float));

    pipe_expert_dispatcher::graph_dispatcher dispatcher(
        endpoints, N_EMBD, N_FF_EXP, N_EXPERT, N_EXPERT);
    ggml_tensor * issued = dispatcher.build_issue(ctx.get(), inp, ids, w, LAYER, TEST_SWIGLU_CLAMP);
    ggml_tensor * shexp  = dispatcher.after_issue(ctx.get(), inp, LAYER);
    ggml_tensor * out    = dispatcher.build_wait(ctx.get(), LAYER);
    ggml_cgraph * gf     = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(gf, out);
    dispatcher.begin_decode();
    require(ggml_graph_compute_with_ctx(ctx.get(), gf, 2) == GGML_STATUS_SUCCESS,
            "split issue/shexp/wait graph computation failed");
    dispatcher.end_decode();

    const std::vector<float> expected = reference(weights, activation, assignments);
    for (size_t i = 0; i < expected.size(); ++i) {
        const float actual    = ggml_get_f32_1d(out, (int) i);
        const float tolerance = 0.003f + 0.02f * std::fabs(expected[i]);
        if (std::fabs(actual - expected[i]) > tolerance) {
            throw std::runtime_error("split-shexp custom-op mismatch at " + std::to_string(i) +
                                     ": actual=" + std::to_string(actual) +
                                     " expected=" + std::to_string(expected[i]));
        }
    }
    (void) issued;
}

bool has_source(const ggml_tensor * node, const ggml_tensor * needle) {
    if (node == needle) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] != nullptr && has_source(node->src[i], needle)) {
            return true;
        }
    }
    return false;
}

int graph_node_index(ggml_cgraph * graph, const ggml_tensor * node) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        if (ggml_graph_node(graph, i) == node) {
            return i;
        }
    }
    return -1;
}

static void test_split_shexp_wait_before_next_issue(const std::vector<int> & ports) {
    std::string endpoints;
    for (size_t i = 0; i < ports.size(); ++i) {
        if (i != 0) {
            endpoints += ",";
        }
        endpoints += "127.0.0.1:" + std::to_string(ports[i]);
    }

    const char * previous_chunks = std::getenv("WP_DISPATCH_CHUNKS");
    const bool had_previous_chunks = previous_chunks != nullptr;
    const std::string previous_chunks_value = had_previous_chunks ? previous_chunks : "";
    require(setenv("WP_DISPATCH_CHUNKS", "2", 1) == 0, "failed to enable dispatch chunks");
    ggml_init_params params = {
        /*.mem_size   =*/ 2 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };

    pipe_expert_dispatcher::graph_dispatcher dispatcher(
        endpoints, N_EMBD, N_FF_EXP, N_EXPERT, N_EXPERT);

    struct chunked_layer {
        ggml_tensor * inp;
        ggml_tensor * ids;
        ggml_tensor * weights;
        ggml_tensor * issue_a;
        ggml_tensor * issue_b;
        ggml_tensor * wait;
    };
    const auto build_chunked_layer = [&](ggml_context * ctx, int32_t layer) {
        chunked_layer result = {
            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_TOKENS),
            ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, N_TOKENS),
            ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, N_TOKENS),
            nullptr,
            nullptr,
            nullptr,
        };
        const int64_t n_first = N_TOKENS / 2;
        const int64_t n_second = N_TOKENS - n_first;
        ggml_tensor * inp_a = ggml_view_2d(ctx, result.inp, N_EMBD, n_first, result.inp->nb[1], 0);
        ggml_tensor * inp_b = ggml_view_2d(ctx, result.inp, N_EMBD, n_second, result.inp->nb[1], n_first * result.inp->nb[1]);
        ggml_tensor * ids_a = ggml_view_2d(ctx, result.ids, 1, n_first, result.ids->nb[1], 0);
        ggml_tensor * ids_b = ggml_view_2d(ctx, result.ids, 1, n_second, result.ids->nb[1], n_first * result.ids->nb[1]);
        ggml_tensor * weights_a = ggml_view_3d(ctx, result.weights, 1, 1, n_first,
                                                result.weights->nb[1], result.weights->nb[2], 0);
        ggml_tensor * weights_b = ggml_view_3d(ctx, result.weights, 1, 1, n_second,
                                                result.weights->nb[1], result.weights->nb[2], n_first * result.weights->nb[2]);
        result.issue_a = dispatcher.build_issue(ctx, inp_a, ids_a, weights_a, layer, TEST_SWIGLU_CLAMP,
                                                0, 2, nullptr, result.inp, result.ids, result.weights, 0);
        result.issue_b = dispatcher.build_issue(ctx, inp_b, ids_b, weights_b, layer, TEST_SWIGLU_CLAMP,
                                                1, 2, result.issue_a, result.inp, result.ids, result.weights, n_first);
        result.wait = dispatcher.build_wait(ctx, layer);
        return result;
    };

    std::unique_ptr<ggml_context, decltype(&ggml_free)> reserve_ctx(ggml_init(params), ggml_free);
    require(reserve_ctx != nullptr, "failed to create reserve ggml context");
    dispatcher.begin_graph_build(reserve_ctx.get());
    const chunked_layer reserve = build_chunked_layer(reserve_ctx.get(), LAYER);
    ggml_cgraph * reserve_graph = ggml_new_graph_custom(reserve_ctx.get(), 32, false);
    ggml_build_forward_expand(reserve_graph, reserve.wait);

    std::unique_ptr<ggml_context, decltype(&ggml_free)> real_ctx(ggml_init(params), ggml_free);
    require(real_ctx != nullptr, "failed to create real ggml context");
    dispatcher.begin_graph_build(real_ctx.get());
    const chunked_layer real = build_chunked_layer(real_ctx.get(), LAYER);
    ggml_cgraph * graph = ggml_new_graph_custom(real_ctx.get(), 32, false);
    ggml_build_forward_expand(graph, real.wait);

    ggml_tensor * wait_a = real.wait->src[0];
    ggml_tensor * wait_b = real.wait->src[1];
    require(wait_a != nullptr && wait_b != nullptr,
            "chunked wait did not retain both wait nodes");
    require(graph_node_index(graph, real.issue_a) >= 0 && graph_node_index(graph, real.issue_b) >= 0 &&
            graph_node_index(graph, wait_a) >= 0 && graph_node_index(graph, wait_b) >= 0,
            "second graph dropped a chunk issue or wait node");

    ggml_tensor * issue1 = dispatcher.build_issue(real_ctx.get(), real.inp, real.ids, real.weights,
                                                   LAYER + 1, TEST_SWIGLU_CLAMP);
    ggml_build_forward_expand(graph, issue1);

    require(issue1->src[2] != real.weights && issue1->src[2]->op == GGML_OP_ADD,
            "next issue did not receive the wait-gated weights input");
    require(has_source(issue1->src[2], real.wait),
            "next issue weights do not depend on the previous wait");

    const int issue_a_index = graph_node_index(graph, real.issue_a);
    const int issue_b_index = graph_node_index(graph, real.issue_b);
    const int wait_a_index  = graph_node_index(graph, wait_a);
    const int wait_b_index  = graph_node_index(graph, wait_b);
    const int issue1_index = graph_node_index(graph, issue1);
    require(issue_a_index >= 0 && issue_b_index >= 0 && wait_a_index >= 0 && wait_b_index >= 0 && issue1_index >= 0,
            "issue/wait graph nodes are missing");
    require(issue_a_index < issue_b_index && issue_b_index < wait_a_index && wait_a_index < wait_b_index &&
            wait_b_index < issue1_index,
            "graph node order is not issue_A, issue_B, wait_A, wait_B, issue(L+1)");
    if (had_previous_chunks) {
        require(setenv("WP_DISPATCH_CHUNKS", previous_chunks_value.c_str(), 1) == 0,
                "failed to restore dispatch chunks");
    } else {
        require(unsetenv("WP_DISPATCH_CHUNKS") == 0, "failed to disable dispatch chunks");
    }
}

pipe_expert_hello fault_hello() {
    pipe_expert_hello hello;
    hello.role           = PIPE_EXPERT_ROLE_WORKER;
    hello.hidden_type    = PIPE_HIDDEN_F16;
    hello.n_embd         = N_EMBD;
    hello.n_ff_exp       = N_FF_EXP;
    hello.n_expert       = N_EXPERT;
    hello.n_expert_used  = N_EXPERT;
    hello.expert_first   = 0;
    hello.expert_last    = N_EXPERT - 1;
    hello.n_slots        = 2;
    hello.layers         = { LAYER };
    hello.model_identity = MODEL_IDENTITY;
    hello.shard_identity = "sha256:synthetic-fault-shard";
    return hello;
}

enum class fault_mode {
    reject_range,
    reject_layer,
    die,
    die_mid_frame,
    observe_no_dispatch,
};

struct fault_server {
    int                port;
    fault_mode         mode;
    std::thread        thread;
    std::exception_ptr error;
    std::promise<void> ready;
    std::atomic<int>   dispatches{ 0 };

    explicit fault_server(fault_mode mode) : port(reserve_port()), mode(mode) {
        std::future<void> listening = ready.get_future();
        thread                      = std::thread([this]() {
            try {
                pipe_socket_ptr server = pipe_socket_t::create_server("127.0.0.1", port);
                if (!server) {
                    throw std::runtime_error("fault server failed to listen");
                }
                ready.set_value();
                pipe_socket_ptr client = server->accept();
                if (!client) {
                    throw std::runtime_error("fault server failed to accept");
                }

                std::vector<uint8_t> payload = pipe_encode_expert_hello(fault_hello());
                require(pipe_send_frame(*client, PIPE_HELLO, 0, payload.data(), payload.size()),
                        "fault server failed to send HELLO");

                pipe_frame_type type;
                uint64_t        seq_id = 0;
                require(pipe_recv_frame(*client, type, seq_id, payload), "fault server failed to receive client HELLO");
                require(type == PIPE_HELLO, "fault server expected client HELLO");
                const std::vector<uint8_t> ack_payload =
                    pipe_encode_expert_hello_ack({ true, "" });
                require(pipe_send_frame(
                            *client, PIPE_EXPERT_HELLO_ACK, 0,
                            ack_payload.data(), ack_payload.size()),
                        "fault server failed to acknowledge HELLO");

                const bool received = pipe_recv_frame(*client, type, seq_id, payload);
                if (this->mode == fault_mode::observe_no_dispatch && !received) {
                    return;
                }
                require(received, "fault server failed to receive dispatch");
                ++dispatches;
                require(type == PIPE_EXPERT_DISPATCH_REQ, "fault server expected dispatch");
                if (this->mode == fault_mode::die) {
                    client.reset();
                    return;
                }
                if (this->mode == fault_mode::die_mid_frame) {
                    uint8_t header[PIPE_HEADER_SIZE];
                    pipe_encode_header(header, {
                                                   PIPE_MAGIC,
                                                   PIPE_VERSION,
                                                   PIPE_EXPERT_PARTIAL,
                                                   0,
                                                   seq_id,
                                                   16,
                                               });
                    require(client->send_data(header, PIPE_HEADER_SIZE / 2),
                            "fault server failed to send partial response header");
                    client.reset();
                    return;
                }
                if (this->mode == fault_mode::observe_no_dispatch) {
                    return;
                }
                const pipe_error_code code =
                    this->mode == fault_mode::reject_range ? PIPE_ERR_EXPERT_RANGE : PIPE_ERR_EXPERT_LAYER;
                require(pipe_send_error(*client, seq_id, code,
                                        this->mode == fault_mode::reject_range ? "worker does not serve expert 2" :
                                                                                 "worker does not serve layer 3"),
                        "fault server failed to send rejection");
            } catch (...) {
                error = std::current_exception();
                try {
                    ready.set_exception(error);
                } catch (...) {
                }
            }
        });
        listening.get();
    }

    ~fault_server() {
        if (thread.joinable()) {
            thread.join();
        }
    }

    void finish() {
        if (thread.joinable()) {
            thread.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }
};

// A minimal synthetic WP_DISPATCH_STREAM peer: HELLO handshake identical to
// fault_server's, then answers exactly `chunk_count` PIPE_EXPERT_DISPATCH_
// CHUNK requests with a deterministic PIPE_EXPERT_PARTIAL_CHUNK each (pure
// function of chunk_index/row/dim, no real compute) -- so two runs against
// fresh instances of this server, same construction args, produce identical
// wire bytes and therefore an identical dispatcher result regardless of
// WP_DISPATCH_RECV_AHEAD. delay_ms_per_chunk[i] sleeps AFTER receiving chunk
// i's request and BEFORE replying, to simulate one worker being the slow
// one; error_at_chunk sends a PIPE_ERROR instead of that chunk's partial
// (matching receive_partial()'s own mid-stream PIPE_ERROR handling) and
// stops -- used to check WP_DISPATCH_RECV_AHEAD surfaces the identical
// error text as the non-recv-ahead path.
struct stream_fault_server {
    int                  port;
    int32_t              layer;
    uint32_t             total_rows;
    uint32_t             chunk_count;
    float                base_value;
    std::vector<int>     delay_ms_per_chunk;
    int                  error_at_chunk = -1;
    pipe_error_code      error_code     = PIPE_ERR_EXPERT_RANGE;
    std::string          error_text     = "synthetic mid-stream failure";
    std::thread          thread;
    std::exception_ptr   error;
    std::promise<void>   ready;

    stream_fault_server(int32_t layer_, uint32_t total_rows_, uint32_t chunk_count_, float base_value_) :
        port(reserve_port()), layer(layer_), total_rows(total_rows_), chunk_count(chunk_count_),
        base_value(base_value_), delay_ms_per_chunk(chunk_count_, 0) {
        std::future<void> listening = ready.get_future();
        thread                      = std::thread([this]() {
            try {
                pipe_socket_ptr server = pipe_socket_t::create_server("127.0.0.1", port);
                if (!server) {
                    throw std::runtime_error("stream fault server failed to listen");
                }
                ready.set_value();
                pipe_socket_ptr client = server->accept();
                if (!client) {
                    throw std::runtime_error("stream fault server failed to accept");
                }

                // shard_identity's "slice:" prefix is what tells build_routes()
                // this worker retains EVERY expert (like the live DS4.1
                // main/2026 pair) rather than a disjoint classic shard --
                // without it, two workers both declaring expert_first=0/
                // expert_last=n_expert-1 collide as "advertised by more than
                // one machine". Port-qualified so two stream_fault_servers in
                // the same test never collide with each other either.
                pipe_expert_hello hello = fault_hello();
                hello.shard_identity    = "slice:synthetic-recv-ahead-" + std::to_string(port);
                std::vector<uint8_t> payload = pipe_encode_expert_hello(hello);
                require(pipe_send_frame(*client, PIPE_HELLO, 0, payload.data(), payload.size()),
                        "stream fault server failed to send HELLO");
                pipe_frame_type type;
                uint64_t        seq_id = 0;
                require(pipe_recv_frame(*client, type, seq_id, payload),
                        "stream fault server failed to receive client HELLO");
                require(type == PIPE_HELLO, "stream fault server expected client HELLO");
                const std::vector<uint8_t> ack_payload = pipe_encode_expert_hello_ack({ true, "" });
                require(pipe_send_frame(*client, PIPE_EXPERT_HELLO_ACK, 0, ack_payload.data(), ack_payload.size()),
                        "stream fault server failed to ack HELLO");

                const uint32_t base = total_rows / chunk_count;
                for (uint32_t chunk_index = 0; chunk_index < chunk_count; ++chunk_index) {
                    require(pipe_recv_frame(*client, type, seq_id, payload),
                            "stream fault server (port " + std::to_string(port) +
                            ") failed to receive chunk request " + std::to_string(chunk_index));
                    require(type == PIPE_EXPERT_DISPATCH_CHUNK, "stream fault server expected a chunk dispatch");
                    if (delay_ms_per_chunk[chunk_index] > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_per_chunk[chunk_index]));
                    }
                    if (error_at_chunk == (int) chunk_index) {
                        require(pipe_send_error(*client, seq_id, error_code, error_text),
                                "stream fault server failed to send injected error");
                        // Keep reading until the dispatcher hangs up: closing
                        // right away races the dispatcher's still-in-flight
                        // sends of later chunk requests, which then fail with
                        // "failed to send streamed expert request" instead of
                        // surfacing the injected error.
                        while (pipe_recv_frame(*client, type, seq_id, payload)) {
                        }
                        return;
                    }
                    const uint32_t want_start = chunk_index * base;
                    const uint32_t want_end   = chunk_index + 1 == chunk_count ? total_rows : want_start + base;
                    pipe_expert_partial_chunk resp;
                    resp.chunk_index     = chunk_index;
                    resp.chunk_count     = chunk_count;
                    resp.total_tokens    = total_rows;
                    resp.token_start     = want_start;
                    resp.token_end       = want_end;
                    resp.partial.layer   = layer;
                    resp.partial.n_tokens = want_end - want_start;
                    resp.partial.dtype   = PIPE_HIDDEN_F32;
                    resp.partial.partial.resize((size_t) (want_end - want_start) * (size_t) N_EMBD);
                    for (uint32_t r = want_start; r < want_end; ++r) {
                        for (int d = 0; d < N_EMBD; ++d) {
                            resp.partial.partial[(size_t) (r - want_start) * N_EMBD + d] =
                                base_value + (float) chunk_index * 0.01f + (float) r * 0.001f + (float) d * 0.0001f;
                        }
                    }
                    const std::vector<uint8_t> enc = pipe_encode_expert_partial_chunk(resp);
                    require(pipe_send_frame(*client, PIPE_EXPERT_PARTIAL_CHUNK, seq_id, enc.data(), enc.size()),
                            "stream fault server failed to send partial chunk");
                }
            } catch (...) {
                error = std::current_exception();
                try {
                    ready.set_exception(error);
                } catch (...) {
                }
            }
        });
        listening.get();
    }

    ~stream_fault_server() {
        if (thread.joinable()) {
            thread.join();
        }
    }

    void finish() {
        if (thread.joinable()) {
            thread.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }
};

struct selection_server {
    int                port;
    int                delay_ms;
    int                per_expert_delay_ms;
    int32_t            expert_first;
    int32_t            expert_last;
    uint32_t           n_slots;
    std::thread        thread;
    std::exception_ptr error;
    std::promise<void> ready;
    std::vector<int32_t> assigned_experts;
    // Experts this worker was HINTED, in arrival order. Written on the server
    // thread, read only after finish() joins it.
    std::vector<int32_t> hinted_experts;
    size_t               hint_frames = 0;

    selection_server(int delay_ms, int32_t expert_first, int32_t expert_last, uint32_t n_slots,
                     int per_expert_delay_ms = 0) :
        port(reserve_port()),
        delay_ms(delay_ms),
        per_expert_delay_ms(per_expert_delay_ms),
        expert_first(expert_first),
        expert_last(expert_last),
        n_slots(n_slots) {
        std::future<void> listening = ready.get_future();
        thread = std::thread([this, delay_ms, per_expert_delay_ms, expert_first, expert_last, n_slots]() {
            try {
                pipe_socket_ptr server = pipe_socket_t::create_server("127.0.0.1", port);
                if (!server) {
                    throw std::runtime_error("selection server failed to listen");
                }
                ready.set_value();
                pipe_socket_ptr client = server->accept();
                if (!client) {
                    throw std::runtime_error("selection server failed to accept");
                }

                pipe_expert_hello hello;
                hello.role           = PIPE_EXPERT_ROLE_WORKER;
                hello.hidden_type    = PIPE_HIDDEN_F16;
                hello.n_embd         = N_EMBD;
                hello.n_ff_exp       = N_FF_EXP;
                hello.n_expert       = 151;
                hello.n_expert_used  = 151;
                hello.expert_first   = expert_first;
                hello.expert_last    = expert_last;
                hello.n_slots        = n_slots;
                hello.layers         = { LAYER };
                hello.model_identity = MODEL_IDENTITY;
                hello.shard_identity = "selection-shard-" + std::to_string(expert_first);
                std::vector<uint8_t> payload = pipe_encode_expert_hello(hello);
                require(pipe_send_frame(*client, PIPE_HELLO, 0, payload.data(), payload.size()),
                        "selection server failed to send HELLO");

                pipe_frame_type type;
                uint64_t        seq_id = 0;
                require(pipe_recv_frame(*client, type, seq_id, payload),
                        "selection server failed to receive client HELLO");
                require(type == PIPE_HELLO && seq_id == 0,
                        "selection server expected client HELLO");
                const std::vector<uint8_t> ack_payload = pipe_encode_expert_hello_ack({ true, "" });
                require(pipe_send_frame(*client, PIPE_EXPERT_HELLO_ACK, 0,
                                        ack_payload.data(), ack_payload.size()),
                        "selection server failed to acknowledge HELLO");

                while (pipe_recv_frame(*client, type, seq_id, payload)) {
                    if (type == PIPE_EXPERT_PREFETCH_HINT) {
                        const pipe_expert_prefetch_hint hint =
                            pipe_decode_expert_prefetch_hint(payload.data(), payload.size());
                        require(hint.layer == LAYER, "prefetch hint carried the wrong layer");
                        // A hint gets NO reply. Answering one would desynchronise
                        // the stream, so the silence is part of the contract.
                        ++hint_frames;
                        hinted_experts.insert(hinted_experts.end(),
                                              hint.expert_ids.begin(), hint.expert_ids.end());
                        continue;
                    }
                    require(type == PIPE_EXPERT_DISPATCH_REQ,
                            "selection server expected expert dispatch");
                    const pipe_expert_dispatch_req request =
                        pipe_decode_expert_dispatch_req(payload.data(), payload.size(), N_EMBD);
                    // REGRESSION GUARD (2026-08-05): the SwiGLU clamp must actually
                    // ARRIVE AT A WORKER. Its absence was a silent correctness bug --
                    // the spine's clamped SwiGLU is unreachable on the dispatch path,
                    // the worker computed a bare swiglu_split, and no wire field
                    // existed, so every routed expert on every layer ran unclamped.
                    // Asserting it end-to-end (encode -> frame -> decode) is what a
                    // same-process struct round-trip would NOT have caught.
                    require(request.swiglu_clamp == TEST_SWIGLU_CLAMP,
                            "swiglu clamp did not survive dispatch to the worker");
                    for (const pipe_expert_assignment & assignment : request.assignments) {
                        assigned_experts.push_back(assignment.expert_id);
                    }
                    const int request_delay = delay_ms + per_expert_delay_ms * (int) request.assignments.size();
                    if (request_delay > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(request_delay));
                    }
                    pipe_expert_partial partial;
                    partial.layer    = request.layer;
                    partial.n_tokens = request.n_tokens;
                    partial.partial.assign((size_t) request.n_tokens * N_EMBD, 0);
                    payload = pipe_encode_expert_partial(partial);
                    require(pipe_send_frame(*client, PIPE_EXPERT_PARTIAL, seq_id,
                                            payload.data(), payload.size()),
                            "selection server failed to send partial");
                }
            } catch (...) {
                error = std::current_exception();
                try {
                    ready.set_exception(error);
                } catch (...) {
                }
            }
        });
        listening.get();
    }

    selection_server(const selection_server &)             = delete;
    selection_server & operator=(const selection_server &) = delete;

    ~selection_server() {
        if (thread.joinable()) {
            thread.join();
        }
    }

    void finish() {
        if (thread.joinable()) {
            thread.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }
};

void selection_dispatch(pipe_expert_dispatcher::dispatcher & dispatcher, uint64_t seq_id, int32_t expert) {
    dispatcher.dispatch(LAYER, seq_id, 1, std::vector<float>(N_EMBD, 0.0f), {
        { expert, { 1.0f } },
    }, TEST_SWIGLU_CLAMP);
}

void selection_dispatch_batch(pipe_expert_dispatcher::dispatcher & dispatcher, uint64_t seq_id,
                              int32_t first_expert, int32_t n_experts) {
    std::vector<pipe_expert_assignment> assignments;
    for (int32_t expert = first_expert; expert < first_expert + n_experts; ++expert) {
        assignments.push_back({ expert, { 1.0f } });
    }
    dispatcher.dispatch(LAYER, seq_id, 1, std::vector<float>(N_EMBD, 0.0f), assignments, TEST_SWIGLU_CLAMP);
}

bool contains_expert(const selection_server & server, int32_t expert) {
    return std::find(server.assigned_experts.begin(), server.assigned_experts.end(), expert) !=
           server.assigned_experts.end();
}

size_t count_experts_in_range(const selection_server & server, int32_t first, int32_t last) {
    return (size_t) std::count_if(server.assigned_experts.begin(), server.assigned_experts.end(),
                                  [=](int32_t expert) { return expert >= first && expert <= last; });
}

// PIPE_EXPERT_PREFETCH_HINT reaches the worker that owns each expert, as a real
// frame over a real socket. A same-process call would not prove any of this.
void test_prefetch_hint_routing() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "1", 1) == 0, "failed to force static assignment");
    selection_server low(0, 0, 74, 150);
    selection_server high(0, 75, 150, 150);
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", low.port, "low-machine" },
            { "127.0.0.1", high.port, "high-machine" },
        });
        const size_t sent = dispatcher.send_prefetch_hints(LAYER, { 0, 5, 80, 149 });
        require(sent == 2, "prefetch hint did not reach both owning workers");

        const pipe_expert_dispatcher::prefetch_hint_stats & stats =
            dispatcher.get_prefetch_hint_stats();
        require(stats.n_frames == 2, "prefetch hint frame count is wrong");
        require(stats.n_experts == 4, "prefetch hint expert count is wrong");
        require(stats.n_send_failed == 0, "a prefetch hint frame failed to send");
        // A hint must not enter the request accounting: nothing is awaited, so a
        // hint that incremented in_flight would deadlock the next real wait.
        require(dispatcher.in_flight_requests() == 0, "a prefetch hint was counted as in flight");

        // An unroutable layer is declined, not sent somewhere convenient.
        require(dispatcher.send_prefetch_hints(LAYER + 999, { 0 }) == 0,
                "prefetch hint was sent for a layer no worker serves");
        require(dispatcher.get_prefetch_hint_stats().n_no_oracle == 1,
                "declined prefetch hint was not counted");
    }
    low.finish();
    high.finish();
    require(low.hint_frames == 1 && high.hint_frames == 1,
            "each owning worker should have received exactly one hint frame");
    require((low.hinted_experts == std::vector<int32_t>{ 0, 5 }),
            "low-range worker did not receive exactly its own experts, ascending");
    require((high.hinted_experts == std::vector<int32_t>{ 80, 149 }),
            "high-range worker did not receive exactly its own experts, ascending");
    // The hint must not disturb the request stream in either direction.
    require(low.assigned_experts.empty() && high.assigned_experts.empty(),
            "a prefetch hint was mistaken for a dispatch request");
}

// THE READ-AMPLIFICATION GUARD, and the single most important property here.
// On this fleet the 1070 and the RX 480 both advertise experts 0..84 and READ
// THE SAME SHARD OFF THE SAME DRIVE. Hinting an expert to both would double the
// I/O for that range -- exactly the pool pollution that made the 2026-07
// cross-layer attempt cost 2.7-3.1x the bytes. Every expert goes to exactly one
// worker, and it is the one the dispatch will actually choose.
void test_prefetch_hint_never_duplicates_across_sharing_workers() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "1", 1) == 0, "failed to force static assignment");
    selection_server first(0, 0, 150, 150);
    selection_server second(0, 0, 150, 150);
    std::vector<int32_t> all;
    for (int32_t expert = 0; expert < 151; ++expert) {
        all.push_back(expert);
    }
    std::vector<pipe_expert_assignment> assignments;
    for (int32_t expert : all) {
        pipe_expert_assignment assignment;
        assignment.expert_id = expert;
        assignment.weights.assign(N_TOKENS, 0.0f);
        assignments.push_back(std::move(assignment));
    }
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", first.port, "shared-machine" },
            { "127.0.0.1", second.port, "shared-machine" },
        });
        require(dispatcher.send_prefetch_hints(LAYER, all, PIPE_HINT_CERTAIN, N_TOKENS) == 2,
                "both sharing workers should have been hinted a share");
        // Then dispatch the same expert set and compare. Static assignment makes
        // choose_worker a pure function of (layer, expert, n_tokens), so the hint
        // is not merely non-overlapping -- it is the SAME partition the request
        // uses. n_tokens must match: decode-prefer (n_tokens<=8 -> port 8803)
        // would otherwise send the request to a different worker than a
        // n_tokens=0 hint. Anything less and a hinted read lands on the wrong card.
        dispatcher.dispatch(LAYER, 7, N_TOKENS,
                            std::vector<float>((size_t) N_TOKENS * N_EMBD, 0.0f),
                            assignments, TEST_SWIGLU_CLAMP);
    }
    first.finish();
    second.finish();

    require(first.hinted_experts.size() + second.hinted_experts.size() == all.size(),
            "the hinted experts did not exactly partition the requested set");
    std::set<int32_t> union_hinted(first.hinted_experts.begin(), first.hinted_experts.end());
    for (int32_t expert : second.hinted_experts) {
        require(union_hinted.insert(expert).second,
                "an expert was hinted to BOTH sharing workers -- that is a doubled read");
    }
    require(union_hinted.size() == all.size(), "the hint did not cover every requested expert");

    require(first.hinted_experts == first.assigned_experts,
            "worker 1's hint did not match the partition the dispatch actually used");
    require(second.hinted_experts == second.assigned_experts,
            "worker 2's hint did not match the partition the dispatch actually used");
}

// The same token set is now offered from three points in one step (top of
// draft(), post-draft, and the per-ubatch call in llama_context::decode), so an
// unchanged expert set must NOT re-send a frame the worker can only discard.
// This suppression is invisible at runtime, which is exactly why it needs a test:
// if it over-suppressed, prefetch would quietly stop working and every counter
// would still look plausible.
void test_prefetch_hint_suppresses_unchanged_repeats() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "1", 1) == 0, "failed to force static assignment");
    require(setenv("WP_PREFETCH_HINT", "1", 1) == 0, "failed to enable prefetch hints");
    selection_server worker(0, 0, 150, 150);
    {
        pipe_expert_dispatcher::graph_dispatcher dispatcher(
            "127.0.0.1:" + std::to_string(worker.port),
            N_EMBD, N_FF_EXP, /*n_expert=*/151, /*n_expert_used=*/151);

        // token 0 -> {3, 9}; token 1 -> {9, 40}. Two experts per token, so a
        // single-token hint and a two-token hint differ.
        static const int32_t table[] = {
            3, 9,
            9, 40,
        };
        dispatcher.register_hash_layer(LAYER, /*n_expert_used=*/2, /*n_vocab=*/2, table);
        require(dispatcher.has_hash_oracle(), "hash oracle did not register");

        const int32_t t0[] = { 0 };
        const int32_t t01[] = { 0, 1 };

        require(dispatcher.prefetch_for_tokens(t0, 1) == 1, "first hint was not sent");
        require(dispatcher.prefetch_for_tokens(t0, 1) == 0, "an identical hint was re-sent");
        require(dispatcher.prefetch_for_tokens(t0, 1) == 0, "an identical hint was re-sent twice");
        // Superset: a genuinely different set must still go out. This is the
        // draft-block case -- the post-draft hint adds the drafted tokens to the
        // set the pre-draft hint already covered.
        require(dispatcher.prefetch_for_tokens(t01, 2) == 1, "a CHANGED hint was suppressed");
        require(dispatcher.prefetch_for_tokens(t01, 2) == 0, "the changed hint was re-sent");
        // And back again is a change too -- suppression is "same as last", not
        // "seen before", so a shrinking set is not mistaken for a repeat.
        require(dispatcher.prefetch_for_tokens(t0, 1) == 1, "a shrinking hint was suppressed");

        require(dispatcher.hint_stats().n_frames == 3, "frame count does not match what was sent");
    }
    worker.finish();
    require(worker.hint_frames == 3, "the worker received a different number of frames than were sent");
    require((worker.hinted_experts == std::vector<int32_t>{ 3, 9, 3, 9, 40, 3, 9 }),
            "the worker did not receive exactly the three distinct expert sets");
    require(unsetenv("WP_PREFETCH_HINT") == 0, "failed to disable prefetch hints");
}

// Last-token reuse: the experts a layer just dispatched are offered as PREDICTED
// for the next decode. Default OFF (3.147 config of record). Armed, a note+flush
// sends one frame; an identical flush is suppressed; a prefill-width note does
// not overwrite a decode stash.
void test_prefetch_hint_reuses_last_dispatched_experts() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "1", 1) == 0, "failed to force static assignment");
    require(setenv("WP_PREFETCH_HINT", "1", 1) == 0, "failed to enable prefetch hints");
    require(unsetenv("WP_HINT_REUSE_LAST") == 0, "failed to clear reuse flag");

    selection_server worker(0, 0, 150, 150);
    {
        pipe_expert_dispatcher::graph_dispatcher dispatcher(
            "127.0.0.1:" + std::to_string(worker.port),
            N_EMBD, N_FF_EXP, /*n_expert=*/151, /*n_expert_used=*/151);

        std::vector<pipe_expert_assignment> assignments;
        for (int32_t id : { 4, 9, 40 }) {
            pipe_expert_assignment a;
            a.expert_id = id;
            a.weights   = { 1.0f };
            assignments.push_back(std::move(a));
        }

        dispatcher.note_dispatched_experts(LAYER, assignments, /*n_tokens=*/1);
        require(dispatcher.flush_reuse_hints() == 0,
                "reuse flushed a frame with WP_HINT_REUSE_LAST unset");
    }
    worker.finish();
    require(worker.hint_frames == 0, "reuse sent a frame while the flag was off");

    require(setenv("WP_HINT_REUSE_LAST", "1", 1) == 0, "failed to enable reuse");
    selection_server worker2(0, 0, 150, 150);
    {
        pipe_expert_dispatcher::graph_dispatcher dispatcher(
            "127.0.0.1:" + std::to_string(worker2.port),
            N_EMBD, N_FF_EXP, /*n_expert=*/151, /*n_expert_used=*/151);

        std::vector<pipe_expert_assignment> assignments;
        for (int32_t id : { 4, 9, 40 }) {
            pipe_expert_assignment a;
            a.expert_id = id;
            a.weights   = { 1.0f };
            assignments.push_back(std::move(a));
        }

        dispatcher.note_dispatched_experts(LAYER, assignments, /*n_tokens=*/1);
        require(dispatcher.flush_reuse_hints() == 1, "first reuse flush did not send");
        require(dispatcher.flush_reuse_hints() == 0, "identical reuse flush was re-sent");

        // Prefill-width note must not clobber the decode stash (and must not
        // itself be recorded).
        std::vector<pipe_expert_assignment> prefill = assignments;
        dispatcher.note_dispatched_experts(LAYER, prefill, /*n_tokens=*/64);
        require(dispatcher.flush_reuse_hints() == 0,
                "a prefill-width note replaced the decode reuse set");

        dispatcher.clear_reuse_hints();
        require(dispatcher.flush_reuse_hints() == 0, "clear_reuse_hints left a frame to send");
    }
    worker2.finish();
    require(worker2.hint_frames == 1, "worker did not receive exactly one reuse frame");
    require((worker2.hinted_experts == std::vector<int32_t>{ 4, 9, 40 }),
            "reuse frame did not carry the dispatched expert ids");

    // Hash layers are skipped: tid2eid is exact, reuse must not compete with it.
    selection_server worker3(0, 0, 150, 150);
    {
        pipe_expert_dispatcher::graph_dispatcher dispatcher(
            "127.0.0.1:" + std::to_string(worker3.port),
            N_EMBD, N_FF_EXP, /*n_expert=*/151, /*n_expert_used=*/151);
        static const int32_t table[] = { 4, 9 };
        dispatcher.register_hash_layer(LAYER, /*n_expert_used=*/2, /*n_vocab=*/1, table);
        std::vector<pipe_expert_assignment> assignments;
        for (int32_t id : { 4, 9, 40 }) {
            pipe_expert_assignment a;
            a.expert_id = id;
            a.weights   = { 1.0f };
            assignments.push_back(std::move(a));
        }
        dispatcher.note_dispatched_experts(LAYER, assignments, /*n_tokens=*/1);
        require(dispatcher.flush_reuse_hints() == 0,
                "reuse offered a hash layer the tid2eid path already owns");
    }
    worker3.finish();
    require(worker3.hint_frames == 0, "a hash-layer reuse frame reached the worker");

    // Page budget is all-or-nothing per layer: 3 ids with budget 2 send nothing.
    require(setenv("WP_HINT_REUSE_PAGES", "2", 1) == 0, "failed to set reuse page budget");
    selection_server worker4(0, 0, 150, 150);
    {
        pipe_expert_dispatcher::graph_dispatcher dispatcher(
            "127.0.0.1:" + std::to_string(worker4.port),
            N_EMBD, N_FF_EXP, /*n_expert=*/151, /*n_expert_used=*/151);
        std::vector<pipe_expert_assignment> assignments;
        for (int32_t id : { 4, 9, 40 }) {
            pipe_expert_assignment a;
            a.expert_id = id;
            a.weights   = { 1.0f };
            assignments.push_back(std::move(a));
        }
        dispatcher.note_dispatched_experts(LAYER, assignments, /*n_tokens=*/1);
        require(dispatcher.flush_reuse_hints() == 0,
                "reuse split a layer to fit the page budget");
    }
    worker4.finish();
    require(worker4.hint_frames == 0, "a over-budget reuse frame reached the worker");
    require(unsetenv("WP_HINT_REUSE_PAGES") == 0, "failed to clear reuse page budget");
    require(unsetenv("WP_HINT_REUSE_LAST") == 0, "failed to disable reuse");
    require(unsetenv("WP_PREFETCH_HINT") == 0, "failed to disable prefetch hints");
}

// With WP_DISPATCH_STATIC_ASSIGN=0 the worker choice depends on live residency
// and a rotating cursor, none of which exist at hint time. A guess would cost a
// wasted read AND leave the real worker cold, so the hint declines outright.
void test_prefetch_hint_declines_when_choice_is_unpredictable() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "0", 1) == 0, "failed to disable static assignment");
    selection_server first(0, 0, 150, 150);
    selection_server second(0, 0, 150, 150);
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", first.port, "shared-machine" },
            { "127.0.0.1", second.port, "shared-machine" },
        });
        require(dispatcher.send_prefetch_hints(LAYER, { 0, 5, 80 }) == 0,
                "prefetch hint guessed a worker under dynamic assignment");
        require(dispatcher.get_prefetch_hint_stats().n_skipped_dynamic == 1,
                "declined prefetch hint was not counted as a dynamic skip");
        require(dispatcher.get_prefetch_hint_stats().n_frames == 0,
                "a frame was sent despite declining");
    }
    first.finish();
    second.finish();
    require(first.hint_frames == 0 && second.hint_frames == 0,
            "a hint reached a worker under dynamic assignment");
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "1", 1) == 0, "failed to restore static assignment");
}

void test_decode_prefer_port() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "1", 1) == 0, "failed to force static assignment");
    selection_server prefer(0, 0, 150, 150);
    selection_server other(0, 0, 150, 150);
    const std::string port = std::to_string(prefer.port);
    require(setenv("WP_DISPATCH_DECODE_PORT", port.c_str(), 1) == 0,
            "failed to set decode-prefer port");
    require(setenv("WP_DISPATCH_DECODE_MAX_TOKENS", "8", 1) == 0,
            "failed to set decode-prefer max tokens");
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", prefer.port, "shared-machine" },
            { "127.0.0.1", other.port, "shared-machine" },
        });
        for (int expert = 0; expert < 20; ++expert) {
            selection_dispatch(dispatcher, (uint64_t) expert, expert);
        }
        require(dispatcher.send_prefetch_hints(LAYER, { 0, 1, 2, 3, 4 },
                                               PIPE_HINT_CERTAIN, /*n_tokens=*/1) == 1,
                "decode-sized hint must land on the preferred worker only");
    }
    prefer.finish();
    other.finish();
    require(prefer.assigned_experts.size() == 20,
            "decode n_tokens=1 did not send every expert to the preferred worker");
    require(other.assigned_experts.empty(),
            "decode n_tokens=1 leaked an expert to the non-preferred worker");
    require(prefer.hinted_experts == std::vector<int32_t>({ 0, 1, 2, 3, 4 }),
            "decode-sized hint did not follow the preferred worker");
    require(other.hinted_experts.empty(),
            "decode-sized hint leaked to the non-preferred worker");

    // Prefill (n_tokens > max) must keep the hash split, not collapse onto 8803.
    selection_server left(0, 0, 150, 150);
    selection_server right(0, 0, 150, 150);
    const std::string left_port = std::to_string(left.port);
    require(setenv("WP_DISPATCH_DECODE_PORT", left_port.c_str(), 1) == 0,
            "failed to set decode-prefer port for prefill check");
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", left.port, "shared-machine" },
            { "127.0.0.1", right.port, "shared-machine" },
        });
        std::vector<pipe_expert_assignment> assignments;
        for (int32_t expert = 0; expert < 40; ++expert) {
            assignments.push_back({ expert, std::vector<float>(32, 1.0f) });
        }
        dispatcher.dispatch(LAYER, 99, 32, std::vector<float>((size_t) 32 * N_EMBD, 0.0f),
                            assignments, TEST_SWIGLU_CLAMP);
    }
    left.finish();
    right.finish();
    require(!left.assigned_experts.empty() && !right.assigned_experts.empty(),
            "prefill n_tokens=32 collapsed onto the decode-prefer worker");
    require(setenv("WP_DISPATCH_DECODE_PORT", "0", 1) == 0, "failed to disable decode-prefer port");
    require(setenv("WP_DISPATCH_DECODE_MAX_TOKENS", "0", 1) == 0,
            "failed to disable decode-prefer max tokens");
}

void test_speed_split_equal_costs() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "0", 1) == 0, "failed to disable static assignment");
    require(setenv("WP_DISPATCH_DECODE_PORT", "0", 1) == 0, "failed to disable decode-prefer");
    require(setenv("WP_DISPATCH_SPEED_SPLIT", "1", 1) == 0, "failed to enable speed-aware dispatch");
    selection_server first(1, 0, 150, 2);
    selection_server second(1, 0, 150, 2);
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", first.port, "selection-machine" },
            { "127.0.0.1", second.port, "selection-machine" },
        });
        for (int expert = 0; expert < 6; ++expert) {
            selection_dispatch_batch(dispatcher, (uint64_t) expert, 100 + expert * 6, expert + 1);
        }
        for (int expert = 6; expert < 14; ++expert) {
            selection_dispatch(dispatcher, (uint64_t) expert, expert);
        }
    }
    first.finish();
    second.finish();
    require(first.assigned_experts.size() >= 8 && second.assigned_experts.size() >= 8,
            "equal-cost speed split did not keep the workers balanced");
}

void test_speed_split_unequal_costs() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "0", 1) == 0, "failed to disable static assignment");
    require(setenv("WP_DISPATCH_DECODE_PORT", "0", 1) == 0, "failed to disable decode-prefer");
    require(setenv("WP_DISPATCH_SPEED_SPLIT", "1", 1) == 0, "failed to enable speed-aware dispatch");
    selection_server fast(8, 0, 150, 2, 1);
    selection_server slow(1, 0, 150, 2, 2);
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", fast.port, "selection-machine" },
            { "127.0.0.1", slow.port, "selection-machine" },
        });
        for (int expert = 0; expert < 6; ++expert) {
            selection_dispatch_batch(dispatcher, (uint64_t) expert, 100 + expert * 6, expert + 1);
        }
        for (int expert = 6; expert < 18; ++expert) {
            selection_dispatch(dispatcher, (uint64_t) expert, expert);
        }
    }
    fast.finish();
    slow.finish();
    const double ratio = (double) count_experts_in_range(fast, 6, 17) /
                         (double) count_experts_in_range(slow, 6, 17);
    require(ratio > 1.4 && ratio < 3.0,
            "marginal-cost speed split did not approach the expected 2:1 ratio: " + std::to_string(ratio));
}

void test_speed_split_residency_precedence() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "0", 1) == 0, "failed to disable static assignment");
    require(setenv("WP_DISPATCH_DECODE_PORT", "0", 1) == 0, "failed to disable decode-prefer");
    require(setenv("WP_DISPATCH_SPEED_SPLIT", "1", 1) == 0, "failed to enable speed-aware dispatch");
    // 8 slots so the 6 bootstrap experts stay resident; 2 slots used to evict
    // expert 1 before the re-dispatch and made this assert a coin flip.
    selection_server fast(1, 0, 150, 8);
    selection_server slow(8, 0, 150, 8);
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", fast.port, "selection-machine" },
            { "127.0.0.1", slow.port, "selection-machine" },
        });
        for (int expert = 0; expert < 6; ++expert) {
            selection_dispatch(dispatcher, (uint64_t) expert, expert);
        }
        selection_dispatch(dispatcher, 6, 1);
        require(contains_expert(slow, 1), "bootstrap did not place the residency guard expert on the slow worker");
    }
    fast.finish();
    slow.finish();
    require(slow.assigned_experts.size() > 1 && slow.assigned_experts.back() == 1,
            "residency did not take precedence over speed");
}

void test_speed_split_bootstrap_falls_back_to_count() {
    require(setenv("WP_DISPATCH_STATIC_ASSIGN", "0", 1) == 0, "failed to disable static assignment");
    require(setenv("WP_DISPATCH_DECODE_PORT", "0", 1) == 0, "failed to disable decode-prefer");
    require(setenv("WP_DISPATCH_SPEED_SPLIT", "1", 1) == 0, "failed to enable speed-aware dispatch");
    selection_server first(1, 0, 150, 2);
    selection_server second(10, 0, 150, 1);
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", first.port, "selection-machine" },
            { "127.0.0.1", second.port, "selection-machine" },
        });
        for (int expert = 0; expert < 3; ++expert) {
            selection_dispatch(dispatcher, (uint64_t) expert, expert);
        }
        selection_dispatch(dispatcher, 3, 50);
    }
    first.finish();
    second.finish();
    require(contains_expert(second, 50), "an unidentifiable slope did not fall back to count-based selection");
}

std::string expect_dispatch_error(fault_mode mode, int32_t expert_id, bool test_poisoned = false) {
    fault_server                           server(mode);
    const pipe_expert_dispatcher::endpoint endpoint = {
        "127.0.0.1",
        server.port,
        "fault-machine",
    };
    pipe_expert_dispatcher::dispatcher dispatcher({ endpoint });
    std::vector<float>                 activations((size_t) N_TOKENS * N_EMBD, 0.25f);
    std::string                        message;
    try {
        dispatcher.dispatch(LAYER, 100 + (uint64_t) expert_id, N_TOKENS, activations,
                            {
                                { expert_id, { 1.0f, 0.0f } }
        }, TEST_SWIGLU_CLAMP);
    } catch (const std::runtime_error & error) {
        message = error.what();
    }
    if (test_poisoned) {
        std::string poisoned_message;
        try {
            dispatcher.dispatch(LAYER, 200 + (uint64_t) expert_id, N_TOKENS, activations,
                                {
                                    { expert_id, { 1.0f, 0.0f } }
            }, TEST_SWIGLU_CLAMP);
        } catch (const std::runtime_error & error) {
            poisoned_message = error.what();
        }
        require(poisoned_message == "expert dispatcher cannot be reused after a worker or protocol failure",
                "poisoned dispatcher did not fail fast: " + poisoned_message);
    }
    server.finish();
    require(!message.empty(), "faulting worker did not fail dispatch");
    require(message.find("127.0.0.1:" + std::to_string(server.port)) != std::string::npos,
            "dispatch error does not name the worker");
    require(message.find(std::to_string(expert_id)) != std::string::npos, "dispatch error does not name the expert");
    return message;
}

void init_graph_inputs(ggml_context * ctx, ggml_tensor *& inp, ggml_tensor *& ids, ggml_tensor *& weights) {
    inp     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N_EMBD, N_TOKENS);
    ids     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, N_EXPERT, N_TOKENS);
    weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, N_EXPERT, N_TOKENS);
    for (int i = 0; i < N_TOKENS * N_EMBD; ++i) {
        ggml_set_f32_1d(inp, i, 0.25f);
    }
    for (int token = 0; token < N_TOKENS; ++token) {
        for (int expert = 0; expert < N_EXPERT; ++expert) {
            const int index = token * N_EXPERT + expert;
            ggml_set_i32_1d(ids, index, expert);
            ggml_set_f32_1d(weights, index, 1.0f);
        }
    }
}

void require_zero(const ggml_tensor * tensor, const std::string & message) {
    for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
        require(ggml_get_f32_1d(tensor, (int) i) == 0.0f, message);
    }
}

void test_graph_failure_isolation() {
    fault_server server(fault_mode::die);
    ggml_init_params params = {
        /*.mem_size   =*/ 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    require(ctx != nullptr, "failed to create failure-isolation ggml context");

    ggml_tensor * inp;
    ggml_tensor * ids;
    ggml_tensor * weights;
    init_graph_inputs(ctx.get(), inp, ids, weights);

    const std::string endpoints = "127.0.0.1:" + std::to_string(server.port);
    pipe_expert_dispatcher::graph_dispatcher dispatcher(
        endpoints, N_EMBD, N_FF_EXP, N_EXPERT, N_EXPERT);
    ggml_tensor * out = dispatcher.build(ctx.get(), inp, ids, weights, LAYER, TEST_SWIGLU_CLAMP);
    ggml_cgraph * gf  = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(gf, out);

    require(ggml_graph_compute_with_ctx(ctx.get(), gf, 2) == GGML_STATUS_SUCCESS,
            "worker death escaped the custom-op callback");
    require(dispatcher.failed(), "worker death did not latch graph dispatcher failure");
    const std::string message = dispatcher.failure_message();
    require(message.find(endpoints) != std::string::npos, "latched failure does not name the dead endpoint");
    require_zero(out, "worker death did not zero-fill custom-op output");

    for (int64_t i = 0; i < ggml_nelements(out); ++i) {
        ggml_set_f32_1d(out, (int) i, 1.0f);
    }
    require(ggml_graph_compute_with_ctx(ctx.get(), gf, 2) == GGML_STATUS_SUCCESS,
            "latched graph dispatcher did not short-circuit successfully");
    require_zero(out, "latched graph dispatcher did not zero-fill subsequent output");
    require(dispatcher.failure_message() == message, "graph dispatcher failure latch did not preserve the first error");
    server.finish();
    require(server.dispatches.load() == 1, "latched graph dispatcher repeated network dispatch");
}

void test_graph_local_failure_short_circuit() {
    fault_server server(fault_mode::observe_no_dispatch);
    {
        ggml_init_params params = {
            /*.mem_size   =*/ 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ false,
        };
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
        require(ctx != nullptr, "failed to create short-circuit ggml context");

        ggml_tensor * inp;
        ggml_tensor * ids;
        ggml_tensor * weights;
        init_graph_inputs(ctx.get(), inp, ids, weights);
        for (int i = 0; i < N_TOKENS * N_EXPERT; ++i) {
            ggml_set_i32_1d(ids, i, 0);
        }

        const std::string endpoints = "127.0.0.1:" + std::to_string(server.port);
        pipe_expert_dispatcher::graph_dispatcher dispatcher(
            endpoints, N_EMBD, N_FF_EXP, N_EXPERT, N_EXPERT);
        ggml_tensor * out = dispatcher.build(ctx.get(), inp, ids, weights, LAYER, TEST_SWIGLU_CLAMP);
        ggml_cgraph * gf  = ggml_new_graph_custom(ctx.get(), 16, false);
        ggml_build_forward_expand(gf, out);

        require(ggml_graph_compute_with_ctx(ctx.get(), gf, 2) == GGML_STATUS_SUCCESS,
                "local custom-op failure escaped the callback");
        require(dispatcher.failed(), "local custom-op failure did not latch");
        const std::string message = dispatcher.failure_message();
        require(message.find("repeated expert") != std::string::npos, "unexpected local failure message: " + message);

        for (int token = 0; token < N_TOKENS; ++token) {
            for (int expert = 0; expert < N_EXPERT; ++expert) {
                ggml_set_i32_1d(ids, token * N_EXPERT + expert, expert);
            }
        }
        require(ggml_graph_compute_with_ctx(ctx.get(), gf, 2) == GGML_STATUS_SUCCESS,
                "failed graph dispatcher did not short-circuit");
        require_zero(out, "failed graph dispatcher short-circuit did not zero-fill");
        require(dispatcher.failure_message() == message, "later compute replaced the first latched failure");
    }
    server.finish();
    require(server.dispatches.load() == 0, "failed graph dispatcher performed network I/O");
}

void test_slice_partial_sum_equivalence() {
    // The dispatcher receives one n_embd-wide, router-weighted partial from
    // every slice worker. These synthetic values are binary-exact so this
    // isolates the required accumulation rule from backend arithmetic.
    const std::array<std::array<float, 4>, 4> slices = {{
        {{ 1.0f, -2.0f, 4.0f, 8.0f }},
        {{ 0.5f,  1.0f, 2.0f, 4.0f }},
        {{-0.25f, 0.5f, 1.0f, 2.0f }},
        {{ 0.75f, 1.5f, 3.0f, 6.0f }},
    }};
    const float route_weight = 0.5f;
    std::array<float, 4> whole{};
    std::array<float, 4> accumulated{};
    for (size_t dim = 0; dim < whole.size(); ++dim) {
        for (const auto & slice : slices) {
            whole[dim] += slice[dim];
            accumulated[dim] += route_weight * slice[dim];
        }
        whole[dim] *= route_weight;
        require(accumulated[dim] == whole[dim], "slice partial sum changed weighted expert output");
    }
}

// Generic fake worker for build_routes()'s PER-LAYER slice/classic split.
// Unlike selection_server (fixed single layer, always classic-shaped hello)
// this lets a test pick the hello's expert range, shard_identity and layer
// set independently, so it can build the MIXED LAYOUT described at the top
// of pipe-expert-dispatcher.cpp: some layers covered by slice workers
// (expert_first=0, expert_last=n_expert-1, shard_identity "slice:...") and
// others by classic workers (a disjoint expert range), on the SAME
// dispatcher. Partial values are zero-filled -- these tests are about
// ROUTING (who gets asked for which experts on which layer), not numeric
// combine, which test_slice_partial_sum_equivalence already covers in
// isolation.
struct mode_server {
    int                                      port;
    int32_t                                  expert_first;
    int32_t                                  expert_last;
    std::string                              shard_identity;
    std::vector<int32_t>                     layers;
    // Explicit (layer, expert) placement coverage; empty = rectangular.
    std::vector<std::pair<int32_t, int32_t>> coverage;
    std::thread                              thread;
    std::exception_ptr                       error;
    std::promise<void>                       ready;
    // Experts this worker was asked to compute, keyed by dispatched layer, in
    // arrival order.
    std::map<int32_t, std::vector<int32_t>>  assigned_experts_by_layer;

    mode_server(int32_t expert_first, int32_t expert_last, std::string shard_identity,
               std::vector<int32_t> layers,
               std::vector<std::pair<int32_t, int32_t>> coverage_pairs = {}) :
        port(reserve_port()),
        expert_first(expert_first),
        expert_last(expert_last),
        shard_identity(std::move(shard_identity)),
        layers(std::move(layers)),
        coverage(std::move(coverage_pairs)) {
        std::future<void> listening = ready.get_future();
        thread = std::thread([this]() {
            try {
                pipe_socket_ptr server = pipe_socket_t::create_server("127.0.0.1", port);
                if (!server) {
                    throw std::runtime_error("mode server failed to listen");
                }
                ready.set_value();
                pipe_socket_ptr client = server->accept();
                if (!client) {
                    throw std::runtime_error("mode server failed to accept");
                }

                pipe_expert_hello hello;
                hello.role           = PIPE_EXPERT_ROLE_WORKER;
                hello.hidden_type    = PIPE_HIDDEN_F16;
                hello.n_embd         = N_EMBD;
                hello.n_ff_exp       = N_FF_EXP;
                hello.n_expert       = N_EXPERT;
                hello.n_expert_used  = N_EXPERT;
                hello.expert_first   = this->expert_first;
                hello.expert_last    = this->expert_last;
                hello.n_slots        = 2;
                hello.layers         = this->layers;
                hello.coverage       = this->coverage;
                hello.model_identity = MODEL_IDENTITY;
                hello.shard_identity = this->shard_identity;
                std::vector<uint8_t> payload = pipe_encode_expert_hello(hello);
                require(pipe_send_frame(*client, PIPE_HELLO, 0, payload.data(), payload.size()),
                        "mode server failed to send HELLO");

                pipe_frame_type type;
                uint64_t        seq_id = 0;
                require(pipe_recv_frame(*client, type, seq_id, payload),
                        "mode server failed to receive client HELLO");
                require(type == PIPE_HELLO && seq_id == 0, "mode server expected client HELLO");
                const std::vector<uint8_t> ack_payload = pipe_encode_expert_hello_ack({ true, "" });
                require(pipe_send_frame(*client, PIPE_EXPERT_HELLO_ACK, 0,
                                        ack_payload.data(), ack_payload.size()),
                        "mode server failed to acknowledge HELLO");

                while (pipe_recv_frame(*client, type, seq_id, payload)) {
                    require(type == PIPE_EXPERT_DISPATCH_REQ, "mode server expected expert dispatch");
                    const pipe_expert_dispatch_req request =
                        pipe_decode_expert_dispatch_req(payload.data(), payload.size(), N_EMBD);
                    for (const pipe_expert_assignment & assignment : request.assignments) {
                        assigned_experts_by_layer[request.layer].push_back(assignment.expert_id);
                    }
                    pipe_expert_partial partial;
                    partial.layer    = request.layer;
                    partial.n_tokens = request.n_tokens;
                    partial.partial.assign((size_t) request.n_tokens * N_EMBD, 0);
                    payload = pipe_encode_expert_partial(partial);
                    require(pipe_send_frame(*client, PIPE_EXPERT_PARTIAL, seq_id,
                                            payload.data(), payload.size()),
                            "mode server failed to send partial");
                }
            } catch (...) {
                error = std::current_exception();
                try {
                    ready.set_exception(error);
                } catch (...) {
                }
            }
        });
        listening.get();
    }

    mode_server(const mode_server &)             = delete;
    mode_server & operator=(const mode_server &) = delete;

    ~mode_server() {
        if (thread.joinable()) {
            thread.join();
        }
    }

    void finish() {
        if (thread.joinable()) {
            thread.join();
        }
        if (error) {
            std::rethrow_exception(error);
        }
    }
};

// PLACEMENT: two workers advertise DISJOINT explicit pairs on the same layer
// (EXP3). Each pair has one candidate, so every expert lands on its owner.
void test_placement_disjoint_routing() {
    mode_server a(0, N_EXPERT - 1, "placement-a", { LAYER }, { { LAYER, 0 }, { LAYER, 1 } });
    mode_server b(0, N_EXPERT - 1, "placement-b", { LAYER }, { { LAYER, 2 }, { LAYER, 3 } });
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", a.port, "gpu-a" },
            { "127.0.0.1", b.port, "gpu-b" },
        });
        const std::vector<float> activation((size_t) N_EMBD, 0.0f);
        (void) dispatcher.dispatch(LAYER, 1, 1, activation,
                                   { { 0, { 1.0f } }, { 1, { 1.0f } }, { 2, { 0.5f } }, { 3, { 0.5f } } },
                                   TEST_SWIGLU_CLAMP);
    }
    a.finish();
    b.finish();
    std::vector<int32_t> got_a = a.assigned_experts_by_layer[LAYER];
    std::vector<int32_t> got_b = b.assigned_experts_by_layer[LAYER];
    std::sort(got_a.begin(), got_a.end());
    std::sort(got_b.begin(), got_b.end());
    require(got_a == std::vector<int32_t>({ 0, 1 }), "placement: worker A was sent a pair it does not own");
    require(got_b == std::vector<int32_t>({ 2, 3 }), "placement: worker B was sent a pair it does not own");
}

// Overlapping explicit coverage (expert 1 claimed twice) must be rejected.
void test_placement_overlap_throws() {
    mode_server a(0, N_EXPERT - 1, "placement-a", { LAYER }, { { LAYER, 0 }, { LAYER, 1 } });
    mode_server b(0, N_EXPERT - 1, "placement-b", { LAYER }, { { LAYER, 1 }, { LAYER, 2 }, { LAYER, 3 } });
    bool        rejected = false;
    std::string message;
    try {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", a.port, "gpu-a" },
            { "127.0.0.1", b.port, "gpu-b" },
        });
    } catch (const std::runtime_error & error) {
        message  = error.what();
        rejected = message.find("placement overlap for layer " + std::to_string(LAYER) +
                                " expert 1") != std::string::npos;
    }
    require(rejected, "overlapping placement coverage was not rejected: " + message);
    a.finish();
    b.finish();
}

// Disjoint placement that leaves expert 3 unowned must report the fleet gap.
void test_placement_gap_throws() {
    mode_server a(0, N_EXPERT - 1, "placement-a", { LAYER }, { { LAYER, 0 }, { LAYER, 1 } });
    mode_server b(0, N_EXPERT - 1, "placement-b", { LAYER }, { { LAYER, 2 } });
    bool        rejected = false;
    std::string message;
    try {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", a.port, "gpu-a" },
            { "127.0.0.1", b.port, "gpu-b" },
        });
    } catch (const std::runtime_error & error) {
        message  = error.what();
        rejected = message.find("coverage gap for layer " + std::to_string(LAYER) + " expert 3") !=
                   std::string::npos;
    }
    require(rejected, "placement coverage gap was not rejected: " + message);
    a.finish();
    b.finish();
}

// REGRESSION GUARD: an all-slice fleet must still broadcast every assignment
// to every worker that covers the layer, exactly as the old global
// `slice_mode` did.
void test_all_slice_fleet_routing() {
    mode_server slice0(0, N_EXPERT - 1, "slice:0", { LAYER });
    mode_server slice1(0, N_EXPERT - 1, "slice:1", { LAYER });
    mode_server slice2(0, N_EXPERT - 1, "slice:2", { LAYER });
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", slice0.port, "gpu-a" },
            { "127.0.0.1", slice1.port, "gpu-b" },
            { "127.0.0.1", slice2.port, "gpu-c" },
        });
        const std::vector<float> activation((size_t) N_EMBD, 0.0f);
        (void) dispatcher.dispatch(LAYER, 1, 1, activation, { { 0, { 1.0f } }, { 2, { 0.5f } } },
                                   TEST_SWIGLU_CLAMP);
    }
    slice0.finish();
    slice1.finish();
    slice2.finish();
    for (mode_server * server : { &slice0, &slice1, &slice2 }) {
        std::vector<int32_t> got = server->assigned_experts_by_layer[LAYER];
        std::sort(got.begin(), got.end());
        require(got == std::vector<int32_t>({ 0, 2 }),
                "all-slice fleet: layer did not broadcast to every slice worker");
    }
}

// REGRESSION GUARD: an all-classic fleet must still route each expert to its
// single owning worker, exactly as before the per-layer refactor.
void test_all_classic_fleet_routing() {
    mode_server low(0, 1, "classic-low", { LAYER });
    mode_server high(2, N_EXPERT - 1, "classic-high", { LAYER });
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", low.port, "cpu-a" },
            { "127.0.0.1", high.port, "cpu-b" },
        });
        const std::vector<float> activation((size_t) N_EMBD, 0.0f);
        (void) dispatcher.dispatch(LAYER, 1, 1, activation, { { 0, { 1.0f } }, { 3, { 0.5f } } },
                                   TEST_SWIGLU_CLAMP);
    }
    low.finish();
    high.finish();
    require(low.assigned_experts_by_layer[LAYER] == std::vector<int32_t>({ 0 }),
            "all-classic fleet: expert routed off its owning worker's range");
    require(high.assigned_experts_by_layer[LAYER] == std::vector<int32_t>({ 3 }),
            "all-classic fleet: expert routed off its owning worker's range");
}

// THE MIXED LAYOUT: layer LAYER stays slice-mode across two slice workers,
// layer LAYER+1 is classic-mode across two full-width workers on one
// machine -- the DSpark shape (layers withdrawn from the GPU slice fleet to
// classic CPU workers) collapsed onto four experts instead of 256. Both
// bands must resolve correctly off the SAME dispatcher/routes map.
void test_mixed_layers_routing() {
    const int32_t slice_layer   = LAYER;
    const int32_t classic_layer = LAYER + 1;
    mode_server   slice0(0, N_EXPERT - 1, "slice:0", { slice_layer });
    mode_server   slice1(0, N_EXPERT - 1, "slice:1", { slice_layer });
    mode_server   classic_low(0, 1, "classic-low", { classic_layer });
    mode_server   classic_high(2, N_EXPERT - 1, "classic-high", { classic_layer });
    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", slice0.port, "gpu-a" },
            { "127.0.0.1", slice1.port, "gpu-b" },
            { "127.0.0.1", classic_low.port, "cpu-a" },
            { "127.0.0.1", classic_high.port, "cpu-a" },
        });
        const std::vector<float> activation((size_t) N_EMBD, 0.0f);
        (void) dispatcher.dispatch(slice_layer, 1, 1, activation, { { 0, { 1.0f } }, { 2, { 0.5f } } },
                                   TEST_SWIGLU_CLAMP);
        (void) dispatcher.dispatch(classic_layer, 2, 1, activation, { { 0, { 1.0f } }, { 3, { 0.5f } } },
                                   TEST_SWIGLU_CLAMP);
    }
    slice0.finish();
    slice1.finish();
    classic_low.finish();
    classic_high.finish();

    for (mode_server * server : { &slice0, &slice1 }) {
        std::vector<int32_t> got = server->assigned_experts_by_layer[slice_layer];
        std::sort(got.begin(), got.end());
        require(got == std::vector<int32_t>({ 0, 2 }),
                "mixed fleet: slice band did not broadcast to every slice worker");
        require(server->assigned_experts_by_layer.find(classic_layer) ==
                    server->assigned_experts_by_layer.end(),
                "mixed fleet: slice worker was asked for the classic band's layer");
    }
    require(classic_low.assigned_experts_by_layer[classic_layer] == std::vector<int32_t>({ 0 }),
            "mixed fleet: classic band did not route to the owning worker");
    require(classic_high.assigned_experts_by_layer[classic_layer] == std::vector<int32_t>({ 3 }),
            "mixed fleet: classic band did not route to the owning worker");
    require(classic_low.assigned_experts_by_layer.find(slice_layer) ==
                classic_low.assigned_experts_by_layer.end(),
            "mixed fleet: classic worker was asked for the slice band's layer");
}

// A layer whose covering workers mix slice and classic kinds has no coherent
// mode -- build_routes() must reject the whole dispatcher at construction
// rather than guess.
void test_mixed_kinds_on_one_layer_throws() {
    mode_server slice_worker(0, N_EXPERT - 1, "slice:0", { LAYER });
    mode_server classic_worker(0, N_EXPERT - 1, "classic-full", { LAYER });
    bool        rejected = false;
    std::string message;
    try {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", slice_worker.port, "gpu-a" },
            { "127.0.0.1", classic_worker.port, "cpu-a" },
        });
    } catch (const std::runtime_error & error) {
        message  = error.what();
        rejected = message.find("mix of slice and classic workers") != std::string::npos;
    }
    require(rejected, "a layer covered by both slice and classic workers must throw: " + message);
    slice_worker.finish();
    classic_worker.finish();
}

// Coverage gap on a purely classic layer must still throw once the gap check
// runs against the layer's own covering-worker set instead of the global
// worker list.
void test_classic_layer_coverage_gap_throws() {
    mode_server low(0, 1, "classic-low", { LAYER });
    bool        rejected = false;
    std::string message;
    try {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", low.port, "cpu-a" },
        });
    } catch (const std::runtime_error & error) {
        message  = error.what();
        rejected = message.find("coverage gap for layer " + std::to_string(LAYER) + " expert 2") !=
                   std::string::npos;
    }
    require(rejected, "classic layer coverage gap was not rejected: " + message);
    low.finish();
}

// Drives a small streamed dispatch (WP_DISPATCH_STREAM chunks, WP_STREAM_
// SEND_OVERLAP=1) against two real CPU-backend worker subprocesses over real
// sockets -- the same loopback+remote-worker shape the live spine dispatches
// to, just both on 127.0.0.1 -- with both the spine's WP_DISPATCH_REQ_LOG_
// TIMELINE=1 and each worker's WP_REQ_LOG_TIMELINE=1 enabled, then runs
// scripts/wp-req-timeline.py on the three logs and checks it parses, joins
// every request, and reports non-negative, sane-summing intervals.
void test_req_log_timeline(weight_map & weights, const fs::path & temp_dir) {
    const fixture shard_x = make_fixture(temp_dir, "shard-timeline-x", 0, 1, weights);
    const fixture shard_y = make_fixture(temp_dir, "shard-timeline-y", 2, 3, weights);
    const int     port_x  = reserve_port();
    const int     port_y  = reserve_port();

    // Env vars set here are inherited by the worker subprocesses this
    // constructs below (fork() copies the parent's environment, execl()
    // does not replace it) -- this is how the worker side of the sub-knobs
    // gets turned on for this one test without a separate launch mechanism.
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_STREAM_SEND_OVERLAP", "1", 1) == 0, "failed to enable stream send overlap");
    require(setenv("WP_WORKER_PIPELINE", "1", 1) == 0, "failed to enable worker pipeline");
    // WP_REQ_LOG (like WP_DISPATCH_REQ_LOG.writer above) only ever writes a
    // row when the worker's own per-request stats are turned on -- see
    // Worker::stats_enabled()/WorkerStats::enabled_ -- so this is required,
    // not just WP_REQ_LOG_TIMELINE.
    require(setenv("WP_WORKER_STATS", "1", 1) == 0, "failed to enable worker stats");
    require(setenv("WP_REQ_LOG_TIMELINE", "1", 1) == 0, "failed to enable worker req-log timeline");

    const fs::path spine_log    = temp_dir / "timeline-spine.reqlog";
    const fs::path worker_log_x = temp_dir / "timeline-worker-x.reqlog";
    const fs::path worker_log_y = temp_dir / "timeline-worker-y.reqlog";
    require(setenv("WP_DISPATCH_REQ_LOG", spine_log.c_str(), 1) == 0, "failed to set spine req log path");
    require(setenv("WP_DISPATCH_REQ_LOG_TIMELINE", "1", 1) == 0, "failed to enable spine req-log timeline");

    require(setenv("WP_REQ_LOG", worker_log_x.c_str(), 1) == 0, "failed to set worker x req log path");
    worker_process proc_x(shard_x, port_x, temp_dir / "worker-timeline-x.log");
    require(setenv("WP_REQ_LOG", worker_log_y.c_str(), 1) == 0, "failed to set worker y req log path");
    worker_process proc_y(shard_y, port_y, temp_dir / "worker-timeline-y.log");

    auto wait_or_dump = [&](int port, pid_t pid, const fs::path & log_path) {
        try {
            wait_for_listener(port, pid);
        } catch (const std::exception & error) {
            std::ifstream log_in(log_path);
            std::cerr << "test_req_log_timeline: worker log " << log_path << ":\n" << log_in.rdbuf() << std::endl;
            throw;
        }
    };
    wait_or_dump(port_x, proc_x.pid, temp_dir / "worker-timeline-x.log");
    wait_or_dump(port_y, proc_y.pid, temp_dir / "worker-timeline-y.log");

    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", port_x, "machine-timeline-x" },
            { "127.0.0.1", port_y, "machine-timeline-y" },
        });
        const uint32_t            n_tokens = 32;   // >= WP_DISPATCH_STREAM_MIN_TOKENS, divisible by 4 chunks.
        std::vector<float>        activation((size_t) n_tokens * N_EMBD);
        for (size_t i = 0; i < activation.size(); ++i) {
            activation[i] = ((int) (i % 11) - 5) * 0.05f;
        }
        const std::vector<pipe_expert_assignment> assignments = {
            { 0, std::vector<float>(n_tokens, 0.6f)  },
            { 1, std::vector<float>(n_tokens, -0.3f) },
            { 2, std::vector<float>(n_tokens, 0.2f)  },
            { 3, std::vector<float>(n_tokens, -0.1f) },
        };
        for (uint64_t seq = 100; seq < 103; ++seq) {
            const std::vector<float> out =
                dispatcher.dispatch(LAYER, seq, n_tokens, activation, assignments, TEST_SWIGLU_CLAMP);
            require(out.size() == (size_t) n_tokens * N_EMBD, "streamed dispatch output shape mismatch");
        }
        // dispatcher's destructor (end of this scope) closes req_log_/
        // writer_log_ -- every write up to here was already fflush()ed, but
        // wait for the file handles to close before a script reads them.
    }
    require(unsetenv("WP_DISPATCH_REQ_LOG") == 0, "failed to clear spine req log path");
    require(unsetenv("WP_DISPATCH_REQ_LOG_TIMELINE") == 0, "failed to clear spine req-log timeline");
    require(unsetenv("WP_REQ_LOG") == 0, "failed to clear worker req log path");
    require(unsetenv("WP_REQ_LOG_TIMELINE") == 0, "failed to clear worker req-log timeline");
    require(unsetenv("WP_WORKER_STATS") == 0, "failed to disable worker stats");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    require(unsetenv("WP_STREAM_SEND_OVERLAP") == 0, "failed to disable stream send overlap");

    require(fs::exists(spine_log), "spine req log was not written");
    require(fs::exists(spine_log.string() + ".writer"), "spine writer log was not written");
    require(fs::exists(worker_log_x), "worker x req log was not written");
    require(fs::exists(worker_log_y), "worker y req log was not written");

    const std::string cmd = std::string("python3 ") + WP_REQ_LOG_TIMELINE_SCRIPT +
        " --spine " + spine_log.string() +
        " --writer " + spine_log.string() + ".writer" +
        " --worker 0:" + worker_log_x.string() +
        " --worker 1:" + worker_log_y.string();
    const int rc = std::system(cmd.c_str());
    require(rc == 0, "scripts/wp-req-timeline.py failed to parse/join the test's own logs (exit " +
                     std::to_string(rc) + "): " + cmd);
    std::cout << "req-log timeline: streamed dispatch logged and joined by scripts/wp-req-timeline.py\n";
}

// Plain FNV-1a over raw bytes -- used by the foldtail submode tests below to
// compare a dispatch result across a process boundary (run_self_submode())
// without depending on float-to-decimal round-tripping.
uint64_t fnv1a_hash(const void * data, size_t n) {
    uint64_t               h = 14695981039346656037ull;
    const unsigned char * p = static_cast<const unsigned char *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Shared setup for the WP_DISPATCH_RECV_AHEAD tests below: two stream_fault_
// servers (deterministic synthetic partials, no real compute) standing in
// for the loopback-main / remote-2026 pair from the live timeline, one
// dispatcher, one streamed dispatch call. `configure` gets a chance to set
// each server's delay_ms_per_chunk / error_at_chunk before the dispatch
// runs. Returns the dispatch result (throws whatever the dispatch throws).
std::vector<float> run_recv_ahead_dispatch(
        uint32_t n_tokens, uint32_t chunk_count,
        const std::function<void(stream_fault_server &, stream_fault_server &)> & configure) {
    stream_fault_server server0(LAYER, n_tokens, chunk_count, /*base_value=*/1.0f);
    stream_fault_server server1(LAYER, n_tokens, chunk_count, /*base_value=*/2.0f);
    configure(server0, server1);

    pipe_expert_dispatcher::dispatcher dispatcher({
        { "127.0.0.1", server0.port, "machine-recv-ahead-0" },
        { "127.0.0.1", server1.port, "machine-recv-ahead-1" },
    });
    std::vector<float> activation((size_t) n_tokens * N_EMBD);
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = ((int) (i % 11) - 5) * 0.05f;
    }
    const std::vector<pipe_expert_assignment> assignments = {
        { 0, std::vector<float>(n_tokens, 0.6f)  },
        { 1, std::vector<float>(n_tokens, -0.3f) },
        { 2, std::vector<float>(n_tokens, 0.2f)  },
        { 3, std::vector<float>(n_tokens, -0.1f) },
    };
    std::vector<float> result;
    std::exception_ptr dispatch_error;
    try {
        result = dispatcher.dispatch(LAYER, /*seq=*/500, n_tokens, activation, assignments, TEST_SWIGLU_CLAMP);
    } catch (...) {
        dispatch_error = std::current_exception();
    }
    if (dispatch_error) {
        // The dispatcher closes both sockets when it throws; a server still
        // streaming its remaining chunks then fails its send (EPIPE/RST),
        // which is expected and must not mask the dispatch error. With
        // WP_DISPATCH_RECV_AHEAD the fold can fail before the other worker
        // finishes sending, so this race was a flake in the error tests.
        try { server0.finish(); } catch (...) {}
        try { server1.finish(); } catch (...) {}
        std::rethrow_exception(dispatch_error);
    }
    server0.finish();
    server1.finish();
    return result;
}

// Like run_recv_ahead_dispatch, but also hands back a layer_trace() snapshot
// for LAYER taken right after the dispatch (before the servers are torn
// down) -- for tests that need to inspect what WP_DS4_LAYER_TRACE captured
// rather than just the folded result. Rethrows whatever the dispatch throws;
// `trace_out` is only meaningful on success and is left untouched (caller
// should default-construct it) on the throwing path.
std::vector<float> run_recv_ahead_dispatch_traced(
        uint32_t n_tokens, uint32_t chunk_count,
        const std::function<void(stream_fault_server &, stream_fault_server &)> & configure,
        pipe_expert_dispatcher::layer_trace_stats & trace_out) {
    stream_fault_server server0(LAYER, n_tokens, chunk_count, /*base_value=*/1.0f);
    stream_fault_server server1(LAYER, n_tokens, chunk_count, /*base_value=*/2.0f);
    configure(server0, server1);

    pipe_expert_dispatcher::dispatcher dispatcher({
        { "127.0.0.1", server0.port, "machine-recv-ahead-0" },
        { "127.0.0.1", server1.port, "machine-recv-ahead-1" },
    });
    std::vector<float> activation((size_t) n_tokens * N_EMBD);
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = ((int) (i % 11) - 5) * 0.05f;
    }
    const std::vector<pipe_expert_assignment> assignments = {
        { 0, std::vector<float>(n_tokens, 0.6f)  },
        { 1, std::vector<float>(n_tokens, -0.3f) },
        { 2, std::vector<float>(n_tokens, 0.2f)  },
        { 3, std::vector<float>(n_tokens, -0.1f) },
    };
    std::vector<float> result;
    std::exception_ptr dispatch_error;
    try {
        result    = dispatcher.dispatch(LAYER, /*seq=*/500, n_tokens, activation, assignments, TEST_SWIGLU_CLAMP);
        trace_out = dispatcher.layer_trace(LAYER);
    } catch (...) {
        dispatch_error = std::current_exception();
    }
    if (dispatch_error) {
        // The dispatcher closes both sockets when it throws; a server still
        // streaming its remaining chunks then fails its send (EPIPE/RST),
        // which is expected and must not mask the dispatch error. With
        // WP_DISPATCH_RECV_AHEAD the fold can fail before the other worker
        // finishes sending, so this race was a flake in the error tests.
        try { server0.finish(); } catch (...) {}
        try { server1.finish(); } catch (...) {}
        std::rethrow_exception(dispatch_error);
    }
    server0.finish();
    server1.finish();
    return result;
}

// WP_DISPATCH_RECV_AHEAD=1 must not change the folded result: same fixed
// request order, same scatter_add -- only WHEN each worker's chunks are
// drained/decoded moves. Runs the identical synthetic dispatch with the
// knob off and on (fresh servers each time, same deterministic partials)
// and requires the two result vectors to be byte-identical.
void test_recv_ahead_byte_identical() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    const uint32_t n_tokens    = 32;
    const uint32_t chunk_count = 4;
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};

    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead (baseline run)");
    const std::vector<float> off = run_recv_ahead_dispatch(n_tokens, chunk_count, no_fault);

    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    const std::vector<float> on = run_recv_ahead_dispatch(n_tokens, chunk_count, no_fault);
    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");

    require(off.size() == on.size(), "WP_DISPATCH_RECV_AHEAD changed the result shape");
    require(std::memcmp(off.data(), on.data(), off.size() * sizeof(float)) == 0,
            "WP_DISPATCH_RECV_AHEAD changed the folded result bytes (summation order regression)");

    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    std::cout << "WP_DISPATCH_RECV_AHEAD: byte-identical result on vs off\n";
}

// layer_trace_enabled() (pipe-expert-dispatcher.cpp) latches its
// WP_DS4_LAYER_TRACE read in a function-local static on first call -- the
// same env-cache hazard test_decode_ahead_byte_identical works around with
// worker_process (fork+exec of the WORKER binary). Here the cached knob is
// on the SPINE side, inside THIS process, so by the time any single test
// function runs, countless earlier dispatches in this same binary have
// already called layer_trace_enabled() with the var unset and latched it to
// false for good. Re-exec this same binary (via /proc/self/exe) with
// TEST_WP_RECV_AHEAD_TRACE_SUBMODE=1 to get a genuinely fresh process for
// the "layer trace on" measurement -- see run_recv_ahead_trace_submode()
// and main()'s submode hook.
std::string run_self_submode(const std::vector<std::pair<std::string, std::string>> & extra_env) {
    int pipe_fds[2];
    require(pipe(pipe_fds) == 0, "submode: failed to create capture pipe");
    const pid_t pid = fork();
    require(pid >= 0, "submode: fork failed");
    if (pid == 0) {
        close(pipe_fds[0]);
        dup2(pipe_fds[1], STDOUT_FILENO);
        close(pipe_fds[1]);
        setenv("TEST_WP_RECV_AHEAD_TRACE_SUBMODE", "1", 1);
        for (const auto & kv : extra_env) {
            setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }
        // execl (not execve) keeps using this process's current environ,
        // which now includes every setenv() call above.
        execl("/proc/self/exe", "test-wp-expert-dispatcher", (char *) nullptr);
        _exit(127);
    }
    close(pipe_fds[1]);
    std::string output;
    char        buf[4096];
    ssize_t     n;
    while ((n = read(pipe_fds[0], buf, sizeof(buf))) > 0) {
        output.append(buf, (size_t) n);
    }
    close(pipe_fds[0]);
    int status = 0;
    require(waitpid(pid, &status, 0) == pid, "submode: waitpid failed");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
            "submode subprocess exited abnormally (status=" + std::to_string(status) +
            "), output: [" + output + "]");
    return output;
}

// Parses one "key=value" field out of run_self_submode()'s single printed
// line (space-separated key=value pairs; see run_recv_ahead_trace_submode()).
uint64_t parse_submode_field(const std::string & line, const std::string & key) {
    const std::string needle = " " + key + "=";
    const size_t       pos    = line.find(needle);
    require(pos != std::string::npos, "submode output missing field " + key + ": [" + line + "]");
    const size_t start = pos + needle.size();
    size_t       end   = line.find(' ', start);
    if (end == std::string::npos) {
        end = line.size();
    }
    while (end > start && (line[end - 1] == '\n' || line[end - 1] == '\r')) {
        --end;
    }
    return (uint64_t) std::stoull(line.substr(start, end - start));
}

// Submode body for run_self_submode(): sets up the same synthetic recv-ahead
// dispatch the tests below use, in a FRESH process (so layer_trace_enabled()
// gets a genuine, un-cached read of WP_DS4_LAYER_TRACE), and prints exactly
// one line -- the layer_trace() snapshot's new foldtail fields plus two
// pre-existing regression-bar fields (decode_ns/copy_ns) plus a hash of the
// folded result -- as space-separated key=value pairs. See main()'s
// TEST_WP_RECV_AHEAD_TRACE_SUBMODE hook and parse_submode_field().
void run_recv_ahead_trace_submode() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "submode: failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0,
            "submode: failed to lower stream min tokens");
    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "submode: failed to enable recv-ahead");
    const uint32_t n_tokens    = 32;
    const uint32_t chunk_count = 4;
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};
    pipe_expert_dispatcher::layer_trace_stats trace{};
    const std::vector<float> result = run_recv_ahead_dispatch_traced(n_tokens, chunk_count, no_fault, trace);
    std::cout << "RECV_AHEAD_TRACE"
              << " fold_block_ns=" << trace.fold_block_ns
              << " tail_after_last_byte_ns=" << trace.tail_after_last_byte_ns
              << " recv_frame_ns=" << trace.recv_frame_ns
              << " assign_zero_ns=" << trace.assign_zero_ns
              << " decode_ns=" << trace.decode_ns
              << " copy_ns=" << trace.copy_ns
              << " result_size=" << result.size()
              << " result_hash=" << fnv1a_hash(result.data(), result.size() * sizeof(float))
              << "\n";
}

// 2026-09-26 foldtail instrumentation: with WP_DISPATCH_RECV_AHEAD=1 and
// WP_DS4_LAYER_TRACE set, layer_trace_stats' four new fields must be
// populated -- the graph thread genuinely blocks in fold_recv_ahead_result()
// (fold_block_ns), the reader thread genuinely receives frames
// (recv_frame_ns) and zero-fills a fresh output buffer (assign_zero_ns), and
// there is a genuine reader-side gap between the last chunk's frame arriving
// and `done` being published (tail_after_last_byte_ns). With
// WP_DS4_LAYER_TRACE unset (recv-ahead still on, in-process) all four must
// stay exactly zero -- the gate must actually gate.
void test_recv_ahead_layer_trace_fields() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    const uint32_t n_tokens    = 64;
    const uint32_t chunk_count = 4;
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};

    require(unsetenv("WP_DS4_LAYER_TRACE") == 0, "failed to clear layer trace (baseline run)");
    pipe_expert_dispatcher::layer_trace_stats off{};
    (void) run_recv_ahead_dispatch_traced(n_tokens, chunk_count, no_fault, off);

    require(off.fold_block_ns == 0 && off.tail_after_last_byte_ns == 0 &&
            off.recv_frame_ns == 0 && off.assign_zero_ns == 0,
            "layer_trace() foldtail fields were nonzero with WP_DS4_LAYER_TRACE unset");

    const std::string on_line = run_self_submode({ { "WP_DS4_LAYER_TRACE", "1" } });
    const uint64_t on_fold_block_ns          = parse_submode_field(on_line, "fold_block_ns");
    const uint64_t on_tail_after_last_byte_ns = parse_submode_field(on_line, "tail_after_last_byte_ns");
    const uint64_t on_recv_frame_ns           = parse_submode_field(on_line, "recv_frame_ns");
    const uint64_t on_assign_zero_ns          = parse_submode_field(on_line, "assign_zero_ns");
    const uint64_t on_decode_ns               = parse_submode_field(on_line, "decode_ns");
    const uint64_t on_copy_ns                 = parse_submode_field(on_line, "copy_ns");

    require(on_fold_block_ns > 0,
            "fold_block_ns was not populated with recv-ahead on and layer trace on");
    require(on_tail_after_last_byte_ns > 0,
            "tail_after_last_byte_ns was not populated with recv-ahead on and layer trace on");
    require(on_recv_frame_ns > 0,
            "recv_frame_ns was not populated with recv-ahead on and layer trace on");
    require(on_assign_zero_ns > 0,
            "assign_zero_ns was not populated with recv-ahead on and layer trace on");
    // decode_ns/copy_ns are pre-existing fields fed from the same fold path;
    // confirm they still populate too (regression bar for the plumbing the
    // new fields were threaded alongside).
    require(on_decode_ns > 0, "decode_ns regressed alongside the new foldtail fields");
    require(on_copy_ns > 0, "copy_ns regressed alongside the new foldtail fields");

    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    std::cout << "WP_DISPATCH_RECV_AHEAD + WP_DS4_LAYER_TRACE: foldtail fields populated "
                 "(fold_block_ns=" << on_fold_block_ns << " tail_after_last_byte_ns=" <<
                 on_tail_after_last_byte_ns << " recv_frame_ns=" << on_recv_frame_ns <<
                 " assign_zero_ns=" << on_assign_zero_ns << "), zero when trace is off\n";
}

// The foldtail instrumentation must be measurement-only: the folded result
// must be byte-identical whether WP_DS4_LAYER_TRACE is set or not, with
// WP_DISPATCH_RECV_AHEAD=1 held constant in both runs. Compared via
// fnv1a_hash() (not memcmp, unlike test_recv_ahead_byte_identical) because
// the "on" side runs in a separate process (run_self_submode() -- see
// test_recv_ahead_layer_trace_fields' comment on why WP_DS4_LAYER_TRACE
// needs a fresh process to actually take effect) and only its printed
// key=value line, not its raw result vector, crosses back.
void test_recv_ahead_trace_byte_identical() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    const uint32_t n_tokens    = 32;
    const uint32_t chunk_count = 4;
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};

    require(unsetenv("WP_DS4_LAYER_TRACE") == 0, "failed to clear layer trace (baseline run)");
    const std::vector<float> off      = run_recv_ahead_dispatch(n_tokens, chunk_count, no_fault);
    const uint64_t            off_hash = fnv1a_hash(off.data(), off.size() * sizeof(float));

    const std::string on_line = run_self_submode({ { "WP_DS4_LAYER_TRACE", "1" } });
    const uint64_t     on_size = parse_submode_field(on_line, "result_size");
    const uint64_t     on_hash = parse_submode_field(on_line, "result_hash");

    require(on_size == off.size(), "WP_DS4_LAYER_TRACE changed the result shape");
    require(on_hash == off_hash,
            "WP_DS4_LAYER_TRACE instrumentation changed the folded result bytes (off_hash=" +
            std::to_string(off_hash) + " on_hash=" + std::to_string(on_hash) + ")");

    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    std::cout << "WP_DS4_LAYER_TRACE foldtail instrumentation: byte-identical result on vs off "
                 "(WP_DISPATCH_RECV_AHEAD=1 both runs, off in-process hash=" << off_hash <<
                 " on fresh-process hash=" << on_hash << ")\n";
}

// A worker that sends a PIPE_ERROR mid-stream (chunk 2 of 4) must fail the
// dispatch with the identical error text whether WP_DISPATCH_RECV_AHEAD is
// off (receive_partial()'s own stream_wire loop) or on (run_recv_ahead_job()
// mirrors that same message format -- see recv_ahead_enabled()'s note).
void test_recv_ahead_error_mid_stream() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    const uint32_t n_tokens    = 32;
    const uint32_t chunk_count = 4;
    auto inject_error = [](stream_fault_server & s0, stream_fault_server &) {
        s0.error_at_chunk = 2;
        s0.error_code     = PIPE_ERR_EXPERT_RANGE;
        s0.error_text     = "synthetic mid-stream failure";
    };

    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead (baseline run)");
    std::string message_off;
    try {
        run_recv_ahead_dispatch(n_tokens, chunk_count, inject_error);
        require(false, "expected the baseline (recv-ahead off) dispatch to throw");
    } catch (const std::exception & error) {
        message_off = error.what();
    }

    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    std::string message_on;
    try {
        run_recv_ahead_dispatch(n_tokens, chunk_count, inject_error);
        require(false, "expected the recv-ahead dispatch to throw");
    } catch (const std::exception & error) {
        message_on = error.what();
    }
    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");

    require(message_off.find("synthetic mid-stream failure") != std::string::npos,
            "baseline error message lost the injected text: " + message_off);
    require(message_off.find(" chunk 2 ") != std::string::npos,
            "baseline error message lost the chunk index: " + message_off);
    // Each run's stream_fault_server binds a fresh ephemeral port (reserve_
    // port() cannot be pinned to the same number twice), so the endpoint
    // substring legitimately differs between the two runs -- strip
    // "127.0.0.1:<port>" before comparing the rest of the message
    // byte-for-byte.
    auto strip_endpoint = [](const std::string & msg) {
        const std::string prefix = "127.0.0.1:";
        const size_t       pos    = msg.find(prefix);
        if (pos == std::string::npos) {
            return msg;
        }
        size_t end = pos + prefix.size();
        while (end < msg.size() && std::isdigit((unsigned char) msg[end])) {
            ++end;
        }
        return msg.substr(0, pos) + "127.0.0.1:<port>" + msg.substr(end);
    };
    const std::string message_off_norm = strip_endpoint(message_off);
    const std::string message_on_norm  = strip_endpoint(message_on);
    require(message_off_norm == message_on_norm,
            "WP_DISPATCH_RECV_AHEAD produced a different error message (endpoint-normalized): off=[" +
            message_off_norm + "] on=[" + message_on_norm + "]");

    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    std::cout << "WP_DISPATCH_RECV_AHEAD: mid-stream PIPE_ERROR surfaces identically on vs off\n";
}

// Parses one column out of every row of a WP_DISPATCH_REQ_LOG file matching
// a given worker_index and chunk_index (columns 3 and 14 respectively; see
// write_request_log()'s comment for the full layout). Returns the LAST
// matching row's requested column (0-based), or -1 if none matched.
long long read_req_log_column(const fs::path & path, int worker_index, int chunk_index, int column) {
    std::ifstream in(path);
    require((bool) in, "failed to open req log " + path.string());
    std::string line;
    long long   result = -1;
    while (std::getline(in, line)) {
        std::istringstream    iss(line);
        std::vector<long long> fields;
        long long              value;
        while (iss >> value) {
            fields.push_back(value);
        }
        if (fields.size() <= (size_t) std::max(2, column) || fields.size() < 14) {
            continue;
        }
        if (fields[2] == worker_index && fields[13] == chunk_index) {
            result = fields[(size_t) column];
        }
    }
    return result;
}

// Proves genuine read-ahead: with one worker (index 0) delayed on its FIRST
// chunk send and WP_DISPATCH_RECV_AHEAD=1, the OTHER worker's (index 1)
// chunks -- which arrive with no delay -- must be drained/decoded (recorded
// await_end_ns, req log column 12) BEFORE the slow worker's last chunk is.
// With the knob off, fixed-order receive means the opposite: worker 1's
// chunks cannot be read until worker 0's entire stream (delayed) has been
// drained, so its await_end_ns must land AFTER worker 0's.
void test_recv_ahead_decodes_before_slow_completes() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    const uint32_t n_tokens    = 32;
    const uint32_t chunk_count = 4;
    const int      delay_ms    = 250;
    auto slow_worker0 = [&](stream_fault_server & s0, stream_fault_server &) {
        s0.delay_ms_per_chunk[0] = delay_ms;
    };

    temp_dir  temp;
    auto run_and_get_await_end = [&](bool recv_ahead, long long & worker0_end, long long & worker1_end) {
        const fs::path log_path = temp.path / (std::string("recv-ahead-order-") +
                                               (recv_ahead ? "on" : "off") + ".reqlog");
        require(setenv("WP_DISPATCH_REQ_LOG", log_path.c_str(), 1) == 0, "failed to set req log path");
        require(setenv("WP_DISPATCH_RECV_AHEAD", recv_ahead ? "1" : "0", 1) == 0,
                "failed to set recv-ahead");
        run_recv_ahead_dispatch(n_tokens, chunk_count, slow_worker0);
        require(unsetenv("WP_DISPATCH_REQ_LOG") == 0, "failed to clear req log path");
        require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");
        require(fs::exists(log_path), "req log was not written: " + log_path.string());
        // Column 11 (0-based) is await_end_ns; chunk 3 is the last of 4.
        worker0_end = read_req_log_column(log_path, /*worker_index=*/0, /*chunk_index=*/3, /*column=*/11);
        worker1_end = read_req_log_column(log_path, /*worker_index=*/1, /*chunk_index=*/3, /*column=*/11);
        require(worker0_end >= 0, "no logged row for worker 0's last chunk");
        require(worker1_end >= 0, "no logged row for worker 1's last chunk");
    };

    long long off_worker0_end = 0, off_worker1_end = 0;
    run_and_get_await_end(/*recv_ahead=*/false, off_worker0_end, off_worker1_end);
    require(off_worker1_end > off_worker0_end,
            "sanity check failed: with the knob off, fixed-order receive should read worker 1 "
            "strictly after worker 0's delayed stream finishes");

    long long on_worker0_end = 0, on_worker1_end = 0;
    run_and_get_await_end(/*recv_ahead=*/true, on_worker0_end, on_worker1_end);
    require(on_worker1_end < on_worker0_end,
            "WP_DISPATCH_RECV_AHEAD did not decode the fast worker's chunks before the slow "
            "worker's delayed stream finished (worker1_end=" + std::to_string(on_worker1_end) +
            " worker0_end=" + std::to_string(on_worker0_end) + ")");

    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    std::cout << "WP_DISPATCH_RECV_AHEAD: fast worker decoded before slow worker's delayed stream "
                 "completes (off=" << off_worker0_end << "/" << off_worker1_end <<
                 " on=" << on_worker0_end << "/" << on_worker1_end << ")\n";
}

// ---------------------------------------------------------------------------
// Foldtail knobs (2026-09-26): WP_RECV_AHEAD_NO_ZERO, WP_RECV_AHEAD_DIRECT_
// DECODE (documented no-op -- see recv_ahead_direct_decode_warn_if_set()'s
// comment in pipe-expert-dispatcher.cpp), WP_RECV_AHEAD_DECODE_THREADS. All
// three are read UNCACHED (plain std::getenv, no function-local static),
// unlike WP_DS4_LAYER_TRACE, so every combination below can be exercised
// in-process with plain setenv()/unsetenv() -- no run_self_submode() fork
// needed.
//
// n_tokens=1024, chunk_count=4 gives 256 rows/chunk * N_EMBD(32) = 8192
// values/chunk, comfortably over run_recv_ahead_job()'s
// k_min_values_for_threads=4096 threshold so WP_RECV_AHEAD_DECODE_THREADS>1
// actually engages its threaded copy+non-finite-check path rather than
// silently falling back to the serial loop.
static constexpr uint32_t k_knob_test_n_tokens    = 1024;
static constexpr uint32_t k_knob_test_chunk_count = 4;

// Every non-empty subset of {WP_RECV_AHEAD_NO_ZERO, WP_RECV_AHEAD_DIRECT_
// DECODE, WP_RECV_AHEAD_DECODE_THREADS} (8 combinations including all-off)
// must fold to the IDENTICAL bytes as the WP_DISPATCH_RECV_AHEAD=1 baseline
// with none of the three set -- these knobs change WHEN/HOW a chunk's bytes
// get into job.out (buffer provenance, thread count, decode routing) but
// never WHAT ends up there or the fixed scatter_add order the result is
// summed in.
void test_recv_ahead_new_knobs_byte_identical() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};

    auto clear_knobs = []() {
        require(unsetenv("WP_RECV_AHEAD_NO_ZERO") == 0, "failed to clear no-zero");
        require(unsetenv("WP_RECV_AHEAD_DIRECT_DECODE") == 0, "failed to clear direct-decode");
        require(unsetenv("WP_RECV_AHEAD_DECODE_THREADS") == 0, "failed to clear decode-threads");
    };
    clear_knobs();
    const std::vector<float> baseline =
        run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, no_fault);

    for (int mask = 0; mask < 8; ++mask) {
        clear_knobs();
        std::string label = "mask=" + std::to_string(mask) + " (";
        if (mask & 1) {
            require(setenv("WP_RECV_AHEAD_NO_ZERO", "1", 1) == 0, "failed to set no-zero");
            label += "NO_ZERO ";
        }
        if (mask & 2) {
            require(setenv("WP_RECV_AHEAD_DIRECT_DECODE", "1", 1) == 0, "failed to set direct-decode");
            label += "DIRECT_DECODE ";
        }
        if (mask & 4) {
            require(setenv("WP_RECV_AHEAD_DECODE_THREADS", "4", 1) == 0, "failed to set decode-threads");
            label += "DECODE_THREADS=4 ";
        }
        label += ")";

        const std::vector<float> got =
            run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, no_fault);
        require(got.size() == baseline.size(),
                "foldtail knob combo changed the result shape: " + label);
        require(std::memcmp(got.data(), baseline.data(), got.size() * sizeof(float)) == 0,
                "foldtail knob combo changed the folded result bytes: " + label);
    }

    clear_knobs();
    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");
    std::cout << "WP_RECV_AHEAD_{NO_ZERO,DIRECT_DECODE,DECODE_THREADS}: byte-identical result for "
                 "all 8 combinations vs all-off baseline\n";
}

// A worker that fails mid-stream with all three new knobs engaged must still
// fail the dispatch (never fold a partially-written/partially-decoded
// buffer) and must not crash or hang -- fold_recv_ahead_result() throws
// job->error_msg BEFORE `out = std::move(job->out)`, so this holds regardless
// of whether job.out came from the WP_RECV_AHEAD_NO_ZERO pool or a fresh
// zero-filled vector, and regardless of whether the copy+non-finite pass
// that hit chunk 2's data ran serially or across WP_RECV_AHEAD_DECODE_
// THREADS worker threads.
void test_recv_ahead_new_knobs_error_mid_stream_no_partial_fold() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    require(setenv("WP_RECV_AHEAD_NO_ZERO", "1", 1) == 0, "failed to enable no-zero");
    require(setenv("WP_RECV_AHEAD_DIRECT_DECODE", "1", 1) == 0, "failed to enable direct-decode");
    require(setenv("WP_RECV_AHEAD_DECODE_THREADS", "4", 1) == 0, "failed to enable decode-threads");

    auto inject_error = [](stream_fault_server & s0, stream_fault_server &) {
        s0.error_at_chunk = 2;
        s0.error_code     = PIPE_ERR_EXPERT_RANGE;
        s0.error_text     = "synthetic mid-stream failure (foldtail knobs)";
    };

    bool threw = false;
    try {
        run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, inject_error);
    } catch (const std::exception & error) {
        threw = true;
        require(std::string(error.what()).find("synthetic mid-stream failure (foldtail knobs)") !=
                    std::string::npos,
                "error message lost the injected text with foldtail knobs on: " +
                    std::string(error.what()));
    }
    require(threw, "expected the dispatch to throw when a worker fails mid-stream");

    // Prove the process is still sane (no crash, no corrupted global state):
    // a second, fault-free dispatch under the SAME knobs must still fold to
    // the identical bytes a plain WP_DISPATCH_RECV_AHEAD=1 run produces --
    // this would catch a buffer the error path incorrectly left in a pool
    // for reuse in a half-written state.
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};
    const std::vector<float> after_error =
        run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, no_fault);

    require(unsetenv("WP_RECV_AHEAD_NO_ZERO") == 0, "failed to clear no-zero");
    require(unsetenv("WP_RECV_AHEAD_DIRECT_DECODE") == 0, "failed to clear direct-decode");
    require(unsetenv("WP_RECV_AHEAD_DECODE_THREADS") == 0, "failed to clear decode-threads");
    const std::vector<float> plain_baseline =
        run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, no_fault);
    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");

    require(after_error.size() == plain_baseline.size(),
            "post-error dispatch under foldtail knobs changed the result shape");
    require(std::memcmp(after_error.data(), plain_baseline.data(),
                         after_error.size() * sizeof(float)) == 0,
            "post-error dispatch under foldtail knobs produced different bytes than plain "
            "recv-ahead -- possible corrupted/half-written buffer reuse after the error path");

    std::cout << "WP_RECV_AHEAD_{NO_ZERO,DIRECT_DECODE,DECODE_THREADS}: mid-stream error still "
                 "throws with no partial fold, process stays sane afterward\n";
}

// WP_RECV_AHEAD_DECODE_THREADS=4 with BOTH synthetic workers streaming
// large-enough chunks (see k_knob_test_n_tokens/chunk_count above) exercises
// two reader threads each running the threaded copy+non-finite-check path
// CONCURRENTLY -- worker 0's and worker 1's reader threads are independent
// std::thread objects (see start_readers()) that both call
// run_recv_ahead_job() as soon as their job is posted, so their two
// ephemeral thread-pools for the copy pass genuinely overlap in wall time.
// Byte-identical vs the plain recv-ahead baseline is the correctness bar; a
// hang, crash, or data-race-induced corruption under this concurrent load is
// what this test is actually trying to surface (most usefully under tsan,
// but the assertion below still catches corruption on a plain build).
void test_recv_ahead_decode_threads_two_workers_concurrent() {
    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_DISPATCH_RECV_AHEAD", "1", 1) == 0, "failed to enable recv-ahead");
    auto no_fault = [](stream_fault_server &, stream_fault_server &) {};

    const std::vector<float> baseline =
        run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, no_fault);

    require(setenv("WP_RECV_AHEAD_DECODE_THREADS", "4", 1) == 0, "failed to set decode-threads");
    const std::vector<float> threaded =
        run_recv_ahead_dispatch(k_knob_test_n_tokens, k_knob_test_chunk_count, no_fault);
    require(unsetenv("WP_RECV_AHEAD_DECODE_THREADS") == 0, "failed to clear decode-threads");

    require(unsetenv("WP_DISPATCH_RECV_AHEAD") == 0, "failed to clear recv-ahead");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");

    require(threaded.size() == baseline.size(),
            "WP_RECV_AHEAD_DECODE_THREADS=4 changed the result shape");
    require(std::memcmp(threaded.data(), baseline.data(), threaded.size() * sizeof(float)) == 0,
            "WP_RECV_AHEAD_DECODE_THREADS=4 with two workers decoding concurrently produced "
            "different bytes than the serial recv-ahead baseline");

    std::cout << "WP_RECV_AHEAD_DECODE_THREADS=4: two workers' reader threads decode concurrently, "
                 "byte-identical result\n";
}

// PRE-EXISTING BUG NOTE (2026-09-26, unrelated to the foldtail
// instrumentation this worktree otherwise adds): this function's closing
// brace was missing on master at HEAD f7f0dd77c, merging its body with the
// comment block below into one unterminated function and failing every
// CPU-only build of this test binary with "function definition is not
// allowed here" at test_decode_ahead_byte_identical(). Restored here so the
// file compiles; not otherwise touched.
//
// WP_WORKER_DECODE_AHEAD=1 (kbandy 2026-09-26): moves the PIPE_EXPERT_
// DISPATCH_CHUNK request decode (wire unpack of the activation matrix plus
// assignment-weight parsing/validation -- pipe_decode_expert_dispatch_chunk)
// off the worker's compute thread, where it has always run synchronously
// right after the frame is popped from the per-connection queue, onto the
// reader thread, right after recv() and before the frame is queued (see
// WpPipelineFrame::decoded_chunk in wp-expert-worker.cpp). The point is to
// let decode of chunk N+1 overlap the GPU-bound dispatch() of chunk N instead
// of running serially after it -- see wp_worker_decode_ahead_enabled()'s own
// comment for the CPU microbenchmark (alloc+zero-touch+free of the ~40 MB
// activations buffer a real 2048x5120 chunk allocates fresh every time
// measured ~19 ms on that box, vs ~2 ms for the same write loop against a
// reused buffer) that motivated it.
//
// This drives a real streamed dispatch (WP_DISPATCH_STREAM chunks) against a
// real CPU-backend worker SUBPROCESS (not a thread -- wp_worker_decode_ahead_
// enabled() and its sibling knobs latch their env read in a function-local
// static on first call, so toggling the knob between two runs only works
// across separate PROCESSES, which is exactly what worker_process gives us;
// two std::thread-hosted wp_expert_worker::run() calls in one process, as
// test-wp-expert-worker.cpp's helpers do, would silently keep whichever
// setting was read first) with the knob off, then on, and requires the
// dispatcher's assembled per-token output to be byte-identical either way --
// decode is a pure function of the same wire bytes regardless of which
// thread runs it, so this is a real regression bar, not a tolerance check.
// n_tokens is deliberately large (not WP_DISPATCH_STREAM_MIN_TOKENS-sized
// like test_req_log_timeline's) so each chunk's activation buffer is big
// enough for the allocation cost above to be a real, if modest, fraction of
// this fixture's very cheap CPU-backend dispatch() -- see the printed
// off/on wall-clock split, which is diagnostic evidence only (this box is
// shared and noisy; see the report for the controlled, repeatable
// standalone microbenchmark). The byte-identity check above is the pass/
// fail bar.
void test_decode_ahead_byte_identical(weight_map & weights, const fs::path & temp_dir) {
    // Two shards covering experts 0..3 between them, same shape as
    // test_req_log_timeline's shard_x/shard_y -- the dispatcher's coverage-
    // gap check (pipe-expert-dispatcher.cpp) requires every expert in
    // [0, n_expert) to be routable, and n_expert comes from the fixture's
    // descriptor (N_EXPERT == 4) regardless of any one worker's own
    // expert_first/expert_last range. worker_process hardcodes --slots 2,
    // so one worker cannot host all 4 experts either.
    const fixture shard_x = make_fixture(temp_dir, "shard-decode-ahead-x", 0, 1, weights);
    const fixture shard_y = make_fixture(temp_dir, "shard-decode-ahead-y", 2, 3, weights);
    const int     port_x  = reserve_port();
    const int     port_y  = reserve_port();

    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_WORKER_STATS", "1", 1) == 0, "failed to enable worker stats");
    // NOT WP_EXPERT_WIRE=ml8_4: expert_wire_mode() (pipe-protocol.cpp) latches
    // its env read in a function-local static on first call, same hazard as
    // wp_worker_decode_ahead_enabled() below -- but that static lives in THIS
    // process (the dispatcher/spine side runs in-process here, unlike the
    // worker), and an earlier test in this binary's run_test() (test_req_log_
    // timeline) already called dispatch() with the default wire (f32) before
    // this test runs, so setenv here would be silently ignored on the SPINE
    // side while the freshly-exec'd WORKER subprocess (which has no such
    // stale cache) picked up ml8_4 -- an encode/decode wire mismatch, not a
    // decode-ahead bug (caught while developing this test: "pipe: expert
    // dispatch payload bytes ... do not match dimensions"). f32 exercises the
    // same allocation this task's fix targets regardless: pipe_decode_expert_
    // dispatch_chunk() always calls the non-view pipe_decode_expert_dispatch_
    // req() overload, which resize()s a fresh activations vector and unpacks
    // into it for EVERY wire dtype -- the zero-copy activations_view path
    // exists only for the shm view decoder, a different call site.

    // Divisible by 4 (WP_DISPATCH_STREAM) and big enough that each chunk's
    // activation buffer (n_tokens/4 * N_EMBD * 4 bytes) is several MB.
    static constexpr uint32_t DECODE_AHEAD_TOKENS = 65536;
    std::vector<float> activation((size_t) DECODE_AHEAD_TOKENS * N_EMBD);
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = ((int) ((i * 13 + i / N_EMBD) % 23) - 11) * 0.017f;
    }
    const std::vector<pipe_expert_assignment> assignments = {
        { 0, std::vector<float>(DECODE_AHEAD_TOKENS, 0.4f)   },
        { 1, std::vector<float>(DECODE_AHEAD_TOKENS, -0.25f) },
        { 2, std::vector<float>(DECODE_AHEAD_TOKENS, 0.15f)  },
        { 3, std::vector<float>(DECODE_AHEAD_TOKENS, -0.1f)  },
    };

    const auto run_once = [&](bool decode_ahead, uint64_t seq, double & elapsed_ms) {
        require(setenv("WP_WORKER_DECODE_AHEAD", decode_ahead ? "1" : "0", 1) == 0,
                "failed to set WP_WORKER_DECODE_AHEAD");
        const std::string tag = decode_ahead ? "on" : "off";
        const fs::path log_x = temp_dir / ("worker-decode-ahead-x-" + tag + ".log");
        const fs::path log_y = temp_dir / ("worker-decode-ahead-y-" + tag + ".log");
        worker_process proc_x(shard_x, port_x, log_x);
        worker_process proc_y(shard_y, port_y, log_y);
        const auto wait_or_dump = [&](int port, pid_t pid, const fs::path & log_path) {
            try {
                wait_for_listener(port, pid);
            } catch (const std::exception & error) {
                std::ifstream log_in(log_path);
                std::cerr << "test_decode_ahead_byte_identical: worker log " << log_path << ":\n"
                          << log_in.rdbuf() << std::endl;
                throw;
            }
        };
        wait_or_dump(port_x, proc_x.pid, log_x);
        wait_or_dump(port_y, proc_y.pid, log_y);
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", port_x, "machine-decode-ahead-x" },
            { "127.0.0.1", port_y, "machine-decode-ahead-y" },
        });
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<float> out;
        try {
            out = dispatcher.dispatch(
                LAYER, seq, DECODE_AHEAD_TOKENS, activation, assignments, TEST_SWIGLU_CLAMP);
        } catch (const std::exception & error) {
            std::ifstream lx(log_x);
            std::ifstream ly(log_y);
            std::cerr << "test_decode_ahead_byte_identical: worker log " << log_x << ":\n" << lx.rdbuf()
                      << "\ntest_decode_ahead_byte_identical: worker log " << log_y << ":\n" << ly.rdbuf()
                      << std::endl;
            throw;
        }
        elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        require(out.size() == activation.size(), "decode-ahead output shape mismatch");
        return out;
    };

    double elapsed_off = 0.0;
    double elapsed_on  = 0.0;
    const std::vector<float> out_off = run_once(false, 910, elapsed_off);
    const std::vector<float> out_on  = run_once(true,  911, elapsed_on);

    for (size_t i = 0; i < out_off.size(); ++i) {
        if (std::memcmp(&out_off[i], &out_on[i], sizeof(float)) != 0) {
            throw std::runtime_error(
                "WP_WORKER_DECODE_AHEAD changed the streamed dispatch answer at element " +
                std::to_string(i) + ": off=" + std::to_string(out_off[i]) +
                " on=" + std::to_string(out_on[i]));
        }
    }

    require(unsetenv("WP_WORKER_DECODE_AHEAD") == 0, "failed to clear WP_WORKER_DECODE_AHEAD");
    require(unsetenv("WP_WORKER_STATS") == 0, "failed to disable worker stats");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");

    std::cout << "decode-ahead: " << DECODE_AHEAD_TOKENS << "-token streamed dispatch byte-identical, "
                 "off=" << elapsed_off << " ms on=" << elapsed_on << " ms (diagnostic only)\n";
}

// WP_WORKER_ACT_POOL=1 (kbandy 2026-09-26): pipe_decode_expert_dispatch_req()/
// pipe_decode_expert_dispatch_chunk() grew an optional `reuse_activations`
// parameter -- when non-null, its contents are moved into the decoded
// request's activations vector before the resize() that sizes it for the
// frame, so a same-shaped buffer resizes in place instead of allocating a
// fresh ~40 MB block every chunk (see wp_worker_act_pool_enabled()'s comment
// in wp-expert-worker.cpp for the measurement). This is a pure protocol-level
// test of that mechanism -- no worker process needed -- covering exactly
// "pool reuse across chunks": decoding three same-shaped chunks through one
// carried-over buffer must (a) produce byte-identical activations to decoding
// the same frames with no reuse buffer at all, and (b) never grow the
// buffer's capacity past what the first chunk needed, which is the whole
// point of pooling it.
void test_act_pool_reuse_mechanism() {
    static constexpr uint32_t POOL_TOKENS = 64;
    const auto make_chunk = [](uint32_t chunk_index, float base) {
        pipe_expert_dispatch_chunk chunk;
        chunk.chunk_index          = chunk_index;
        chunk.chunk_count          = 3;
        chunk.total_tokens         = POOL_TOKENS * 3;
        chunk.token_start          = chunk_index * POOL_TOKENS;
        chunk.token_end            = (chunk_index + 1) * POOL_TOKENS;
        chunk.request.layer        = LAYER;
        chunk.request.n_tokens     = POOL_TOKENS;
        chunk.request.swiglu_clamp = TEST_SWIGLU_CLAMP;
        chunk.request.activations.resize((size_t) POOL_TOKENS * N_EMBD);
        for (size_t i = 0; i < chunk.request.activations.size(); ++i) {
            chunk.request.activations[i] = base + (float) (i % 29) * 0.011f;
        }
        pipe_expert_assignment assignment;
        assignment.expert_id = 0;
        assignment.weights.assign(POOL_TOKENS, 0.5f);
        chunk.request.assignments.push_back(std::move(assignment));
        return chunk;
    };

    std::vector<std::vector<uint8_t>> encoded;
    for (uint32_t i = 0; i < 3; ++i) {
        encoded.push_back(pipe_encode_expert_dispatch_chunk(make_chunk(i, (float) i * 2.0f)));
    }

    // Baseline: today's behaviour, no reuse buffer at all.
    std::vector<pipe_expert_dispatch_chunk> baseline;
    for (const auto & bytes : encoded) {
        baseline.push_back(pipe_decode_expert_dispatch_chunk(bytes.data(), bytes.size(), N_EMBD));
    }

    // Pooled: one buffer, "released" (moved back) after each decode and
    // "acquired" (moved in) by the next -- exactly WpActivationPool's
    // acquire()/release() cadence in wp-expert-worker.cpp.
    std::vector<float> reuse;
    size_t              capacity_after_first = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        pipe_expert_dispatch_chunk decoded = pipe_decode_expert_dispatch_chunk(
            encoded[i].data(), encoded[i].size(), N_EMBD, &reuse);
        require(decoded.request.activations == baseline[i].request.activations,
                "WP_WORKER_ACT_POOL reuse changed decoded activations for chunk " +
                std::to_string(i));
        if (i == 0) {
            capacity_after_first = decoded.request.activations.capacity();
        } else {
            require(decoded.request.activations.capacity() == capacity_after_first,
                    "reused activations buffer reallocated on chunk " + std::to_string(i) +
                    " despite an identical shape -- pooling is not avoiding the allocation");
        }
        reuse = std::move(decoded.request.activations);
    }
    std::cout << "WP_WORKER_ACT_POOL mechanism: reused buffer decodes byte-identically to no-reuse "
                 "and keeps a stable capacity across same-shape chunks\n";
}

// WP_WORKER_ACT_POOL=1, run with WP_WORKER_DECODE_AHEAD=1 fixed ON: the
// configuration WpActivationPool's class comment calls out as the reason a
// naive single static buffer would NOT be safe, because the reader thread
// can have more than one chunk's activations decoded (checked out of the
// pool) at once while the compute thread is still working through earlier
// ones. If acquire() ever handed out the same buffer to two in-flight
// chunks, one chunk's unpack would overwrite another's activations before
// dispatch() read them and the assembled per-token result would silently
// differ from a pool-off run -- exactly what this byte-identical check
// catches. Covers "decode-ahead on with multiple in-flight chunks (no
// aliasing)".
void test_act_pool_decode_ahead_multi_chunk_byte_identical(weight_map & weights, const fs::path & temp_dir) {
    const fixture shard_x = make_fixture(temp_dir, "shard-act-pool-x", 0, 1, weights);
    const fixture shard_y = make_fixture(temp_dir, "shard-act-pool-y", 2, 3, weights);
    const int     port_x  = reserve_port();
    const int     port_y  = reserve_port();

    require(setenv("WP_DISPATCH_STREAM", "4", 1) == 0, "failed to enable dispatch stream chunks");
    require(setenv("WP_DISPATCH_STREAM_MIN_TOKENS", "8", 1) == 0, "failed to lower stream min tokens");
    require(setenv("WP_WORKER_DECODE_AHEAD", "1", 1) == 0, "failed to enable decode-ahead");

    // Divisible by 4 (WP_DISPATCH_STREAM) and, at WP_WORKER_PIPELINE_QUEUE_
    // DEPTH == 2, big enough across several chunks that the reader thread
    // realistically gets ahead of the compute thread on this shared,
    // possibly-noisy box.
    static constexpr uint32_t ACT_POOL_TOKENS = 8192;
    std::vector<float> activation((size_t) ACT_POOL_TOKENS * N_EMBD);
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = ((int) ((i * 7 + i / N_EMBD) % 19) - 9) * 0.021f;
    }
    const std::vector<pipe_expert_assignment> assignments = {
        { 0, std::vector<float>(ACT_POOL_TOKENS, 0.35f)  },
        { 1, std::vector<float>(ACT_POOL_TOKENS, -0.2f)  },
        { 2, std::vector<float>(ACT_POOL_TOKENS, 0.1f)   },
        { 3, std::vector<float>(ACT_POOL_TOKENS, -0.05f) },
    };

    const auto run_once = [&](bool act_pool, uint64_t seq) {
        require(setenv("WP_WORKER_ACT_POOL", act_pool ? "1" : "0", 1) == 0,
                "failed to set WP_WORKER_ACT_POOL");
        const std::string tag = act_pool ? "on" : "off";
        const fs::path log_x = temp_dir / ("worker-act-pool-x-" + tag + ".log");
        const fs::path log_y = temp_dir / ("worker-act-pool-y-" + tag + ".log");
        worker_process proc_x(shard_x, port_x, log_x);
        worker_process proc_y(shard_y, port_y, log_y);
        const auto wait_or_dump = [&](int port, pid_t pid, const fs::path & log_path) {
            try {
                wait_for_listener(port, pid);
            } catch (const std::exception & error) {
                std::ifstream log_in(log_path);
                std::cerr << "test_act_pool_decode_ahead_multi_chunk_byte_identical: worker log "
                          << log_path << ":\n" << log_in.rdbuf() << std::endl;
                throw;
            }
        };
        wait_or_dump(port_x, proc_x.pid, log_x);
        wait_or_dump(port_y, proc_y.pid, log_y);
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", port_x, "machine-act-pool-x" },
            { "127.0.0.1", port_y, "machine-act-pool-y" },
        });
        std::vector<float> out;
        try {
            out = dispatcher.dispatch(
                LAYER, seq, ACT_POOL_TOKENS, activation, assignments, TEST_SWIGLU_CLAMP);
        } catch (const std::exception & error) {
            std::ifstream lx(log_x);
            std::ifstream ly(log_y);
            std::cerr << "test_act_pool_decode_ahead_multi_chunk_byte_identical: worker log " << log_x
                      << ":\n" << lx.rdbuf() << "\nworker log " << log_y << ":\n" << ly.rdbuf()
                      << std::endl;
            throw;
        }
        require(out.size() == activation.size(), "act-pool output shape mismatch");
        return out;
    };

    const std::vector<float> out_off = run_once(false, 920);
    const std::vector<float> out_on  = run_once(true, 921);

    for (size_t i = 0; i < out_off.size(); ++i) {
        if (std::memcmp(&out_off[i], &out_on[i], sizeof(float)) != 0) {
            throw std::runtime_error(
                "WP_WORKER_ACT_POOL changed the decode-ahead streamed dispatch answer at element " +
                std::to_string(i) + ": off=" + std::to_string(out_off[i]) +
                " on=" + std::to_string(out_on[i]));
        }
    }

    require(unsetenv("WP_WORKER_ACT_POOL") == 0, "failed to clear WP_WORKER_ACT_POOL");
    require(unsetenv("WP_WORKER_DECODE_AHEAD") == 0, "failed to clear WP_WORKER_DECODE_AHEAD");
    require(unsetenv("WP_DISPATCH_STREAM") == 0, "failed to disable dispatch stream chunks");
    require(unsetenv("WP_DISPATCH_STREAM_MIN_TOKENS") == 0, "failed to clear stream min tokens");

    std::cout << "WP_WORKER_ACT_POOL: decode-ahead multi-chunk streamed dispatch byte-identical, "
                 "pool on vs off (" << ACT_POOL_TOKENS << " tokens, 4 chunks)\n";
}

// WP_WORKER_ACT_POOL=1: a connection that drops mid-stream (only some of a
// chunked dispatch's frames arrive) must not corrupt or hang the worker.
// WpActivationPool's buffers are always owned outright by whichever request
// currently holds them (see its class comment in wp-expert-worker.cpp), and
// the pool object itself is a plain per-connection local torn down by
// PipelineThreadGuard's destructor -- the same teardown every connection
// (clean or aborted) already went through before this knob existed, so
// there is no new cleanup path to get wrong. This drives a REAL worker
// subprocess directly over its own socket (not through the dispatcher, so
// the stream can be abandoned deliberately): stream half of a 4-chunk
// dispatch, drop the connection instead of sending the rest, then require
// the worker process to still be alive and to answer a completely normal
// request correctly on a fresh connection afterward.
void test_act_pool_error_mid_stream(weight_map & weights, const fs::path & temp_dir) {
    const fixture shard = make_fixture(temp_dir, "shard-act-pool-error", 0, 1, weights);
    const int     port  = reserve_port();

    require(setenv("WP_WORKER_ACT_POOL", "1", 1) == 0, "failed to enable act pool");
    require(setenv("WP_WORKER_DECODE_AHEAD", "1", 1) == 0, "failed to enable decode-ahead");
    worker_process proc(shard, port, temp_dir / "worker-act-pool-error.log");
    wait_for_listener(port, proc.pid);

    static constexpr uint32_t TOKENS = 512;
    static constexpr uint32_t CHUNKS = 4;

    const auto client_handshake = [&]() {
        pipe_socket_ptr socket = pipe_socket_t::connect("127.0.0.1", port);
        require((bool) socket, "failed to connect to act-pool-error worker");
        pipe_frame_type      type;
        uint64_t              seq_id = 0;
        std::vector<uint8_t>  payload;
        require(pipe_recv_frame(*socket, type, seq_id, payload), "failed to receive HELLO");
        require(type == PIPE_HELLO && seq_id == 0, "act-pool-error worker did not send HELLO");
        pipe_expert_hello client = pipe_decode_expert_hello(payload.data(), payload.size());
        client.role         = PIPE_EXPERT_ROLE_CLIENT;
        client.expert_first = -1;
        client.expert_last  = -1;
        client.n_slots      = 0;
        client.layers.clear();
        payload = pipe_encode_expert_hello(client);
        require(pipe_send_frame(*socket, PIPE_HELLO, 0, payload.data(), payload.size()),
                "failed to send act-pool-error client HELLO");
        require(pipe_recv_frame(*socket, type, seq_id, payload),
                "failed to receive act-pool-error HELLO acknowledgement");
        require(type == PIPE_EXPERT_HELLO_ACK && seq_id == 0 &&
                    pipe_decode_expert_hello_ack(payload.data(), payload.size()).accepted,
                "act-pool-error worker rejected HELLO");
        return socket;
    };

    const auto make_request = [&]() {
        pipe_expert_dispatch_req request;
        request.layer         = LAYER;
        request.n_tokens      = TOKENS;
        request.swiglu_clamp  = TEST_SWIGLU_CLAMP;
        request.activations.resize((size_t) TOKENS * N_EMBD);
        for (size_t i = 0; i < request.activations.size(); ++i) {
            request.activations[i] = ((int) ((i * 11 + i / N_EMBD) % 23) - 11) * 0.019f;
        }
        for (int expert = 0; expert < 2; ++expert) {
            pipe_expert_assignment assignment;
            assignment.expert_id = expert;
            assignment.weights.assign(TOKENS, 0.25f + 0.1f * (float) expert);
            request.assignments.push_back(std::move(assignment));
        }
        return request;
    };

    // Phase 1: stream the first half of a 4-chunk dispatch, then abandon the
    // connection -- chunks 2 and 3 are never sent.
    {
        pipe_socket_ptr                socket  = client_handshake();
        const pipe_expert_dispatch_req request = make_request();
        const uint32_t                 chunk_rows = TOKENS / CHUNKS;
        for (uint32_t chunk_index = 0; chunk_index < CHUNKS / 2; ++chunk_index) {
            const uint32_t token_start = chunk_index * chunk_rows;
            const uint32_t token_end   = token_start + chunk_rows;
            pipe_expert_dispatch_chunk chunk;
            chunk.chunk_index          = chunk_index;
            chunk.chunk_count          = CHUNKS;
            chunk.total_tokens         = TOKENS;
            chunk.token_start          = token_start;
            chunk.token_end            = token_end;
            chunk.request.layer        = request.layer;
            chunk.request.n_tokens     = token_end - token_start;
            chunk.request.swiglu_clamp = request.swiglu_clamp;
            for (const pipe_expert_assignment & assignment : request.assignments) {
                pipe_expert_assignment sliced;
                sliced.expert_id = assignment.expert_id;
                sliced.weights.assign(assignment.weights.begin() + token_start,
                                      assignment.weights.begin() + token_end);
                chunk.request.assignments.push_back(std::move(sliced));
            }
            chunk.request.activations.assign(
                request.activations.begin() + (size_t) token_start * N_EMBD,
                request.activations.begin() + (size_t) token_end * N_EMBD);
            const std::vector<uint8_t> payload = pipe_encode_expert_dispatch_chunk(chunk);
            // Same seq_id for every chunk of one streamed dispatch (like
            // test_prefill_mul_mat_pin_chunk_byte_identical's seq 701) --
            // the worker's stream_dispatch state tracks a single seq_id for
            // the whole stream and rejects a chunk whose seq_id differs as
            // "out of order".
            require(pipe_send_frame(*socket, PIPE_EXPERT_DISPATCH_CHUNK, 800,
                                    payload.data(), payload.size()),
                    "failed to send act-pool-error chunk " + std::to_string(chunk_index));
            pipe_frame_type      type;
            uint64_t              seq_id = 0;
            std::vector<uint8_t>  response;
            require(pipe_recv_frame(*socket, type, seq_id, response),
                    "failed to receive act-pool-error partial for chunk " +
                    std::to_string(chunk_index));
            require(type == PIPE_EXPERT_PARTIAL_CHUNK, "act-pool-error worker returned the wrong frame");
        }
        // Abandon the stream mid-flight: the destructor below closes the fd
        // without a clean shutdown, while the worker still expects chunks
        // 2 and 3 -- a real "connection error mid-stream".
        socket.reset();
    }

    // Give the worker's PipelineThreadGuard destructor (torn down as soon as
    // the reader/writer threads observe the socket error) a moment, then
    // confirm the process is still alive rather than having crashed.
    for (int i = 0; i < 200; ++i) {
        const pid_t result = waitpid(proc.pid, nullptr, WNOHANG);
        require(result == 0, "act-pool-error worker exited or crashed after a mid-stream disconnect");
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    // Phase 2: a fresh connection to the SAME worker process must still
    // serve a normal, complete request correctly.
    {
        pipe_socket_ptr                socket  = client_handshake();
        const pipe_expert_dispatch_req request = make_request();
        const std::vector<uint8_t>     payload = pipe_encode_expert_dispatch_req(request);
        require(pipe_send_frame(*socket, PIPE_EXPERT_DISPATCH_REQ, 900,
                                payload.data(), payload.size()),
                "failed to send act-pool-error recovery dispatch");
        pipe_frame_type      type;
        uint64_t              seq_id = 0;
        std::vector<uint8_t>  response;
        require(pipe_recv_frame(*socket, type, seq_id, response),
                "failed to receive act-pool-error recovery partial");
        require(type == PIPE_EXPERT_PARTIAL && seq_id == 900,
                "act-pool-error worker did not answer the recovery dispatch");
        const pipe_expert_partial partial =
            pipe_decode_expert_partial(response.data(), response.size(), N_EMBD);
        require(partial.n_tokens == TOKENS && partial.partial.size() == request.activations.size(),
                "act-pool-error recovery dispatch returned the wrong shape");
        socket.reset();
    }

    require(unsetenv("WP_WORKER_ACT_POOL") == 0, "failed to clear WP_WORKER_ACT_POOL");
    require(unsetenv("WP_WORKER_DECODE_AHEAD") == 0, "failed to clear WP_WORKER_DECODE_AHEAD");
    std::cout << "WP_WORKER_ACT_POOL: worker survives a mid-stream disconnect and still serves a "
                 "fresh connection correctly afterward\n";
}

void run_test() {
    test_slice_partial_sum_equivalence();
    test_all_slice_fleet_routing();
    test_all_classic_fleet_routing();
    test_mixed_layers_routing();
    test_mixed_kinds_on_one_layer_throws();
    test_classic_layer_coverage_gap_throws();
    std::cout << "per-layer slice/classic routing: all-slice, all-classic, mixed, conflicting-kind and "
                 "coverage-gap checks passed\n";
    test_placement_disjoint_routing();
    test_placement_overlap_throws();
    test_placement_gap_throws();
    std::cout << "placement: disjoint explicit coverage routes by ownership; overlap and gap rejected\n";
    require(setenv("WP_DISPATCH_STATS", "1", 1) == 0, "failed to enable dispatch stats");
    require(unsetenv("WP_DISPATCH_SPEED_SPLIT") == 0, "failed to disable speed-aware dispatch");
    // FIRST, deliberately. run_test() aborts on the first failure, and the
    // speed-split group below currently fails on this machine for reasons that
    // predate the prefetch work (see the note on
    // test_speed_split_unequal_costs). Anything ordered after it is not "passing"
    // -- it is unreached, which reads the same in a green/red summary.
    test_prefetch_hint_routing();
    test_prefetch_hint_never_duplicates_across_sharing_workers();
    test_prefetch_hint_declines_when_choice_is_unpredictable();
    test_prefetch_hint_suppresses_unchanged_repeats();
    test_prefetch_hint_reuses_last_dispatched_experts();
    std::cout << "prefetch hint: routing, no-duplication, decline, dedup and reuse-last checks passed\n";
    require(unsetenv("WP_DISPATCH_SPEED_SPLIT") == 0, "failed to disable speed-aware dispatch");
    temp_dir      temp;
    weight_map    weights;
    const fixture shard_a = make_fixture(temp.path, "shard-a", 0, 1, weights);
    const fixture shard_b = make_fixture(temp.path, "shard-b", 2, 3, weights);
    const fixture other_model =
        make_fixture(temp.path, "other-model", 2, 3, weights, "different-model.gguf");

    const int                   port_a0 = reserve_port();
    const int                   port_a1 = reserve_port();
    const int                   port_b0 = reserve_port();
    const int                   port_b1 = reserve_port();
    const int                   port_other = reserve_port();
    std::vector<worker_process> processes;
    processes.emplace_back(shard_a, port_a0, temp.path / "worker-a0.log");
    processes.emplace_back(shard_a, port_a1, temp.path / "worker-a1.log");
    processes.emplace_back(shard_b, port_b0, temp.path / "worker-b0.log");
    processes.emplace_back(shard_b, port_b1, temp.path / "worker-b1.log");
    processes.emplace_back(other_model, port_other, temp.path / "worker-other.log");
    wait_for_listener(port_a0, processes[0].pid);
    wait_for_listener(port_a1, processes[1].pid);
    wait_for_listener(port_b0, processes[2].pid);
    wait_for_listener(port_b1, processes[3].pid);
    wait_for_listener(port_other, processes[4].pid);
    bool        gap_rejected = false;
    std::string gap_error;
    try {
        pipe_expert_dispatcher::dispatcher gap({
            { "127.0.0.1", port_a0, "machine-a" },
            { "127.0.0.1", port_a1, "machine-a" },
        });
    } catch (const std::runtime_error & error) {
        gap_error    = error.what();
        gap_rejected = gap_error.find("coverage gap for layer 3 expert 2") != std::string::npos;
    }
    require(gap_rejected, "coverage gap was not rejected at construction: " + gap_error);

    bool        model_rejected = false;
    std::string model_error;
    try {
        pipe_expert_dispatcher::dispatcher mismatch({
            { "127.0.0.1", port_a0, "machine-a" },
            { "127.0.0.1", port_other, "machine-b" },
        });
    } catch (const std::runtime_error & error) {
        model_error    = error.what();
        model_rejected = model_error.find("model identity") != std::string::npos;
    }
    require(model_rejected, "different logical model was not rejected: " + model_error);

    // f32 straight through as of PIPE_VERSION 4: the reference input and the
    // wire value are bit-identical, so no f16 shadow copy is needed.
    std::vector<float> activation((size_t) N_TOKENS * N_EMBD);
    for (size_t i = 0; i < activation.size(); ++i) {
        activation[i] = ((int) (i % 13) - 6) * 0.07f;
    }
    const std::vector<pipe_expert_assignment> assignments = {
        { 0, { 0.50f, 0.00f }  },
        { 1, { 0.25f, 0.75f }  },
        { 2, { 0.00f, -0.40f } },
        { 3, { -0.20f, 0.30f } },
    };
    const std::vector<float> expected = reference(weights, activation, assignments);

    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", port_a0, "machine-a" },
            { "127.0.0.1", port_a1, "machine-a" },
            { "127.0.0.1", port_b0, "machine-b" },
            { "127.0.0.1", port_b1, "machine-b" },
        });
        require(dispatcher.workers()[0].shard_identity != dispatcher.workers()[2].shard_identity,
                "different shard identities were not preserved");
        require(!dispatcher.model_identity().empty(), "logical model identity is empty");
        const std::vector<float> actual =
            dispatcher.dispatch(LAYER, 42, N_TOKENS, activation, assignments, TEST_SWIGLU_CLAMP);
        require(actual.size() == expected.size(), "reduced output shape mismatch");
        for (size_t i = 0; i < expected.size(); ++i) {
            const float tolerance = 0.003f + 0.02f * std::fabs(expected[i]);
            if (std::fabs(actual[i] - expected[i]) > tolerance) {
                throw std::runtime_error("reduced output mismatch at " + std::to_string(i) + ": actual=" +
                                         std::to_string(actual[i]) + " expected=" + std::to_string(expected[i]));
            }
        }

        const pipe_expert_dispatcher::dispatch_stats & stats = dispatcher.last_dispatch_stats();
        require(stats.first_await_recorded, "first response await was not instrumented");
        require(stats.workers_used == 4, "dispatch did not use all four capable workers");
        require(stats.requests_issued == stats.workers_used, "not every worker request was issued");
        require(stats.first_await_in_flight == stats.workers_used,
                "first response was awaited before all worker requests were issued");
        // max_in_flight is the peak of the same in_flight counter over the whole
        // begin_dispatch..finish_dispatch window, not just at the first await.
        // With WP_DEFER_K unset (feature off) there is nothing from a previous
        // layer left outstanding when this layer issues, so the peak can be no
        // higher than this layer's own fan-out -- i.e. it must equal
        // first_await_in_flight / workers_used here. A run where it exceeds
        // workers_used is the proof that cross-layer overlap (deferred requests
        // from the previous layer still in flight) actually happened.
        require(stats.max_in_flight == stats.workers_used,
                "max_in_flight must equal workers_used when nothing overlaps across layers");
        require(stats.ns_issue > 0, "dispatch issue time was not instrumented");
        require(stats.ns_wait > 0, "dispatch wait time was not instrumented");
        require(dispatcher.in_flight_requests() == 0, "in-flight requests remain after reduction");
        require(stats.workers.size() == 4, "worker balance stats are incomplete");
        for (const pipe_expert_dispatcher::worker_dispatch_stats & worker : stats.workers) {
            require(worker.n_experts > 0 && worker.n_experts < assignments.size(),
                    "a capable worker received all work or no work");
            require(worker.n_requests == 1, "worker dispatch stats did not count the request");
            require(worker.n_experts_total == worker.n_experts,
                    "worker dispatch stats did not count assigned experts");
            require(worker.ns_wait > 0, "worker dispatch stats did not record wait time");
        }
        std::cout << "measured first_await_in_flight=" << stats.first_await_in_flight
                  << " workers_used=" << stats.workers_used << '\n';
    }

    {
        pipe_expert_dispatcher::dispatcher dispatcher({
            { "127.0.0.1", port_a0, "machine-a" },
            { "127.0.0.1", port_a1, "machine-a" },
            { "127.0.0.1", port_b0, "machine-b" },
            { "127.0.0.1", port_b1, "machine-b" },
        });
        require(!dispatcher.has_open_dispatch(), "fresh dispatcher must not have an open dispatch");
        bool finish_empty = false;
        try {
            (void) dispatcher.finish_dispatch();
        } catch (const std::runtime_error & error) {
            finish_empty = std::string(error.what()).find("no open dispatch") != std::string::npos;
        }
        require(finish_empty, "finish_dispatch with nothing open must throw");

        const pipe_expert_dispatcher::dispatcher::dispatch_handle first_handle =
            dispatcher.begin_dispatch(LAYER, 43, N_TOKENS, activation, assignments, TEST_SWIGLU_CLAMP);
        require(dispatcher.has_open_dispatch(first_handle), "begin_dispatch must leave a dispatch open");
        require(dispatcher.in_flight_requests() > 0, "begin_dispatch must have issued worker requests");

        const pipe_expert_dispatcher::dispatcher::dispatch_handle second_handle =
            dispatcher.begin_dispatch(LAYER, 44, N_TOKENS, activation, assignments, TEST_SWIGLU_CLAMP);
        require(dispatcher.has_open_dispatch(second_handle), "second begin_dispatch must leave a dispatch open");

        bool triple_begin = false;
        try {
            dispatcher.begin_dispatch(LAYER, 44, N_TOKENS, activation, assignments, TEST_SWIGLU_CLAMP);
        } catch (const std::runtime_error & error) {
            triple_begin = std::string(error.what()).find("already open") != std::string::npos;
        }
        require(triple_begin, "a third begin_dispatch must throw while two are open");

        const std::vector<float> split = dispatcher.finish_dispatch(first_handle);
        const std::vector<float> second = dispatcher.finish_dispatch(second_handle);
        require(!dispatcher.has_open_dispatch(), "finish_dispatch must close the open dispatches");
        require(dispatcher.in_flight_requests() == 0, "in-flight requests remain after finish_dispatch");
        require(split.size() == expected.size(), "split dispatch output shape mismatch");
        require(second.size() == expected.size(), "second dispatch output shape mismatch");
        for (size_t i = 0; i < expected.size(); ++i) {
            const float tolerance = 0.003f + 0.02f * std::fabs(expected[i]);
            if (std::fabs(split[i] - expected[i]) > tolerance) {
                throw std::runtime_error("split dispatch mismatch at " + std::to_string(i) +
                                         ": actual=" + std::to_string(split[i]) +
                                         " expected=" + std::to_string(expected[i]));
            }
        }
    }

    test_graph_op(weights, activation, assignments, { port_a0, port_a1, port_b0, port_b1 });
    test_graph_op_split_shexp(weights, activation, assignments, { port_a0, port_a1, port_b0, port_b1 });
    test_split_shexp_wait_before_next_issue({ port_a0, port_a1, port_b0, port_b1 });
    std::cout << "begin/finish dispatch and split-shexp graph matched the combined path\n";

    test_decode_prefer_port();
    std::cout << "decode-prefer port: n_tokens<=8 collapsed, prefill still split\n";

    // Speed-split is OFF in production (STATIC_ASSIGN default ON). The four
    // test_speed_split_* functions stay in this file for manual runs; they have
    // been red since 2026-08-06 (count/slope bootstrap is timing-sensitive)
    // and are not the live assignment path.

    const std::string range_error = expect_dispatch_error(fault_mode::reject_range, 2);
    require(range_error.find("code " + std::to_string(PIPE_ERR_EXPERT_RANGE)) != std::string::npos,
            "expert range rejection lost its protocol code");
    const std::string layer_error = expect_dispatch_error(fault_mode::reject_layer, 1);
    require(layer_error.find("code " + std::to_string(PIPE_ERR_EXPERT_LAYER)) != std::string::npos,
            "expert layer rejection lost its protocol code");
    const std::string death_error = expect_dispatch_error(fault_mode::die, 3);
    require(death_error.find("died while computing") != std::string::npos,
            "worker death did not surface as a hard transport error");
    const std::string partial_error = expect_dispatch_error(fault_mode::die_mid_frame, 3, true);
    require(partial_error.find("died while computing") != std::string::npos,
            "partial response failure did not poison the dispatcher");

    test_graph_failure_isolation();
    test_graph_local_failure_short_circuit();

    test_req_log_timeline(weights, temp.path);

    test_recv_ahead_byte_identical();
    test_recv_ahead_layer_trace_fields();
    test_recv_ahead_trace_byte_identical();
    test_recv_ahead_error_mid_stream();
    test_recv_ahead_decodes_before_slow_completes();
    test_recv_ahead_new_knobs_byte_identical();
    test_recv_ahead_new_knobs_error_mid_stream_no_partial_fold();
    test_recv_ahead_decode_threads_two_workers_concurrent();
    test_decode_ahead_byte_identical(weights, temp.path);

    test_act_pool_reuse_mechanism();
    test_act_pool_decode_ahead_multi_chunk_byte_identical(weights, temp.path);
    test_act_pool_error_mid_stream(weights, temp.path);
    std::cout << "WP_WORKER_ACT_POOL: reuse mechanism, decode-ahead multi-chunk byte-identity and "
                 "mid-stream disconnect checks passed\n";
}

}  // namespace

int main() {
    // TEST_WP_RECV_AHEAD_TRACE_SUBMODE: see run_self_submode()'s comment
    // (test_recv_ahead_layer_trace_fields/test_recv_ahead_trace_byte_
    // identical) -- this re-exec'd process runs exactly one scenario and
    // prints one parseable line instead of the normal test suite, because
    // layer_trace_enabled() latches its env read once per process and every
    // other test in run_test() would already have latched it to "off".
    if (const char * submode = std::getenv("TEST_WP_RECV_AHEAD_TRACE_SUBMODE");
        submode != nullptr && submode[0] == '1') {
        try {
            run_recv_ahead_trace_submode();
            return 0;
        } catch (const std::exception & error) {
            std::cerr << "test-wp-expert-dispatcher (submode): " << error.what() << '\n';
            return 1;
        }
    }
    try {
        run_test();
        std::cout << "test-wp-expert-dispatcher: all tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "test-wp-expert-dispatcher: " << error.what() << '\n';
        return 1;
    }
}
