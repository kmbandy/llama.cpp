#include "wp-expert-descriptor.h"

#include "ggml.h"
#include "ggml-ml8.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

static constexpr const char * MANIFEST_FORMAT =
    "llama.cpp.weight-pager.expert-shard-manifest";
static constexpr const char * INDEX_FORMAT =
    "llama.cpp.weight-pager.expert-shard-index";
static constexpr const char * DESCRIPTOR_FORMAT =
    "llama.cpp.weight-pager.expert-descriptor";

struct gguf_deleter {
    void operator()(gguf_context * ctx) const {
        gguf_free(ctx);
    }
};

struct ggml_deleter {
    void operator()(ggml_context * ctx) const {
        ggml_free(ctx);
    }
};

using gguf_ptr = std::unique_ptr<gguf_context, gguf_deleter>;
using ggml_ptr = std::unique_ptr<ggml_context, ggml_deleter>;

// Options is defined in wp-expert-descriptor.h (shared with the test target).

// ml8 rotation for a (layer, role): mirrors the top-level "ml8_rotation"
// index entry (see tools/wp-repack/wp-repack.cpp's ml8_rotation_json_for_layer).
// kind 1 = kronecker_orth_sylvester (carries h_a, size a*a floats),
// kind 2 = block_hadamard (no h_a).
struct RotationDesc {
    int                kind = 0;
    int64_t            a = 0;
    int64_t            b = 0;
    int64_t            k = 0;
    std::vector<float> h_a;
};

struct RoleDesc {
    std::string    role;
    std::string    source_tensor_name;
    enum ggml_type type = GGML_TYPE_COUNT;
    int64_t        ne0 = 0;
    int64_t        ne1 = 0;
    uint64_t       bytes = 0;

    // lut_bytes_per_expert: the ML8_4 centroid LUT size appended after the
    // weight bytes in this role's shard-index member, in bytes; 0 when the
    // role carries no LUT (non-ML8_4, or ML8_4 with a global/no LUT). Set the
    // first time a group's member for this (layer, role) is seen and then
    // required to match on every subsequent expert -- back-compat manifests
    // (no "lut_bytes" member key) leave this 0, matching today's output.
    uint64_t lut_bytes_per_expert = 0;
    bool     lut_bytes_seen = false;

    // Optional per-(layer, role) rotation, from the shard index's top-level
    // "ml8_rotation" key. has_rotation stays false (today's output, exactly)
    // when the index carries no such key for this layer/role.
    bool          has_rotation = false;
    RotationDesc  rotation;
};

using LayerRoles = std::map<std::string, RoleDesc>;

json read_json(const fs::path & path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open " + path.string());
    }
    json value;
    try {
        input >> value;
    } catch (const json::exception & error) {
        throw std::runtime_error("failed to parse " + path.string() + ": " + error.what());
    }
    return value;
}

template <typename T>
T get_value(const json & value, const char * key, const fs::path & path) {
    try {
        return value.at(key).get<T>();
    } catch (const json::exception & error) {
        throw std::runtime_error(path.string() + ": invalid " + key + ": " + error.what());
    }
}

const json & get_array(const json & value, const char * key, const fs::path & path) {
    try {
        const json & result = value.at(key);
        if (!result.is_array()) {
            throw std::runtime_error(path.string() + ": " + key + " is not an array");
        }
        return result;
    } catch (const json::exception & error) {
        throw std::runtime_error(path.string() + ": invalid " + key + ": " + error.what());
    }
}

void check_format(const json & value, const char * expected, const fs::path & path) {
    if (get_value<std::string>(value, "format", path) != expected ||
        get_value<int>(value, "version", path) != 1) {
        throw std::runtime_error(path.string() + ": unsupported format or version");
    }
}

std::string required_string(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) {
        throw std::runtime_error("GGUF is missing string metadata " + key);
    }
    return gguf_get_val_str(ctx, id);
}

uint64_t required_uint(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        throw std::runtime_error("GGUF is missing integer metadata " + key);
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8(ctx, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_UINT64: return gguf_get_val_u64(ctx, id);
        case GGUF_TYPE_INT8: {
            const int64_t v = gguf_get_val_i8(ctx, id);
            if (v >= 0) return (uint64_t) v;
        } break;
        case GGUF_TYPE_INT16: {
            const int64_t v = gguf_get_val_i16(ctx, id);
            if (v >= 0) return (uint64_t) v;
        } break;
        case GGUF_TYPE_INT32: {
            const int64_t v = gguf_get_val_i32(ctx, id);
            if (v >= 0) return (uint64_t) v;
        } break;
        case GGUF_TYPE_INT64: {
            const int64_t v = gguf_get_val_i64(ctx, id);
            if (v >= 0) return (uint64_t) v;
        } break;
        default:
            break;
    }
    throw std::runtime_error("GGUF metadata " + key + " is not a non-negative integer");
}

std::pair<gguf_ptr, ggml_ptr> load_gguf(const fs::path & path) {
    ggml_context * raw_tensors = nullptr;
    const gguf_init_params params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &raw_tensors,
    };
    gguf_ptr gguf(gguf_init_from_file(path.string().c_str(), params));
    ggml_ptr tensors(raw_tensors);
    if (!gguf || !tensors) {
        throw std::runtime_error("failed to read GGUF metadata: " + path.string());
    }
    return { std::move(gguf), std::move(tensors) };
}

bool parse_expert_tensor_name(
        const std::string & name, int & layer, std::string & role) {
    static const std::string prefix = "blk.";
    if (name.compare(0, prefix.size(), prefix) != 0) {
        return false;
    }
    const size_t dot = name.find('.', prefix.size());
    if (dot == std::string::npos || dot == prefix.size()) {
        return false;
    }
    const std::string layer_text = name.substr(prefix.size(), dot - prefix.size());
    if (!std::all_of(layer_text.begin(), layer_text.end(),
                     [](unsigned char c) { return std::isdigit(c) != 0; })) {
        return false;
    }
    const long parsed = std::strtol(layer_text.c_str(), nullptr, 10);
    if (parsed < 0 || parsed > std::numeric_limits<int>::max()) {
        return false;
    }

    const std::string suffix = name.substr(dot + 1);
    if (suffix == "ffn_gate_exps.weight") {
        role = "gate";
    } else if (suffix == "ffn_up_exps.weight") {
        role = "up";
    } else if (suffix == "ffn_down_exps.weight") {
        role = "down";
    } else {
        return false;
    }
    layer = (int) parsed;
    return true;
}

std::string role_from_mask(uint64_t mask) {
    switch (mask) {
        case 1: return "up";
        case 2: return "gate";
        case 4: return "down";
        default: throw std::runtime_error("sidecar member has unknown expert role mask " + std::to_string(mask));
    }
}

json role_to_json(const RoleDesc & role) {
    json out = {
        { "ggml_type",         (int) role.type       },
        { "ggml_type_name",    ggml_type_name(role.type) },
        { "shape",             { role.ne0, role.ne1 } },
        { "bytes_per_expert",  role.bytes           },
        { "source_tensor_name", role.source_tensor_name },
        { "lut_bytes_per_expert", role.lut_bytes_per_expert },
    };
    if (role.has_rotation) {
        json rotation = {
            { "kind", role.rotation.kind },
            { "a",    role.rotation.a    },
            { "b",    role.rotation.b    },
            { "k",    role.rotation.k    },
        };
        if (role.rotation.kind == GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER) {
            rotation["h_a"] = role.rotation.h_a;
        }
        out["rotation"] = std::move(rotation);
    }
    return out;
}

void validate_role_shape(
        const RoleDesc & role, int64_t n_embd, int64_t n_ff_exp) {
    const int64_t want0 = role.role == "down" ? n_ff_exp : n_embd;
    const int64_t want1 = role.role == "down" ? n_embd : n_ff_exp;
    if (role.ne0 != want0 || role.ne1 != want1) {
        throw std::runtime_error(
            role.source_tensor_name + ": per-expert shape [" +
            std::to_string(role.ne0) + ", " + std::to_string(role.ne1) +
            "] does not match expected [" + std::to_string(want0) + ", " +
            std::to_string(want1) + "]");
    }
}

void print_usage(const char * argv0) {
    std::cout
        << "usage: " << argv0
        << " --model FIRST.gguf --shard-manifest MANIFEST [--expert-model EXPERTS.gguf] [--output DESCRIPTOR]\n\n"
        << "The output defaults to MANIFEST.expert-descriptor.json in the manifest directory.\n"
        << "--expert-model supplies the routed-expert tensors (expert-index-range manifests only)\n"
        << "when the manifest's model_files is a spine with no expert tensors.\n";
}

Options parse_cli(int argc, char ** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto take = [&](fs::path & dst) {
            if (++i >= argc) {
                throw std::invalid_argument(arg + " requires a path");
            }
            dst = argv[i];
        };
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--model" || arg == "-m") {
            take(options.model);
        } else if (arg == "--shard-manifest") {
            take(options.manifest);
        } else if (arg == "--output") {
            take(options.output);
        } else if (arg == "--expert-model") {
            take(options.expert_model);
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }
    if (options.model.empty() || options.manifest.empty()) {
        throw std::invalid_argument("--model and --shard-manifest are required");
    }
    options.model    = fs::canonical(options.model);
    options.manifest = fs::canonical(options.manifest);
    if (!options.expert_model.empty()) {
        options.expert_model = fs::canonical(options.expert_model);
    }
    if (options.output.empty()) {
        options.output = options.manifest.parent_path() /
            (options.manifest.stem().string() + ".expert-descriptor.json");
    } else {
        options.output = fs::absolute(options.output).lexically_normal();
    }
    if (fs::exists(options.output)) {
        throw std::runtime_error("refusing to overwrite existing output: " + options.output.string());
    }
    return options;
}

} // namespace

// External linkage: declared in wp-expert-descriptor.h so the test target can
// link this translation unit (built with WP_EXPERT_DESCRIPTOR_NO_MAIN).
int run(const Options & options) {
    const json manifest = read_json(options.manifest);
    check_format(manifest, MANIFEST_FORMAT, options.manifest);
    const std::string sharding_mode = get_value<std::string>(manifest, "sharding_mode", options.manifest);
    const bool sliced = sharding_mode == "expert-slice";
    // layer-ranges (DeepSeek-V4.1 layer-band EP): every retained expert of a
    // band of layers, one shard per layer, stitched from per-layer repacks.
    // The source GGUF is the SPINE (no routed experts in-file), so the role
    // geometry comes from the manifest's expert type + hparams, and per-layer
    // expert counts come from each shard's group_count (V4.1's MTP blocks
    // route over 128 experts against a 384-expert main stack).
    const bool layered = sharding_mode == "layer-ranges" ||
        (sharding_mode == "expert-slice" && manifest.contains("expert_ggml_type"));
    if (!sliced && !layered && sharding_mode != "expert-index-range") {
        throw std::runtime_error("descriptor requires an expert-index-range, expert-slice or layer-ranges shard manifest");
    }
    if (layered && !options.expert_model.empty()) {
        throw std::runtime_error("--expert-model is only valid for expert-index-range or expert-slice manifests");
    }
    const json & retained = manifest.at("retained_expert_range");
    const int expert_first = get_value<int>(retained, "first", options.manifest);
    const int expert_last  = get_value<int>(retained, "last", options.manifest);
    if (expert_first < 0 || expert_last < expert_first) {
        throw std::runtime_error("manifest has an invalid retained expert range");
    }

    const json & model_files_json = get_array(manifest, "model_files", options.manifest);
    if (model_files_json.empty()) {
        throw std::runtime_error("manifest has no model files");
    }
    std::vector<fs::path> model_files;
    for (const json & item : model_files_json) {
        model_files.push_back(fs::canonical(item.get<std::string>()));
    }
    if (model_files.front() != options.model) {
        throw std::runtime_error("--model is not the manifest's first model file");
    }

    auto first_loaded = load_gguf(model_files.front());
    const std::string architecture = required_string(first_loaded.first.get(), "general.architecture");
    const std::string model_name   = required_string(first_loaded.first.get(), "general.name");
    const uint64_t n_layer = required_uint(first_loaded.first.get(), architecture + ".block_count");
    const uint64_t n_embd = required_uint(first_loaded.first.get(), architecture + ".embedding_length");
    const uint64_t n_ff_exp =
        required_uint(first_loaded.first.get(), architecture + ".expert_feed_forward_length");
    const uint64_t n_expert = required_uint(first_loaded.first.get(), architecture + ".expert_count");
    const uint64_t n_expert_used =
        required_uint(first_loaded.first.get(), architecture + ".expert_used_count");
    if (n_layer > INT32_MAX || n_embd > INT32_MAX || n_ff_exp > INT32_MAX ||
        n_expert > INT32_MAX || n_expert_used > INT32_MAX) {
        throw std::runtime_error("model hparams exceed descriptor integer range");
    }
    if (expert_last >= (int) n_expert) {
        throw std::runtime_error("manifest retained range exceeds model expert count");
    }
    int64_t slice_first = 0;
    int64_t slice_last  = (int64_t) n_ff_exp;
    int64_t slice_width = (int64_t) n_ff_exp;
    if (sliced) {
        const json & slicing = manifest.at("expert_slicing");
        const int slice_index = get_value<int>(slicing, "selected_slice", options.manifest);
        const json & widths = get_array(slicing, "widths", options.manifest);
        if (get_value<int64_t>(slicing, "n_ff_exp", options.manifest) != (int64_t) n_ff_exp ||
            get_value<int64_t>(slicing, "n_embd", options.manifest) != (int64_t) n_embd ||
            slice_index < 0 || slice_index >= (int) widths.size()) {
            throw std::runtime_error("manifest has invalid expert slice geometry");
        }
        slice_width = widths.at(slice_index).get<int64_t>();
        for (int i = 0; i < slice_index; ++i) {
            slice_first += widths.at(i).get<int64_t>();
        }
        slice_last = slice_first + slice_width;
        if (slice_width <= 0 || slice_last > (int64_t) n_ff_exp) {
            throw std::runtime_error("manifest has an invalid selected expert slice");
        }
    }

    std::string activation;
    const int64_t activation_id =
        gguf_find_key(first_loaded.first.get(), (architecture + ".hidden_activation").c_str());
    if (activation_id >= 0) {
        activation = required_string(first_loaded.first.get(), architecture + ".hidden_activation");
    } else if (architecture == "glm-dsa" || architecture == "deepseek4" ||
               architecture == "deepseek41" || architecture == "qwen4exp" ||
               architecture == "qwen35moe") {
        // NOTE 2026-07-31: this was a one-entry allowlist ("glm-dsa"), so every
        // other SwiGLU model failed here with a message implying the MODEL was
        // deficient rather than this list. deepseek4 added on evidence, not
        // assumption: the GGUF carries deepseek4.swiglu_clamp_exp and
        // .swiglu_clamp_shexp, which only a SwiGLU FFN emits.
        // qwen4exp (Qwen3.8-Flash-Next) added 2026-08-26 on the same standard.
        // Its GGUF declares no activation KV at all -- the only qwen4exp.* FFN
        // keys are expert_count / expert_used_count /
        // expert_feed_forward_length / expert_shared_feed_forward_length -- so
        // the evidence is the graph instead: src/models/qwen4exp.cpp builds the
        // routed experts with build_moe_ffn(..., LLM_FFN_SILU, ...) and the
        // shared expert with build_ffn(..., LLM_FFN_SILU, LLM_FFN_PAR, il),
        // i.e. gated SiLU on both paths.
        // TODO: derive this from the presence of a swiglu_clamp key (or an
        // explicit activation KV) instead of naming architectures. Note that
        // qwen4exp would NOT be caught by a swiglu_clamp probe -- it emits no
        // such key -- so that derivation needs the arch's own FFN metadata,
        // not just a clamp sniff.
        activation = "silu";
    } else {
        throw std::runtime_error(
            "GGUF does not declare hidden_activation and architecture is not a known SwiGLU model");
    }
    if (activation != "silu") {
        throw std::runtime_error("expert worker only supports silu/SwiGLU, model declares " + activation);
    }

    std::map<int, LayerRoles> layers;
    std::set<std::string> tensor_names;
    enum ggml_type layered_type = GGML_TYPE_COUNT;
    if (layered) {
        const std::string type_name = get_value<std::string>(manifest, "expert_ggml_type", options.manifest);
        for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
            const char * name = ggml_type_name((enum ggml_type) t);
            if (name != nullptr && type_name == name) {
                layered_type = (enum ggml_type) t;
                break;
            }
        }
        if (layered_type == GGML_TYPE_COUNT) {
            throw std::runtime_error("manifest expert_ggml_type is not a ggml type: " + type_name);
        }
    }
    // Expert tensors come from --expert-model when given, else from every
    // model file. The identity check above is unaffected: model_files stays
    // the manifest's list, and that list is what the descriptor records.
    std::vector<fs::path> expert_files = model_files;
    if (!options.expert_model.empty()) {
        expert_files = { options.expert_model };
    }
    for (size_t file_index = 0; !layered && file_index < expert_files.size(); ++file_index) {
        const bool reuse_first = file_index == 0 && expert_files.front() == model_files.front();
        std::pair<gguf_ptr, ggml_ptr> loaded =
            reuse_first ? std::move(first_loaded) : load_gguf(expert_files[file_index]);
        if (!options.expert_model.empty()) {
            // The experts GGUF must describe the same model as the spine.
            const gguf_context * experts_gguf = loaded.first.get();
            if (required_string(experts_gguf, "general.architecture") != architecture ||
                required_uint(experts_gguf, architecture + ".embedding_length") != n_embd ||
                required_uint(experts_gguf, architecture + ".expert_feed_forward_length") != n_ff_exp ||
                required_uint(experts_gguf, architecture + ".expert_count") != n_expert) {
                throw std::runtime_error("--expert-model hparams disagree with the manifest's first model file");
            }
        }
        const int64_t n_tensors = gguf_get_n_tensors(loaded.first.get());
        for (int64_t tensor_index = 0; tensor_index < n_tensors; ++tensor_index) {
            const char * raw_name = gguf_get_tensor_name(loaded.first.get(), tensor_index);
            if (raw_name == nullptr) {
                throw std::runtime_error("GGUF tensor has no name");
            }
            int         layer = -1;
            std::string role_name;
            if (!parse_expert_tensor_name(raw_name, layer, role_name)) {
                continue;
            }
            if (!tensor_names.insert(raw_name).second) {
                throw std::runtime_error("duplicate expert tensor across GGUF shards: " + std::string(raw_name));
            }
            const ggml_tensor * tensor = ggml_get_tensor(loaded.second.get(), raw_name);
            if (tensor == nullptr) {
                throw std::runtime_error("missing GGML tensor metadata for " + std::string(raw_name));
            }
            if (tensor->ne[2] != (int64_t) n_expert || tensor->ne[3] != 1) {
                throw std::runtime_error(
                    std::string(raw_name) + ": expert dimension does not match model expert count");
            }
            RoleDesc role;
            role.role               = role_name;
            role.source_tensor_name = raw_name;
            role.type               = tensor->type;
            role.ne0                = tensor->ne[0];
            role.ne1                = tensor->ne[1];
            role.bytes              = ggml_row_size(role.type, role.ne0) * (uint64_t) role.ne1;
            if (ggml_nbytes(tensor) % n_expert != 0 ||
                ggml_nbytes(tensor) / n_expert != role.bytes) {
                throw std::runtime_error(
                    std::string(raw_name) + ": tensor bytes do not divide into uniform experts");
            }
            validate_role_shape(role, n_embd, n_ff_exp);
            if (!layers[layer].emplace(role_name, std::move(role)).second) {
                throw std::runtime_error("duplicate role for expert layer " + std::to_string(layer));
            }
        }
    }

    const json & shards = get_array(manifest, "shards", options.manifest);
    const uint64_t shard_count = get_value<uint64_t>(manifest, "shard_count", options.manifest);
    if (shards.size() != shard_count) {
        throw std::runtime_error("manifest shard count does not match shards array");
    }

    std::set<int> served_layers;
    std::map<int, int> layer_n_expert;
    std::set<int> seen_shard_indices;
    uint64_t checked_groups = 0;
    uint64_t checked_members = 0;
    uint64_t checked_bytes = 0;
    for (const json & shard : shards) {
        const fs::path index_path = options.manifest.parent_path() /
            get_value<std::string>(shard, "index_file", options.manifest);
        const json index = read_json(index_path);
        check_format(index, INDEX_FORMAT, index_path);
        const int shard_index = get_value<int>(index, "shard_index", index_path);
        const int layer_first = get_value<int>(index, "layer_first", index_path);
        const int layer_last  = get_value<int>(index, "layer_last", index_path);
        if (shard_index < 0 || (uint64_t) shard_index >= shard_count ||
            !seen_shard_indices.insert(shard_index).second ||
            get_value<uint64_t>(index, "shard_count", index_path) != shard_count ||
            get_value<int>(shard, "shard_index", options.manifest) != shard_index ||
            get_value<int>(shard, "layer_first", options.manifest) != layer_first ||
            get_value<int>(shard, "layer_last", options.manifest) != layer_last ||
            get_value<uint64_t>(shard, "group_count", options.manifest) !=
                get_value<uint64_t>(index, "group_count", index_path) ||
            get_value<uint64_t>(shard, "blob_bytes", options.manifest) !=
                get_value<uint64_t>(index, "blob_bytes", index_path) ||
            get_value<std::string>(shard, "blob_file", options.manifest) !=
                get_value<std::string>(index, "blob_file", index_path) ||
            get_array(index, "model_files", index_path) != model_files_json ||
            layer_first != layer_last || !served_layers.insert(layer_first).second) {
            throw std::runtime_error(index_path.string() + ": expected one unique layer");
        }
        if (layered) {
            LayerRoles roles;
            for (const std::string role_name : { "gate", "up", "down" }) {
                RoleDesc role;
                role.role = role_name;
                role.source_tensor_name = "blk." + std::to_string(layer_first) + ".ffn_" + role_name + "_exps.weight";
                role.type = layered_type;
                role.ne0  = role_name == "down" ? (int64_t) n_ff_exp : (int64_t) n_embd;
                role.ne1  = role_name == "down" ? (int64_t) n_embd   : (int64_t) n_ff_exp;
                // A GGUF-sourced repack (wp-repack on the full model) can mix
                // expert types per role (e.g. MXFP4_MOE quants keep down in
                // q5_K). When the model actually carries the tensor, its real
                // type/shape wins over the manifest's single expert_ggml_type;
                // the forge path (per-layer synthetic model files) keeps using
                // the manifest type.
                if (const ggml_tensor * t = ggml_get_tensor(first_loaded.second.get(), role.source_tensor_name.c_str())) {
                    if (t->ne[2] != (int64_t) n_expert || t->ne[3] != 1) {
                        throw std::runtime_error(role.source_tensor_name + ": expert dimension does not match model expert count");
                    }
                    role.type = t->type;
                    role.ne0  = t->ne[0];
                    role.ne1  = t->ne[1];
                }
                role.bytes = ggml_row_size(role.type, role.ne0) * (uint64_t) role.ne1;
                validate_role_shape(role, n_embd, n_ff_exp);
                roles.emplace(role_name, std::move(role));
            }
            layers.emplace(layer_first, std::move(roles));
        }
        auto layer_it = layers.find(layer_first);
        if (layer_it == layers.end() || layer_it->second.size() != 3) {
            throw std::runtime_error(
                "GGUF does not contain all expert roles for shard layer " + std::to_string(layer_first));
        }

        const json & groups = get_array(index, "groups", index_path);
        if (groups.size() != get_value<uint64_t>(index, "group_count", index_path)) {
            throw std::runtime_error(index_path.string() + ": group count mismatch");
        }
        // A layer-band shard may route over fewer experts than the main stack
        // (V4.1 MTP: 128 of 384); it must still start at expert_first.
        if (layered ? (groups.empty() || groups.size() > (uint64_t) (expert_last - expert_first + 1))
                    : groups.size() != (uint64_t) (expert_last - expert_first + 1)) {
            throw std::runtime_error(index_path.string() + ": group count does not match retained range");
        }
        layer_n_expert[layer_first] = (int) groups.size();

        // ml8_rotation: optional top-level index key, per (layer, role).
        // Missing entirely (or missing this layer) leaves every role's
        // has_rotation false -- today's output, exactly.
        if (index.contains("ml8_rotation")) {
            const json & rotation_top = index.at("ml8_rotation");
            if (!rotation_top.is_object()) {
                throw std::runtime_error(index_path.string() + ": ml8_rotation is not an object");
            }
            const std::string layer_key = std::to_string(layer_first);
            if (rotation_top.contains(layer_key)) {
                const json & layer_rotation = rotation_top.at(layer_key);
                if (!layer_rotation.is_object()) {
                    throw std::runtime_error(index_path.string() + ": ml8_rotation." + layer_key + " is not an object");
                }
                for (const auto & rk : layer_rotation.items()) {
                    const std::string & role_name = rk.key();
                    if (role_name != "gate" && role_name != "up" && role_name != "down") {
                        throw std::runtime_error(index_path.string() + ": ml8_rotation has unknown role " + role_name);
                    }
                    const json & entry = rk.value();
                    RotationDesc rd;
                    rd.kind = get_value<int>(entry, "kind", index_path);
                    rd.a    = get_value<int64_t>(entry, "a", index_path);
                    rd.b    = get_value<int64_t>(entry, "b", index_path);
                    rd.k    = get_value<int64_t>(entry, "k", index_path);
                    if (rd.kind != GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER &&
                        rd.kind != GGML_ML8_ROTATION_KIND_BLOCK_HADAMARD) {
                        throw std::runtime_error(
                            index_path.string() + ": ml8_rotation role " + role_name +
                            " has unknown kind " + std::to_string(rd.kind));
                    }
                    if (rd.a <= 0 || rd.b <= 0 || rd.a * rd.b != rd.k) {
                        throw std::runtime_error(
                            index_path.string() + ": ml8_rotation role " + role_name + " has inconsistent a*b != k");
                    }
                    if ((rd.b & (rd.b - 1)) != 0) {
                        throw std::runtime_error(
                            index_path.string() + ": ml8_rotation role " + role_name + " has non-power-of-2 b");
                    }
                    const int64_t want_k = sliced ? (role_name == "down" ? slice_width : (int64_t) n_embd)
                                                   : layer_it->second.at(role_name).ne0;
                    if (rd.k != want_k) {
                        throw std::runtime_error(
                            index_path.string() + ": ml8_rotation role " + role_name + " k=" +
                            std::to_string(rd.k) + " does not match role ne0=" + std::to_string(want_k));
                    }
                    if (rd.kind == GGML_ML8_ROTATION_KIND_KRONECKER_ORTH_SYLVESTER) {
                        const json & h_a = get_array(entry, "h_a", index_path);
                        if ((int64_t) h_a.size() != rd.a * rd.a) {
                            throw std::runtime_error(
                                index_path.string() + ": ml8_rotation role " + role_name +
                                " h_a size does not match a*a");
                        }
                        rd.h_a.reserve(h_a.size());
                        for (const json & v : h_a) {
                            rd.h_a.push_back(v.get<float>());
                        }
                    } else if (entry.contains("h_a")) {
                        throw std::runtime_error(
                            index_path.string() + ": ml8_rotation role " + role_name +
                            " is block_hadamard but carries h_a");
                    }
                    RoleDesc & role = layer_it->second.at(role_name);
                    role.has_rotation = true;
                    role.rotation     = std::move(rd);
                }
            }
        }
        {
            const RoleDesc & gate = layer_it->second.at("gate");
            const RoleDesc & up   = layer_it->second.at("up");
            if (gate.has_rotation != up.has_rotation ||
                (gate.has_rotation &&
                 (gate.rotation.kind != up.rotation.kind || gate.rotation.a != up.rotation.a ||
                  gate.rotation.b != up.rotation.b || gate.rotation.k != up.rotation.k ||
                  gate.rotation.h_a != up.rotation.h_a))) {
                throw std::runtime_error(
                    index_path.string() + ": gate and up rotations must be identical (they share the input)");
            }
        }

        uint64_t next_offset = 0;
        int expected_expert = expert_first;
        for (const json & group : groups) {
            const int layer = get_value<int>(group, "block_idx", index_path);
            const int expert = get_value<int>(group, "expert_idx", index_path);
            if (layer != layer_first || expert != expected_expert++) {
                throw std::runtime_error(index_path.string() + ": expert groups are not dense and ordered");
            }
            const json & members = get_array(group, "members", index_path);
            if (members.size() != 3 ||
                get_value<uint64_t>(group, "member_count", index_path) != 3) {
                throw std::runtime_error(index_path.string() + ": expert group does not have three members");
            }
            std::set<std::string> roles_seen;
            for (const json & member : members) {
                const std::string role_name =
                    role_from_mask(get_value<uint64_t>(member, "role_mask", index_path));
                if (!roles_seen.insert(role_name).second) {
                    throw std::runtime_error(index_path.string() + ": expert group repeats role " + role_name);
                }
                RoleDesc & role = layer_it->second.at(role_name);
                const uint64_t offset = get_value<uint64_t>(member, "offset", index_path);
                const uint64_t size   = get_value<uint64_t>(member, "size", index_path);
                const std::string source_name =
                    get_value<std::string>(member, "source_tensor_name", index_path);
                const int64_t want0 = sliced ? (role_name == "down" ? slice_width : (int64_t) n_embd) : role.ne0;
                const int64_t want1 = sliced ? (role_name == "down" ? (int64_t) n_embd : slice_width) : role.ne1;
                const uint64_t want_bytes = ggml_row_size(role.type, want0) * (uint64_t) want1;

                // lut_bytes: omitted (0) unless this member carries an ML8_4
                // centroid LUT appended after its weight bytes. Must be
                // identical across every expert of this (layer, role).
                const uint64_t member_lut_bytes = member.value("lut_bytes", (uint64_t) 0);
                if (!role.lut_bytes_seen) {
                    role.lut_bytes_per_expert = member_lut_bytes;
                    role.lut_bytes_seen       = true;
                } else if (role.lut_bytes_per_expert != member_lut_bytes) {
                    throw std::runtime_error(
                        index_path.string() + ": layer " + std::to_string(layer_first) +
                        " expert " + std::to_string(expert) + " role " + role_name +
                        " lut_bytes differs from other experts of this role");
                }
                if (role.type == GGML_TYPE_ML8_4) {
                    if (want0 % 64 != 0) {
                        throw std::runtime_error(
                            index_path.string() + ": layer " + std::to_string(layer_first) +
                            " role " + role_name + " ML8_4 ne0 is not a multiple of 64");
                    }
                    const uint64_t want_lut_bytes = 16 * (uint64_t) (want0 / 64);
                    if (member_lut_bytes != want_lut_bytes) {
                        throw std::runtime_error(
                            index_path.string() + ": layer " + std::to_string(layer_first) +
                            " expert " + std::to_string(expert) + " role " + role_name +
                            " ML8_4 lut_bytes=" + std::to_string(member_lut_bytes) +
                            " does not match expected 16*K/64=" + std::to_string(want_lut_bytes));
                    }
                } else if (member_lut_bytes != 0) {
                    throw std::runtime_error(
                        index_path.string() + ": layer " + std::to_string(layer_first) +
                        " expert " + std::to_string(expert) + " role " + role_name +
                        " has a non-zero lut_bytes but is not ML8_4");
                }
                const uint64_t want_total_bytes = want_bytes + member_lut_bytes;

                if (sliced && (get_array(member, "slice_shape", index_path) != json({ want0, want1 }) ||
                               get_value<int>(group, "slice_idx", index_path) !=
                                   get_value<int>(manifest.at("expert_slicing"), "selected_slice", options.manifest) ||
                               get_value<int64_t>(group, "ff_first", index_path) != slice_first ||
                               get_value<int64_t>(group, "ff_last", index_path) != slice_last)) {
                    throw std::runtime_error(index_path.string() + ": expert slice metadata disagrees with manifest");
                }
                if (offset != next_offset || size != want_total_bytes ||
                    source_name != role.source_tensor_name) {
                    throw std::runtime_error(
                        index_path.string() + ": layer " + std::to_string(layer_first) +
                        " expert " + std::to_string(expert) + " role " + role_name +
                        " disagrees with GGUF shape/type bytes");
                }
                next_offset += size;
                checked_bytes += size;
                ++checked_members;
            }
            // Sliced pages are padded to the O_DIRECT alignment after their last
            // role member, so the next group does NOT start where this group's
            // payload ended. Skip the padding, or every group after the first
            // padded one reports a bogus "disagrees with GGUF shape/type bytes".
            // Count it in checked_bytes too: both blob_bytes and the manifest's
            // total_blob_bytes are ON-DISK totals, so a payload-only tally would
            // fail the coverage and cross-check comparisons below.
            const uint64_t page_padding = group.value("padding_bytes", (uint64_t) 0);
            next_offset   += page_padding;
            checked_bytes += page_padding;
            ++checked_groups;
        }
        if (next_offset != get_value<uint64_t>(index, "blob_bytes", index_path)) {
            throw std::runtime_error(index_path.string() + ": member spans do not cover blob_bytes");
        }
    }

    if (served_layers.empty()) {
        throw std::runtime_error("manifest serves no layers");
    }
    if (checked_groups != get_value<uint64_t>(manifest, "total_group_count", options.manifest) ||
        checked_bytes != get_value<uint64_t>(manifest, "total_blob_bytes", options.manifest)) {
        throw std::runtime_error("descriptor cross-check totals disagree with manifest");
    }

    const json & content_hash = manifest.at("content_hash");
    const std::string hash_algorithm =
        get_value<std::string>(content_hash, "algorithm", options.manifest);
    const std::string hash_value =
        get_value<std::string>(content_hash, "value", options.manifest);
    if (hash_algorithm.empty() || hash_value.empty()) {
        throw std::runtime_error("manifest content hash is empty");
    }

    json descriptor = {
        { "format",  DESCRIPTOR_FORMAT },
        { "version", 1 },
        { "source_model",
          {
              { "input_model",  get_value<std::string>(manifest, "input_model", options.manifest) },
              { "model_files",  model_files_json },
              { "architecture", architecture },
              { "name",         model_name },
          } },
        { "shard_manifest_identity",
          {
              { "algorithm", hash_algorithm },
              { "value",     hash_value },
          } },
        { "retained_expert_range",
          {
              { "first", expert_first },
              { "last",  expert_last },
          } },
        { "hparams",
          {
              { "n_layer",       n_layer },
              { "n_embd",        n_embd },
              { "n_ff_exp",      n_ff_exp },
              { "n_expert",      n_expert },
              { "n_expert_used", n_expert_used },
              { "activation",    activation },
          } },
        { "layers", json::array() },
    };
    if (sliced) {
        descriptor["expert_slicing"] = manifest.at("expert_slicing");
    }
    if (manifest.contains("layer_ranges")) {
        descriptor["layer_ranges"] = manifest.at("layer_ranges");
    }
    descriptor["sharding_mode"] = sharding_mode;

    std::map<std::string, std::map<std::pair<int, std::string>, int>> distribution;
    for (int layer : served_layers) {
        const LayerRoles & roles = layers.at(layer);
        const auto sliced_role = [&](const RoleDesc & role) {
            RoleDesc result = role;
            if (sliced) {
                result.ne0 = role.role == "down" ? slice_width : (int64_t) n_embd;
                result.ne1 = role.role == "down" ? (int64_t) n_embd : slice_width;
                result.bytes = ggml_row_size(result.type, result.ne0) * (uint64_t) result.ne1;
            }
            return result;
        };
        json layer_json = {
            { "layer", layer },
            { "n_expert", layer_n_expert.at(layer) },
            { "roles",
              {
                  { "gate", role_to_json(sliced_role(roles.at("gate"))) },
                  { "up",   role_to_json(sliced_role(roles.at("up")))   },
                  { "down", role_to_json(sliced_role(roles.at("down"))) },
              } },
        };
        descriptor["layers"].push_back(std::move(layer_json));
        for (const auto & item : roles) {
            distribution[item.first][{ (int) item.second.type, ggml_type_name(item.second.type) }]++;
        }
    }

    std::ofstream output(options.output);
    if (!output) {
        throw std::runtime_error("failed to create " + options.output.string());
    }
    output << descriptor.dump(2) << '\n';
    output.close();
    if (!output) {
        throw std::runtime_error("failed to write " + options.output.string());
    }

    std::cout << "descriptor complete: layers=" << served_layers.size()
              << " groups=" << checked_groups
              << " members=" << checked_members
              << " bytes=" << checked_bytes
              << " output=" << options.output.string() << '\n';
    for (const std::string role_name : { "gate", "up", "down" }) {
        std::cout << role_name << " type distribution:";
        for (const auto & item : distribution.at(role_name)) {
            std::cout << " " << item.first.second << "(" << item.first.first << ")=" << item.second;
        }
        std::cout << '\n';
    }
    return 0;
}

#ifndef WP_EXPERT_DESCRIPTOR_NO_MAIN
int main(int argc, char ** argv) {
    try {
        return run(parse_cli(argc, argv));
    } catch (const std::exception & error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
}
#endif // WP_EXPERT_DESCRIPTOR_NO_MAIN
