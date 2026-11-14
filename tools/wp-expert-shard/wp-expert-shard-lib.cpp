#include "wp-expert-shard-lib.h"

#include "nlohmann/json.hpp"

extern "C" {
#include "sha256/sha256.h"
}

#include "ml8-moe-layout.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json   = nlohmann::ordered_json;

namespace wp_expert_shard {
namespace {

constexpr const char * INDEX_FORMAT     = "llama.cpp.weight-pager.expert-shard-index";
constexpr const char * MANIFEST_FORMAT  = "llama.cpp.weight-pager.expert-shard-manifest";
constexpr int          FORMAT_VERSION   = 1;
constexpr int          SLICED_VERSION   = 2;
constexpr size_t       COPY_BUFFER_SIZE = 8u * 1024u * 1024u;
constexpr const char * ML8_LAYOUT_MOE_V1 = "moe_v1";

struct ShardPaths {
    fs::path blob;
    fs::path index;
};

struct PlannedShard {
    fs::path          source_blob;
    int               layer        = -1;
    size_t            output_index = 0;
    uint64_t          blob_bytes   = 0;
    std::vector<json> groups;
    std::string       content_hash;
    // MAD ML8: the source index's "ml8_rotation"[<layer>] role map, or null
    // if this layer has none. Since every source shard here is exactly one
    // layer (layer_first == layer_last is enforced above), this is at most
    // one layer's worth of roles.
    json              ml8_rotation = nullptr;
};

struct Plan {
    fs::path                  out_base;
    json                      source_manifest;
    bool                      sliced = false;
    json                      expert_slicing;
    int                       expert_first = -1;
    int                       expert_last  = -1;
    std::vector<PlannedShard> shards;
    std::string               ml8_layout;
};

json read_json(const fs::path & path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("failed to open " + path.string());
    }
    try {
        json value;
        input >> value;
        return value;
    } catch (const std::exception & error) {
        throw std::runtime_error("failed to parse " + path.string() + ": " + error.what());
    }
}

template <typename T> T get_value(const json & value, const char * key, const fs::path & path) {
    const auto it = value.find(key);
    if (it == value.end()) {
        throw std::runtime_error(path.string() + " is missing required field '" + key + "'");
    }
    try {
        return it->get<T>();
    } catch (const std::exception & error) {
        throw std::runtime_error(path.string() + " field '" + key + "' has the wrong type: " + error.what());
    }
}

const json & get_array(const json & value, const char * key, const fs::path & path) {
    const auto it = value.find(key);
    if (it == value.end() || !it->is_array()) {
        throw std::runtime_error(path.string() + " is missing array field '" + key + "'");
    }
    return *it;
}

void check_format(const json & value, const char * format, const fs::path & path, int version = FORMAT_VERSION) {
    if (get_value<std::string>(value, "format", path) != format ||
        get_value<int>(value, "version", path) != version) {
        throw std::runtime_error("unsupported or invalid weight-pager metadata format in " + path.string());
    }
}

uint64_t checked_add(uint64_t left, uint64_t right, const std::string & what) {
    if (right > std::numeric_limits<uint64_t>::max() - left) {
        throw std::runtime_error(what + " byte count overflows uint64");
    }
    return left + right;
}

void sha_update_u64(sha256_t & hash, uint64_t value) {
    std::array<unsigned char, 8> bytes{};
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (i * 8)) & 0xffu);
    }
    sha256_update(&hash, bytes.data(), bytes.size());
}

void sha_update_string(sha256_t & hash, const std::string & value) {
    sha_update_u64(hash, value.size());
    sha256_update(&hash, reinterpret_cast<const unsigned char *>(value.data()), value.size());
}

void sha_update_group(sha256_t & hash, const json & group) {
    sha_update_u64(hash, static_cast<uint64_t>(group.at("block_idx").get<int>()));
    sha_update_u64(hash, static_cast<uint64_t>(group.at("expert_idx").get<int>()));
    if (group.contains("slice_idx")) {
        sha_update_u64(hash, static_cast<uint64_t>(group.at("slice_idx").get<int>()));
        sha_update_u64(hash, group.at("ff_first").get<uint64_t>());
        sha_update_u64(hash, group.at("ff_last").get<uint64_t>());
    }
    const json & members = group.at("members");
    sha_update_u64(hash, members.size());
    for (const json & member : members) {
        sha_update_u64(hash, member.at("role_mask").get<uint64_t>());
        sha_update_u64(hash, member.at("size").get<uint64_t>());
        sha_update_string(hash, member.at("catalog_name").get<std::string>());
        sha_update_string(hash, member.at("source_tensor_name").get<std::string>());
    }
}

std::string finish_sha(sha256_t & hash) {
    std::array<unsigned char, SHA256_DIGEST_SIZE> digest{};
    sha256_final(&hash, digest.data());
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const unsigned char byte : digest) {
        out << std::setw(2) << static_cast<unsigned int>(byte);
    }
    return out.str();
}

// Empty layout (legacy) leaves the identity bytes untouched; a non-empty layout
// is salted in so legacy and repacked shards of the same source never collide.
void sha_update_layout(sha256_t & hash, const std::string & ml8_layout) {
    if (!ml8_layout.empty()) {
        sha_update_string(hash, "ml8_layout");
        sha_update_string(hash, ml8_layout);
    }
}

std::string hash_groups(const std::vector<json> & groups, const std::string & ml8_layout) {
    sha256_t hash;
    sha256_init(&hash);
    sha_update_string(hash, "llama.cpp.wp-repack.identity.v1");
    sha_update_layout(hash, ml8_layout);
    sha_update_u64(hash, groups.size());
    for (const json & group : groups) {
        sha_update_group(hash, group);
    }
    return finish_sha(hash);
}

std::string hash_plan(const std::vector<PlannedShard> & shards, const std::string & ml8_layout) {
    uint64_t group_count = 0;
    for (const PlannedShard & shard : shards) {
        group_count = checked_add(group_count, shard.groups.size(), "manifest group");
    }

    sha256_t hash;
    sha256_init(&hash);
    sha_update_string(hash, "llama.cpp.wp-repack.identity.v1");
    sha_update_layout(hash, ml8_layout);
    sha_update_u64(hash, group_count);
    for (const PlannedShard & shard : shards) {
        for (const json & group : shard.groups) {
            sha_update_group(hash, group);
        }
    }
    return finish_sha(hash);
}

std::string numbered_name(const std::string & base, size_t index, size_t total) {
    std::ostringstream name;
    name << base << "-experts-" << std::setw(5) << std::setfill('0') << index + 1 << "-of-" << std::setw(5)
         << std::setfill('0') << total;
    return name.str();
}

ShardPaths shard_paths(const fs::path & out_base, size_t index, size_t total) {
    const std::string prefix = numbered_name(out_base.string(), index, total);
    return { fs::path(prefix + ".wpb"), fs::path(prefix + ".wpi.json") };
}

void require_absent(const fs::path & path) {
    if (fs::exists(path)) {
        throw std::runtime_error("refusing to overwrite existing output: " + path.string());
    }
}

void write_json(const fs::path & path, const json & value) {
    std::ofstream output(path);
    if (!output) {
        throw std::runtime_error("failed to create " + path.string());
    }
    output << value.dump(2) << '\n';
    output.close();
    if (!output) {
        throw std::runtime_error("failed to write " + path.string());
    }
}

std::string serialize_json(const json & value) {
    return value.dump(2) + '\n';
}

void verify_existing_json(const fs::path & path, const json & value) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open " + path.string());
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    if (input.bad()) {
        throw std::runtime_error("failed to read " + path.string());
    }
    if (contents.str() != serialize_json(value)) {
        throw std::runtime_error("refusing to overwrite existing output that differs from planned metadata: " +
                                 path.string());
    }
}

void write_or_verify_json(const fs::path & path, const json & value) {
    const fs::path temp_path = fs::path(path.string() + ".tmp");
    require_absent(temp_path);
    if (fs::exists(path)) {
        verify_existing_json(path, value);
        return;
    }

    try {
        write_json(temp_path, value);
        fs::rename(temp_path, path);
    } catch (...) {
        std::error_code ignored;
        fs::remove(temp_path, ignored);
        throw;
    }
}

Plan build_plan(const Options & options) {
    const fs::path source_manifest_path = fs::canonical(options.src_manifest);
    const fs::path source_dir           = source_manifest_path.parent_path();
    json           manifest             = read_json(source_manifest_path);
    const bool sliced = options.slice_index >= 0;
    if (!options.ml8_layout.empty() && options.ml8_layout != ML8_LAYOUT_MOE_V1) {
        throw std::invalid_argument("unknown ml8 layout: " + options.ml8_layout);
    }
    if (sliced && !options.ml8_layout.empty()) {
        throw std::invalid_argument("--ml8-layout is not supported with --slice");
    }
    check_format(manifest, MANIFEST_FORMAT, source_manifest_path,
                 sliced ? SLICED_VERSION : FORMAT_VERSION);
    if (sliced && !manifest.contains("expert_slicing")) {
        throw std::runtime_error("--slice requires a format-v2 expert-slices manifest");
    }

    get_value<std::string>(manifest, "input_model", source_manifest_path);
    const json & model_files = get_array(manifest, "model_files", source_manifest_path);
    if (model_files.empty()) {
        throw std::runtime_error(source_manifest_path.string() + " has no model_files");
    }

    const json & source_shards = get_array(manifest, "shards", source_manifest_path);
    const size_t source_count  = get_value<uint64_t>(manifest, "shard_count", source_manifest_path);
    if (source_shards.empty() || source_shards.size() != source_count) {
        throw std::runtime_error("source manifest shard count mismatch");
    }

    std::vector<std::optional<PlannedShard>> selected_by_source(source_count);
    std::vector<bool>                        seen_source_indices(source_count, false);
    std::set<std::pair<int, int>>            seen_groups;
    std::set<int>                            seen_layers;
    uint64_t                                 source_total_groups = 0;
    uint64_t                                 source_total_bytes  = 0;

    for (const json & source_shard : source_shards) {
        const int source_index = get_value<int>(source_shard, "shard_index", source_manifest_path);
        if (source_index < 0 || static_cast<size_t>(source_index) >= source_count ||
            seen_source_indices[source_index]) {
            throw std::runtime_error("source manifest has an invalid or repeated shard_index");
        }
        seen_source_indices[source_index] = true;

        const fs::path index_path =
            source_dir / get_value<std::string>(source_shard, "index_file", source_manifest_path);
        const fs::path blob_path = source_dir / get_value<std::string>(source_shard, "blob_file", source_manifest_path);
        const json     index     = read_json(index_path);
        check_format(index, INDEX_FORMAT, index_path, sliced ? SLICED_VERSION : FORMAT_VERSION);
        if (sliced && index.at("expert_slicing") != manifest.at("expert_slicing")) {
            throw std::runtime_error("source manifest and sidecar expert_slicing disagree for " + index_path.string());
        }

        const int layer_first = get_value<int>(index, "layer_first", index_path);
        const int layer_last  = get_value<int>(index, "layer_last", index_path);
        if (layer_first < 0 || layer_first != layer_last) {
            throw std::runtime_error("expert-index sharding requires one source layer per shard: " +
                                     index_path.string());
        }
        if (!seen_layers.insert(layer_first).second) {
            throw std::runtime_error("source manifest repeats layer " + std::to_string(layer_first));
        }

        const uint64_t group_count = get_value<uint64_t>(index, "group_count", index_path);
        const uint64_t blob_bytes  = get_value<uint64_t>(index, "blob_bytes", index_path);
        if (get_value<int>(index, "shard_index", index_path) != source_index ||
            get_value<uint64_t>(index, "shard_count", index_path) != source_count ||
            get_value<std::string>(index, "blob_file", index_path) != blob_path.filename().string() ||
            get_value<int>(source_shard, "layer_first", source_manifest_path) != layer_first ||
            get_value<int>(source_shard, "layer_last", source_manifest_path) != layer_last ||
            get_value<uint64_t>(source_shard, "group_count", source_manifest_path) != group_count ||
            get_value<uint64_t>(source_shard, "blob_bytes", source_manifest_path) != blob_bytes) {
            throw std::runtime_error("source manifest and sidecar disagree for " + index_path.string());
        }
        if (get_array(index, "model_files", index_path) != model_files) {
            throw std::runtime_error("source manifest and sidecar model_files disagree for " + index_path.string());
        }

        std::error_code size_error;
        const uint64_t  actual_blob_bytes = fs::file_size(blob_path, size_error);
        if (size_error || actual_blob_bytes != blob_bytes) {
            throw std::runtime_error("source blob size mismatch for " + blob_path.string());
        }

        const json & groups = get_array(index, "groups", index_path);
        if (groups.size() != group_count) {
            throw std::runtime_error("source group count mismatch in " + index_path.string());
        }

        PlannedShard planned;
        planned.source_blob         = blob_path;
        planned.layer               = layer_first;
        uint64_t source_next_offset = 0;

        // MAD ML8: carry the source layer's rotation block through verbatim
        // -- this tool re-shards by expert range, it never touches weight
        // bytes or rotation math, so there's nothing to recompute.
        if (index.contains("ml8_rotation")) {
            const std::string layer_key = std::to_string(layer_first);
            const json &      rotation  = index.at("ml8_rotation");
            if (rotation.contains(layer_key)) {
                planned.ml8_rotation = rotation.at(layer_key);
            }
        }

        for (const json & group : groups) {
            const int block_idx  = get_value<int>(group, "block_idx", index_path);
            const int expert_idx = get_value<int>(group, "expert_idx", index_path);
            if (block_idx != layer_first || expert_idx < 0 || !seen_groups.insert({ block_idx, expert_idx }).second) {
                throw std::runtime_error("invalid or repeated source expert group in " + index_path.string());
            }

            const auto consume_members = [&](const json & members, uint64_t & bytes) {
                if (members.size() != 3) {
                    throw std::runtime_error("source expert group does not contain exactly three members in " +
                                             index_path.string());
                }
                for (const json & member : members) {
                    const uint64_t offset = get_value<uint64_t>(member, "offset", index_path);
                    const uint64_t size   = get_value<uint64_t>(member, "size", index_path);
                    get_value<uint64_t>(member, "role_mask", index_path);
                    get_value<std::string>(member, "catalog_name", index_path);
                    get_value<std::string>(member, "source_tensor_name", index_path);
                    get_value<uint64_t>(member, "source_file_idx", index_path);
                    get_value<uint64_t>(member, "source_file_offset", index_path);
                    if (size == 0 || offset != source_next_offset) {
                        throw std::runtime_error("source groups are not gapless and contiguous in " + index_path.string());
                    }
                    source_next_offset = checked_add(source_next_offset, size, "source blob");
                    bytes              = checked_add(bytes, size, "source group");
                }
            };

            if (!sliced) {
                const json & members = get_array(group, "members", index_path);
                if (get_value<uint64_t>(group, "member_count", index_path) != members.size()) {
                    throw std::runtime_error("source expert group member count mismatch in " + index_path.string());
                }
                uint64_t group_bytes = 0;
                consume_members(members, group_bytes);
                // wp-repack zero-pads each group to 4096 (v1 pages) and records
                // it as padding_bytes; ML8_4 pages (weight + LUT) need it, the
                // MXFP4 pages happened to be 4096-multiples already.
                const uint64_t padding = group.value("padding_bytes", (uint64_t) 0);
                source_next_offset = checked_add(source_next_offset, padding, "source blob");
                group_bytes        = checked_add(group_bytes, padding, "source group");
                if (expert_idx >= options.expert_first && expert_idx <= options.expert_last) {
                    if (!options.ml8_layout.empty()) {
                        // moe_v1 is a per-role ML8_4 layout; a non-ML8 member has no LUT to derive K from.
                        for (const json & member : members) {
                            if (member.value("lut_bytes", (uint64_t) 0) == 0) {
                                throw std::runtime_error("--ml8-layout moe_v1 requires every expert member to be ML8_4: " +
                                                         index_path.string());
                            }
                        }
                    }
                    planned.groups.push_back(group);
                    planned.blob_bytes = checked_add(planned.blob_bytes, group_bytes, "output shard");
                }
                continue;
            }

            const json & slices = get_array(group, "slices", index_path);
            const json & widths = manifest.at("expert_slicing").at("widths");
            if (options.slice_index >= (int) slices.size() || slices.size() != widths.size()) {
                throw std::runtime_error("source expert group has an invalid slice count in " + index_path.string());
            }
            for (size_t slice_pos = 0; slice_pos < slices.size(); ++slice_pos) {
                const json & source_slice = slices.at(slice_pos);
                if (get_value<int>(source_slice, "slice_idx", index_path) != (int) slice_pos ||
                    get_value<uint64_t>(source_slice, "offset", index_path) != source_next_offset ||
                    get_value<int64_t>(source_slice, "width", index_path) != widths.at(slice_pos).get<int64_t>()) {
                    throw std::runtime_error("source expert slice metadata is invalid in " + index_path.string());
                }
                uint64_t slice_bytes = 0;
                consume_members(get_array(source_slice, "members", index_path), slice_bytes);
                if (slice_bytes != get_value<uint64_t>(source_slice, "bytes", index_path)) {
                    throw std::runtime_error("source expert slice byte count mismatch in " + index_path.string());
                }
                if ((int) slice_pos == options.slice_index) {
                    json output_group = {
                        { "block_idx", block_idx },
                        { "expert_idx", expert_idx },
                        { "member_count", 3 },
                        { "slice_idx", get_value<int>(source_slice, "slice_idx", index_path) },
                        { "ff_first", get_value<int64_t>(source_slice, "ff_first", index_path) },
                        { "ff_last", get_value<int64_t>(source_slice, "ff_last", index_path) },
                        { "width", get_value<int64_t>(source_slice, "width", index_path) },
                        { "members", source_slice.at("members") },
                    };
                    planned.groups.push_back(std::move(output_group));
                    planned.blob_bytes = checked_add(planned.blob_bytes, slice_bytes, "output shard");
                }
            }
        }

        if (source_next_offset != blob_bytes) {
            throw std::runtime_error("source groups do not cover the recorded blob size in " + index_path.string());
        }
        source_total_groups = checked_add(source_total_groups, groups.size(), "source manifest group");
        source_total_bytes  = checked_add(source_total_bytes, source_next_offset, "source manifest");

        if (!planned.groups.empty()) {
            selected_by_source[source_index] = std::move(planned);
        } else {
            std::cout << "skipping layer " << layer_first << ": no groups in retained expert range\n";
        }
    }

    if (get_value<uint64_t>(manifest, "total_group_count", source_manifest_path) != source_total_groups ||
        get_value<uint64_t>(manifest, "total_blob_bytes", source_manifest_path) != source_total_bytes) {
        throw std::runtime_error("source manifest totals do not match its sidecars");
    }

    Plan plan;
    plan.out_base        = fs::absolute(options.out_base).lexically_normal();
    plan.sliced          = sliced;
    if (sliced) {
        plan.expert_slicing = manifest.at("expert_slicing");
        plan.expert_slicing["selected_slice"] = options.slice_index;
    }
    plan.source_manifest = std::move(manifest);
    plan.ml8_layout      = options.ml8_layout;
    for (std::optional<PlannedShard> & selected : selected_by_source) {
        if (selected.has_value()) {
            selected->output_index = plan.shards.size();
            selected->content_hash = hash_groups(selected->groups, options.ml8_layout);
            plan.shards.push_back(std::move(*selected));
        }
    }
    for (const PlannedShard & shard : plan.shards) {
        for (const json & group : shard.groups) {
            const int expert = group.at("expert_idx").get<int>();
            plan.expert_first = plan.expert_first < 0 ? expert : std::min(plan.expert_first, expert);
            plan.expert_last  = std::max(plan.expert_last, expert);
        }
    }
    if (plan.shards.empty()) {
        throw std::runtime_error(sliced ? "the requested slice retains no groups" :
                                 "the requested expert range retains no groups");
    }
    return plan;
}

json build_output_index(const Plan & plan, const PlannedShard & shard) {
    const ShardPaths paths = shard_paths(plan.out_base, shard.output_index, plan.shards.size());
    json             index = {
        { "format",       INDEX_FORMAT                           },
        { "version",      FORMAT_VERSION                         },
        { "blob_file",    paths.blob.filename().string()         },
        { "shard_index",  shard.output_index                     },
        { "shard_count",  plan.shards.size()                     },
        { "layer_first",  shard.layer                            },
        { "layer_last",   shard.layer                            },
        { "group_count",  shard.groups.size()                    },
        { "blob_bytes",   shard.blob_bytes                       },
        { "content_hash",
         {
              { "algorithm", "sha256" },
              { "value", shard.content_hash },
          }                                                      },
        { "model_files",  plan.source_manifest.at("model_files") },
        { "groups",       json::array()                          },
    };
    if (plan.sliced) {
        index["expert_slicing"] = plan.expert_slicing;
    }
    if (!shard.ml8_rotation.is_null()) {
        index["ml8_rotation"] = { { std::to_string(shard.layer), shard.ml8_rotation } };
    }
    if (!plan.ml8_layout.empty()) {
        index["ml8_layout"] = plan.ml8_layout;
    }

    uint64_t output_offset = 0;
    for (const json & source_group : shard.groups) {
        json output_group       = source_group;
        output_group["members"] = json::array();
        for (const json & source_member : source_group.at("members")) {
            json output_member      = source_member;
            output_member["offset"] = output_offset;
            output_offset = checked_add(output_offset, source_member.at("size").get<uint64_t>(), "output blob");
            output_group["members"].push_back(std::move(output_member));
        }
        output_offset = checked_add(output_offset, source_group.value("padding_bytes", (uint64_t) 0), "output blob");
        index["groups"].push_back(std::move(output_group));
    }
    if (output_offset != shard.blob_bytes) {
        throw std::runtime_error("internal output byte count mismatch");
    }
    return index;
}

void copy_member(std::ifstream &     source,
                 uint64_t            source_offset,
                 uint64_t            size,
                 std::ofstream &     output,
                 std::vector<char> & buffer) {
    source.clear();
    source.seekg(static_cast<std::streamoff>(source_offset));
    if (!source) {
        throw std::runtime_error("failed to seek source blob");
    }

    uint64_t remaining = size;
    while (remaining > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(remaining, buffer.size()));
        source.read(buffer.data(), static_cast<std::streamsize>(chunk));
        if (source.gcount() != static_cast<std::streamsize>(chunk)) {
            throw std::runtime_error("short read from source blob");
        }
        output.write(buffer.data(), static_cast<std::streamsize>(chunk));
        if (!output) {
            throw std::runtime_error("failed to write output blob");
        }
        remaining -= chunk;
    }
}

void compare_member_bytes(std::ifstream &     source,
                          uint64_t            source_offset,
                          std::ifstream &     output,
                          uint64_t            output_offset,
                          uint64_t            size,
                          const std::string & name,
                          std::vector<char> & source_buffer,
                          std::vector<char> & output_buffer) {
    source.clear();
    source.seekg(static_cast<std::streamoff>(source_offset));
    output.clear();
    output.seekg(static_cast<std::streamoff>(output_offset));
    if (!source || !output) {
        throw std::runtime_error("failed to seek while verifying " + name);
    }

    uint64_t remaining = size;
    uint64_t compared  = 0;
    while (remaining > 0) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(remaining, source_buffer.size()));
        source.read(source_buffer.data(), static_cast<std::streamsize>(chunk));
        output.read(output_buffer.data(), static_cast<std::streamsize>(chunk));
        if (source.gcount() != static_cast<std::streamsize>(chunk) ||
            output.gcount() != static_cast<std::streamsize>(chunk)) {
            throw std::runtime_error("short read while verifying " + name);
        }
        if (std::memcmp(source_buffer.data(), output_buffer.data(), chunk) != 0) {
            throw std::runtime_error("payload byte mismatch for " + name + " at member byte " +
                                     std::to_string(compared));
        }
        remaining -= chunk;
        compared += chunk;
    }
}

// moe_v1 shape of one ML8_4 expert member. The index carries no tensor shape, so
// K and N are derived from the member's own metadata:
//   - the ML8_4 LUT is [K/64][16] bytes, so lut_bytes == K/4 and K = 4 * lut_bytes
//     (wp-expert-descriptor.cpp enforces the same lut_bytes rule at load);
//   - the weight section is N rows of K/64 block_ml8_4, so N follows from size.
// Both are checked by requiring ml8_moe_v1_role_bytes(K, N) == size exactly.
struct Ml8MemberShape {
    int K = 0;
    int N = 0;
};

Ml8MemberShape ml8_member_shape(uint64_t size, uint64_t lut_bytes, const std::string & name) {
    const auto fail = [&](const char * why) {
        return std::runtime_error("moe_v1 shape derivation failed for " + name + ": " + why);
    };
    if (lut_bytes == 0 || lut_bytes % 16 != 0) {
        throw fail("lut_bytes is not a positive multiple of 16");
    }
    const uint64_t K         = lut_bytes * 4;
    const uint64_t row_bytes = (K / QK_ML8) * sizeof(block_ml8_4);
    if (size <= lut_bytes || (size - lut_bytes) % row_bytes != 0) {
        throw fail("weight section is not a whole number of rows");
    }
    const uint64_t N = (size - lut_bytes) / row_bytes;
    if (N == 0 || N % 16 != 0 || K > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        N > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw fail("N is not a positive multiple of 16 or does not fit int");
    }
    const int K_int = static_cast<int>(K);
    const int N_int = static_cast<int>(N);
    if (ml8_moe_v1_role_bytes(K_int, N_int) != size) {
        throw fail("moe_v1 role size does not equal the source member size");
    }
    return { K_int, N_int };
}

void read_source_range(std::ifstream & source, uint64_t offset, uint8_t * dst, uint64_t size, const std::string & name) {
    source.clear();
    source.seekg(static_cast<std::streamoff>(offset));
    source.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(size));
    if (!source || source.gcount() != static_cast<std::streamsize>(size)) {
        throw std::runtime_error("short read while packing " + name);
    }
}

// Reads one ML8_4 member (N rows of block_ml8_4 followed by its LUT) and packs it
// into the moe_v1 role blob. Output size is identical to the source size.
std::vector<uint8_t> pack_member_moe_v1(std::ifstream & source,
                                        uint64_t        source_offset,
                                        uint64_t        size,
                                        uint64_t        lut_bytes,
                                        const std::string & name) {
    const Ml8MemberShape shape = ml8_member_shape(size, lut_bytes, name);
    std::vector<uint8_t> raw(static_cast<size_t>(size));
    read_source_range(source, source_offset, raw.data(), size, name);

    const size_t         weight_bytes = static_cast<size_t>(size - lut_bytes);
    std::vector<uint8_t> packed(static_cast<size_t>(size));
    ml8_moe_v1_pack(reinterpret_cast<const block_ml8_4 *>(raw.data()), raw.data() + weight_bytes, shape.K,
                    shape.N, packed.data());
    return packed;
}

// Emits one member of a group. Legacy copies bytes; moe_v1 packs ML8_4 members.
void write_member(std::ifstream &     source,
                  const json &        member,
                  const std::string & ml8_layout,
                  std::ofstream &     output,
                  std::vector<char> & buffer) {
    const uint64_t offset = member.at("offset").get<uint64_t>();
    const uint64_t size   = member.at("size").get<uint64_t>();
    if (ml8_layout.empty()) {
        copy_member(source, offset, size, output, buffer);
        return;
    }
    const uint64_t lut_bytes = member.value("lut_bytes", (uint64_t) 0);
    const std::string name   = member.at("catalog_name").get<std::string>();
    const std::vector<uint8_t> packed = pack_member_moe_v1(source, offset, size, lut_bytes, name);
    output.write(reinterpret_cast<const char *>(packed.data()), static_cast<std::streamsize>(packed.size()));
    if (!output) {
        throw std::runtime_error("failed to write output blob");
    }
}

// verify counterpart of write_member: compares the output bytes against the
// packed bytes for moe_v1 ML8_4 members, and against the source bytes otherwise.
void verify_member(std::ifstream &     source,
                   uint64_t            source_offset,
                   std::ifstream &     output,
                   uint64_t            output_offset,
                   const json &        source_member,
                   const std::string & ml8_layout,
                   std::vector<char> & source_buffer,
                   std::vector<char> & output_buffer) {
    const uint64_t     size = source_member.at("size").get<uint64_t>();
    const std::string  name = source_member.at("catalog_name").get<std::string>();
    const uint64_t     lut_bytes = source_member.value("lut_bytes", (uint64_t) 0);
    if (ml8_layout.empty()) {
        compare_member_bytes(source, source_offset, output, output_offset, size, name, source_buffer, output_buffer);
        return;
    }
    const std::vector<uint8_t> expected = pack_member_moe_v1(source, source_offset, size, lut_bytes, name);
    output.clear();
    output.seekg(static_cast<std::streamoff>(output_offset));
    std::vector<uint8_t> actual(static_cast<size_t>(size));
    output.read(reinterpret_cast<char *>(actual.data()), static_cast<std::streamsize>(size));
    if (!output || output.gcount() != static_cast<std::streamsize>(size)) {
        throw std::runtime_error("short read while verifying " + name);
    }
    if (expected != actual) {
        throw std::runtime_error("moe_v1 payload mismatch for " + name);
    }
}

RunStats verify_output(const PlannedShard & shard,
                       const json &         expected_index,
                       const fs::path &     index_path,
                       const fs::path &     blob_path,
                       const std::string &  ml8_layout) {
    const json actual_index = read_json(index_path);
    if (actual_index != expected_index) {
        throw std::runtime_error("emitted sidecar differs from the planned metadata");
    }

    std::error_code size_error;
    const uint64_t  actual_size = fs::file_size(blob_path, size_error);
    if (size_error || actual_size != shard.blob_bytes || actual_index.at("blob_bytes").get<uint64_t>() != actual_size) {
        throw std::runtime_error("emitted blob_bytes does not match the output file size");
    }

    std::ifstream source(shard.source_blob, std::ios::binary);
    std::ifstream output(blob_path, std::ios::binary);
    if (!source || !output) {
        throw std::runtime_error("failed to reopen blobs for verification");
    }

    RunStats          stats;
    std::vector<char> source_buffer(COPY_BUFFER_SIZE);
    std::vector<char> output_buffer(COPY_BUFFER_SIZE);
    uint64_t          output_offset = 0;
    const json &      output_groups = actual_index.at("groups");
    for (size_t group_index = 0; group_index < shard.groups.size(); ++group_index) {
        const json & source_group   = shard.groups[group_index];
        const json & output_group   = output_groups.at(group_index);
        const json & source_members = source_group.at("members");
        const json & output_members = output_group.at("members");
        if (source_members.size() != output_members.size()) {
            throw std::runtime_error("emitted member count mismatch");
        }

        for (size_t member_index = 0; member_index < source_members.size(); ++member_index) {
            const json &   source_member = source_members.at(member_index);
            const json &   output_member = output_members.at(member_index);
            const uint64_t size          = source_member.at("size").get<uint64_t>();
            if (output_member.at("offset").get<uint64_t>() != output_offset ||
                output_member.at("size").get<uint64_t>() != size ||
                output_member.at("catalog_name") != source_member.at("catalog_name")) {
                throw std::runtime_error("emitted member metadata or contiguity mismatch");
            }
            verify_member(source, source_member.at("offset").get<uint64_t>(), output, output_offset, source_member,
                          ml8_layout, source_buffer, output_buffer);
            output_offset = checked_add(output_offset, size, "verified output");
            ++stats.members;
            stats.bytes += size;
        }
        output_offset = checked_add(output_offset, source_group.value("padding_bytes", (uint64_t) 0), "verified output");
        ++stats.groups;
    }
    if (output_offset != actual_size) {
        throw std::runtime_error("emitted groups do not cover the output blob");
    }
    stats.shards = 1;
    return stats;
}

void add_stats(RunStats & total, const RunStats & value) {
    total.shards += value.shards;
    total.groups += value.groups;
    total.members += value.members;
    total.bytes += value.bytes;
}

RunStats write_shard(const Plan & plan, const PlannedShard & shard, bool verify) {
    const ShardPaths paths      = shard_paths(plan.out_base, shard.output_index, plan.shards.size());
    const fs::path   temp_blob  = fs::path(paths.blob.string() + ".tmp");
    const fs::path   temp_index = fs::path(paths.index.string() + ".tmp");
    require_absent(paths.blob);
    require_absent(temp_blob);
    require_absent(temp_index);

    const json index        = build_output_index(plan, shard);
    const bool index_exists = fs::exists(paths.index);
    if (index_exists) {
        verify_existing_json(paths.index, index);
    }
    try {
        std::ifstream source(shard.source_blob, std::ios::binary);
        std::ofstream output(temp_blob, std::ios::binary);
        if (!source || !output) {
            throw std::runtime_error("failed to open source or output blob for layer " + std::to_string(shard.layer));
        }

        std::vector<char> buffer(COPY_BUFFER_SIZE);
        for (const json & group : shard.groups) {
            for (const json & member : group.at("members")) {
                write_member(source, member, plan.ml8_layout, output, buffer);
            }
            const uint64_t padding = group.value("padding_bytes", (uint64_t) 0);
            if (padding > 0) {
                const std::vector<char> zeros(padding, 0);
                output.write(zeros.data(), static_cast<std::streamsize>(padding));
            }
        }
        output.close();
        if (!output || fs::file_size(temp_blob) != shard.blob_bytes) {
            throw std::runtime_error("failed to finish output blob for layer " + std::to_string(shard.layer));
        }
        if (!index_exists) {
            write_json(temp_index, index);
        }

        RunStats stats;
        if (verify) {
            stats = verify_output(shard, index, index_exists ? paths.index : temp_index, temp_blob, plan.ml8_layout);
        } else {
            stats.shards  = 1;
            stats.groups  = shard.groups.size();
            stats.members = shard.groups.size() * 3;
            stats.bytes   = shard.blob_bytes;
        }

        fs::rename(temp_blob, paths.blob);
        if (!index_exists) {
            fs::rename(temp_index, paths.index);
        }
        if (verify) {
            std::cout << "verify PASS: layer=" << shard.layer << " groups=" << stats.groups
                      << " members=" << stats.members << " bytes=" << stats.bytes << '\n';
        }
        std::cout << "wrote layer " << shard.layer << ": groups=" << stats.groups << " bytes=" << stats.bytes
                  << " blob=" << paths.blob.string() << '\n';
        return stats;
    } catch (...) {
        std::error_code ignored;
        fs::remove(temp_blob, ignored);
        fs::remove(temp_index, ignored);
        throw;
    }
}

RunStats plan_stats(const Plan & plan) {
    RunStats stats;
    stats.shards = plan.shards.size();
    for (const PlannedShard & shard : plan.shards) {
        stats.groups += shard.groups.size();
        stats.members += shard.groups.size() * 3;
        stats.bytes += shard.blob_bytes;
    }
    return stats;
}

RunStats write_manifest(const Plan & plan, const Options & options) {
    const fs::path manifest_path = output_manifest_path(plan.out_base);

    const RunStats stats    = plan_stats(plan);
    json           manifest = {
        { "format",                MANIFEST_FORMAT                         },
        { "version",               FORMAT_VERSION                          },
        { "input_model",           plan.source_manifest.at("input_model") },
        { "model_files",           plan.source_manifest.at("model_files") },
        { "sharding_mode",         plan.sliced ? "expert-slice" : "expert-index-range" },
        { "retained_expert_range",
         {
              { "first", plan.sliced ? plan.expert_first : options.expert_first },
              { "last", plan.sliced ? plan.expert_last : options.expert_last },
          }                                                               },
        { "total_group_count",     stats.groups                           },
        { "total_blob_bytes",      stats.bytes                            },
        { "shard_count",           stats.shards                           },
        { "content_hash",
         {
              { "algorithm", "sha256" },
              { "value", hash_plan(plan.shards, plan.ml8_layout) },
          }                                                               },
        { "shards",                json::array()                          },
    };
    if (plan.sliced) {
        manifest["expert_slicing"] = plan.expert_slicing;
    }
    if (!plan.ml8_layout.empty()) {
        manifest["ml8_layout"] = plan.ml8_layout;
    }

    for (const PlannedShard & shard : plan.shards) {
        const ShardPaths paths = shard_paths(plan.out_base, shard.output_index, plan.shards.size());
        manifest["shards"].push_back({
            { "blob_file",    paths.blob.filename().string()  },
            { "index_file",   paths.index.filename().string() },
            { "shard_index",  shard.output_index              },
            { "layer_first",  shard.layer                     },
            { "layer_last",   shard.layer                     },
            { "group_count",  shard.groups.size()             },
            { "blob_bytes",   shard.blob_bytes                },
            { "content_hash",
             {
                  { "algorithm", "sha256" },
                  { "value", shard.content_hash },
              }                                               },
        });
    }

    for (const PlannedShard & shard : plan.shards) {
        const ShardPaths paths = shard_paths(plan.out_base, shard.output_index, plan.shards.size());
        write_or_verify_json(paths.index, build_output_index(plan, shard));
    }
    write_or_verify_json(manifest_path, manifest);

    std::cout << "manifest complete: shards=" << stats.shards << " groups=" << stats.groups << " bytes=" << stats.bytes
              << " manifest=" << manifest_path.string() << '\n';
    return stats;
}

}  // namespace

fs::path output_manifest_path(const fs::path & out_base) {
    return fs::path(fs::absolute(out_base).lexically_normal().string() + "-experts-manifest.json");
}

RunStats run(const Options & options) {
    if (options.slice_index < 0 && (options.expert_first < 0 || options.expert_last < options.expert_first)) {
        throw std::invalid_argument("invalid retained expert range");
    }
    if (options.manifest_only && (options.verify || options.layers.has_value())) {
        throw std::invalid_argument("--manifest-only cannot be combined with --verify or --layers");
    }

    Plan plan = build_plan(options);
    if (!plan.out_base.parent_path().empty()) {
        fs::create_directories(plan.out_base.parent_path());
    }
    if (options.manifest_only) {
        return write_manifest(plan, options);
    }

    RunStats emitted;
    for (const PlannedShard & shard : plan.shards) {
        if (options.layers.has_value() &&
            (shard.layer < options.layers->first || shard.layer > options.layers->second)) {
            continue;
        }
        add_stats(emitted, write_shard(plan, shard, options.verify));
    }
    if (emitted.shards == 0) {
        throw std::runtime_error(options.slice_index >= 0 ? "the requested layer range retains no slice groups" :
                                 "the requested layer range retains no expert groups");
    }
    std::cout << "shard emission complete: shards=" << emitted.shards << " groups=" << emitted.groups
              << " bytes=" << emitted.bytes << "; manifest not written (run --manifest-only separately)\n";
    return emitted;
}

}  // namespace wp_expert_shard
