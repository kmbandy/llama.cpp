// moe_v1 expert-shard transform test (CPU only, no model, no GPU).
//
// The fixture is one layer, one expert, three ML8_4 members (gate, up, down).
// Each member is N rows of block_ml8_4 followed by its LUT, exactly as the
// wp-repack output carries it. The test checks that --ml8-layout moe_v1:
//   - emits each member as ml8_moe_v1_pack() output, with unchanged size and offset;
//   - records "ml8_layout" in the .wpi.json sidecar and in the manifest;
//   - salts the identity hashes so they differ from the legacy output;
//   - rejects an unknown layout and an ML8-less member.

#include "nlohmann/json.hpp"
#include "ml8-moe-layout.h"
#include "wp-expert-shard-lib.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json   = nlohmann::ordered_json;

static int g_fail = 0;

static void check(bool ok, const std::string & what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) {
        ++g_fail;
    }
}

static constexpr int K  = 128;  // two K-groups of 64
static constexpr int N  = 16;   // one 16-row tile group
static constexpr int KB = K / QK_ML8;
static constexpr int LUT_BYTES = KB * 16;

static constexpr uint64_t ROLE_BYTES = static_cast<uint64_t>(N) * KB * sizeof(block_ml8_4) + LUT_BYTES;

// Raw member bytes: N*KB block_ml8_4 followed by LUT_BYTES of LUT. Values are
// chosen so that scales are finite and every nibble position is exercised.
static std::vector<uint8_t> make_member(int seed) {
    std::vector<block_ml8_4> rows(static_cast<size_t>(N) * KB);
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < KB; ++g) {
            block_ml8_4 & block = rows[static_cast<size_t>(n) * KB + g];
            block.scale         = 0.25f * static_cast<float>(1 + n + 3 * g + seed);
            for (int i = 0; i < QK_ML8 / 2; ++i) {
                block.qs[i] = static_cast<uint8_t>((n * 37 + g * 11 + i * 5 + seed * 13) & 0xff);
            }
        }
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(ROLE_BYTES));
    std::memcpy(bytes.data(), rows.data(), rows.size() * sizeof(block_ml8_4));
    for (int i = 0; i < LUT_BYTES; ++i) {
        bytes[rows.size() * sizeof(block_ml8_4) + i] = static_cast<uint8_t>(0x30 + i + seed);
    }
    return bytes;
}

static std::vector<uint8_t> read_file(const fs::path & path) {
    std::ifstream input(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

static json read_json(const fs::path & path) {
    std::ifstream input(path);
    json          value;
    input >> value;
    return value;
}

struct Fixture {
    fs::path dir;
    fs::path source_manifest;

    // strip_lut_on_gate: drop lut_bytes from the gate member to test the rejection path.
    explicit Fixture(const fs::path & root, bool strip_lut_on_gate) : dir(root) {
        std::error_code ignored;
        fs::remove_all(dir, ignored);
        fs::create_directories(dir);
        source_manifest = dir / "source-experts-manifest.json";

        const fs::path blob_path  = dir / "source-experts-00001-of-00001.wpb";
        const fs::path index_path = dir / "source-experts-00001-of-00001.wpi.json";

        const char *      roles[] = { "gate", "up", "down" };
        const int         masks[] = { 1, 2, 4 };
        json              members = json::array();
        std::vector<uint8_t> blob;
        uint64_t          offset = 0;
        for (int m = 0; m < 3; ++m) {
            const std::vector<uint8_t> bytes = make_member(m);
            blob.insert(blob.end(), bytes.begin(), bytes.end());
            const std::string tensor = std::string("blk.0.ffn_") + roles[m] + "_exps.weight";
            json              member = {
                { "role_mask",          masks[m]                                   },
                { "size",               ROLE_BYTES                                 },
                { "offset",             offset                                     },
                { "catalog_name",       tensor + "#expert.0"                       },
                { "source_tensor_name", tensor                                     },
                { "source_file_idx",    0                                          },
                { "source_file_offset", 100000 + offset                            },
            };
            if (!(strip_lut_on_gate && m == 0)) {
                member["lut_bytes"] = LUT_BYTES;
            }
            members.push_back(std::move(member));
            offset += ROLE_BYTES;
        }
        {
            std::ofstream out(blob_path, std::ios::binary);
            out.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
        }

        const json index = {
            { "format",       "llama.cpp.weight-pager.expert-shard-index"           },
            { "version",      1                                                     },
            { "blob_file",    blob_path.filename().string()                         },
            { "shard_index",  0                                                     },
            { "shard_count",  1                                                     },
            { "layer_first",  0                                                     },
            { "layer_last",   0                                                     },
            { "group_count",  1                                                     },
            { "blob_bytes",   offset                                                },
            { "content_hash", { { "algorithm", "sha256" }, { "value", "fixture" } } },
            { "model_files",  { "/models/toy-model.gguf" }                          },
            { "groups",       json::array({ {
                                 { "block_idx",    0 },
                                 { "expert_idx",   0 },
                                 { "member_count", 3 },
                                 { "members",      members },
                             } }) },
        };
        {
            std::ofstream out(index_path);
            out << index.dump(2) << '\n';
        }

        const json manifest = {
            { "format",            "llama.cpp.weight-pager.expert-shard-manifest"        },
            { "version",           1                                                     },
            { "input_model",       "/models/toy-model.gguf"                              },
            { "model_files",       { "/models/toy-model.gguf" }                          },
            { "sharding_mode",     "shard-by-layer"                                      },
            { "total_group_count", 1                                                     },
            { "total_blob_bytes",  offset                                                },
            { "shard_count",       1                                                     },
            { "content_hash",      { { "algorithm", "sha256" }, { "value", "fixture" } } },
            { "shards",            json::array({ {
                                       { "blob_file",    blob_path.filename().string()  },
                                       { "index_file",   index_path.filename().string() },
                                       { "shard_index",  0                              },
                                       { "layer_first",  0                              },
                                       { "layer_last",   0                              },
                                       { "group_count",  1                              },
                                       { "blob_bytes",   offset                         },
                                       { "content_hash", { { "algorithm", "sha256" }, { "value", "fixture" } } },
                                   } }) },
        };
        std::ofstream out(source_manifest);
        out << manifest.dump(2) << '\n';
    }
};

static wp_expert_shard::Options make_options(const Fixture & fixture, const fs::path & out_base, const std::string & layout) {
    wp_expert_shard::Options options;
    options.src_manifest = fixture.source_manifest;
    options.out_base     = out_base;
    options.expert_first = 0;
    options.expert_last  = 0;
    options.verify       = true;
    options.ml8_layout   = layout;
    return options;
}

// Same options as the data run, but with the --manifest-only flow (the library
// rejects --verify with manifest_only). The CLI runs this step separately after
// the data emission, and it verifies the sidecars that the data run wrote.
static wp_expert_shard::Options make_manifest_options(const Fixture & fixture, const fs::path & out_base, const std::string & layout) {
    wp_expert_shard::Options options = make_options(fixture, out_base, layout);
    options.verify                   = false;
    options.manifest_only            = true;
    return options;
}

static void test_moe_v1_transform(const fs::path & root) {
    std::printf("moe_v1 shard transform\n");
    Fixture fixture(root / "source", false);

    const fs::path legacy_base = root / "legacy" / "cut";
    const fs::path moe_base    = root / "moe" / "cut";
    wp_expert_shard::run(make_options(fixture, legacy_base, ""));
    wp_expert_shard::run(make_options(fixture, moe_base, "moe_v1"));
    wp_expert_shard::run(make_manifest_options(fixture, legacy_base, ""));
    wp_expert_shard::run(make_manifest_options(fixture, moe_base, "moe_v1"));

    const fs::path legacy_blob  = fs::path(legacy_base.string() + "-experts-00001-of-00001.wpb");
    const fs::path moe_blob     = fs::path(moe_base.string() + "-experts-00001-of-00001.wpb");
    const fs::path legacy_index = fs::path(legacy_base.string() + "-experts-00001-of-00001.wpi.json");
    const fs::path moe_index    = fs::path(moe_base.string() + "-experts-00001-of-00001.wpi.json");
    const fs::path legacy_man   = wp_expert_shard::output_manifest_path(legacy_base);
    const fs::path moe_man      = wp_expert_shard::output_manifest_path(moe_base);

    const std::vector<uint8_t> legacy_bytes = read_file(legacy_blob);
    const std::vector<uint8_t> moe_bytes    = read_file(moe_blob);
    const uint64_t             total        = 3 * ROLE_BYTES;

    check(legacy_bytes.size() == total, "legacy blob size equals source size");
    check(moe_bytes.size() == total, "moe_v1 blob size equals source size (offsets unchanged)");

    // Expected bytes: each member packed independently with the public packer.
    std::vector<uint8_t> expected(static_cast<size_t>(total));
    for (int m = 0; m < 3; ++m) {
        const std::vector<uint8_t> raw = make_member(m);
        ml8_moe_v1_pack(reinterpret_cast<const block_ml8_4 *>(raw.data()),
                        raw.data() + static_cast<size_t>(N) * KB * sizeof(block_ml8_4), K, N,
                        expected.data() + static_cast<size_t>(m) * ROLE_BYTES);
    }
    check(moe_bytes == expected, "moe_v1 blob bytes equal ml8_moe_v1_pack output for every member");
    check(moe_bytes != legacy_bytes, "moe_v1 blob differs from legacy blob");

    const json legacy_idx = read_json(legacy_index);
    const json moe_idx    = read_json(moe_index);
    check(!legacy_idx.contains("ml8_layout"), "legacy index has no ml8_layout key");
    check(moe_idx.value("ml8_layout", std::string()) == "moe_v1", "moe_v1 index records ml8_layout");

    bool offsets_match = true;
    for (size_t i = 0; i < 3; ++i) {
        const json & a = legacy_idx.at("groups").at(0).at("members").at(i);
        const json & b = moe_idx.at("groups").at(0).at("members").at(i);
        offsets_match = offsets_match && a.at("offset") == b.at("offset") && a.at("size") == b.at("size");
    }
    check(offsets_match, "moe_v1 member offsets and sizes equal legacy");

    check(legacy_idx.at("content_hash").at("value") != moe_idx.at("content_hash").at("value"),
          "moe_v1 group identity hash differs from legacy");

    const json legacy_manifest = read_json(legacy_man);
    const json moe_manifest    = read_json(moe_man);
    check(!legacy_manifest.contains("ml8_layout"), "legacy manifest has no ml8_layout key");
    check(moe_manifest.value("ml8_layout", std::string()) == "moe_v1", "moe_v1 manifest records ml8_layout");
    check(legacy_manifest.at("content_hash").at("value") != moe_manifest.at("content_hash").at("value"),
          "moe_v1 plan identity hash differs from legacy");
}

static void test_rejections(const fs::path & root) {
    std::printf("moe_v1 rejections\n");
    Fixture good(root / "source-ok", false);

    bool unknown_threw = false;
    try {
        wp_expert_shard::run(make_options(good, root / "bad-layout" / "cut", "moe_v2"));
    } catch (const std::exception &) {
        unknown_threw = true;
    }
    check(unknown_threw, "unknown layout name is rejected");

    Fixture no_lut(root / "source-nolut", true);
    bool nolut_threw = false;
    try {
        wp_expert_shard::run(make_options(no_lut, root / "nolut" / "cut", "moe_v1"));
    } catch (const std::exception &) {
        nolut_threw = true;
    }
    check(nolut_threw, "moe_v1 rejects a member without lut_bytes");
}

int main() {
    const fs::path root = fs::current_path() / "wp-shard-moe-v1-test";
    std::error_code ignored;
    fs::remove_all(root, ignored);
    fs::create_directories(root);

    try {
        test_moe_v1_transform(root);
        test_rejections(root);
    } catch (const std::exception & error) {
        std::printf("  FAIL unexpected exception: %s\n", error.what());
        ++g_fail;
    }

    fs::remove_all(root, ignored);
    std::printf("%s\n", g_fail == 0 ? "all moe_v1 shard checks passed" : "moe_v1 shard checks FAILED");
    return g_fail == 0 ? 0 : 1;
}
