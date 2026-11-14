#include "wp-placement.h"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace wp {

namespace {

[[noreturn]] void fail_line(const std::string & source, size_t line_number, const std::string & why) {
    throw std::invalid_argument(source + ":" + std::to_string(line_number) + ": " + why);
}

// Non-negative decimal integer, no sign, no whitespace, fits in int.
bool parse_index(const std::string & text, int & out) {
    if (text.empty() || text.size() > 9) {
        return false;
    }
    long long value = 0;
    for (char c : text) {
        if (!std::isdigit((unsigned char) c)) {
            return false;
        }
        value = value * 10 + (c - '0');
    }
    out = (int) value;
    return true;
}

std::string trim(const std::string & text) {
    const size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) {
        return std::string();
    }
    const size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

} // namespace

PlacementFile parse_placement_text(const std::string & text, const std::string & source) {
    PlacementFile file;
    std::istringstream input(text);
    std::string line;
    size_t line_number = 0;
    while (std::getline(input, line)) {
        ++line_number;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) {
            line.resize(hash);
        }
        line = trim(line);
        if (line.empty()) {
            continue;
        }
        std::istringstream fields(line);
        std::string layer_text;
        std::string expert_text;
        std::string owner;
        std::string extra;
        if (!(fields >> layer_text >> expert_text >> owner) || (fields >> extra)) {
            fail_line(source, line_number, "expected 'layer expert owner'");
        }
        int layer = -1;
        int expert = -1;
        if (!parse_index(layer_text, layer)) {
            fail_line(source, line_number, "layer '" + layer_text + "' is not a non-negative integer");
        }
        if (!parse_index(expert_text, expert)) {
            fail_line(source, line_number, "expert '" + expert_text + "' is not a non-negative integer");
        }
        const placement_key key{ layer, expert };
        if (!file.owners.emplace(key, owner).second) {
            fail_line(source, line_number,
                      "pair " + std::to_string(layer) + " " + std::to_string(expert) +
                      " is assigned more than once");
        }
    }
    if (file.owners.empty()) {
        throw std::invalid_argument(source + ": no assignments");
    }
    return file;
}

PlacementFile load_placement_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::invalid_argument("failed to open placement file: " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return parse_placement_text(buffer.str(), path);
}

std::set<placement_key> placement_owned_pairs(
        const PlacementFile & file,
        const std::string & label,
        bool is_default,
        const std::vector<placement_key> & universe) {
    std::set<placement_key> owned;
    for (const placement_key & key : universe) {
        const auto it = file.owners.find(key);
        if (it == file.owners.end()) {
            if (is_default) {
                owned.insert(key);
            }
        } else if (it->second == label) {
            owned.insert(key);
        }
    }
    return owned;
}

std::vector<placement_key> placement_unassigned_pairs(
        const PlacementFile & file,
        const std::vector<placement_key> & universe) {
    std::vector<placement_key> unassigned;
    for (const placement_key & key : universe) {
        if (file.owners.find(key) == file.owners.end()) {
            unassigned.push_back(key);
        }
    }
    return unassigned;
}

std::vector<int> PlacementCoverage::layers() const {
    std::vector<int> out;
    for (const placement_key & key : owned) {
        if (out.empty() || out.back() != key.first) {
            out.push_back(key.first);
        }
    }
    return out;
}

PlacementCoverage placement_coverage_for(
        const PlacementFile & file,
        const std::string & label,
        bool is_default,
        const std::vector<placement_key> & universe) {
    PlacementCoverage coverage;
    coverage.label      = label;
    coverage.is_default = is_default;
    coverage.owned      = placement_owned_pairs(file, label, is_default, universe);
    if (coverage.owned.empty()) {
        throw std::invalid_argument(
            "placement owner '" + label + "' serves no (layer, expert) pairs of this shard set" +
            (is_default ? std::string() : std::string(" (and is not --placement-default)")));
    }
    return coverage;
}

} // namespace wp
