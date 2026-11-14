#pragma once

// Placement file: which expert worker serves which (layer, expert) pair.
//
// Text format, one assignment per line:
//
//     layer expert owner
//
// `layer` and `expert` are non-negative decimal integers, `owner` is a worker
// label (no whitespace). `#` starts a comment that runs to the end of the line;
// blank lines are ignored. A pair may appear at most once. Pairs the file does
// not mention belong to the single worker started with --placement-default.

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace wp {

using placement_key = std::pair<int, int>; // (layer, expert)

struct PlacementFile {
    std::map<placement_key, std::string> owners;
};

// Throws std::invalid_argument naming `source` and the 1-based line number on
// any malformed line, a repeated pair, or a file with no assignments.
PlacementFile parse_placement_text(const std::string & text, const std::string & source = "placement");
PlacementFile load_placement_file(const std::string & path);

// Pairs of `universe` that `label` serves: every universe pair the file assigns
// to `label`, plus -- only when `is_default` -- every universe pair the file
// assigns to nobody.
std::set<placement_key> placement_owned_pairs(
        const PlacementFile & file,
        const std::string & label,
        bool is_default,
        const std::vector<placement_key> & universe);

// Universe pairs the file assigns to nobody. Non-empty means a default owner
// is required; the dispatcher's init coverage check enforces that fleet-wide.
std::vector<placement_key> placement_unassigned_pairs(
        const PlacementFile & file,
        const std::vector<placement_key> & universe);

// What one expert worker serves under a placement. `owned` is the exact set
// of pairs it advertises in HELLO and accepts in dispatch.
struct PlacementCoverage {
    std::string label;
    bool        is_default = false;
    std::set<placement_key> owned;

    bool owns(int layer, int expert) const {
        return owned.count({ layer, expert }) != 0;
    }
    // Sorted, unique layers that have at least one owned pair.
    std::vector<int> layers() const;
};

// Builds the coverage for `label` over `universe`. Throws std::invalid_argument
// when the worker would own nothing, so a mislabelled worker fails at startup
// rather than advertising an empty set.
PlacementCoverage placement_coverage_for(
        const PlacementFile & file,
        const std::string & label,
        bool is_default,
        const std::vector<placement_key> & universe);

} // namespace wp
