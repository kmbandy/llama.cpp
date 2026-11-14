// CPU-only unit tests for the expert placement file parser and the per-worker
// coverage it yields. No sockets, no shards, no backend.
#include "weight-pager/wp-placement.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// The invalid_argument message, or "" when the text parses.
std::string parse_error(const std::string & text) {
    try {
        (void) wp::parse_placement_text(text, "t.place");
    } catch (const std::invalid_argument & error) {
        return error.what();
    }
    return "";
}

// Layers 0 and 1, experts 0..3: eight pairs.
std::vector<wp::placement_key> small_universe() {
    std::vector<wp::placement_key> universe;
    for (int layer = 0; layer < 2; ++layer) {
        for (int expert = 0; expert < 4; ++expert) {
            universe.push_back({ layer, expert });
        }
    }
    return universe;
}

void test_parses_pairs_comments_and_blank_lines() {
    const wp::PlacementFile file = wp::parse_placement_text(
        "# header comment\n"
        "\n"
        "0 1 A        # hottest\n"
        "  0\t2   B  \r\n"
        "1 0 A\n",
        "t.place");
    require(file.owners.size() == 3, "expected three assignments");
    require(file.owners.at({ 0, 1 }) == "A", "pair (0,1) should belong to A");
    require(file.owners.at({ 0, 2 }) == "B", "pair (0,2) should belong to B");
    require(file.owners.at({ 1, 0 }) == "A", "pair (1,0) should belong to A");
}

void test_rejects_malformed_input() {
    const std::string cases[] = {
        "0 1\n",             // missing owner
        "0 1 A extra\n",     // trailing field
        "-1 0 A\n",          // negative layer
        "0 x A\n",           // non-numeric expert
        "0 1 A\n1 2\n",      // second line malformed
        "0 1 A\n0 1 B\n",    // repeated pair, different owner
        "0 1 A\n0 1 A\n",    // repeated pair, same owner
        "# only comments\n", // no assignments at all
    };
    for (const std::string & text : cases) {
        const std::string message = parse_error(text);
        require(!message.empty(), "malformed placement accepted: " + text);
        require(message.find("t.place") != std::string::npos,
                "error does not name the source: " + message);
    }
    const std::string second_line = parse_error("0 1 A\n1 2\n");
    require(second_line.find(":2:") != std::string::npos,
            "error does not name line 2: " + second_line);
}

void test_owned_pairs_without_default() {
    const wp::PlacementFile file = wp::parse_placement_text("0 0 A\n0 1 A\n1 3 B\n");
    const auto universe = small_universe();

    const auto a = wp::placement_owned_pairs(file, "A", /*is_default=*/false, universe);
    require(a.size() == 2 && a.count({ 0, 0 }) == 1 && a.count({ 0, 1 }) == 1,
            "A should own exactly its two listed pairs");

    // Without a default owner an unlisted pair is owned by nobody here. The
    // fleet-level dispatcher check is what turns that gap into an error.
    const auto b = wp::placement_owned_pairs(file, "B", /*is_default=*/false, universe);
    require(b.size() == 1 && b.count({ 1, 3 }) == 1, "B should own only (1,3)");

    const auto unassigned = wp::placement_unassigned_pairs(file, universe);
    require(unassigned.size() == 5, "eight pairs minus three listed should leave five unassigned");
}

void test_default_owner_takes_unlisted_pairs() {
    const wp::PlacementFile file = wp::parse_placement_text("0 0 A\n0 1 A\n1 3 B\n");
    const auto universe = small_universe();

    const auto b = wp::placement_owned_pairs(file, "B", /*is_default=*/true, universe);
    require(b.size() == 6, "B as default should own its one listed pair plus five unlisted");
    require(b.count({ 1, 3 }) == 1 && b.count({ 0, 2 }) == 1 && b.count({ 0, 0 }) == 0,
            "default owner must not take pairs the file assigns to another label");

    const auto a = wp::placement_owned_pairs(file, "A", /*is_default=*/false, universe);
    require(a.size() == 2 && b.size() + a.size() == universe.size(),
            "A and default-B must partition the universe");
    for (const wp::placement_key & key : a) {
        require(b.count(key) == 0, "A and default-B overlap");
    }
}

void test_coverage_layers_and_owns() {
    const wp::PlacementFile file = wp::parse_placement_text("0 2 A\n0 3 A\n4 0 A\n4 1 B\n");
    const std::vector<wp::placement_key> universe = { { 0, 2 }, { 0, 3 }, { 4, 0 }, { 4, 1 } };
    const wp::PlacementCoverage coverage =
        wp::placement_coverage_for(file, "A", /*is_default=*/false, universe);

    require(coverage.label == "A" && !coverage.is_default, "coverage lost its label");
    require(coverage.owns(0, 2) && coverage.owns(4, 0), "coverage must own its listed pairs");
    require(!coverage.owns(4, 1), "coverage must not own another label's pair");
    require(!coverage.owns(0, 0), "coverage must not own a pair outside the file");
    const std::vector<int> layers = coverage.layers();
    require(layers.size() == 2 && layers[0] == 0 && layers[1] == 4,
            "coverage layers should be the sorted layers with owned pairs");
}

void test_coverage_rejects_empty_owner() {
    const wp::PlacementFile file = wp::parse_placement_text("0 0 A\n");
    const std::vector<wp::placement_key> universe = { { 0, 0 } };
    bool rejected = false;
    try {
        (void) wp::placement_coverage_for(file, "nobody", /*is_default=*/false, universe);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "a label that owns no pair must be rejected at startup");
}

} // namespace

int main() {
    try {
        test_parses_pairs_comments_and_blank_lines();
        test_rejects_malformed_input();
        test_owned_pairs_without_default();
        test_default_owner_takes_unlisted_pairs();
        test_coverage_layers_and_owns();
        test_coverage_rejects_empty_owner();
        std::cout << "test-wp-placement: all tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "test-wp-placement: " << error.what() << '\n';
        return 1;
    }
}
