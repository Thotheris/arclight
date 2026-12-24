#pragma once
#include "ce/spec_tree.hpp"
#include <array>
#include <span>
#include <unordered_map>
#include <vector>

namespace ce {
// History includes the current anchor. Copy candidates exclude it. Linear
// bypass uses a separate target batch because tree depth is capped at 15.
class SuffixCache {
  public:
    struct Copy {
        std::array<int32_t, 31> tokens{};
        uint32_t matched = 0, count = 0;
        bool bypass = false;
        std::span<const int32_t> candidates() const { return {tokens.data(), count}; }
    };
    explicit SuffixCache(uint32_t min_match_len = 6);
    void clear();
    void append(std::span<const int32_t> committed);
    Copy lookup() const;
    // Record survival of the copy branch only (anchor and bonus excluded).
    void observe(uint32_t proposed, uint32_t accepted);
    double survival() const { return rate; }
    // Preserve the width budget, replacing trailing leaves as needed.
    static void merge(WideTreePlan &, std::span<const int32_t> candidates);

  private:
    uint32_t minimum;
    std::vector<int32_t> history;
    std::unordered_map<uint64_t, uint32_t> latest;
    std::vector<uint32_t> previous;
    double rate = 1;
    bool diverged = false;
};
} // namespace ce
