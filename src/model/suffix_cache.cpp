#include "model/suffix_cache.hpp"
#include <algorithm>
#include <stdexcept>

namespace ce {
SuffixCache::SuffixCache(uint32_t min_match_len) : minimum(min_match_len) {
    if (minimum < 4 || minimum > 8)
        throw std::invalid_argument("suffix minimum outside [4,8]");
}
void SuffixCache::clear() {
    latest.clear();
    history.clear();
    previous.clear();
    rate = 1;
    diverged = false;
}
void SuffixCache::append(std::span<const int32_t> committed) {
    if (committed.size() > UINT32_MAX - history.size())
        throw std::length_error("suffix history overflow");
    for (auto token : committed) {
        history.push_back(token);
        uint32_t end = history.size();
        if (end < minimum) {
            previous.push_back(0);
            continue;
        }
        uint64_t hash = 14695981039346656037ull;
        for (uint32_t j = end - minimum; j < end; ++j)
            hash = (hash ^ uint32_t(history[j])) * 1099511628211ull;
        auto &head = latest[hash];
        previous.push_back(head);
        head = end;
    }
}
SuffixCache::Copy SuffixCache::lookup() const {
    Copy result;
    uint32_t n = history.size(), source = 0;
    if (n <= minimum)
        return result;
    // Check the 128 most recent occurrences. Compare tokens all the way
    // back, including the hashed key, so even adversarial collisions lose.
    unsigned budget = 128;
    for (uint32_t end = previous.back(); end && budget--; end = previous[end - 1]) {
        if (end <= result.matched)
            break;
        uint32_t len = 0;
        while (len < end && history[end - 1 - len] == history[n - 1 - len])
            ++len;
        if (len >= minimum && len > result.matched) {
            result.matched = len;
            source = end;
        }
    }
    if (!source)
        return result;
    uint32_t available = n - source;
    if (!diverged && rate >= .8 && result.matched >= 16 && available >= 15) {
        result.bypass = true;
        result.count = available >= 31 && result.matched >= 32   ? 31
                       : available >= 23 && result.matched >= 24 ? 23
                                                                 : 15;
    } else {
        result.count = std::min(available, diverged || rate < .5 ? 2u : std::min(8u, result.matched / 2));
    }
    std::copy_n(history.begin() + source, result.count, result.tokens.begin());
    return result;
}
void SuffixCache::observe(uint32_t proposed, uint32_t accepted) {
    if (!proposed || accepted > proposed)
        throw std::invalid_argument("invalid suffix feedback");
    rate = .75 * rate + .25 * double(accepted) / proposed;
    diverged = accepted < proposed;
}

void SuffixCache::merge(WideTreePlan &tree, std::span<const int32_t> copy) {
    if (!tree.validate())
        throw std::invalid_argument("invalid draft tree");
    // Mark the shared prefix and reserve nodes for its continuation. Drop
    // leaves in reverse preorder, never an ancestor of a retained node.
    uint32_t parent = 0, shared = 0, protect = 1;
    copy = copy.first(std::min<size_t>({copy.size(), kMaxTreeDepth, tree.m - 1}));
    for (auto token : copy) {
        uint32_t i = parent + 1;
        while (i < tree.m && (tree.parent[i] != int(parent) || tree.tokens[i] != token))
            ++i;
        if (i == tree.m)
            break;
        parent = i;
        protect |= 1u << i;
        ++shared;
    }
    copy = copy.subspan(shared);
    if (copy.empty())
        return;
    uint32_t drop = 0, left = copy.size();
    for (uint32_t i = tree.m - 1; left; --i)
        if (!(protect & (1u << i))) {
            drop |= 1u << i;
            --left;
        }
    WideTreePlan out = tree;
    out.m = 1;
    auto add = [&](uint32_t p, int token) {
        uint32_t j = out.m++;
        out.parent[j] = p;
        out.tokens[j] = token;
        out.depth[j] = out.depth[p] + 1;
        out.anc_mask[j] = out.anc_mask[p] | (1u << j);
        return j;
    };
    auto visit = [&](auto &self, uint32_t old, uint32_t row) -> void {
        for (uint32_t i = old + 1; i < tree.m; ++i)
            if (tree.parent[i] == int(old) && !(drop & (1u << i)))
                self(self, i, add(row, tree.tokens[i]));
        if (old == parent)
            for (auto token : copy)
                row = add(row, token);
    };
    visit(visit, 0, 0);
    tree = out;
}
} // namespace ce
