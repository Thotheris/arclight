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
    latest_used = 0;
    history.clear();
    previous.clear();
    rate = 1;
    diverged = false;
}
void SuffixCache::rehash_latest(size_t new_cap) {
    std::vector<Slot> next(new_cap);
    const size_t mask = new_cap - 1;
    for (const auto &s : latest) {
        if (!s.value) continue;
        size_t idx = size_t(s.key) & mask;
        while (next[idx].value) idx = (idx + 1) & mask;
        next[idx] = s;
    }
    latest = std::move(next);
}
uint32_t &SuffixCache::latest_slot(uint64_t hash) {
    if (latest.empty())
        latest.resize(256);
    else if ((latest_used + 1) * 10 >= latest.size() * 6)
        rehash_latest(latest.size() * 2);
    const size_t mask = latest.size() - 1;
    size_t idx = size_t(hash) & mask;
    for (;;) {
        auto &s = latest[idx];
        if (!s.value) {
            s.key = hash;
            ++latest_used;
            return s.value;
        }
        if (s.key == hash) return s.value;
        idx = (idx + 1) & mask;
    }
}
void SuffixCache::append(std::span<const int32_t> committed) {
    if (committed.size() > UINT32_MAX - history.size())
        throw std::length_error("suffix history overflow");
    if (committed.empty()) return;
    const size_t target = history.size() + committed.size();
    history.reserve(target);
    previous.reserve(target);
    if (target >= minimum) {
        size_t need = 256;
        const size_t expected = latest_used + committed.size();
        while (expected * 10 >= need * 6) need <<= 1;
        if (need > latest.size()) rehash_latest(need);
    }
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
        auto &head = latest_slot(hash);
        previous.push_back(head);
        head = end;
    }
}
void SuffixCache::append(std::span<const uint32_t> committed) {
    if (committed.size() > UINT32_MAX - history.size())
        throw std::length_error("suffix history overflow");
    if (committed.empty()) return;
    const size_t target = history.size() + committed.size();
    history.reserve(target);
    previous.reserve(target);
    if (target >= minimum) {
        size_t need = 256;
        const size_t expected = latest_used + committed.size();
        while (expected * 10 >= need * 6) need <<= 1;
        if (need > latest.size()) rehash_latest(need);
    }
    for (auto raw : committed) {
        history.push_back(static_cast<int32_t>(raw));
        uint32_t end = history.size();
        if (end < minimum) {
            previous.push_back(0);
            continue;
        }
        uint64_t hash = 14695981039346656037ull;
        for (uint32_t j = end - minimum; j < end; ++j)
            hash = (hash ^ uint32_t(history[j])) * 1099511628211ull;
        auto &head = latest_slot(hash);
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
