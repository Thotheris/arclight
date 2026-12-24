#include "model/dflash2.hpp"
#include "model/glimmer_runner.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ce {
namespace {
constexpr uint32_t V = 202048;
void require(bool b, const char *msg) {
    if (!b)
        throw std::invalid_argument(msg);
}
uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
int draw(size_t size, uint64_t pos, const TargetSampling &s, auto value, auto id_of) {
    auto cap = [&](float v) {
        require(!std::isnan(v), "NaN target logit");
        return s.already_softcapped ? v : 20.f * std::tanh((v * .19611613513818404f) / 20.f);
    };
    if (s.temperature == 0) {
        float best = cap(value(0));
        int id = 0;
        for (size_t i = 1; i < size; ++i) {
            float x = cap(value(i));
            if (x > best) {
                best = x;
                id = i;
            }
        }
        return id_of(id);
    }
    std::vector<double> logits(size);
    std::vector<int> ids(size);
    std::iota(ids.begin(), ids.end(), 0);
    for (size_t i = 0; i < size; ++i)
        logits[i] = double(cap(value(i))) / s.temperature;
    auto better = [&](int a, int b) {
        return logits[a] == logits[b] ? id_of(a) < id_of(b) : logits[a] > logits[b];
    };
    if (s.top_k && s.top_k < ids.size()) {
        std::nth_element(ids.begin(), ids.begin() + s.top_k, ids.end(), better);
        ids.resize(s.top_k);
    }
    if (s.top_p < 1) {
        std::sort(ids.begin(), ids.end(), better);
        double sum = 0, cumulative = 0;
        for (auto i : ids)
            sum += std::exp(logits[i] - logits[ids.front()]);
        size_t count = 0;
        do {
            cumulative += std::exp(logits[ids[count++]] - logits[ids.front()]);
        } while (count < ids.size() && cumulative < s.top_p * sum);
        ids.resize(count);
    }
    // The normalizing log constant cancels in the argmax.
    for (auto i : ids)
        logits[i] -= std::log(-std::log(uniform01(s.key, pos, id_of(i))));
    return id_of(*std::min_element(ids.begin(), ids.end(), better));
}
VerifiedPath traverse(const WideTreePlan &tree, uint64_t anchor_pos, auto next) {
    VerifiedPath out;
    uint32_t node = 0;
    for (;;) {
        out.path[out.keep] = node;
        int token = next(node, anchor_pos + out.keep + 1);
        out.emitted[out.keep++] = token;
        out.eos = token == 200001 || token == 200008;
        if (out.eos)
            break;
        uint32_t child = node + 1;
        while (child < tree.m && (tree.parent[child] != int(node) || tree.tokens[child] != token))
            ++child;
        if (child == tree.m)
            break;
        node = child;
    }
    return out;
}
} // namespace
double uniform01(DraftKey key, uint64_t pos, uint32_t id) {
    auto x = mix64(mix64(mix64(key.seed) ^ key.request_id) ^ pos);
    return (double(mix64(x ^ id) >> 12) + .5) * 0x1p-52;
}
VerifiedPath verify_tree_exact(const WideTreePlan &tree, std::span<const float> logits, uint32_t vocab,
                               uint64_t anchor_pos, const TargetSampling &s, uint32_t pitch) {
    if (!pitch)
        pitch = vocab;
    require(tree.validate() && vocab && vocab <= V && pitch >= vocab &&
                logits.size() >= size_t(tree.m - 1) * pitch + vocab && std::isfinite(s.temperature) &&
                s.temperature >= 0 && s.top_p > 0 && s.top_p <= 1,
            "invalid target verification inputs");
    return traverse(tree, anchor_pos, [&](uint32_t node, uint64_t pos) {
        auto row = logits.subspan(size_t(node) * pitch, vocab);
        return draw(vocab, pos, s, [&](int i) { return row[i]; }, [](int i) { return i; });
    });
}

int32_t target_draw(const Prediction &row, uint64_t pos, const TargetSampling &options) {
    auto s = options;
    if (options.temperature_for_row)
        s.temperature = options.temperature_for_row(row);
    require(std::isfinite(s.temperature) && s.temperature >= 0 && s.top_p > 0 && s.top_p <= 1,
            "invalid target sampling");
    s.already_softcapped = true;
    if (!s.temperature) {
        require(!std::isnan(row.top.front().value), "NaN target logit");
        if (!row.logits.empty())
            for (float v : row.logits)
                require(!std::isnan(v), "NaN target logit");
        return row.top.front().token_id;
    }
    if (s.top_k && s.top_k <= row.top.size())
        return draw(
            s.top_k, pos, s, [&](int i) { return row.top[i].value; },
            [&](int i) { return row.top[i].token_id; });
    require(!row.logits.empty(), "full logits required for unbounded sampling");
    return draw(row.logits.size(), pos, s, [&](int i) { return row.logits[i]; }, [](int i) { return i; });
}

VerifiedPath verify_tree_exact(const WideTreePlan &tree, std::span<const Prediction> rows,
                               uint64_t anchor_pos, const TargetSampling &s) {
    require(tree.validate() && rows.size() == tree.m, "invalid target predictions");
    return traverse(tree, anchor_pos,
                    [&](uint32_t node, uint64_t pos) { return target_draw(rows[node], pos, s); });
}
} // namespace ce
