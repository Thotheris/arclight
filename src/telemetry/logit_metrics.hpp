#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace ce {
struct LogitMetrics {
    double kl, reference_nll, candidate_nll;
    uint32_t reference_top, candidate_top;
    unsigned overlap;
};

inline LogitMetrics compare_logits(const auto &a, const auto &b, uint32_t ref) {
    if (a.size() != b.size() || a.size() < 5 || ref >= a.size())
        throw std::invalid_argument("invalid vocabulary or reference token");
    auto log_z = [](const auto &x) {
        double peak = *std::max_element(x.begin(), x.end()), sum = 0;
        for (double v : x) {
            if (!std::isfinite(v))
                throw std::invalid_argument("non-finite logits");
            sum += std::exp(v - peak);
        }
        return peak + std::log(sum);
    };
    auto top5 = [](const auto &x) {
        std::vector<uint32_t> ids(x.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
                          [&](auto i, auto j) { return x[i] == x[j] ? i < j : x[i] > x[j]; });
        ids.resize(5);
        return ids;
    };
    auto z = log_z(a), w = log_z(b);
    double kl = 0;
    for (size_t i = 0; i < a.size(); i++)
        kl += std::exp(a[i] - z) * ((a[i] - z) - (b[i] - w));
    auto x = top5(a), y = top5(b);
    unsigned overlap = 0;
    for (auto id : x)
        overlap += std::count(y.begin(), y.end(), id);
    return {kl, z - a[ref], w - b[ref], x[0], y[0], overlap};
}
} // namespace ce
