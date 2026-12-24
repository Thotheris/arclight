#include "serve/sampler_dyn.hpp"

#include <algorithm>
#include <cmath>

namespace ce::serve {
namespace {

double adjust(const DynTempConfig &c, double h, double v) {
    if (!c.enabled || !(c.base_temp > 0) || !(c.min_temp >= 0 && c.max_temp >= c.min_temp) ||
        !std::isfinite(c.max_temp))
        return c.base_temp;
    double t = std::clamp(c.base_temp, c.min_temp, c.max_temp);
    if (h < c.low_entropy) return std::lerp(c.min_temp, t, h / c.low_entropy);
    if (v > c.high_varentropy && c.high_varentropy >= 0 && c.high_entropy > 0) {
        // Saturate at a quarter of the available headroom. Above the
        // entropy knee, attenuate the lift even for a very heavy tail.
        double lift = (1 - c.high_varentropy / v) * (c.high_entropy / std::max(h, c.high_entropy));
        t = std::lerp(t, c.max_temp, 0.25 * lift);
    }
    return std::clamp(t, c.min_temp, c.max_temp);
}

EntropyStats compute(auto row, const DynTempConfig &cfg, auto logit) {
    EntropyStats fallback{0, 0, cfg.base_temp};
    if (row.empty()) return fallback;
    double peak = logit(row.front());
    for (auto &entry : row) {
        double x = logit(entry);
        if (!std::isfinite(x)) return fallback;
        peak = std::max(peak, x);
    }
    // Center before forming moments. log1p retains the small tail of a
    // nearly deterministic distribution. O(1) scratch, two exp passes.
    double tail = 0, first = 0;
    bool skipped_peak = false;
    for (auto &entry : row) {
        double d = peak - logit(entry);
        if (d == 0 && !skipped_peak) {
            skipped_peak = true;
            continue;
        }
        double w = std::exp(-d);
        tail += w;
        first += w * d;
    }
    double mean = first / (1 + tail);
    double h = std::log1p(tail) + mean;
    double variance = 0;
    for (auto &entry : row) {
        double d = peak - logit(entry);
        variance += std::exp(-d) * (d - mean) * (d - mean);
    }
    double v = variance / (1 + tail);
    return {h, v, adjust(cfg, h, v)};
}

} // namespace

EntropyStats dynamic_temperature(std::span<const float> logits, const DynTempConfig &cfg) {
    return compute(logits, cfg, [](float x) { return double(x); });
}

EntropyStats dynamic_temperature(std::span<const LogitId> top, const DynTempConfig &cfg) {
    return compute(top, cfg, [](LogitId x) { return double(x.first); });
}

} // namespace ce::serve
