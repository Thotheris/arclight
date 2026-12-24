#pragma once

#include <cstdint>
#include <span>
#include <utility>

namespace ce::serve {

struct DynTempConfig {
    bool enabled = false;
    double base_temp = 1.0;
    double min_temp = 0.2;
    double max_temp = 1.5;
    double low_entropy = 0.35;
    double high_entropy = 2.0;
    double high_varentropy = 1.5;
};

struct EntropyStats {
    double entropy = 0.0;
    double varentropy = 0.0;
    double effective_temp = 0.0;
};

// Inputs are final (already softcapped), untempered logits. Top-K statistics
// describe the conditional distribution on the supplied candidates.
using LogitId = std::pair<float, int32_t>;
[[nodiscard]] EntropyStats dynamic_temperature(std::span<const float> logits, const DynTempConfig &cfg);
[[nodiscard]] EntropyStats dynamic_temperature(std::span<const LogitId> top, const DynTempConfig &cfg);

} // namespace ce::serve
