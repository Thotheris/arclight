#include "telemetry/logit_metrics.hpp"
#include <iostream>
int main() {
    std::array<float, 6> a = {0, 0, 0, 0, 0, 0}, b = {0, 0, 0, 0, 0, 1};
    auto same = ce::compare_logits(a, a, 0);
    if (same.kl != 0 || same.overlap != 5 || same.reference_top != 0)
        return 1;
    auto m = ce::compare_logits(a, b, 0);
    auto delta = std::log((5 + std::exp(1.0)) / 6);
    if (std::abs(m.kl - (delta - 1. / 6)) > 1e-12 ||
        std::abs(m.candidate_nll - m.reference_nll - delta) > 1e-12 || m.overlap != 4 ||
        m.candidate_top != 5)
        return 1;
    b[4] = NAN;
    try {
        ce::compare_logits(a, b, 0);
        return 1;
    } catch (const std::invalid_argument &) {
    }
    try {
        ce::compare_logits(a, a, 6);
        return 1;
    } catch (const std::invalid_argument &) {
    }
}
