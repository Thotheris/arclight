#pragma once
#include "model/glimmer_weights.hpp"
#include "quant/ref_cpu.hpp"
#include "ce/model_config.hpp"

namespace ce::ref_cpu {
// Independent teacher-forced CPU forward. The layer entry point also accepts
// a fixed residual from a capture to distinguish drift from a local error.
struct GlimmerReference {
    const Manifest &m;
    KvFormat format;
    // Optional device rounding for fixed-input comparisons only. Projections
    // still decode the original file on CPU and accumulate in binary64.
    bool fp32_seams = false;
    Matrix embed(std::span<const uint32_t>) const;
    Matrix layer(unsigned, Matrix residual) const;
    Matrix logits(std::span<const double> residual, uint32_t vocab = 202048) const;
};
} // namespace ce::ref_cpu
