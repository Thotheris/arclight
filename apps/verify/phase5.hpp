#pragma once
#include "model/glimmer_weights.hpp"
#include "text/tokenizer.hpp"

namespace ce {
void phase5(std::string_view mode, GlimmerWeights &, const text::Tokenizer &,
            const std::filesystem::path &drafter, const std::filesystem::path &spill, unsigned sessions);
} // namespace ce
