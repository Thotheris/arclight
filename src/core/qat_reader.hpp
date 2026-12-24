#pragma once
#include "core/safetensors.hpp"

namespace ce {
struct QatLinear {
    uint32_t n, k;
    TensorView packed, scale, offset; // [N,K/2], [N,K/256], [N,K/256]
};
using QatLayers = std::map<std::string, QatLinear>;
Result<QatLayers> read_qat(const std::filesystem::path& dir, const Safetensors& files);
} // namespace ce
