#pragma once
#include "core/safetensors.hpp"
#include "ce/quant_backend.hpp"

namespace ce {
struct Exl3Linear {
    uint32_t n, k; // physical, including H128 padding
    unsigned bits;
    bool half_bit;
    Exl3Codebook codebook;
    TensorView trellis, su, sv; // I16 packed signs or F16 channel multipliers
    double bpw() const { return bits + (half_bit ? 0.5 : 0); }
};
using Exl3Layers = std::map<std::string, Exl3Linear>;
Result<Exl3Layers> read_exl3(const std::filesystem::path& dir, const Safetensors& files);
} // namespace ce
