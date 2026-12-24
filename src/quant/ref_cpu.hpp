#pragma once
#include "core/exl3_reader.hpp"
#include "core/qat_reader.hpp"
#include <array>

// Independent Run B oracles. Inputs are row-major [M,K], outputs [M,N].
// Tensor descriptors borrow the validated mappings returned by the readers.
namespace ce::ref_cpu {
using Matrix = std::vector<double>;
using Tile = std::array<double, 256>;
float from_bf16(uint16_t bits);
uint16_t to_bf16(double value);
double from_f16(uint16_t bits);
Matrix bf16_matmul(const TensorView& w, std::span<const double> x);

enum class QatMode { Naive, ExactSplit, A8Bf16 };
double qat_weight(const QatLinear& w, size_t n, size_t k);
Matrix qat_matmul(const QatLinear& w, std::span<const double> x, QatMode mode);

constexpr double mul1_scale = 4.0 * 1774 / 262144;
int8_t mul1_int8(uint16_t window);
uint16_t codebook_fp16(Exl3Codebook cb, uint16_t window);
Tile exl3_tile(const Exl3Linear& w, size_t tile_k, size_t tile_n, bool int8 = false);
// Unnormalized Sylvester butterflies. H(H(x)) = 128*x exactly for small integers.
void hadamard128(std::span<double> values);
Matrix exl3_matmul(const Exl3Linear& w, std::span<const double> x, bool int8 = false);
} // namespace ce::ref_cpu
