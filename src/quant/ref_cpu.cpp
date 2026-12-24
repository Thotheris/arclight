#include "quant/ref_cpu.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ce::ref_cpu {
namespace {
uint16_t word(const TensorView& t, size_t index) {
    uint16_t v;
    std::memcpy(&v, t.bytes.data() + index * 2, 2);
    return v;
}
// One RNE step from binary64, including subnormals. Avoid double rounding via FP32.
template <unsigned Fraction, unsigned Bias> uint16_t round16(double value) {
    uint64_t raw = std::bit_cast<uint64_t>(value);
    unsigned sign = (raw >> 63) << 15;
    constexpr unsigned infinity = (2 * Bias + 1) << Fraction;
    int exponent = int((raw >> 52) & 2047) - 1023;
    auto mantissa = raw & ((1ULL << 52) - 1);
    if (exponent == 1024) return sign | infinity | (mantissa ? (1u << (Fraction - 1)) : 0);
    if (exponent > int(Bias)) return sign | infinity;
    int biased = exponent + int(Bias);
    if (biased < -int(Fraction)) return sign;
    unsigned shift = 52 - Fraction + std::max(0, 1 - biased);
    mantissa |= 1ULL << 52;
    auto halfway = 1ULL << (shift - 1);
    auto rounded = (mantissa + halfway - 1 + ((mantissa >> shift) & 1)) >> shift;
    return sign | ((std::max(0, biased - 1) << Fraction) + rounded);
}
size_t rows(std::span<const double> x, size_t k, size_t n) {
    if (!k || !n || x.size() % k || x.size() / k > SIZE_MAX / n)
        throw std::invalid_argument("invalid matmul dimensions");
    return x.size() / k;
}
int byte_sum(uint16_t window) {
    uint32_t p = window * kExl3Mul1Marker;
    return (p & 255) + ((p >> 8) & 255) + ((p >> 16) & 255) + (p >> 24);
}
double channel(const TensorView& s, size_t i) {
    if (s.dtype == "F16") return from_f16(word(s, i));
    return 1 - 2 * ((word(s, i / 16) >> (i % 16)) & 1);
}
int q4(const QatLinear& w, size_t row, size_t col) {
    return (w.packed.bytes[(row * w.k + col) / 2] >> ((col % 2) * 4)) & 15;
}
double bf(double x) {
    return from_bf16(to_bf16(x));
}
} // namespace
float from_bf16(uint16_t bits) {
    return std::bit_cast<float>(uint32_t(bits) << 16);
}
uint16_t to_bf16(double v) {
    return round16<7, 127>(v);
}
double from_f16(uint16_t bits) {
    unsigned sign = uint32_t(bits & 0x8000) << 16;
    unsigned e = (bits >> 10) & 31, mantissa = bits & 1023;
    if (!e) return (sign ? -1.0 : 1.0) * mantissa * 0x1p-24;
    return std::bit_cast<float>(sign | ((e == 31 ? 255 : e + 112) << 23) | (mantissa << 13));
}
Matrix bf16_matmul(const TensorView& w, std::span<const double> x) {
    if (w.dtype != "BF16" || w.shape.size() != 2) throw std::invalid_argument("expected BF16 [N,K]");
    auto n = w.shape[0], k = w.shape[1], m = rows(x, k, n);
    if (n > SIZE_MAX / 2 / k || w.bytes.size() != 2 * n * k)
        throw std::invalid_argument("bad BF16 payload");
    Matrix y(m * n);
    for (size_t r = 0; r < m; r++)
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < k; j++)
                y[r * n + i] += x[r * k + j] * from_bf16(word(w, i * k + j));
    return y;
}
double qat_weight(const QatLinear& w, size_t n, size_t k) {
    if (n >= w.n || k >= w.k) throw std::out_of_range("QAT coordinate");
    auto group = (n * w.k + k) / 256;
    return (q4(w, n, k) + from_f16(word(w.offset, group))) * from_f16(word(w.scale, group));
}
Matrix qat_matmul(const QatLinear& w, std::span<const double> x, QatMode mode) {
    auto m = rows(x, w.k, w.n);
    Matrix y(m * w.n);
    for (size_t r = 0; r < m; r++) {
        for (size_t g = 0; g < w.k; g += 256) {
            auto a = x.subspan(r * w.k + g, 256);
            double sum = 0, amax = 0;
            std::array<int8_t, 256> act{};
            for (double v : a) {
                if (mode == QatMode::A8Bf16) v = bf(v);
                sum += v;
                amax = std::max(amax, std::abs(v));
            }
            if (mode == QatMode::A8Bf16 && amax > 0 && std::isfinite(sum))
                for (size_t j = 0; j < 256; j++)
                    act[j] = int8_t(std::nearbyint(bf(a[j]) * 127 / amax));
            for (size_t i = 0; i < w.n; i++) {
                auto group = (i * w.k + g) / 256;
                double scale = from_f16(word(w.scale, group)), offset = from_f16(word(w.offset, group));
                double& out = y[r * w.n + i];
                if (mode == QatMode::Naive) {
                    for (size_t j = 0; j < 256; j++)
                        out += a[j] * qat_weight(w, i, g + j);
                    continue;
                }
                int32_t dot = 0;
                double exact = 0;
                for (size_t j = 0; j < 256; j++) {
                    int nibble = q4(w, i, g + j) ^ 8;
                    int s4 = nibble >= 8 ? nibble - 16 : nibble;
                    if (mode == QatMode::A8Bf16)
                        dot += s4 * act[j];
                    else
                        exact += a[j] * s4;
                }
                double corr = (offset + 8) * scale;
                if (mode == QatMode::A8Bf16)
                    out += dot * (amax / 127) * scale + bf(sum) * bf(corr);
                else
                    out += exact * scale + sum * corr;
            }
        }
    }
    return y;
}
int8_t mul1_int8(uint16_t window) {
    return int8_t((byte_sum(window) - 509) >> 2);
}
uint16_t codebook_fp16(Exl3Codebook cb, uint16_t window) {
    if (cb == Exl3Codebook::Mul1)
        return round16<10, 15>((1024 + byte_sum(window)) * from_f16(0x1eee) + from_f16(0xc931));
    uint32_t x = cb == Exl3Codebook::Mcg ? window * kExl3McgMarker : window * 89226354u + 64248484u;
    x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
    return round16<10, 15>(from_f16(uint16_t(x)) + from_f16(x >> 16));
}
Tile exl3_tile(const Exl3Linear& w, size_t tk, size_t tn, bool int8) {
    if (tk >= w.k / 16 || tn >= w.n / 16) throw std::out_of_range("EXL3 tile");
    if (int8 && w.codebook != Exl3Codebook::Mul1) throw std::invalid_argument("INT8 requires mul1");
    size_t rate2 = 2 * w.bits + w.half_bit, words = rate2 * 8;
    auto base = (tk * (w.n / 16) + tn) * words;
    // pack.cu SWAP16 places the first MSB-first half at the odd u16 address.
    auto get = [&](size_t i) { return uint32_t(word(w.trellis, base + ((i % words) ^ 1))); };
    Tile tile;
    for (unsigned p = 0; p < 256; p++) {
        // E(p) includes floor((p+1)/2) extra bits for odd positions.
        auto end = (p + 1) * rate2 / 2;
        auto start = end + 16 * words - 16;
        auto pair = (get(start / 16) << 16) | get(start / 16 + 1);
        uint16_t window = pair >> (16 - start % 16);
        unsigned lane = p / 8;
        unsigned k = 2 * (lane % 4) + (p & 1) + 4 * (p & 2);
        unsigned n = lane / 4 + 2 * (p & 4);
        tile[k * 16 + n] =
            int8 ? mul1_int8(window) * mul1_scale : from_f16(codebook_fp16(w.codebook, window));
    }
    return tile;
}
void hadamard128(std::span<double> values) {
    if (values.size() % 128) throw std::invalid_argument("expected whole H128 blocks");
    for (size_t step = 1; step < 128; step *= 2)
        for (size_t i = 0; i < values.size(); i += 2 * step)
            for (size_t j = i; j < i + step; j++) {
                auto a = values[j], b = values[j + step];
                values[j] = a + b;
                values[j + step] = a - b;
            }
}
Matrix exl3_matmul(const Exl3Linear& w, std::span<const double> x, bool int8) {
    auto m = rows(x, w.k, w.n);
    Matrix a(x.begin(), x.end()), y(m * w.n);
    for (size_t j = 0; j < a.size(); j++)
        a[j] *= channel(w.su, j % w.k);
    hadamard128(a);
    for (size_t tk = 0; tk < w.k / 16; tk++)
        for (size_t tn = 0; tn < w.n / 16; tn++) {
            auto tile = exl3_tile(w, tk, tn, int8);
            for (size_t r = 0; r < m; r++)
                for (size_t i = 0; i < 16; i++)
                    for (size_t j = 0; j < 16; j++)
                        y[r * w.n + tn * 16 + j] += a[r * w.k + tk * 16 + i] * tile[i * 16 + j];
        }
    hadamard128(y);
    // Combine the two 1/sqrt(128) factors to avoid irrational roundoff.
    for (size_t j = 0; j < y.size(); j++)
        y[j] = y[j] / 128 * channel(w.sv, j % w.n);
    return y;
}
} // namespace ce::ref_cpu
