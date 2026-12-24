#pragma once
#include "quant/glimmer_ref.hpp"
#include <cstring>
#include <deque>
#include <random>
#include <numeric>

namespace ce::contract {
constexpr unsigned H = 6656, V = 192;
// Real feature widths, one transformer block, a truncated vocabulary with
// a 64-column EXL3 tail. All arrays retain the checkpoint's on-disk layout.
struct Fixture {
    Manifest m;
    std::deque<std::vector<uint8_t>> data;
    std::mt19937 rng{17};
    TensorView make(std::string type, Shape dims, int bits = -1) {
        size_t n = std::accumulate(dims.begin(), dims.end(), size_t(1), std::multiplies<>());
        auto &v = data.emplace_back(n * (type == "U8" ? 1 : 2));
        if (bits < 0) {
            for (size_t j = 0; j < v.size(); j += 4) {
                uint32_t x = rng();
                std::memcpy(&v[j], &x, std::min<size_t>(4, v.size() - j));
            }
        } else
            for (size_t j = 0; j < n; j++) {
                v[2 * j] = bits;
                v[2 * j + 1] = bits >> 8;
            }
        return {type, dims, v};
    }
    void linear(std::string key, unsigned n, unsigned k) {
        if (m.format == CheckpointFormat::EXL3) {
            n = (n + 127) / 128 * 128;
            m.exl3[key] = {n,
                           k,
                           4,
                           false,
                           Exl3Codebook::Mul1,
                           make("I16", {k / 16, n / 16, 64}),
                           make("I16", {k / 16}),
                           make("F16", {n}, 0x2400)};
        } else {
            m.qat[key] = {n, k, make("U8", {n, k / 2}), make("F16", {n, k / 256}, 0x1800),
                          make("F16", {n, k / 256}, 0xc780)};
        }
    }
    explicit Fixture(CheckpointFormat f) {
        m.format = f;
        std::string root = text_root;
        m.text[root + "norm.weight"] = make("BF16", {H}, 0x3f40);
        for (auto name : norm_names)
            m.text[layer_root(0) + name + ".weight"] = make("BF16", {H}, 0x3e00);
        if (f == CheckpointFormat::FRAC_Q4_256)
            linear(root + "embed_tokens", V, H);
        else {
            auto t = make("BF16", {V, H});
            auto &v = data.back();
            for (size_t j = 1; j < v.size(); j += 2)
                v[j] = (v[j] & 128) | 0x3f;
            m.text[root + "embed_tokens.weight"] = t;
        }
        const unsigned widths[] = {4096, 256, 256, 4096, H, 19968, 19968, H};
        for (unsigned i = 0; i < 8; i++)
            linear(layer_root(0) + linear_names[i], widths[i], i == 4 ? 4096 : i == 7 ? 19968 : H);
        linear("lm_head", V, H);
    }
};

} // namespace ce::contract
