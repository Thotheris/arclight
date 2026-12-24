#include "bench_ze.hpp"
#include "contract/contract_gates.hpp"
#include "xpu/xe2_dpas.hpp"
#include <iostream>
#include <numeric>

namespace {
using namespace bench;
using namespace ce::contract;
using namespace ce::xpu;
using Words = std::vector<uint32_t>;

// Exercise the same AOT bytes as arclight-bench. Only these small contract fixtures
// use shared USM so both guard bands and every input byte are observable.
template <class Bind>
Words guarded(const Device &d, const Words &input, size_t count, Bind bind, bool counter = false) {
    constexpr size_t pad = guard_elements<uint32_t>;
    auto x = take(ZeBuffer::allocate(d.ctx, input.size() * 4, MemoryKind::Shared));
    auto y = take(ZeBuffer::allocate(d.ctx, (count + 2 * pad) * 4, MemoryKind::Shared));
    auto dst = static_cast<uint32_t *>(y.data()) + pad;
    auto k = bind(static_cast<uint32_t *>(x.data()), dst);
    auto list = k.record(1);
    gate2_repeatability<uint32_t>(std::span(input), count, [&](auto in, auto out) {
        std::memcpy(x.data(), in.data(), x.size());
        if (counter)
            out[0] = 0;
        std::memcpy(y.data(), out.data() - pad, y.size());
        d.execute(list.get());
        std::memcpy(in.data(), x.data(), x.size());
        std::memcpy(out.data() - pad, y.data(), y.size());
    });
    return {dst, dst + count};
}

void streaming(const Device &d, ze_module_handle_t mod) {
    for (auto name : stream_names) {
        bool block = std::string_view(name).starts_with("block");
        uint32_t width = std::string_view(name).back() - '0';
        gate3_edges(
            {1, 4, 1, 17},
            [&](uint32_t rounds) {
                Words input(group_size * width * rounds);
                std::iota(input.begin(), input.end(), 1u);
                return guarded(d, input, group_size, [&](auto x, auto y) {
                    return Kernel(d, mod, name, group_size, x, y, rounds);
                });
            },
            [&](uint32_t rounds) {
                Words expected(group_size);
                for (uint32_t i = 0; i < group_size * width * rounds; ++i) {
                    auto lane = block ? (i / (16 * width) * 16 + i % 16) : i / width;
                    expected[lane % group_size] += i + 1;
                }
                return expected;
            });
    }
}

void floating(const Device &d, ze_module_handle_t mod, bool bf) {
    const char *name = bf ? "bf16" : "f16";
    const auto kind = bf ? DpasKind::Bf16 : DpasKind::F16;
    const uint32_t one = bf ? 0x3f80 : 0x3c00, inf = bf ? 0x7f80 : 0x7c00;
    std::array<uint32_t, 16> a, b;
    a.fill(one);
    b.fill(one);
    auto run = [&](uint32_t rounds) {
        Words input(group_size * 36);
        for (uint32_t i = 0; i < group_size; ++i) {
            std::fill_n(input.begin() + i * 4, 4, a[i % 16] * 65537);
            for (uint32_t j = 0; j < 32; ++j)
                input[group_size * 4 + i * 32 + j] = b[2 * (j % 8)] | (b[2 * (j % 8) + 1] << 16);
        }
        return guarded(d, input, group_size * 32, [&](auto x, auto y) {
            return Kernel(d, mod, name, group_size, x, x + group_size * 4, y, rounds);
        });
    };
    for (auto v : {inf, inf | 0x8000u, inf | 0x200u}) {
        a[0] = v;
        double expected = dpas_fp64(kind, a, b);
        for (auto value : run(1))
            if (!same_class(std::bit_cast<float>(value), expected))
                throw Violation("Gate 1 XMX");
    }
    a[0] = one;
    b[5] |= 0x8000;
    gate3_edges({1, 4, 1, 17}, run, [&](uint32_t rounds) {
        float c = 0;
        while (rounds--)
            c = dpas_mad(kind, a, b, c);
        return Words(group_size * 32, std::bit_cast<uint32_t>(c));
    });
    // 2^20 products in each accumulator. Every K16 adds exactly four.
    // Even if the dot itself is FP32, rounding C to half loses increments.
    uint32_t large = bf ? 0x4700 : 0x7800;
    for (uint32_t i = 0; i < 16; i += 4) {
        b[i] = large;
        b[i + 1] = one;
        b[i + 2] = large | 0x8000;
        b[i + 3] = 0;
    }
    auto results = run(1u << 16);
    for (auto v : results)
        if (std::bit_cast<float>(v) != 262144.f)
            throw Violation("Gate 4 XMX");
}

void integer(const Device &d, ze_module_handle_t mod) {
    for (auto name : {"dp4a", "s8_s4", "s8_s8"}) {
        bool dot = std::string_view(name) == "dp4a", s4 = std::string_view(name) == "s8_s4";
        size_t count = group_size * (dot ? 8 : 32);
        Words input(group_size * (dot ? 16 : 36), 0x01010101);
        if (!dot)
            std::fill(input.begin() + group_size * 4, input.end(), s4 ? 0xeeeeeeee : 0xfefefefe);
        gate3_edges(
            {1, 4, 1, 17},
            [&](uint32_t rounds) {
                return guarded(d, input, count, [&](auto x, auto y) {
                    if (dot)
                        return Kernel(d, mod, name, group_size, x, y, rounds);
                    return Kernel(d, mod, name, group_size, x, x + group_size * 4, y, rounds);
                });
            },
            [&](uint32_t rounds) { return Words(count, rounds * (dot ? 4 : -64)); });
    }
    for (auto name : linear_names) {
        constexpr uint32_t n = 48, depth = 5;
        bool s4 = std::string_view(name).ends_with("s4");
        for (auto m : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 23u, 24u, 25u, 31u, 32u, 33u, 64u, 512u}) {
            uint32_t rows = (m + 7) / 8, offset = rows * depth * 64;
            Words input(offset + n * depth * (s4 ? 4 : 8), 0x02020202);
            std::fill(input.begin() + offset, input.end(), s4 ? 0x8f8f8f8f : 0xfff8fff8);
            auto result = guarded(d, input, n * m, [&](auto x, auto y) {
                return Kernel(d, mod, name, n * rows, x, x + offset, y, m, n, depth);
            });
            if (result != Words(n * m, uint32_t(-9 * 32 * int(depth))))
                throw Violation("Gate 3 linear tail");
        }
    }
}

void launch(const Device &d, ze_module_handle_t mod) {
    // This kernel reads and increments its destination. Set the initial
    // counter explicitly while leaving the two poisoned guard bands intact.
    auto result =
        guarded(d, {0}, 1, [&](auto, auto y) { return Kernel(d, mod, "launch", group_size, y); }, true);
    if (result[0] != 1)
        throw Violation("launch count");
}
} // namespace

int main() try {
    Device d;
    for (auto &[name, b] : variants) {
        gate5_hardware(b);
        auto module = d.module(b);
        streaming(d, module.get());
        std::cout << name << " " << b.sha256_hex << " grf_mode=" << b.grf_mode
                  << " spill_bytes=" << b.spill_bytes << " slm_bytes=" << b.slm_bytes << '\n';
    }
    auto mod = d.module(microbench);
    integer(d, mod.get());
    floating(d, mod.get(), true);
    floating(d, mod.get(), false);
    launch(d, mod.get());
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
