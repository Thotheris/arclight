#include "contract/dpas_controls.hpp"
#include "xpu/xe2_dpas.hpp"

#include <iostream>
#include <numeric>

namespace {
using namespace ce::xpu;
using namespace ce::contract;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_controls() {
    check_dpas_controls([](const DpasCase& c) { return c.bits(); });
}

void test_integer() {
    DpasA8 a{};
    DpasB8 b{};
    DpasC32 c{};
    for (size_t i = 0; i < a.size(); ++i) a[i] = int(i) - 128;
    for (size_t i = 0; i < b.size(); ++i) b[i] = int((i * 73 + i / 16) % 256) - 128;
    for (size_t i = 0; i < c.size(); ++i) c[i] = int(i) - 60;
    auto out = dpas_s8_s8_s32(a, b, c);
    const auto expected = dpas_integer_fp64(a, b, c);
    require(std::equal(out.begin(), out.end(), expected.begin()), "S8 x S8 tile mismatch");

    // Eight K=32 calls per Meta group. Use BF16-exact activations on the
    // quantization grid to isolate the algebra from activation rounding.
    std::array<double, 128> naive{};
    std::array<double, 8> row_sum{};
    constexpr double activation_scale = 0.125;
    constexpr double scale = 0.03125, offset = -7.375;
    c.fill(0);
    for (int block = 0; block < 8; ++block) {
        DpasB4 packed{};
        for (int k = 0; k < 32; ++k) {
            for (int r = 0; r < 8; ++r) {
                // Permute -127..127 then repeat one element, keeping the
                // unquantized group sum exactly representable in BF16.
                a[r * 32 + k] = (r * 41 + (block * 32 + k) * 7) % 255 - 127;
                row_sum[r] += a[r * 32 + k] * activation_scale;
            }
            for (int n = 0; n < 16; ++n) {
                const int q = (n * 5 + k * 3 + block) % 16;
                packed[k * 8 + n / 2] |= (q ^ 8) << (4 * (n % 2));
                b[k * 16 + n] = q - 8;
                for (int r = 0; r < 8; ++r)
                    naive[r * 16 + n] += a[r * 32 + k] * activation_scale * (q + offset) * scale;
            }
        }
        auto ref = dpas_integer_fp64(a, b, c);
        c = dpas_s8_s4_s32(a, packed, c);
        require(std::equal(c.begin(), c.end(), ref.begin()), "S8 x S4 tile mismatch");
    }
    for (size_t i = 0; i < c.size(); ++i) {
        const float rs_bf16 = static_cast<float>(row_sum[i / 16]);
        require((std::bit_cast<uint32_t>(rs_bf16) & 0xffff) == 0, "BF16 group sum fixture");
        const double split = c[i] * activation_scale * scale + (offset + 8) * scale * rs_bf16;
        require(split == naive[i], "FRAC_Q4_256 split mismatch");
    }
}

void test_gates() {
    auto oracle = [](double x) { return x < 0 ? 0.0 : x; };
    gate1_nonfinite([](float x) { return x < 0 ? 0.0f : x; }, oracle);
    expect_planted_control_fails("NaN dropped", [&] {
        gate1_nonfinite([](float x) { return std::fmax(x, 0.0f); }, oracle);
    });
    expect_planted_control_fails("wrong infinity sign", [] {
        gate1_nonfinite([](float x) { return std::abs(x); }, [](double x) { return x; });
    });

    const std::array input{0.0f, 1.0f, -1.0f};
    auto repeat = [&](auto kernel) {
        gate2_repeatability(std::span<const float>(input), input.size(), kernel);
    };
    auto copy = [](auto in, auto out) { std::copy(in.begin(), in.end(), out.begin()); };
    int runs = 0;
    repeat([&](auto in, auto out) { ++runs; copy(in, out); });
    require(runs == 5, "Gate 2 must run five times");
    expect_planted_control_fails("last run changes sign bit", [&] {
        int calls = 0;
        repeat([&](auto in, auto out) {
            copy(in, out);
            if (++calls == 5) out[0] = -0.0f;
        });
    });
    expect_planted_control_fails("input overwrite", [&] {
        repeat([&](auto in, auto out) { copy(in, out); in[1] = 3; });
    });
    for (int side : {-1, 1})
        expect_planted_control_fails("guard overwrite", [&] {
            repeat([&](auto in, auto out) {
                copy(in, out);
                out.data()[side < 0 ? -1 : int(out.size())] = 0;
            });
        });

    constexpr EdgeShapes sizes{1, 16, 1, 257};
    auto reference = [](size_t n) { return std::vector<double>(n, 2.0); };
    gate3_edges(sizes, [](size_t n) { return std::vector<float>(n, 2.0f); }, reference);
    expect_planted_control_fails("tail dropped", [&] {
        gate3_edges(sizes, [](size_t n) {
            std::vector<float> result(n, 2.0f);
            if (n == 17) result.back() = 0;
            return result;
        }, reference);
    });

    gate4_accumulation([](auto x) { return std::accumulate(x.begin(), x.end(), 0.0f); });
    for (int fraction : {10, 7}) {
        expect_planted_control_fails(fraction == 10 ? "FP16" : "BF16", [&] {
            gate4_accumulation([&](auto x) {
                // For this sequence all narrowed intermediates are normal or zero
                // and in half range. Round to nearest even after each addition.
                float sum = 0;
                const uint32_t unit = 1u << (23 - fraction);
                for (float v : x) {
                    auto bits = std::bit_cast<uint32_t>(sum + v);
                    bits += unit / 2 - 1 + ((bits / unit) & 1);
                    sum = std::bit_cast<float>(bits & ~(unit - 1));
                }
                require(sum == 0, "narrow accumulator should lose every unit");
                return sum;
            });
        });
    }

    struct Metadata { uint32_t grf_mode, spill_bytes, slm_bytes; };
    gate5_hardware(Metadata{128, 0, 0});
    gate5_hardware(Metadata{256, 0, 131072});
    expect_planted_control_fails("spill", [] { gate5_hardware(Metadata{128, 1, 0}); });
    expect_planted_control_fails("SLM", [] { gate5_hardware(Metadata{256, 0, 131073}); });
    expect_planted_control_fails("GRF", [] { gate5_hardware(Metadata{64, 0, 0}); });
}
} // namespace

int main() {
    try {
        test_controls();
        test_integer();
        test_gates();
        std::cout << "PASS: 18 DPAS controls, integer tiles, FRAC_Q4_256 and all five gates\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
