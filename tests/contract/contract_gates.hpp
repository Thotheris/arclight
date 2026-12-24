#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ce::contract {

// Only an observed contract violation counts as a red control. Setup errors,
// invalid test dimensions and backend failures must propagate to the suite.
struct Violation : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template<class Check>
void expect_planted_control_fails(std::string_view name, Check check) {
    try {
        check();
    } catch (const Violation&) {
        return;
    }
    throw std::runtime_error("Planted control escaped detection: " + std::string(name));
}

inline constexpr std::array<float, 10> class_inputs{
    std::bit_cast<float>(0x7fc00001u), std::bit_cast<float>(0x7f800001u),
    std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
    -0.0f, 0.0f, std::numeric_limits<float>::denorm_min(),
    -std::numeric_limits<float>::denorm_min(), 1.0f, -1.0f
};

inline bool same_class(double actual, double expected) {
    if (std::isnan(expected)) return std::isnan(actual);
    if (std::isinf(expected)) return actual == expected;
    return std::isfinite(actual);
}

template<class Kernel, class Oracle>
void gate1_nonfinite(Kernel kernel, Oracle oracle) {
    for (size_t i = 0; i < class_inputs.size(); ++i) {
        const float x = class_inputs[i];
        if (!same_class(kernel(x), oracle(double(x))))
            throw Violation("Gate 1 class mismatch at case " + std::to_string(i));
    }
}

// The output span points into a larger allocation. A device adapter must
// upload and read back both guards and the input, even on the first run.
template<class T>
inline constexpr size_t guard_elements = (64 + sizeof(T) - 1) / sizeof(T);

template<class Out = float, class In, class Kernel>
void gate2_repeatability(std::span<const In> input, size_t output_count, Kernel kernel) {
    static_assert(std::is_trivially_copyable_v<In> && std::is_trivially_copyable_v<Out>);
    constexpr auto guard = guard_elements<Out>;
    if (input.empty() || !output_count || output_count > std::vector<Out>().max_size() - 2 * guard)
        throw std::invalid_argument("Gate 2 requires nonempty bounded buffers");
    std::vector<In> copy(input.begin(), input.end());
    std::vector<Out> storage(output_count + 2 * guard);
    auto output = std::span(storage).subspan(guard, output_count);
    std::vector<std::byte> baseline(output.size_bytes());
    auto intact = [](std::span<const Out> band) {
        auto bytes = std::as_bytes(band);
        return std::all_of(bytes.begin(), bytes.end(), [](auto b) { return b == std::byte{0xa5}; });
    };
    for (int run = 0; run < 5; ++run) {
        std::memset(storage.data(), 0xa5, storage.size() * sizeof(Out));
        // Vary the initial payload so unwritten lanes cannot look repeatable.
        std::memset(output.data(), 0x11 + run, output.size_bytes());
        kernel(std::span(copy), output);
        if (std::memcmp(copy.data(), input.data(), input.size_bytes()))
            throw Violation("Gate 2 input modified");
        if (!intact(std::span(storage).first(guard)) || !intact(std::span(storage).last(guard)))
            throw Violation("Gate 2 output guard modified");
        if (run && std::memcmp(baseline.data(), output.data(), output.size_bytes()))
            throw Violation("Gate 2 nonrepeatable output on run " + std::to_string(run + 1));
        std::memcpy(baseline.data(), output.data(), output.size_bytes());
    }
}

struct EdgeShapes {
    size_t minimum, tile, step, maximum;

    std::array<size_t, 5> sizes() const {
        if (!minimum || !step || tile < minimum || tile > maximum ||
            step > tile - minimum || step > maximum - tile)
            throw std::invalid_argument("Gate 3 requires min <= tile-step and tile+step <= max");
        return {minimum, tile - step, tile, tile + step, maximum};
    }
};

struct MatchBits {
    template<class Actual, class Expected>
    bool operator()(Actual actual, Expected expected) const {
        const Actual rounded = static_cast<Actual>(expected);
        return std::memcmp(&actual, &rounded, sizeof(Actual)) == 0;
    }
};

// Kernel and oracle each return a contiguous sequence for one shape.
// Supply a comparator for tolerance-based FP64 checks. DPAS defaults to bits.
template<class Kernel, class Oracle, class Match = MatchBits>
void gate3_edges(EdgeShapes shapes, Kernel kernel, Oracle oracle, Match matches = {}) {
    for (auto size : shapes.sizes()) {
        const auto expected = oracle(size);
        const auto actual = kernel(size);
        if (expected.empty()) throw std::invalid_argument("Gate 3 empty oracle result");
        if (actual.size() != expected.size())
            throw Violation("Gate 3 output count mismatch at size " + std::to_string(size));
        for (size_t i = 0; i < actual.size(); ++i)
            if (!matches(actual[i], expected[i]))
                throw Violation("Gate 3 mismatch at size " + std::to_string(size) +
                                ", lane " + std::to_string(i));
    }
}

// 2^20 terms. Each group of four contributes 1 in FP32, while adding 1 to
// 32768 disappears in both half and BF16. No intermediate exceeds 2^24.
inline std::vector<float> cancellation_inputs() {
    std::vector<float> input(1u << 20);
    for (size_t i = 0; i < input.size(); i += 4) {
        input[i] = 32768.0f;
        input[i + 1] = 1.0f;
        input[i + 2] = -32768.0f;
    }
    return input;
}

template<class Reduce>
void gate4_accumulation(Reduce reduce) {
    const auto input = cancellation_inputs();
    const double expected = double(input.size() / 4);
    const double actual = reduce(std::span<const float>(input));
    if (actual != expected)
        throw Violation("Gate 4 FP32 cancellation mismatch, got " + std::to_string(actual));
}

// Accepts generated ce::xpu::OclocBinary and host-only metadata fixtures.
template<class Binary>
void gate5_hardware(const Binary& binary) {
    if (binary.spill_bytes != 0) throw Violation("Gate 5 register spill");
    if (binary.slm_bytes > 131072) throw Violation("Gate 5 SLM exceeds 128 KiB");
    if (binary.grf_mode != 128 && binary.grf_mode != 256)
        throw Violation("Gate 5 invalid GRF mode");
}

} // namespace ce::contract
