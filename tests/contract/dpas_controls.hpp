#pragma once

#include "contract/contract_gates.hpp"
#include "xpu/xe2_dpas.hpp"

namespace ce::contract {
using ce::xpu::DpasKind;
using ce::xpu::DpasFault;

struct DpasCase {
    DpasKind kind = DpasKind::Bf16;
    std::array<uint32_t, 16> a{}, b{};
    float acc = 0;

    uint32_t bits(DpasFault fault = DpasFault::None) const {
        auto k = dpas_depth(kind);
        return std::bit_cast<uint32_t>(
            dpas_mad(kind, std::span(a).first(k), std::span(b).first(k), acc, fault));
    }
};

template<class Observe>
void check_dpas_controls(Observe observe) {
    using F = DpasFault;
    std::array<bool, 19> seen{};
    auto check = [&](const DpasCase& c, uint32_t expected, std::initializer_list<F> faults) {
        const uint32_t actual = observe(c);
        if (actual != expected || c.bits() != actual)
            throw Violation("DPAS baseline mismatch, expected " + std::to_string(expected) +
                            ", observed " + std::to_string(actual));
        for (auto f : faults) {
            seen[size_t(f)] = true;
            expect_planted_control_fails("DPAS fault " + std::to_string(int(f)), [&] {
                if (c.bits(f) != actual) throw Violation("DPAS bits differ");
            });
        }
    };

    // BF16 products with B=1. A negative 2^-28 floors to -2^-27
    // in the window opened by the cancelling pair.
    DpasCase c;
    c.b.fill(0x3f80);
    c.a = {0x3f80, 0xbf80, 0xb180};
    check(c, 0xb2000000, {F::Window26, F::Window28, F::Truncate, F::Exact, F::GroupHalf});
    if (dpas_fp64(c.kind, c.a, c.b) != -0x1p-28) throw Violation("unwindowed FP64 sum");

    c.a = {0x3f80, 0xbf80, 0, 0, 0x3180};
    check(c, 0x31800000, {F::GroupDouble, F::Reverse, F::NoReset});
    c.a = {0x3f80, 0xbf7e, 0, 0, 0x3080};
    check(c, 0x3c000000, {F::Renormalise});
    c.a = {0x3f80, 0xbf80};
    c.acc = 0x1p-35f;
    check(c, 0x2e000000, {F::AccFirst});

    c.acc = 1.0f;
    c.a = {0x3380}; // half an ULP at 1
    check(c, 0x3f800000, {F::TiesAway});
    c.a[1] = 0x3380;
    check(c, 0x3f800001, {F::Chain});
    c.a[1] = 0x3300;
    check(c, 0x3f800001, {F::TowardZero});

    c.acc = 0;
    c.a = {1};
    check(c, 0x00010000, {F::Flush});
    c.a.fill(0x8000);
    c.acc = -0.0f;
    check(c, 0, {F::IeeeZero});
    c.a = {0x7f81};
    check(c, 0xffc00000, {F::NanPositive});

    // Half subnormals +/-2^-24 times 2^15 open a window at -9.
    c = {DpasKind::F16, {1, 0x8001, 0x200}, {0x7800, 0x7800, 0x200}};
    check(c, 0x30800000, {F::NormaliseFlip});
    c = {DpasKind::Tf32, {0x3f801fff}, {0x3f800000}};
    check(c, 0x3f800000, {F::Tf32Nearest});

    // TF32 also closes a cancelled window after just two products.
    c = {DpasKind::Tf32, {0x3f800000, 0xbf800000, 0x31800000},
         {0x3f800000, 0x3f800000, 0x3f800000}};
    check(c, 0x31800000, {}); // TF32 group depth
    c = {DpasKind::Tf32, {0x7f800001}, {0x3f800000}};
    check(c, 0x7f800000, {}); // TF32 truncation precedes classification
    c.a[0] = 0x7f802000;
    check(c, 0xffc00000, {}); // TF32 retained NaN payload
    c = {DpasKind::F16, {0xfc00}, {0x3c00}};
    check(c, 0xff800000, {}); // negative infinity
    c.acc = std::numeric_limits<float>::infinity();
    check(c, 0xffc00000, {}); // opposite infinities
    c.b[0] = 0;
    check(c, 0xffc00000, {}); // infinity times zero

    c = {DpasKind::Bf16, {0x7f7f, 0xff7f, 1}, {0x7f7f, 0x7f7f, 1}};
    if (dpas_fp64(c.kind, c.a, c.b) != 0x1p-266) throw Violation("exact sum across exponent range");
    c = {DpasKind::Bf16, {0x3f80, 0x3380}, {0x3f80, 0x3f80}, 0x1p-149f};
    check(c, 0x3f800001, {}); // tiny accumulator breaks a rounding tie
    c.acc = -0x1p-149f;
    check(c, 0x3f800000, {}); // negative sticky bit

    if (!std::all_of(seen.begin() + 1, seen.end(), [](bool v) { return v; }))
        throw std::runtime_error("missing DPAS fault control");
}
} // namespace ce::contract
