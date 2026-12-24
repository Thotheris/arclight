#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace ce::xpu {

enum class DpasKind : uint8_t { Bf16, F16, Tf32 };
enum class DpasFault : uint8_t {
    None, Window26, Window28, GroupHalf, GroupDouble, Reverse, Truncate,
    AccFirst, NormaliseFlip, NoReset, Renormalise, TowardZero, TiesAway,
    Flush, IeeeZero, Tf32Nearest, NanPositive, Chain, Exact
};

constexpr size_t dpas_depth(DpasKind kind) { return kind == DpasKind::Tf32 ? 8 : 16; }

namespace dpas_detail {

// The exponent used for alignment is independent of the product's leading
// bit. Only half operands move their exponent down for subnormals.
struct Term {
    int64_t mantissa; // signed value in units of 2^low
    int low;
    int window;
};

struct Operand {
    Term term;
    bool negative, inf, nan;

    float value() const {
        const auto mag = std::ldexp(static_cast<float>(std::abs(term.mantissa)), term.low);
        return negative ? -mag : mag;
    }
};

inline Operand unpack(uint32_t word, int fraction, int bias, bool normalize) {
    const int exp_mask = 2 * bias + 1;
    const int exp = (word >> fraction) & exp_mask;
    const bool sign = word >> (fraction + std::bit_width(unsigned(exp_mask)));
    const int hidden = 1 << fraction;
    const int m = (word & (hidden - 1)) + (exp ? hidden : 0);
    const int e = std::max(exp, 1) - bias;
    const int shift = normalize && m ? fraction + 1 - std::bit_width(unsigned(m)) : 0;
    return {{sign ? -m : m, e - fraction, e - shift}, sign,
            exp == exp_mask && m == hidden, exp == exp_mask && m != hidden};
}

inline Operand decode(DpasKind kind, uint32_t word, DpasFault fault) {
    const bool normalize = (kind == DpasKind::F16) != (fault == DpasFault::NormaliseFlip);
    if (kind == DpasKind::Tf32) {
        // Classification follows truncation. A payload entirely in the
        // discarded 13 bits therefore leaves an infinity on BMG-G31.
        if (fault == DpasFault::Tf32Nearest && (word & 0x7f800000u) != 0x7f800000u)
            word += 0xfffu + ((word >> 13) & 1);
        return unpack(word >> 13, 10, 127, normalize);
    }
    if (word > 0xffff) throw std::invalid_argument("DPAS operand exceeds 16 bits");
    if (kind == DpasKind::F16) return unpack(word, 10, 15, normalize);
    return unpack(word, 7, 127, normalize);
}

// Exact final addition, including the sticky bits when an accumulator and
// product are hundreds of exponents apart. The same sum supports an oracle
// with no window. 25 signed radix-2^24 digits cover [-312,287], including
// the lowest TF32 window (-272 - 28) and 16 maximal products (< 2^260).
class ExactSum {
    static constexpr int radix = 24, base = -312;
    static constexpr int64_t mask = (1 << radix) - 1;
    std::array<int64_t, 25> digits_{};

    void carry() {
        for (size_t i = 0; i + 1 < digits_.size(); ++i) {
            digits_[i + 1] += digits_[i] >> radix;
            digits_[i] &= mask;
        }
    }

    bool bit(int e) const {
        return (digits_[(e - base) / radix] >> ((e - base) % radix)) & 1;
    }

public:
    void add(int64_t m, int low) {
        // At most 35 significant bits before the intra-digit shift.
        digits_[(low - base) / radix] += m * (int64_t{1} << ((low - base) % radix));
    }

    template<class T>
    T rounded(DpasFault fault) {
        carry();
        const bool negative = digits_.back() < 0;
        if (negative) {
            for (auto& digit : digits_) digit = -digit;
            carry();
        }
        int top = base + radix * int(digits_.size()) - 1;
        while (top >= base && !bit(top)) --top;
        if (top < base) return T{0};
        using Limits = std::numeric_limits<T>;
        if (fault == DpasFault::Flush && top < Limits::min_exponent - 1)
            return negative ? -T{0} : T{0};
        const int low = std::max(top + 1, Limits::min_exponent) - Limits::digits;
        uint64_t m = 0;
        for (int i = top; i >= low; --i)
            m = (m << 1) | (i >= base && bit(i));
        if (fault != DpasFault::TowardZero && low > base && bit(low - 1)) {
            bool up = (m & 1) || fault == DpasFault::TiesAway;
            for (int i = low - 2; !up && i >= base; --i) up = bit(i);
            m += up;
        }
        T result;
        if (top >= Limits::max_exponent ||
            (top == Limits::max_exponent - 1 && m == (uint64_t{1} << Limits::digits)))
            result = fault == DpasFault::TowardZero ? Limits::max() : Limits::infinity();
        else
            result = std::ldexp(static_cast<T>(m), low);
        return negative ? -result : result;
    }
};

inline int64_t align(int64_t m, int shift, DpasFault fault) {
    if (shift >= 0) return m << shift;
    const int down = std::min(-shift, 63);
    if (fault == DpasFault::Truncate && m < 0) return -((-m) >> down);
    return m >> down; // C++20 arithmetic shift floors negative products
}

inline void reduce(ExactSum& result, std::span<const Term> terms, Term acc, DpasFault fault) {
    if (fault == DpasFault::Exact) {
        for (auto t : terms) result.add(t.mantissa, t.low);
        result.add(acc.mantissa, acc.low);
        return;
    }
    const int width = 27 + (fault == DpasFault::Window28) - (fault == DpasFault::Window26);
    size_t group = terms.size() / 4;
    if (fault == DpasFault::GroupHalf) group /= 2;
    if (fault == DpasFault::GroupDouble) group *= 2;

    constexpr int empty = -1000;
    int window = empty;
    int64_t sum = 0;
    if (fault == DpasFault::AccFirst && acc.mantissa) {
        window = acc.window;
        sum = acc.mantissa << (width - 23);
    }
    for (size_t pos = 0; pos < terms.size(); pos += group) {
        const auto chunk = terms.subspan(
            fault == DpasFault::Reverse ? terms.size() - group - pos : pos, group);
        int next = empty;
        for (auto t : chunk)
            if (t.mantissa) next = std::max(next, t.window);
        if (next == empty) continue;
        next = std::max(next, window);
        sum = align(sum, window - next, fault);
        window = next;
        for (auto t : chunk)
            if (t.mantissa) sum += align(t.mantissa, t.low - window + width, fault);
        if (!sum && fault != DpasFault::NoReset) window = empty;
        if (sum && fault == DpasFault::Renormalise) {
            const int shift = width + 2 - int(std::bit_width(uint64_t(std::abs(sum))));
            if (shift > 0) {
                sum <<= shift;
                window -= shift;
            }
        }
    }
    if (sum) result.add(sum, window - width);
    if (fault != DpasFault::AccFirst) result.add(acc.mantissa, acc.low);
}

template<class T>
T evaluate(DpasKind kind, std::span<const uint32_t> a, std::span<const uint32_t> b,
           float accumulator, DpasFault fault) {
    if (a.size() != dpas_depth(kind) || b.size() != a.size())
        throw std::invalid_argument("DPAS requires K=16 (BF16/F16) or K=8 (TF32)");
    const float nan = std::bit_cast<float>(
        fault == DpasFault::NanPositive ? 0x7fc00000u : 0xffc00000u);
    auto acc = unpack(std::bit_cast<uint32_t>(accumulator), 23, 127, false);
    if (acc.nan) return nan;
    bool positive_inf = acc.inf && !acc.negative, negative_inf = acc.inf && acc.negative;
    bool all_negative_zero = accumulator == 0 && acc.negative;
    float chain = accumulator;
    std::array<Term, 16> terms{};
    for (size_t i = 0; i < a.size(); ++i) {
        const auto x = decode(kind, a[i], fault);
        const auto y = decode(kind, b[i], fault);
        const bool negative = x.negative != y.negative;
        if (x.nan || y.nan) return nan;
        if (x.inf || y.inf) {
            if (!x.term.mantissa || !y.term.mantissa) return nan;
            (negative ? negative_inf : positive_inf) = true;
            continue;
        }
        if (fault == DpasFault::Chain) chain = std::fma(x.value(), y.value(), chain);
        terms[i] = {x.term.mantissa * y.term.mantissa, x.term.low + y.term.low,
                    x.term.window + y.term.window};
        all_negative_zero &= negative && !terms[i].mantissa;
    }
    if (positive_inf && negative_inf) return nan;
    if (positive_inf || negative_inf)
        return negative_inf ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity();
    if (fault == DpasFault::Chain) return chain;
    if (fault == DpasFault::IeeeZero && all_negative_zero) return -T{0};

    ExactSum sum;
    reduce(sum, std::span(terms).first(a.size()), acc.term, fault);
    return sum.rounded<T>(fault);
}

} // namespace dpas_detail

// One instruction. BF16/F16 use raw low 16 bits, TF32 uses uncut F32 bits.
inline float dpas_mad(DpasKind kind, std::span<const uint32_t> a,
                      std::span<const uint32_t> b, float acc = 0,
                      DpasFault fault = DpasFault::None) {
    return dpas_detail::evaluate<float>(kind, a, b, acc, fault);
}

// Exact products and sum, rounded once to binary64 without windowing.
inline double dpas_fp64(DpasKind kind, std::span<const uint32_t> a,
                        std::span<const uint32_t> b, float acc = 0) {
    return dpas_detail::evaluate<double>(kind, a, b, acc, DpasFault::Exact);
}

// Logical row-major A[8,32], B[32,16], C[8,16]. Packed B stores even
// columns in low nibbles. The caller supplies signed codes (Meta q ^ 8).
using DpasA8 = std::array<int8_t, 8 * 32>;
using DpasB8 = std::array<int8_t, 32 * 16>;
using DpasB4 = std::array<uint8_t, 32 * 8>;
using DpasC32 = std::array<int32_t, 8 * 16>;

inline DpasC32 dpas_s8_s8_s32(const DpasA8& a, const DpasB8& b, DpasC32 c = {}) {
    for (size_t i = 0; i < c.size(); ++i) {
        int32_t dot = 0;
        for (size_t k = 0; k < 32; ++k)
            dot += a[i / 16 * 32 + k] * b[k * 16 + i % 16];
        // Non-saturating destination wraps, including nonzero input C.
        c[i] = std::bit_cast<int32_t>(uint32_t(c[i]) + uint32_t(dot));
    }
    return c;
}

inline DpasC32 dpas_s8_s4_s32(const DpasA8& a, const DpasB4& b, DpasC32 c = {}) {
    DpasB8 signed_b{};
    for (size_t i = 0; i < signed_b.size(); ++i) {
        const int nibble = (b[i / 2] >> (4 * (i % 2))) & 15;
        signed_b[i] = static_cast<int8_t>((nibble ^ 8) - 8);
    }
    return dpas_s8_s8_s32(a, signed_b, c);
}

inline std::array<double, 128> dpas_integer_fp64(const DpasA8& a, const DpasB8& unpacked,
                                                const DpasC32& c = {}) {
    std::array<double, 128> result{};
    for (size_t r = 0; r < 8; ++r)
        for (size_t n = 0; n < 16; ++n) {
            double sum = c[r * 16 + n];
            for (size_t k = 0; k < 32; ++k)
                sum += double(a[r * 32 + k]) * unpacked[k * 16 + n];
            result[r * 16 + n] = sum;
        }
    return result;
}

} // namespace ce::xpu
