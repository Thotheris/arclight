#include "core/scratch.hpp"

#include <stdexcept>

namespace ce {
namespace {
uint64_t add(uint64_t a, uint64_t b) {
    if (b > UINT64_MAX - a)
        throw std::overflow_error("scratch offset overflow");
    return a + b;
}
uint64_t mul(uint64_t a, uint64_t b) {
    if (a && b > UINT64_MAX / a)
        throw std::overflow_error("scratch size overflow");
    return a * b;
}
} // namespace

ScratchPlanner::ScratchPlanner(const MuseGlimmerConfig &c, uint64_t m, uint64_t head_rows) {
    if (!m || head_rows > m || !c.validate_glimmer_1_5_30b())
        throw std::invalid_argument("invalid Glimmer scratch geometry");
    const uint64_t padded = add(m, 7) & ~uint64_t{7};
    uint64_t cursor = 0;
    auto reserve = [&](uint64_t size) {
        ScratchRange range{cursor, size};
        cursor = add(add(cursor, size), 255) & ~uint64_t{255};
        return range;
    };
    auto matrix = [&](uint64_t width, unsigned element = 4) {
        return reserve(mul(m, mul(width, element)));
    };
    auto input = [&](uint64_t width) {
        const auto packed = mul(padded, width);
        const auto qat = add(packed, mul(m, mul(width / 256, 6)));
        const auto exl = add(packed, mul(m, add(width, 8)));
        return Input{matrix(width, 2), reserve(std::max(qat, exl))};
    };
    residual = matrix(c.hidden_size, 2);
    hidden = input(c.hidden_size);
    const auto head_start = cursor;
    projection = matrix(c.hidden_size);
    const auto layer_start = cursor;
    p1 = {matrix(c.q_dim()), matrix(c.kv_dim()), matrix(c.kv_dim()), matrix(c.q_dim())};
    p2 = {matrix(c.q_dim()), input(c.q_dim())};
    bytes = cursor;

    cursor = layer_start;
    p3 = {matrix(c.intermediate_size), matrix(c.intermediate_size)};
    p4 = {input(c.intermediate_size)};
    bytes = std::max(bytes, cursor);

    cursor = head_start;
    const uint64_t tiles = (c.vocab_size + logits_per_tile - 1) / logits_per_tile;
    // EXL3 physically pads each LM head row to the next H128 boundary.
    const auto rows = head_rows ? head_rows : m;
    const auto top_bytes = mul(rows, top_count * sizeof(TopToken));
    head = {reserve(mul(rows, ((c.vocab_size + 127u) & ~127u) * sizeof(float))),
            reserve(mul(tiles, top_bytes)), reserve(top_bytes)};
    bytes = std::max(bytes, cursor);
}
} // namespace ce
