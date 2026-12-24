#include "core/blake3.hpp"

#include <algorithm>
#include <bit>
#include <cstring>

namespace ce {
namespace {

using Cv = std::array<uint32_t, 8>;
using Words = std::array<uint32_t, 16>;
constexpr Cv iv{0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
constexpr uint32_t chunk_start = 1, chunk_end = 2, parent = 4, root = 8;

constexpr auto schedule = [] {
    constexpr int perm[] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    std::array<std::array<int, 16>, 7> rounds{};
    for (int i = 0; i < 16; ++i) rounds[0][i] = i;
    for (int r = 1; r < 7; ++r)
        for (int i = 0; i < 16; ++i) rounds[r][i] = rounds[r - 1][perm[i]];
    return rounds;
}();

void mix(uint32_t &a, uint32_t &b, uint32_t &c, uint32_t &d, uint32_t x, uint32_t y) {
    a += b + x;
    d = std::rotr(d ^ a, 16);
    c += d;
    b = std::rotr(b ^ c, 12);
    a += b + y;
    d = std::rotr(d ^ a, 8);
    c += d;
    b = std::rotr(b ^ c, 7);
}

// Retain the final compression inputs until we know whether to set ROOT.
// Both a chaining value and the 256-bit digest need only output words 0..7.
struct Output {
    Cv cv;
    Words block;
    uint64_t counter;
    uint32_t length, flags;

    Cv compress(uint32_t extra = 0) const {
        Words v{cv[0],
                cv[1],
                cv[2],
                cv[3],
                cv[4],
                cv[5],
                cv[6],
                cv[7],
                iv[0],
                iv[1],
                iv[2],
                iv[3],
                uint32_t(counter),
                uint32_t(counter >> 32),
                length,
                flags | extra};
        for (const auto &s : schedule) {
            for (int i = 0; i < 4; ++i)
                mix(v[i], v[4 + i], v[8 + i], v[12 + i], block[s[2 * i]], block[s[2 * i + 1]]);
            for (int i = 0; i < 4; ++i)
                mix(v[i], v[4 + (i + 1) % 4], v[8 + (i + 2) % 4], v[12 + (i + 3) % 4], block[s[8 + 2 * i]],
                    block[s[9 + 2 * i]]);
        }
        Cv result;
        for (size_t i = 0; i < result.size(); ++i) result[i] = v[i] ^ v[i + 8];
        return result;
    }
};

Output chunk_output(std::span<const uint8_t> bytes, uint64_t index) {
    Cv cv = iv;
    uint32_t flags = chunk_start;
    for (;;) {
        const auto n = std::min<size_t>(bytes.size(), 64);
        Words words{};
        if constexpr (std::endian::native == std::endian::little) {
            if (n) std::memcpy(words.data(), bytes.data(), n);
        } else {
            for (size_t i = 0; i < n; ++i) words[i / 4] |= uint32_t(bytes[i]) << (8 * (i % 4));
        }
        Output output{cv, words, index, uint32_t(n), flags};
        bytes = bytes.subspan(n);
        if (bytes.empty()) {
            output.flags |= chunk_end;
            return output;
        }
        cv = output.compress();
        flags = 0;
    }
}

Output join(const Cv &left, const Cv &right) {
    Words block;
    std::copy(left.begin(), left.end(), block.begin());
    std::copy(right.begin(), right.end(), block.begin() + 8);
    return {iv, block, 0, 64, parent};
}

template <typename T> auto little_endian(T value) {
    std::array<uint8_t, sizeof(T)> bytes;
    for (auto &byte : bytes) {
        byte = uint8_t(value);
        value >>= 8;
    }
    return bytes;
}

} // namespace

void Blake3Hasher::update(std::span<const uint8_t> bytes) {
    while (!bytes.empty()) {
        // Keep even a full last chunk pending until another byte arrives.
        if (buffered_ == chunk_.size()) {
            auto cv = chunk_output(chunk_, chunks_).compress();
            for (auto n = ++chunks_; (n & 1) == 0; n >>= 1) cv = join(stack_[--depth_], cv).compress();
            stack_[depth_++] = cv;
            buffered_ = 0;
        }
        const size_t n = std::min(bytes.size(), chunk_.size() - buffered_);
        std::copy_n(bytes.data(), n, chunk_.data() + buffered_);
        bytes = bytes.subspan(n);
        buffered_ += n;
    }
}

void Blake3Hasher::update_u32(uint32_t value) { update(little_endian(value)); }
void Blake3Hasher::update_u64(uint64_t value) { update(little_endian(value)); }

Blake3Digest Blake3Hasher::finalize() const {
    auto output = chunk_output({chunk_.data(), buffered_}, chunks_);
    for (size_t i = depth_; i; --i) output = join(stack_[i - 1], output.compress());
    Blake3Digest result;
    size_t offset = 0;
    for (auto word : output.compress(root)) {
        for (auto byte : little_endian(word)) result[offset++] = byte;
    }
    return result;
}

void Blake3Hasher::reset() { chunks_ = buffered_ = depth_ = 0; }

Blake3Digest blake3_hash(std::span<const uint8_t> bytes) {
    Blake3Hasher hasher;
    hasher.update(bytes);
    return hasher.finalize();
}

std::string blake3_hex(const Blake3Digest &digest) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(64);
    for (auto byte : digest) {
        result.push_back(hex[byte >> 4]);
        result.push_back(hex[byte & 15]);
    }
    return result;
}

} // namespace ce
