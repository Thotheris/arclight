#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace ce {

using Blake3Digest = std::array<uint8_t, 32>;

// Unkeyed BLAKE3-256. Integers are encoded little-endian. Finalization is
// non-destructive, so the same stream can be extended after taking a digest.
class Blake3Hasher {
  public:
    void update(std::span<const uint8_t> bytes);
    void update_u32(uint32_t value);
    void update_u64(uint64_t value);
    [[nodiscard]] Blake3Digest finalize() const;
    void reset();

  private:
    std::array<uint8_t, 1024> chunk_;
    // One subtree per set bit in the number of completed 1 KiB chunks.
    std::array<std::array<uint32_t, 8>, 54> stack_;
    uint64_t chunks_ = 0;
    size_t buffered_ = 0;
    size_t depth_ = 0;
};

[[nodiscard]] Blake3Digest blake3_hash(std::span<const uint8_t> bytes);
[[nodiscard]] std::string blake3_hex(const Blake3Digest &digest);

} // namespace ce
