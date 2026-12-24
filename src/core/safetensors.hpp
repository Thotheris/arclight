#pragma once
#include "ce/status.hpp"
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <vector>

namespace ce {
using Shape = std::vector<uint64_t>;
struct TensorView {
    std::string dtype;
    Shape shape;
    std::span<const uint8_t> bytes;
    void require(std::string_view name, std::string_view type, const Shape& dims) const;
};
bool is_vision(std::string_view name);

// Owns all mappings. Borrowed tensor views survive moves and cache eviction.
class Safetensors {
    struct Mapping;
    std::vector<std::shared_ptr<Mapping>> mappings;
    std::map<std::string, TensorView, std::less<>> tensors;
    std::string generation;
    void add_shard(const std::filesystem::path& path);

  public:
    static Result<Safetensors> open(const std::filesystem::path& path);
    const auto& identity() const { return generation; }
    const auto& all() const { return tensors; }
    const TensorView* find(std::string_view name) const;
    const TensorView& at(std::string_view name) const;
    Result<void> sequential_reads() const;
    // Bounded reads into pinned staging avoid page faults on the streaming path.
    void read_into(std::span<const uint8_t> src, std::span<uint8_t> dst) const;
    Result<void> evict_mmap() const;
};
} // namespace ce
