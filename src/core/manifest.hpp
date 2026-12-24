#pragma once
#include "core/exl3_reader.hpp"
#include "core/qat_reader.hpp"

namespace ce {
enum class CheckpointFormat { BF16, FRAC_Q4_256, EXL3, DFlash2 };
struct Manifest {
    static Result<Manifest> open(const std::filesystem::path& dir);
    Result<void> sequential_reads() const { return owner.sequential_reads(); }
    void read_into(std::span<const uint8_t> src, std::span<uint8_t> dst) const { owner.read_into(src, dst); }
    Result<void> evict_mmap() const { return owner.evict_mmap(); }
    CheckpointFormat format = CheckpointFormat::BF16;
    std::map<std::string, TensorView> text;
    QatLayers qat;
    Exl3Layers exl3;
    uint64_t text_bytes = 0, vision_bytes = 0, vision_count = 0, active_bytes = 0;
    const auto& identity() const { return owner.identity(); }
    std::string_view format_name() const;

  private:
    Safetensors owner;
};
} // namespace ce
