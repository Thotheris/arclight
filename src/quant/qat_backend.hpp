#pragma once
#include "ce/quant_backend.hpp"
#include "core/qat_reader.hpp"
#include "xpu/ze_memory.hpp"

namespace ce {
struct Manifest;

// Borrowed in-order Level Zero list. The caller owns submission and synchronization.
struct CommandQueue {
    ze::ze_command_list_handle_t list;
};

class QatLinearBackend final : public ILinearKernel {
  public:
    explicit QatLinearBackend(std::shared_ptr<ze::ZeContext>);
    ~QatLinearBackend() override;
    bool supports(const QuantTensor &) const noexcept override;

    // Blocking load. Stack in argument order, with no gaps between matrices.
    // Tensor storage and descriptors live until the backend is destroyed.
    static constexpr size_t staging_limit = 16u << 20;
    static constexpr uint32_t linear_group_size = 32;
#ifdef CE_QAT_SQUARE
    static constexpr uint32_t gemm_tile_m = 128, gemm_tile_n = 128;
#else
    static constexpr uint32_t gemm_tile_m = 64, gemm_tile_n = 256;
#endif
    static constexpr uint32_t gemm_wg_size = 256;
    static constexpr uint32_t gemm_groups(uint32_t m, uint32_t n) {
        return ((m + gemm_tile_m - 1) / gemm_tile_m) * ((n + gemm_tile_n - 1) / gemm_tile_n);
    }
    QuantTensor load(std::span<const QatLinear> parts, const Safetensors *owner = nullptr);
    QuantTensor load(const Manifest &, std::span<const std::string> names);
    size_t staging_bytes() const;

    // Bind caller-planned device scratch before recording prepare_input.
    static size_t scratch_bytes(uint32_t m, uint32_t k);
    static RotatedAct bind_input(void *scratch, size_t bytes, uint32_t m, uint32_t k);
    void prepare_input(const void *, uint32_t, const RotationSpec &, ComputeDomain, RotatedAct &,
                       CommandQueue &) override;
    void gemv(const RotatedAct &, const QuantTensor &, void *, CommandQueue &) override;
    void gemm(const RotatedAct &, const QuantTensor &, void *, CommandQueue &) override;
    void moe_group_linear(const RotatedAct &, const QuantTensor *const *, const uint32_t *, uint32_t, void *,
                          CommandQueue &) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace ce
