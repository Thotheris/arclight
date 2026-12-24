#pragma once
#include "core/exl3_reader.hpp"
#include <algorithm>
#include "quant/qat_backend.hpp" // shared borrowed CommandQueue

namespace ce {

struct Exl3Desc {
    uint32_t rate2;
    Exl3Codebook codebook;
};

// Load is synchronous. All compute methods append to the caller's in-order list.
// Keep this backend, weights and activation scratch live through submission.
class Exl3LinearBackend final : public ILinearKernel {
  public:
    explicit Exl3LinearBackend(std::shared_ptr<ze::ZeContext>);
    ~Exl3LinearBackend() override;
    bool supports(const QuantTensor &) const noexcept override;

    static constexpr size_t staging_limit = 16u << 20;
    // Each backend records onto one ordered stream. Its prefill launches
    // reuse a single reconstructed slice, allocated on first prefill.
    static constexpr uint32_t split_threads = 128;
    static constexpr size_t slice_bytes = 32u << 20;
    static constexpr uint32_t slice_width(uint32_t k) {
        return std::min(4096u, uint32_t(slice_bytes / k) / 128 * 128);
    }
    QuantTensor load(const Exl3Linear &, const Safetensors *owner = nullptr,
                     const TensorView *bias = nullptr);
    QuantTensor load(const Manifest &, const std::string &name);

    static size_t scratch_bytes(uint32_t m, uint32_t k, ComputeDomain);
    static RotatedAct bind_input(void *scratch, size_t bytes, uint32_t m, uint32_t k, ComputeDomain);
    void prepare_input(const void *, uint32_t, const RotationSpec &, ComputeDomain, RotatedAct &,
                       CommandQueue &) override;
    // Bind a fresh cache for each immutable BF16 source on one list. Sibling
    // projections reuse the cached result when their interned suh matches.
    void prepare_shared(const void *x, const QuantTensor &, RotatedAct &cache, CommandQueue &);
    // Optional second A8 digit [M,K], and optional unnormalized FP16 rotation.
    // For R > 128 provide an FP32 [M,K] workspace and bitfield signs only.
    void rotate_a8(const void *bf16, const RotationSpec &, RotatedAct &, CommandQueue &,
                   void *residual = nullptr, void *fp16 = nullptr, void *work = nullptr);
    // Outputs are FP32 [M,N]. The optional residual is produced by rotate_a8.
    void gemv(const RotatedAct &, const QuantTensor &, void *, CommandQueue &) override;
    void gemv_residual(const RotatedAct &, const void *residual, const QuantTensor &, void *,
                       CommandQueue &);
    // dst holds [count/16][K/32][16][8 u32], with first/count in columns.
    void reconstruct_i8_slice(const QuantTensor &, uint32_t first, uint32_t count, void *dst,
                              CommandQueue &);
    void gemm(const RotatedAct &, const QuantTensor &, void *, CommandQueue &) override;
    void moe_group_linear(const RotatedAct &, const QuantTensor *const *, const uint32_t *, uint32_t,
                          void *, CommandQueue &) override;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace ce
