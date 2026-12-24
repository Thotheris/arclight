#pragma once
#include "core/manifest.hpp"
#include "quant/exl3_backend.hpp"
#include <array>
#include <string>

namespace ce {
inline constexpr char text_root[] = "model.language_model.";
inline std::string layer_root(unsigned i) {
    return std::string(text_root) + "layers." + std::to_string(i) + ".";
}
inline constexpr std::array norm_names = {"input_layernorm", "post_attention_layernorm",
                                          "pre_feedforward_layernorm", "post_feedforward_layernorm"};
inline constexpr std::array linear_names = {"self_attn.q_proj",    "self_attn.k_proj", "self_attn.v_proj",
                                            "self_attn.gate_proj", "self_attn.o_proj", "mlp.gate_proj",
                                            "mlp.up_proj",         "mlp.down_proj"};

struct GlimmerWeights {
    struct Layer {
        std::array<float *, 4> norm{};
        // QAT stacks Q,K,V,gate at 0 and gate,up at 5.
        std::array<QuantTensor, 8> linear{};
    };
    // Reduced layer and vocabulary counts are for in-memory contract fixtures.
    GlimmerWeights(std::shared_ptr<ze::ZeContext>, const Manifest &, uint32_t count = 52,
                   uint32_t vocab = 202048);
    std::shared_ptr<ze::ZeContext> ctx;
    std::unique_ptr<QatLinearBackend> qat;
    std::unique_ptr<Exl3LinearBackend> exl;
    std::vector<Layer> layers;
    float *final_norm{};
    QuantTensor head{};
    uint32_t vocab;
    std::string checkpoint_id;
    std::vector<ze::ZeBuffer> storage;
#if CE_ENABLE_TELEMETRY
    // Run A borrows the mapped source for the lifetime of the runner.
    const Manifest *streamed{};
#endif
};
} // namespace ce
