#pragma once

#include "ce/status.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string_view>

namespace ce {

enum class AttentionType : uint8_t {
    Sliding,
    Full,
};

enum class RmsNormVariant : uint8_t {
    Scaleless,        // x * rsqrt(mean(x^2) + eps)                -- embed_norm, q_norm, k_norm
    CenteredOnePlusW, // x * rsqrt(mean(x^2) + eps) * (1.0 + w)    -- 4 transformer layer norms
    StandardW,        // x * rsqrt(mean(x^2) + eps) * w            -- model.language_model.norm ONLY
};

enum class NormSite : uint8_t {
    EmbedNorm,
    QNorm,
    KNorm,
    InputLayernorm,
    PostAttentionLayernorm,
    PreFeedforwardLayernorm,
    PostFeedforwardLayernorm,
    FinalNorm,
};

struct NormSpec {
    RmsNormVariant variant;
    double eps;
    bool has_weight;
    bool pre_fold_one_plus_w;
};

[[nodiscard]] constexpr std::string_view attention_type_name(AttentionType type) noexcept {
    switch (type) {
        case AttentionType::Sliding: return "sliding_attention";
        case AttentionType::Full:    return "full_attention";
    }
    return "unknown";
}

[[nodiscard]] constexpr std::string_view rms_norm_variant_name(RmsNormVariant variant) noexcept {
    switch (variant) {
        case RmsNormVariant::Scaleless:        return "scaleless";
        case RmsNormVariant::CenteredOnePlusW: return "centered_1_plus_w";
        case RmsNormVariant::StandardW:        return "standard_w";
    }
    return "unknown";
}

enum class KvFormat : uint8_t {
    BF16,
    FP16,
    FP8_E4M3,
    Q8_0,
    Q4_gs32, // Meta fractional Q4 (gs=32, 20 B per 32 elements)
    Q4_0,    // Symmetric Q4_0 (gs=32, 18 B per 32 elements)
    Q4_g64,  // Rotated H_128*D asymmetric Q4 (gs=64, 18 B per 32 elems / 72 B per token-head for K or V)
};

struct KvFormatSpec {
    KvFormat format;
    std::string_view name;
    uint32_t bytes_per_32_elems;
};

[[nodiscard]] constexpr KvFormatSpec kv_format_spec(KvFormat fmt) noexcept {
    switch (fmt) {
        case KvFormat::BF16:     return {KvFormat::BF16,     "BF16",    64};
        case KvFormat::FP16:     return {KvFormat::FP16,     "FP16",    64};
        case KvFormat::FP8_E4M3: return {KvFormat::FP8_E4M3, "FP8",     32};
        case KvFormat::Q8_0:     return {KvFormat::Q8_0,     "Q8_0",    34};
        case KvFormat::Q4_gs32:  return {KvFormat::Q4_gs32,  "Q4_gs32", 20};
        case KvFormat::Q4_0:     return {KvFormat::Q4_0,     "Q4_0",    18};
        case KvFormat::Q4_g64:   return {KvFormat::Q4_g64,   "Q4_g64",  18};
    }
    return {KvFormat::BF16, "UNKNOWN", 0};
}

struct MuseGlimmerConfig {
    uint32_t num_hidden_layers       = 52;
    uint32_t hidden_size             = 6656;
    uint32_t intermediate_size       = 19968;
    uint32_t num_attention_heads     = 32;
    uint32_t num_key_value_heads     = 2;
    uint32_t head_dim                = 128;
    uint32_t vocab_size              = 202048;
    uint32_t max_position_embeddings = 1048576;
    uint32_t sliding_window          = 2048;
    uint32_t local_layers_per_group  = 3; // 3:1 sliding/full schedule

    double rope_theta              = 500000.0;
    double rms_norm_eps            = 1e-5;
    double post_norm_eps           = 1e-8;
    double qk_scale_factor         = 3.87;
    double output_multiplier       = 0.19611613513818404; // 1 / sqrt(hidden_size / 256)
    double final_logit_softcapping = 20.0;

    bool tie_word_embeddings = false;
    bool attention_bias      = false;

    uint32_t bos_token_id   = 200000;
    uint32_t eos_token_id   = 200001;
    uint32_t eot_token_id   = 200008;
    uint32_t pad_token_id   = 200018;
    uint32_t video_token_id = 200091;
    uint32_t image_token_id = 200092;

    [[nodiscard]] static constexpr MuseGlimmerConfig glimmer_1_5_30b() noexcept {
        return MuseGlimmerConfig{};
    }

    [[nodiscard]] constexpr uint32_t q_dim() const noexcept {
        return num_attention_heads * head_dim;
    }

    [[nodiscard]] constexpr uint32_t kv_dim() const noexcept {
        return num_key_value_heads * head_dim;
    }

    [[nodiscard]] constexpr uint32_t gqa_ratio() const noexcept {
        return num_key_value_heads == 0 ? 0 : (num_attention_heads / num_key_value_heads);
    }

    [[nodiscard]] constexpr uint32_t schedule_period() const noexcept {
        return local_layers_per_group + 1;
    }

    [[nodiscard]] constexpr AttentionType layer_attention_type(uint32_t layer_idx) const noexcept {
        const uint32_t period = schedule_period();
        return (layer_idx % period) == local_layers_per_group
                   ? AttentionType::Full
                   : AttentionType::Sliding;
    }

    [[nodiscard]] constexpr bool layer_is_local(uint32_t layer_idx) const noexcept {
        return layer_attention_type(layer_idx) == AttentionType::Sliding;
    }

    [[nodiscard]] constexpr bool layer_is_global_nope(uint32_t layer_idx) const noexcept {
        return layer_attention_type(layer_idx) == AttentionType::Full;
    }

    [[nodiscard]] constexpr double layer_rope_theta(uint32_t layer_idx) const noexcept {
        return layer_is_local(layer_idx) ? rope_theta : 0.0;
    }

    [[nodiscard]] constexpr uint32_t num_global_layers() const noexcept {
        return num_hidden_layers / schedule_period();
    }

    [[nodiscard]] constexpr uint32_t num_local_layers() const noexcept {
        return num_hidden_layers - num_global_layers();
    }

    [[nodiscard]] constexpr NormSpec norm_spec(NormSite site) const noexcept {
        switch (site) {
            case NormSite::EmbedNorm:
            case NormSite::QNorm:
            case NormSite::KNorm:
                return {RmsNormVariant::Scaleless, rms_norm_eps, false, false};
            case NormSite::InputLayernorm:
            case NormSite::PreFeedforwardLayernorm:
                return {RmsNormVariant::CenteredOnePlusW, rms_norm_eps, true, true};
            case NormSite::PostAttentionLayernorm:
            case NormSite::PostFeedforwardLayernorm:
                return {RmsNormVariant::CenteredOnePlusW, post_norm_eps, true, true};
            case NormSite::FinalNorm:
                return {RmsNormVariant::StandardW, rms_norm_eps, true, false};
        }
        return {RmsNormVariant::Scaleless, rms_norm_eps, false, false};
    }

    [[nodiscard]] double sdpa_scale() const noexcept {
        return 1.0 / std::sqrt(static_cast<double>(head_dim));
    }

    [[nodiscard]] double combined_q_sdpa_scale() const noexcept {
        return qk_scale_factor / std::sqrt(static_cast<double>(head_dim));
    }

    [[nodiscard]] Result<void> validate() const {
        if (num_hidden_layers == 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "num_hidden_layers", "must be > 0");
        }
        if (local_layers_per_group != 3) {
            return Result<void>::err(ErrorCode::InvalidConfig, "local_layers_per_group",
                                     "Muse Glimmer 1.5 requires 3:1 sliding/full schedule");
        }
        if ((num_hidden_layers % schedule_period()) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "num_hidden_layers",
                                     "must be divisible by schedule period (4)");
        }
        if (hidden_size == 0 || (hidden_size % 128) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "hidden_size",
                                     "must be a positive multiple of 128 for H_128");
        }
        if (intermediate_size == 0 || (intermediate_size % 128) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "intermediate_size",
                                     "must be a positive multiple of 128 for H_128");
        }
        if (head_dim == 0 || (head_dim % 128) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "head_dim",
                                     "must be a positive multiple of 128 (SIMD16 NeoX RoPE)");
        }
        if (num_attention_heads == 0 || num_key_value_heads == 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "num_attention_heads/num_key_value_heads",
                                     "head counts must be > 0");
        }
        if ((num_attention_heads % num_key_value_heads) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "num_attention_heads",
                                     "must be divisible by num_key_value_heads");
        }
        if ((q_dim() % 128) != 0 || (kv_dim() % 128) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "q_dim/kv_dim",
                                     "must be multiples of 128 for H_128");
        }
        if (vocab_size == 0 || (vocab_size % 64) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "vocab_size",
                                     "must be a positive multiple of 64");
        }
        if (sliding_window == 0 || (sliding_window % 128) != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "sliding_window",
                                     "must be a positive multiple of 128");
        }
        if (max_position_embeddings < sliding_window) {
            return Result<void>::err(ErrorCode::InvalidConfig, "max_position_embeddings",
                                     "must be >= sliding_window");
        }
        if (attention_bias) {
            return Result<void>::err(ErrorCode::InvalidConfig, "attention_bias",
                                     "Muse Glimmer 1.5 text backbone is bias-free");
        }
        if (!std::isfinite(rope_theta) || rope_theta <= 0.0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "rope_theta",
                                     "must be finite and > 0.0");
        }
        if (!std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "rms_norm_eps",
                                     "must be finite and > 0.0");
        }
        if (!std::isfinite(post_norm_eps) || post_norm_eps <= 0.0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "post_norm_eps",
                                     "must be finite and > 0.0");
        }
        if (post_norm_eps >= rms_norm_eps) {
            return Result<void>::err(ErrorCode::InvalidConfig, "post_norm_eps",
                                     "must be strictly smaller than rms_norm_eps (1e-8 vs 1e-5)");
        }
        if (!std::isfinite(qk_scale_factor) || qk_scale_factor <= 0.0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "qk_scale_factor",
                                     "must be finite and > 0.0");
        }
        if (!std::isfinite(final_logit_softcapping) || final_logit_softcapping <= 0.0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "final_logit_softcapping",
                                     "must be finite and > 0.0");
        }
        const double expected_mult = 1.0 / std::sqrt(static_cast<double>(hidden_size) / 256.0);
        if (!std::isfinite(output_multiplier) || output_multiplier <= 0.0 ||
            std::abs(output_multiplier - expected_mult) > 1e-12) {
            return Result<void>::err(ErrorCode::InvalidConfig, "output_multiplier",
                                     "must match 1 / sqrt(hidden_size / 256)");
        }
        if (bos_token_id >= vocab_size || eos_token_id >= vocab_size ||
            eot_token_id >= vocab_size || pad_token_id >= vocab_size ||
            video_token_id >= vocab_size || image_token_id >= vocab_size) {
            return Result<void>::err(ErrorCode::InvalidConfig, "special_tokens",
                                     "token IDs must be < vocab_size");
        }
        return Result<void>::ok();
    }

    // Exact canonical Muse Glimmer 1.5 30B check (dimensions + exact constants).
    [[nodiscard]] Result<void> validate_glimmer_1_5_30b() const {
        auto r = validate();
        if (!r) return r;
        if (num_hidden_layers != 52 || hidden_size != 6656 || intermediate_size != 19968 ||
            num_attention_heads != 32 || num_key_value_heads != 2 || head_dim != 128 ||
            vocab_size != 202048 || max_position_embeddings != 1048576 ||
            sliding_window != 2048 || tie_word_embeddings) {
            return Result<void>::err(ErrorCode::InvalidConfig, "geometry",
                                     "does not match canonical Muse Glimmer 1.5 30B dimensions");
        }
        if (rope_theta != 500000.0 || rms_norm_eps != 1e-5 || post_norm_eps != 1e-8 ||
            qk_scale_factor != 3.87 || final_logit_softcapping != 20.0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "hyperparameters",
                                     "does not match canonical Muse Glimmer 1.5 30B constants");
        }
        return Result<void>::ok();
    }

    // ---- Exact Parameter Census (text-only LM) ----

    [[nodiscard]] constexpr uint64_t per_layer_attn_params() const noexcept {
        const uint64_t h = hidden_size;
        const uint64_t q = q_dim();
        const uint64_t kv = kv_dim();
        // q_proj + k_proj + v_proj + gate_proj + o_proj
        return (q + kv + kv + q + q) * h;
    }

    [[nodiscard]] constexpr uint64_t per_layer_mlp_params() const noexcept {
        // gate_proj + up_proj + down_proj
        return 3ULL * static_cast<uint64_t>(intermediate_size) * static_cast<uint64_t>(hidden_size);
    }

    [[nodiscard]] constexpr uint64_t per_layer_linear_params() const noexcept {
        return per_layer_attn_params() + per_layer_mlp_params();
    }

    [[nodiscard]] constexpr uint64_t per_layer_norm_params() const noexcept {
        // input, post_attn, pre_ffn, post_ffn (embed/q/k norms are scaleless)
        return 4ULL * static_cast<uint64_t>(hidden_size);
    }

    [[nodiscard]] constexpr uint64_t embed_params() const noexcept {
        return static_cast<uint64_t>(vocab_size) * static_cast<uint64_t>(hidden_size);
    }

    [[nodiscard]] constexpr uint64_t lm_head_params() const noexcept {
        return static_cast<uint64_t>(vocab_size) * static_cast<uint64_t>(hidden_size);
    }

    [[nodiscard]] constexpr uint64_t total_norm_params() const noexcept {
        // 52 * 4 layer norms + 1 final norm
        return static_cast<uint64_t>(num_hidden_layers) * per_layer_norm_params() +
               static_cast<uint64_t>(hidden_size);
    }

    [[nodiscard]] constexpr uint64_t active_linear_params_per_token() const noexcept {
        return static_cast<uint64_t>(num_hidden_layers) * per_layer_linear_params() +
               lm_head_params();
    }

    [[nodiscard]] constexpr uint64_t total_lm_params() const noexcept {
        const uint64_t tied_head = tie_word_embeddings ? 0ULL : lm_head_params();
        return embed_params() + tied_head +
               static_cast<uint64_t>(num_hidden_layers) * per_layer_linear_params() +
               total_norm_params();
    }

    // ---- Exact KV Cache Byte Budget (batch = 1) ----

    [[nodiscard]] constexpr uint64_t kv_elements_per_layer_token() const noexcept {
        return 2ULL * static_cast<uint64_t>(kv_dim()); // K + V
    }

    [[nodiscard]] constexpr uint64_t global_kv_bytes_per_token(KvFormat global_fmt) const noexcept {
        const uint64_t elems = static_cast<uint64_t>(num_global_layers()) * kv_elements_per_layer_token();
        return (elems / 32ULL) * static_cast<uint64_t>(kv_format_spec(global_fmt).bytes_per_32_elems);
    }

    [[nodiscard]] constexpr uint64_t local_swa_kv_bytes(uint64_t seq_len, KvFormat local_fmt) const noexcept {
        const uint64_t capped = std::min<uint64_t>(seq_len, sliding_window);
        const uint64_t elems =
            static_cast<uint64_t>(num_local_layers()) * capped * kv_elements_per_layer_token();
        return (elems / 32ULL) * static_cast<uint64_t>(kv_format_spec(local_fmt).bytes_per_32_elems);
    }

    [[nodiscard]] constexpr uint64_t global_kv_bytes(uint64_t seq_len, KvFormat global_fmt) const noexcept {
        return seq_len * global_kv_bytes_per_token(global_fmt);
    }

    [[nodiscard]] constexpr uint64_t kv_cache_bytes(uint64_t seq_len,
                                                    KvFormat local_fmt,
                                                    KvFormat global_fmt) const noexcept {
        return local_swa_kv_bytes(seq_len, local_fmt) + global_kv_bytes(seq_len, global_fmt);
    }

    [[nodiscard]] constexpr uint64_t kv_cache_bytes(uint64_t seq_len,
                                                    KvFormat uniform_fmt) const noexcept {
        return kv_cache_bytes(seq_len, uniform_fmt, uniform_fmt);
    }

    // Rotated H_128 * D asymmetric Q4_g64 KV helper: 64 B packed u4 + 8 B (bf16 scale, min) per 128-dim K or V head.
    [[nodiscard]] constexpr uint64_t q4_g64_bytes_per_token_head() const noexcept {
        return (static_cast<uint64_t>(head_dim) / 64ULL) * 36ULL;
    }

    [[nodiscard]] constexpr uint64_t rotated_q4_g64_kv_bytes(uint64_t seq_len,
                                                             KvFormat local_fmt = KvFormat::BF16) const noexcept {
        return kv_cache_bytes(seq_len, local_fmt, KvFormat::Q4_g64);
    }
};

} // namespace ce
