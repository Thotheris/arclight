#pragma once

#include "ce/status.hpp"

#include <cmath>
#include <cstdint>
#include <string_view>

namespace ce {

// Wide-tree DFlash-2 / DBlaze-P8 speculative verification limits.
// W <= 31 non-root candidates + 1 anchor fits inside a 32-bit ancestor mask.
inline constexpr uint32_t kMaxTreeRows  = 32;
inline constexpr uint8_t  kMaxTreeDepth = 15;

enum class TreeScoringMode : uint8_t {
    BestFirstTemp,     // GPU best-first frontier expansion with separate tree_temp
    ZeroEntropyGumbel, // Shared keyed Gumbel-max uniform tree ranking (ZE, beta=0.25)
};

[[nodiscard]] constexpr std::string_view tree_scoring_mode_name(TreeScoringMode mode) noexcept {
    switch (mode) {
        case TreeScoringMode::BestFirstTemp:     return "BestFirstTemp";
        case TreeScoringMode::ZeroEntropyGumbel: return "ZeroEntropyGumbel";
    }
    return "UNKNOWN";
}

// Backend-free POD verification plan passed from draft tree builder to target verify.
struct WideTreePlan {
    uint32_t m = 0;                       // Total rows including root anchor (1..kMaxTreeRows)
    uint32_t anc_mask[kMaxTreeRows]{};    // Bitmask of ancestors including self (bit i)
    int8_t parent[kMaxTreeRows]{};        // Root = -1; node i requires 0 <= parent[i] < i
    uint8_t depth[kMaxTreeRows]{};        // Root = 0; node i requires depth[parent[i]] + 1 <= 15
    int32_t tokens[kMaxTreeRows]{};       // Candidate token IDs (anchor at index 0)
    TreeScoringMode scoring_mode = TreeScoringMode::BestFirstTemp;
    float tree_temp = 1.4f;               // Tree-widening temperature (strictly separate from sampling temp)
    float ze_beta   = 0.25f;              // Zero-Entropy shared-uniform scoring weight

    [[nodiscard]] Result<void> validate() const {
        if (m == 0 || m > kMaxTreeRows) {
            return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.m",
                                     "must be in [1, 32]");
        }
        if (!std::isfinite(tree_temp) || tree_temp <= 0.0f) {
            return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.tree_temp",
                                     "must be finite and > 0.0");
        }
        if (!std::isfinite(ze_beta) || ze_beta < 0.0f) {
            return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.ze_beta",
                                     "must be finite and >= 0.0");
        }
        if (parent[0] != -1) {
            return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.parent[0]",
                                     "root parent must be -1");
        }
        if (depth[0] != 0) {
            return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.depth[0]",
                                     "root depth must be 0");
        }
        if (anc_mask[0] != 1u) {
            return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.anc_mask[0]",
                                     "root ancestor mask must be 1");
        }

        for (uint32_t i = 1; i < m; ++i) {
            if (parent[i] < 0 || static_cast<uint32_t>(parent[i]) >= i) {
                return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.parent",
                                         "node parent must satisfy 0 <= parent[i] < i");
            }
            const auto p = static_cast<uint32_t>(parent[i]);
            if (depth[i] > kMaxTreeDepth) {
                return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.depth",
                                         "node depth must be <= 15");
            }
            if (depth[i] != static_cast<uint8_t>(depth[p] + 1u)) {
                return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.depth",
                                         "node depth must equal depth[parent[i]] + 1");
            }
            const uint32_t expected_mask = anc_mask[p] | (1u << i);
            if (anc_mask[i] != expected_mask) {
                return Result<void>::err(ErrorCode::InvalidConfig, "WideTreePlan.anc_mask",
                                         "must equal anc_mask[parent[i]] | (1u << i)");
            }
        }
        return Result<void>::ok();
    }
};

} // namespace ce
