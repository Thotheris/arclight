#pragma once

#include "ce/model_config.hpp"
#include "ce/quant_backend.hpp"
#include "ce/status.hpp"
#include "core/scratch.hpp"

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ce {

struct PrefixFingerprint {
    std::string checkpoint_id;
    QuantFormat quant_format = QuantFormat::FRAC_Q4_256;
    KvFormat kv_format = KvFormat::BF16; // Global layers. Local rings are BF16.
    bool has_drafter = false;
    std::string drafter_id; // Include both checkpoint identity and precision.
    uint32_t block_tokens = 256;
    bool operator==(const PrefixFingerprint &) const = default;
};

struct PrefixSnapshot {
    PrefixFingerprint fingerprint;
    std::vector<uint32_t> tokens;
    uint32_t seq_len = 0;
    int32_t last_predicted_token = -1;

    // Global layers hold the committed prefix. Keep local and draft rings
    // in physical slot order, including any speculative padding slots.
    std::array<std::vector<uint8_t>, 52> kv_layers;
    std::array<uint32_t, 52> kv_layer_lengths{};
    bool has_draft_context = false;
    uint32_t draft_length = 0;
    std::array<std::vector<uint8_t>, 5> draft_k_rings;
    std::array<std::vector<uint8_t>, 5> draft_v_rings;
    // KvSnapshot::oldest can advance on speculative writes before rollback.
    std::array<uint32_t, 52> kv_layer_oldest{};

    // Optional exact post-prefill prediction at position seq_len. Only consumed
    // by callers whose sampling reads top-64 (never full-vocab logits).
    bool has_prediction = false;
    std::array<TopToken, 64> prediction_top{};

    // Token storage and all target/draft buffers, excluding container overhead.
    [[nodiscard]] uint64_t payload_bytes() const;
    bool operator==(const PrefixSnapshot &) const;
};

struct PrefixCacheConfig {
    uint64_t ram_budget_bytes = 4ULL << 30;
    std::filesystem::path spill_dir{}; // Dedicated to this cache. Empty disables spill.
    uint64_t spill_budget_bytes = 0;   // Unlimited if spill is enabled.
};

class PrefixCache {
  public:
    struct LookupHit {
        uint32_t matched_tokens = 0;
        bool from_spill = false;
        // Shared immutable lease: RAM hits copy no payload under the mutex and
        // stay valid after eviction or clear().
        std::shared_ptr<const PrefixSnapshot> snapshot;
    };
    struct Stats {
        uint64_t ram_entries = 0, ram_bytes = 0;
        uint64_t spill_entries = 0, spill_bytes = 0;
        uint64_t ram_hits = 0, spill_hits = 0, misses = 0, evictions = 0, corrupt_rejects = 0;
        uint64_t removal_failures = 0;
    };

    explicit PrefixCache(PrefixCacheConfig config = {});
    ~PrefixCache();

    Result<void> insert(PrefixSnapshot snapshot);
    // Exact length first, then unaligned endpoints nested inside aligned
    // blocks and complete block boundaries, longest first across both tiers.
    // The result owns its bytes independently of eviction.
    Result<std::optional<LookupHit>> lookup_longest(const PrefixFingerprint &fp,
                                                    std::span<const uint32_t> tokens);
    [[nodiscard]] Stats stats() const;
    // Synchronously demote RAM entries to the configured disk tier.
    Result<void> spill_all();
    // Drop RAM entries and reset counters. By default keep disk entries usable.
    // After clear(false) the unaligned secondary index is forgotten, so an
    // oversized (disk-only) unaligned endpoint stays reachable by exact or
    // aligned probes only until a promotion re-indexes its bucket.
    void clear(bool remove_spill_files = false);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ce
