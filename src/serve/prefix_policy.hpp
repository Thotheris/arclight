#pragma once

#include <cstdint>
#include <optional>

namespace ce::serve {

// Probe length for PrefixCache::lookup_longest: bounded top-64 sampling can
// draw from a complete N-token prediction; full-logit sampling needs N-1.
constexpr uint32_t prefix_probe_length(uint32_t prompt_tokens, bool needs_logits) {
    return needs_logits ? prompt_tokens - 1 : prompt_tokens;
}

// A full-N hit without a stored prediction (e.g. an aligned boundary entry)
// retries at N-1 for bounded sampling rather than failing or missing.
constexpr bool prefix_retry_previous(uint32_t prompt_tokens, bool needs_logits,
                                     uint32_t matched_tokens, bool has_prediction) {
    return !needs_logits && matched_tokens == prompt_tokens && !has_prediction;
}

enum class PrefixCheckpointSave { None, Boundary, Last, FullEndpoint };

// Shared write policy for prefill chunk/checkpoint planning. Mirrors
// PrefixWrite in GlimmerRunner; engine_adapter maps caching() to
// RepeatAndBoundary and !caching() to ReadOnly.
enum class PrefixWritePolicy : uint8_t { ReadOnly, BoundaryOnly, RepeatAndBoundary };

struct PrefixChunkPlan {
    uint32_t end;
    uint32_t draft_earliest;
    PrefixCheckpointSave save;
};

// Choose the next chunk endpoint and cache checkpoint.
// ReadOnly stops only at N and saves nothing. BoundaryOnly stops at and saves
// the aligned boundary (never N-1 or N). RepeatAndBoundary also stops at and
// saves N-1 when needs_logits, and saves N (`FullEndpoint` wins over
// `Boundary` when they coincide). draft_earliest is the next observation
// checkpoint (boundary / last / prompt_tokens) for draft dead-row skip.
constexpr PrefixChunkPlan plan_prefix_chunk(uint32_t pos, uint32_t prompt_tokens,
                                            uint32_t block_tokens, uint32_t step,
                                            PrefixWritePolicy policy, bool needs_logits) {
    const uint32_t last = prompt_tokens - 1;
    const uint32_t boundary = last - last % block_tokens;
    const bool write = policy != PrefixWritePolicy::ReadOnly;
    const bool repeat = policy == PrefixWritePolicy::RepeatAndBoundary;
    std::optional<uint32_t> next_stop;
    if (write && boundary > pos && boundary < prompt_tokens)
        next_stop = boundary;
    if (repeat && needs_logits && last > pos && (!next_stop || last < *next_stop))
        next_stop = last;
    const uint32_t target = next_stop.value_or(prompt_tokens);
    const uint32_t remaining = target > pos ? target - pos : 0;
    const uint32_t end = pos + (step < remaining ? step : remaining);
    PrefixCheckpointSave save = PrefixCheckpointSave::None;
    if (repeat && end == prompt_tokens)
        save = PrefixCheckpointSave::FullEndpoint;
    else if (write && boundary > 0 && end == boundary)
        save = PrefixCheckpointSave::Boundary;
    else if (repeat && needs_logits && end == last)
        save = PrefixCheckpointSave::Last;
    return {end, target, save};
}

// Legacy boolean wrapper: cache_stops == true matches RepeatAndBoundary.
constexpr PrefixChunkPlan plan_prefix_chunk(uint32_t pos, uint32_t prompt_tokens,
                                            uint32_t block_tokens, uint32_t step,
                                            bool cache_stops, bool needs_logits) {
    auto plan = plan_prefix_chunk(pos, prompt_tokens, block_tokens, step,
                                  cache_stops ? PrefixWritePolicy::RepeatAndBoundary
                                              : PrefixWritePolicy::ReadOnly,
                                  needs_logits);
    if (!cache_stops && plan.end == prompt_tokens)
        plan.save = PrefixCheckpointSave::FullEndpoint;
    return plan;
}

} // namespace ce::serve
