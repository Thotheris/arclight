#pragma once
#include "model/glimmer_runner.hpp"
#include "model/suffix_cache.hpp"

namespace ce {
struct SpecOptions {
    DraftOptions draft;
    TargetSampling sampling;
    bool suffix_copy = false;
    bool full_logits = false;
    bool needs_logits() const {
        return full_logits ||
               ((sampling.temperature > 0 || sampling.temperature_for_row) &&
                (!sampling.top_k || sampling.top_k > top_count));
    }
};

// Host-only proposal shared by the standalone runner and continuous batches.
// The row budget includes the anchor, even on linear suffix bypass.
struct SpecProposal {
    SuffixCache::Copy copy;
    WideTreePlan tree;
    std::array<uint32_t, kMaxTreeRows> ids;
    uint32_t count = 0;

    void prepare(DFlash2Drafter &, const DFlash2Drafter::Target &, int32_t anchor,
                 const SpecOptions &, const SuffixCache &, uint32_t row_budget = kMaxTreeRows);
    std::span<const uint32_t> tokens() const { return std::span(ids).first(count); }
    const WideTreePlan *plan() const { return copy.bypass ? nullptr : &tree; }
    VerifiedPath verify(std::span<const Prediction>, uint32_t pos, const TargetSampling &) const;
    void update_suffix(SuffixCache &, std::span<const int32_t> emitted) const;
};

// Host state paired with one pool slot while another request is active.
struct SpecSession {
    SessionPool *pool;
    uint64_t id;
    DraftContextSnapshot context;
    SuffixCache suffix;
    SpecOptions options;
    int32_t anchor;
};

// A recorded round captures the currently bound KV and draft ring addresses.
// Keep one cache per runner and retire it before either binding changes.
class FusedSpecRound {
  public:
    FusedSpecRound(std::shared_ptr<ze::ZeContext>, GlimmerRunner &);
    ~FusedSpecRound();
    bool supports(const SpecOptions &) const;
    VerifiedPath run(DFlash2Drafter &, const DFlash2Drafter::Target &, int32_t anchor,
                     const SpecOptions &, SuffixCache::Copy &, uint32_t remaining);
    void clear();
    // Per-session retirement: never disturbs other sessions' graphs.
    void evict_kv(const KvCache *kv);
    void evict_draft_context(uint32_t ctx_id);
  private:
    struct Round;
    std::shared_ptr<ze::ZeContext> ctx;
    GlimmerRunner &target;
    std::unique_ptr<Round> round;
};

// One request at a time. The last emitted ID is the next unprocessed
// anchor. The prefix before it is committed to both KV caches.
class SpecRunner {
  public:
    SpecRunner(GlimmerWeights &, KvFormat, const std::filesystem::path &, bool graph = true,
               bool keep_draft_bf16 = false, ze::GraphBackend = ze::GraphBackend::Auto);
    ~SpecRunner();
    VerifiedPath step(uint32_t remaining, bool *was_bypass = nullptr);
    bool can_run_fused_round() const { return fused.supports(options); }
#if CE_ENABLE_TELEMETRY
    size_t capture_capacity() const { return target.captures().capacity(); }
#endif
    int32_t prefill(std::span<const uint32_t>, SpecOptions, Prediction *boundary = nullptr);
    void set_prefix_cache(PrefixCache *p, uint32_t block = 256,
                          PrefixWrite policy = PrefixWrite::RepeatAndBoundary) {
        target.set_prefix_cache(p, block, policy);
    }
    PrefillStats last_prefill() const { return target.last_prefill(); }
    void bind_session(SessionPool *pool = nullptr, uint64_t id = 0);
    SpecSession suspend();
    void resume(SessionPool &, SpecSession &&);
    // Separate synchronous phases allow the benchmark to time the host
    // calls without instrumenting production graphs or model code.
    bool propose(); // true for a linear suffix bypass
    void verify();
    VerifiedPath commit(uint32_t remaining);
#if CE_ENABLE_TELEMETRY
    // Read-only diagnostic access for arclight-profile-track0. Compiled out in release.
    const DFlash2Drafter &debug_drafter() const { return drafter; }
    const WideTreePlan *debug_tree() const { return proposal.plan(); }
    VerifiedPath debug_accepted() const { return accepted; }
    int32_t debug_anchor() const { return anchor; }
#endif

  private:
    VerifiedPath finish(uint32_t remaining);
    SessionPool *bound_pool = nullptr;
    uint64_t session_id = 0;
    GlimmerRunner target;
    DFlash2Drafter drafter;
    DFlash2Drafter::Target shared;
    SuffixCache suffix;
    SpecOptions options;
    SpecProposal proposal;
    VerifiedPath accepted;
    int32_t anchor{};
    FusedSpecRound fused;
    enum class Phase { Idle, Draft, Verify, Commit } phase = Phase::Idle;
};
} // namespace ce
