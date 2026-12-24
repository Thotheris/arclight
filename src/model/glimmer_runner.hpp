#pragma once
#include "ce/telemetry.hpp"
#include "model/dflash2.hpp"
#include "model/prefix_cache.hpp"
#include "ce/spec_tree.hpp"
#include "xpu/ze_graph.hpp"
#include "model/glimmer_weights.hpp"
#include "core/scratch.hpp"

namespace ce {
// Argmax transfers only top[0]. The remaining entries are value-initialized.
enum class PredictionOutput { Top64, Argmax };
struct Prediction {
    std::array<TopToken, top_count> top{};
    std::vector<float> logits;
};
#if CE_ENABLE_TELEMETRY
enum class Fault { None, PostEps, QScale, GlobalRope, Gate };
struct Capture {
    uint32_t layer, position;
    TapPoint point;
    std::vector<float> values;
};
#endif

class SessionPool;
class KvCache;
struct BatchSlot {
    SessionPool *pool;
    uint64_t session_id;
    KvCache *kv;
    std::span<const uint32_t> tokens;
    const WideTreePlan *tree = nullptr;
    bool full_logits = false;
};
// Save the last complete block before the live tail and optionally the
// N-1 state. ReadOnly probes without synchronously exporting new snapshots.
enum class PrefixWrite { RepeatAndBoundary, Boundary, ReadOnly };
struct PrefillStats {
    uint32_t matched_prefix_tokens = 0;
    bool prefix_from_spill = false;
    double restore_ms = 0, suffix_prefill_ms = 0;
};

// One synchronous command stream. The weights and their context must outlive this runner.
// The prediction is always for the position following the last supplied token.
class GlimmerRunner {
  public:
    explicit GlimmerRunner(GlimmerWeights &, KvFormat = KvFormat::BF16,
                           PredictionOutput = PredictionOutput::Top64);
    ~GlimmerRunner();
    void reset();
    // Bind at a committed boundary. A null pool returns to the private cache.
    void bind_session(SessionPool *pool = nullptr, uint64_t id = 0);
    // A borrowed cache applies at position zero. Reset before a new prompt.
    void set_prefix_cache(PrefixCache *, uint32_t block_tokens = 256,
                          PrefixWrite = PrefixWrite::RepeatAndBoundary);
    PrefillStats last_prefill() const;
    void set_graph(bool enabled, ze::GraphBackend = ze::GraphBackend::Auto);
    // Linear verification consumes all rows. Tree verification is provisional
    // until commit_path (an empty path rejects the entire proposal).
    std::vector<Prediction> verify_rows(std::span<const uint32_t>, bool logits = false);
    std::vector<Prediction> verify_rows(const WideTreePlan &, bool logits = false);
    void commit_path(std::span<const uint8_t>);
    Prediction prefill(std::span<const uint32_t>, bool logits = false);
    bool supports_wide_prefill() const;
    // S4: QAT short prompts (33..511) project all rows in one wide-linear pass
    // and run serial decode attention in <=32-row slices. Toggle for A/B parity.
    void set_decoupled_short_prefill(bool enabled);
    bool supports_decoupled_short_prefill() const;
    Prediction prefill_chunk(std::span<const uint32_t>, bool wide, bool compute_pred, bool full_logits,
                             DFlash2Drafter * = nullptr, uint32_t draft_earliest = UINT32_MAX);
    // Rows are packed in slot order. Commit each provisional tree before reusing
    // its cache. Rebind a batch participant before resuming single-slot replay.
    std::vector<Prediction> batch_forward(std::span<const BatchSlot>, bool capture_taps = false);
    void commit_slot_tree(KvCache &, uint32_t pos0, std::span<const uint8_t>);
    struct SlotCommit {
        KvCache *kv;
        uint32_t pos;
        std::span<const uint8_t> path;
        bool is_tree;
    };
    // All tree compactions (and host-only bypass rollbacks) in one flush.
    void commit_slot_trees(std::span<const SlotCommit>);
    DFlash2Drafter::Taps tap_rows(uint32_t row_offset = 0) const;
    DFlash2Drafter::Target drafter_target();
    std::vector<Prediction> spec_verify(std::span<const uint32_t>, bool full, const WideTreePlan *);
    void spec_commit(DFlash2Drafter &, uint32_t rows, std::span<const uint8_t>, bool linear);
    Prediction decode_step(uint32_t token, bool logits = false);
    Prediction forward_tokens(std::span<const uint32_t>, uint32_t pos0, bool logits = false);
#if CE_ENABLE_TELEMETRY
    // Borrow one live recorder for serial decode. Detach with nullptr.
    void set_live_tap(class LiveTap *);
    void set_stream_cache_budget(uint64_t bytes);
    void set_plan(TelemetryPlan, Fault = Fault::None);
    const std::vector<Capture> &captures() const;
#endif
  private:
    friend class SpecRunner;
    friend class FusedSpecRound;
    bool graph_enabled() const;
    PredictionOutput output() const;
    ze::GraphBackend graph_backend() const;
    uint64_t graph_generation() const;
    void on_graph_invalidation(std::function<void()>);
    void on_kv_retire(std::function<void(KvCache *)>);
    const KvCache *bound_kv() const;
    uint64_t bound_kv_generation() const;
#if CE_ENABLE_TELEMETRY
    bool is_telemetry_active() const;
#endif
    void reserve_for_spec(uint32_t pos, uint32_t m);
    ze::StepState *device_step_state();
    const TopToken *device_head_top() const;
    DFlash2Drafter::Taps spec_feature_taps() const;
    const uint64_t *kv_layer_table() const;
    uint32_t kv_global_slot_words() const;
    void record_spec_verify(ze::ze_command_list_handle_t, uint32_t m, uint32_t splits,
                            bool greedy_top1 = false);
    void publish_spec_round(uint32_t m, uint32_t keep);
    Prediction cached_prefill(std::span<const uint32_t>, bool full, DFlash2Drafter *);
    Prediction spec_prefill(std::span<const uint32_t>, bool full, DFlash2Drafter &);
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace ce
