#pragma once
#include "ce/quant_backend.hpp"
#include "ce/spec_tree.hpp"
#include "xpu/ze_graph.hpp"
#include <array>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if CE_ENABLE_TELEMETRY
#include "core/scratch.hpp"
#endif

namespace ce {
#if CE_ENABLE_TELEMETRY
// Host copy of the last non-captured proposal's device scratch. Compiled
// out entirely when CE_ENABLE_TELEMETRY=0.
struct DraftDebugSnapshot {
    // Packed projection geometry from the last propose_rows: logical depth d
    // maps to packed row (d - proj_off) in top/partial/hp below.
    uint32_t proj_rows = 0, proj_off = 0;
    std::vector<TopToken> top;     // proj_rows packed rows x 16 candidates
    std::vector<TopToken> partial; // proj_rows x 198 tiles x 16 Stage-1 candidates
    std::vector<float> scores;     // proj_rows x 256 bigram scores (packed order)
    std::vector<float> hp;         // proj_rows x 256 hidden projections (packed order)
};
#endif
constexpr unsigned dflash_group_size(std::string_view name) {
    if (name == "dflash_topk16" || name.starts_with("dflash_topk16_cert") ||
        name == "dflash_d1_cond_s1" || name == "dflash_d1_cond_s1_round" ||
        name == "dflash_d1_cond_merge")
        return 256;
    if (name == "dflash_attn_dpas_splitkv" || name == "dflash_attn_dpas_round" ||
        name == "dflash_attn_dpas_pair")
        return 64;
    return name.starts_with("dflash_linear_s8") ? 32 : 16;
}

struct DraftKey {
    uint64_t seed = 0, request_id = 0;
};
double uniform01(DraftKey, uint64_t position, uint32_t token);

struct DraftOptions {
    uint32_t width = 23;
    TreeScoringMode scoring = TreeScoringMode::BestFirstTemp;
    float tree_temp = 1.4f, ze_beta = .25f;
    DraftKey key{};
};
struct Prediction;
struct TargetSampling {
    float temperature = 0;
    uint32_t top_k = 0;
    double top_p = 1;
    DraftKey key{};
    bool already_softcapped = false;
    // Evaluated only for visited target rows, including the prefill draw.
    std::function<float(const Prediction &)> temperature_for_row{};
};
struct VerifiedPath {
    std::array<uint8_t, kMaxTreeRows> path{};
    std::array<int32_t, kMaxTreeRows> emitted{};
    uint32_t keep = 0;
    bool eos = false;
};
// Row zero holds the anchor at anchor_pos. Keep includes the anchor. The
// last emitted draw (bonus, miss or EOS) has no KV yet. Never draft past EOS.
VerifiedPath verify_tree_exact(const WideTreePlan &, std::span<const float> target_logits, uint32_t vocab,
                               uint64_t anchor_pos, const TargetSampling & = {}, uint32_t pitch = 0);

// Runner predictions are already softcapped. Use the ranked device result
// for greedy and bounded top-k, retaining the original vocabulary RNG keys.
int32_t target_draw(const Prediction &, uint64_t position, const TargetSampling &);
VerifiedPath verify_tree_exact(const WideTreePlan &, std::span<const Prediction>, uint64_t anchor_pos,
                               const TargetSampling &);

struct DraftContextSnapshot {
    uint32_t length = 0;
    std::array<std::vector<uint8_t>, 5> k_rings;
    std::array<std::vector<uint8_t>, 5> v_rings;
};

class DFlash2Drafter {
  public:
    static constexpr std::array<unsigned, 5> tap_layers{1, 13, 25, 37, 49};
    static constexpr uint32_t block = 16, mask_token = 201818, ring_slots = 2080;
    using Taps = std::array<const uint16_t *, 5>;
    using List = ze::ze_command_list_handle_t;
    // Append on the supplied list, device pointers only. Gather `rows` raw
    // target embeddings before embed_norm. Head emits raw FP32 [rows,pitch]
    // logits. Rows are independent, so packed multi-slot rows are exact.
    struct Target {
        std::function<void(List, uint32_t rows, const int32_t *, uint16_t *)> embed;
        std::function<void(List, uint32_t rows, const uint16_t *, float *)> head;
        uint32_t pitch = 202048;
    };
    struct BatchProposalReq {
        uint32_t context_id;
        int32_t anchor;
        DraftOptions options;
    };
    struct BatchCommitReq {
        uint32_t context_id;
        Taps taps;
        uint32_t rows;
        std::span<const uint8_t> path;
    };
    DFlash2Drafter(std::shared_ptr<ze::ZeContext>, const std::filesystem::path &, bool keep_bf16 = false,
                   QuantFormat target_head = QuantFormat::FRAC_Q4_256);
    ~DFlash2Drafter();
    uint32_t length() const;
    const std::string &identity() const { return checkpoint_id; }
    void reset();
    uint32_t create_context();
    void bind_context(uint32_t id);
    void destroy_context(uint32_t id);
    [[nodiscard]] DraftContextSnapshot export_context() const;
    void import_context(const DraftContextSnapshot &);
    // Zero-copy overload borrowing ring vectors directly (no DraftContextSnapshot move/copy).
    void import_context_view(uint32_t length, std::span<const std::vector<uint8_t>, 5> k_rings,
                             std::span<const std::vector<uint8_t>, 5> v_rings);
    // Append accepted target features even for bypassed copy rounds.
    // Empty path selects all rows in order. Buffers are borrowed until return.
    void commit(const Taps &, uint32_t rows, std::span<const uint8_t> path = {});
    // Sequential rows 0..rows-1 in one flush; sparse paths keep commit().
    void commit_contiguous(const Taps &, uint32_t rows);
    // Advance the cursor without writing ring slots that expire unseen.
    void skip_dead_commit(uint32_t rows);
    uint32_t active_context() const;
    WideTreePlan propose(int32_t anchor, const Target &, const DraftOptions & = {});
    // Paired 32-row backbones, one packed head/topk/selector pass over the
    // reachable rows (1..min(width,15) per slot). Two flushes total for 3..4
    // slots (one inter-chunk flush plus the final readback flush), one flush
    // for 1..2 slots. Plans are bit-identical to per-slot propose() at each
    // slot's own position.
    std::vector<WideTreePlan> propose_batch(std::span<const BatchProposalReq>, const Target &);
    // Accepted tap rows of every slot in one stacked fc/commit_kv/rope pass
    // after per-slot tap concat staging: B + 3 flushes on the stacked path
    // (non-stacked falls back to per-slot commit()). Context lengths advance
    // only after the final flush succeeds.
    void commit_batch(std::span<const BatchCommitReq>);
    uint32_t context_length(uint32_t id) const;
    const uint16_t *hidden() const; // device [16,6656], until next call
    // S1-A depth-1 anchor-conditioned rescue. Host dispatch selection only;
    // never changes kernels' signatures or adds runtime telemetry arguments.
    void set_s1a_rescue(bool enabled);
    bool s1a_rescue() const;
#if CE_ENABLE_TELEMETRY
    using DraftDebugSnapshot = ::ce::DraftDebugSnapshot;
    // Copies top/partial/scores/hp back after a non-captured propose().
    DraftDebugSnapshot debug_last_proposal() const;
    // CPU bigram scores for `cands` at logical depth `depth` (1..15, packed
    // row depth - proj_off) conditioned on predecessor `pred_id`, mirroring
    // dflash_bigram_score: accumulate the FP32 dot product over j first, then
    // add cand.value. Lazily caches pred/succ codebooks on first use.
    void debug_score_candidates(int32_t pred_id, uint32_t depth, std::span<const TopToken> cands,
                                std::span<float> out_scores) const;
#endif
  private:
    friend class SpecRunner;
    friend class FusedSpecRound;
    void record_propose(List, const Target &, const ze::DeviceRoundState *);
    void record_commit(List, const Taps &, const ze::DeviceRoundState *, const ze::DeviceRoundResult *);
    const int32_t *device_plan() const;
    void advance_length(uint32_t keep);
    std::string checkpoint_id;
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace ce
