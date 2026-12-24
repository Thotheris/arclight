#pragma once
#include "xpu/ze_device.hpp"

namespace ce::ze {
// Mirrored in glimmer_attn.cl. The parent chain is a lossless encoding
// of the masks for a validated WideTreePlan. Only the prefix crosses PCIe.
struct StepState {
    int32_t token_ids[32];
    uint32_t pos, m, tree_mode, split_k;
    uint8_t depths[32];
    int8_t parent[32];
    uint32_t anc_mask[32];
};
inline constexpr size_t step_upload_bytes = offsetof(StepState, anc_mask);
static_assert(std::is_trivial_v<StepState> && std::is_standard_layout_v<StepState>);
static_assert(step_upload_bytes == 208 && sizeof(StepState) == 336);

// Mirrored in spec_round.cl and dflash2.cl. Uploaded once per round (H2D).
struct alignas(8) DeviceRoundState {
    int32_t draft_ids[16];
    int32_t copy_tokens[16];
    uint64_t seed;
    uint64_t request_id;
    uint64_t pos;
    double top_p;
    int32_t anchor;
    uint32_t width;
    uint32_t m;
    uint32_t split_k;
    uint32_t scoring_mode;
    float tree_temp;
    float ze_beta;
    float temperature;
    uint32_t top_k;
    uint32_t remaining;
    uint32_t copy_count;
    uint32_t _pad;
};
static_assert(std::is_trivial_v<DeviceRoundState> && std::is_standard_layout_v<DeviceRoundState>);
static_assert(alignof(DeviceRoundState) == 8 && std::is_trivially_copyable_v<DeviceRoundState>);
static_assert(sizeof(DeviceRoundState) == 208);

// Mirrored in spec_round.cl and dflash2.cl. Copied once per round (D2H).
struct alignas(4) DeviceRoundResult {
    int32_t emitted[32];
    uint8_t path[32];
    uint32_t keep;
    uint32_t eos;
    uint32_t err;
    uint32_t needs_compact;
};
static_assert(std::is_trivial_v<DeviceRoundResult> && std::is_standard_layout_v<DeviceRoundResult>);
static_assert(alignof(DeviceRoundResult) == 4 && std::is_trivially_copyable_v<DeviceRoundResult>);
static_assert(sizeof(DeviceRoundResult) == 176);

enum class GraphBackend { Auto, Regular, Extension };

// Commands and captured addresses are immutable after close(). Their
// allocations and kernels must outlive the graph. replay() waits once.
class ZeRecordedGraph {
  public:
    explicit ZeRecordedGraph(std::shared_ptr<ZeContext>, GraphBackend = GraphBackend::Auto);
    ~ZeRecordedGraph();
    ZeRecordedGraph(const ZeRecordedGraph &) = delete;
    ZeRecordedGraph &operator=(const ZeRecordedGraph &) = delete;
    ze_command_list_handle_t list() const;
    void close();
    void replay();
    GraphBackend backend() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> p;
};
} // namespace ce::ze
