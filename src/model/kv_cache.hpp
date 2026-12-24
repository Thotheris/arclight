#pragma once

#include "ce/model_config.hpp"
#include "ce/spec_tree.hpp"
#include "xpu/ze_memory.hpp"
#include "xpu/ze_graph.hpp"

#include <array>
#include <functional>
#include <span>
#include <vector>

namespace ce {

// Physical slot order, including the SWA wrap. Unpopulated layers are empty.
struct KvSnapshot {
    KvFormat global_format = KvFormat::BF16;
    uint32_t seq_len = 0;
    std::array<std::vector<uint8_t>, 52> layers;
    std::array<uint32_t, 52> lengths{};
    // A rolled-back tree may have overwritten part of the 32-slot margin.
    std::array<uint32_t, 52> oldest{};
};

// Non-owning view of snapshot payloads; no vector or byte copies. Spans must
// remain valid for the duration of import_snapshot/validate_snapshot.
struct KvSnapshotView {
    KvFormat global_format = KvFormat::BF16;
    uint32_t seq_len = 0;
    std::array<std::span<const uint8_t>, 52> layers{};
    std::array<uint32_t, 52> lengths{};
    std::array<uint32_t, 52> oldest{};
};

// One sequence. Record on an in-order Level Zero list. Host lengths track
// recorded writes, so submit lists in order and drain before resize/reset.
// The cache, inputs and outputs must outlive all commands that use them.
class KvCache {
  public:
#if CE_ENABLE_TELEMETRY
    bool force_global_rope = false;
#endif
    static constexpr uint32_t ring_slots = 2048 + kMaxTreeRows;
    static constexpr uint32_t context_limit = 1u << 20;
    KvCache(std::shared_ptr<ze::ZeContext>, KvFormat global_format, uint32_t initial_cap = 4096,
            uint32_t max_cap = context_limit);
    ~KvCache();

    // Call once before recording a block. Growing invalidates recorded pointers.
    void reserve(uint32_t end_pos, uint32_t prefill_rows = 0);
    [[nodiscard]] uint32_t capacity() const;
    [[nodiscard]] uint32_t length(uint32_t layer) const;
    [[nodiscard]] uint32_t slot_bytes(uint32_t layer) const;
    [[nodiscard]] const void *data(uint32_t layer) const;

    // Synchronous, at a committed block boundary. Submit pending lists first.
    [[nodiscard]] KvSnapshot export_snapshot() const;
    void import_snapshot(const KvSnapshot &);
    void import_snapshot(const KvSnapshotView &);
    static void validate_snapshot(const KvSnapshot &, KvFormat, uint32_t max_cap);
    static void validate_snapshot(const KvSnapshotView &, KvFormat, uint32_t max_cap);

    // FP32 row-major projections. Zero stride selects separate dense Q/K/V
    // matrices, otherwise pass the fused row pitch in floats. prepared_q is
    // dense [rows,4096] and may equal dense q. A tree must be committed
    // or rolled back before appending another block to the same layer.
    void prepare_qk_and_store(ze::ze_command_list_handle_t, uint32_t layer, uint32_t pos0, uint32_t rows,
                              const float *q, const float *k, const float *v, float *prepared_q,
                              const WideTreePlan *tree = nullptr, uint32_t stride = 0,
                              bool prefill = false);
    // KV-only store (no Q, no attend) with the same norm/RoPE/store math.
    // Advances the layer cursor like prepare_qk_and_store; never staged.
    void store_kv_only(ze::ze_command_list_handle_t, uint32_t layer, uint32_t pos0, uint32_t rows,
                       const float *k, const float *v, uint32_t stride = 0);
    void finish_kv_only();
    // Monotonic buffer epoch: bumps only on reallocation/growth/destruction.
    [[nodiscard]] uint64_t buffer_generation() const;
    // Explicit prefill keeps a final 1..32 row tail on the same DPAS path.
    // Consumes the latest preparation. For local prefill this also
    // publishes the end of the block to the ring. Output is dense FP32.
    void attend(ze::ze_command_list_handle_t, float *output, const float *gate = nullptr,
                uint32_t gate_stride = 4096);

    // Recording a step does not advance the host cursor. Publish once
    // after each successful submission, including the first replay.
    void expand_step(ze::ze_command_list_handle_t, ze::StepState *);
    void record_step(ze::ze_command_list_handle_t, uint32_t layer, uint32_t rows, uint32_t splits,
                     const ze::StepState *, const float *q, const float *k, const float *v, float *prepared,
                     float *output, uint32_t stride);
    void publish_step(uint32_t layers, uint32_t pos, uint32_t rows, const WideTreePlan *);

    // Applies to all populated layers. Rollback to 0 always resets the cache.
    void compact_accepted_path(ze::ze_command_list_handle_t, uint32_t pos0,
                               std::span<const uint8_t> path_indices, uint32_t keep_count);
    void rollback(uint32_t new_seq_len);

  private:
    friend class SessionPool;
    friend class GlimmerRunner;
    const uint64_t *device_layer_table() const;
    uint32_t global_slot_words() const;
    void publish_committed_tree_step(uint32_t layers, uint32_t pos, uint32_t m, uint32_t keep);
    bool compatible(const ze::ZeContext *, KvFormat) const;
    bool ready_for_batch(unsigned layers) const;
    void reserve_prefill_tiles();
    // One synchronous borrower. Retire captured addresses before releasing
    // buffers, including pool-driven offload and failed partial growth.
    enum class Change { Buffers, Imported, Destroyed };
    std::function<void(Change)> invalidate;
    static constexpr uint32_t growth_capacity(uint32_t cap, uint32_t end, uint32_t limit) {
        while (cap < end)
            cap = std::min(cap * 2, limit);
        return cap;
    }
    void reserve_admitted(uint32_t end, uint32_t rows, uint32_t limit);
    static constexpr uint32_t split_limit = 128;
    static constexpr uint64_t decode_scratch_bytes = kMaxTreeRows * 32 * split_limit * 132 * sizeof(float);
    uint64_t allocated_kv_bytes(uint32_t requested_cap = 0) const;
    uint64_t extra_scratch_bytes(uint32_t rows) const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ce
