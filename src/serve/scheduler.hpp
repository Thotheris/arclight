#pragma once

#include "model/prefix_cache.hpp"
#include "serve/http_server.hpp"

namespace ce::serve {
struct SchedulerConfig {
    uint32_t max_concurrent = 4;
    uint32_t prefill_chunk = 512;
    uint32_t decode_steps_per_prefill_chunk = 1;
    uint32_t tree_width = 23;
    bool has_drafter = false;
};
struct SchedulerStats {
    uint32_t active_requests = 0, queued_requests = 0;
    double aggregate_tok_s = 0;
};
struct SlotStepOutcome {
    std::vector<int32_t> emitted_tokens;
    bool eos = false;
    bool failed = false;
    Error error{};
};

// The owner thread calls every backend method. A failed admission must leave
// the hit intact so a capacity-limited request can retry after a slot retires.
class ISchedulerBackend {
  public:
    struct SlotHandle { uint64_t id = 0; };
    virtual ~ISchedulerBackend() = default;
    virtual Result<SlotHandle> acquire_slot(const ServeGenerateRequest &,
                                            std::optional<PrefixCache::LookupHit> &) = 0;
    virtual void release_slot(SlotHandle) noexcept = 0;
    virtual Result<bool> step_prefill_chunk(SlotHandle, uint32_t limit, int32_t &first_token,
                                            uint32_t &cached_tokens) = 0;
    virtual SlotStepOutcome step_single(SlotHandle, uint32_t remaining) = 0;
    virtual std::vector<SlotStepOutcome> step_batch(std::span<const SlotHandle>,
                                                    std::span<const uint32_t> remaining,
                                                    std::span<const uint32_t> widths) = 0;
    virtual bool format_and_emit(SlotHandle, int32_t token, bool &eos, bool &stopped,
                                 std::string &piece, std::string &finish_reason) = 0;
    virtual void finalize_metrics(ServeGenerateResult &, uint32_t decode_steps) = 0;
};

// One group of up to four clients. Zero denotes a serial row.
std::vector<uint32_t> assign_batch_widths(std::span<const uint8_t> speculative, SchedulerConfig);
// Tail-aware variant: tau[i] is slot i's recent accepted tokens per round.
// At B=3 all-speculative with tree_width>=15 the lowest-tau slot takes
// W15 (16 rows) and the others W7 (8 rows): 16+8+8=32 rows exactly.
std::vector<uint32_t> assign_batch_widths(std::span<const uint8_t> speculative, SchedulerConfig,
                                          std::span<const double> tau);

class Scheduler {
  public:
    Scheduler(ISchedulerBackend &, SchedulerConfig);
    ~Scheduler();
    Result<ServeGenerateResult> run(const ServeGenerateRequest &, std::optional<PrefixCache::LookupHit>,
                                    const std::function<bool(const ServeTokenEvent &)> &);
    void shutdown();
    SchedulerStats stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ce::serve
