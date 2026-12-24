#include "telemetry/live_tap.hpp"
#if CE_ENABLE_TELEMETRY
#include "model/commands.hpp"
#include <algorithm>

namespace ce {
namespace {
constexpr uint32_t width = 6656;
constexpr auto blocks = kDefaultLiveBlocks;
} // namespace
LiveTap::LiveTap(ze::ZeContext &ctx, std::string socket_path) : context(ctx) {
    TapRecorderConfig config;
    config.plan = TelemetryPlan::LiveSample;
    config.unix_socket_path = std::move(socket_path);
    config.context = &ctx;
    if (auto r = recorder.start(config); !r)
        throw r.error();
}

void LiveTap::bind(const std::shared_ptr<ze::ZeContext> &ctx) {
    if (ctx.get() != &context)
        throw std::invalid_argument("live tap context mismatch");
    if (!staging)
        staging.emplace(model::take(
            ze::ZeBuffer::allocate(ctx, tickets.size() * blocks.size() * width * sizeof(uint16_t))));
}

// A graph embeds its destinations. Alternate two device frames so the
// previous step's BCS transfers overlap the next step's compute. Slot
// zero selects an uninstrumented graph when both are still in flight.
uint32_t LiveTap::reserve() {
    const auto done = recorder.stats().completed_dma;
    auto oldest = std::min_element(tickets.begin(), tickets.end());
    if (*oldest <= done)
        return 1 + (oldest - tickets.begin());
    dropped.fetch_add(blocks.size(), std::memory_order_relaxed);
    return 0;
}

uint16_t *LiveTap::destination(uint32_t slot, uint32_t block) {
    auto it = std::find(blocks.begin(), blocks.end(), block);
    if (it == blocks.end())
        return nullptr;
    size_t row = (slot - 1) * blocks.size() + (it - blocks.begin());
    return static_cast<uint16_t *>(staging->data()) + row * width;
}

void LiveTap::commit(uint32_t slot, uint32_t sequence, uint32_t pos, uint32_t token) {
    recorder.try_record_token(sequence, pos, token, tap_flags::kCommitted);
    if (!slot)
        return;
    TapRecordHeader h;
    h.flags = tap_flags::kCommitted;
    h.sequence_id = sequence;
    h.logical_pos = pos;
    h.token_id = token;
    h.dim0 = width;
    h.payload_bytes = width * sizeof(uint16_t);
    for (auto block : blocks) {
        h.block_id = block;
        // The runner's existing readback fence covers the staging copies.
        if (recorder.try_record_device(h, destination(slot, block), nullptr))
            tickets[slot - 1] = ++submitted;
    }
}

TapStats LiveTap::stats() const {
    auto s = recorder.stats();
    s.dropped_ring_full += dropped.load(std::memory_order_relaxed);
    return s;
}
} // namespace ce
#endif
