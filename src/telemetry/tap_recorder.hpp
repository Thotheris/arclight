#pragma once

#include "ce/status.hpp"
#include "ce/telemetry.hpp"
#include <span>
#if CE_ENABLE_TELEMETRY == 1
#include <filesystem>
#include <memory>
#include <vector>
#ifdef CE_TELEMETRY_GPU
#include "xpu/ze_device.hpp"
#endif
#endif

namespace ce {
struct TapStats {
    uint64_t enqueued = 0;
    uint64_t emitted_socket = 0; // Complete frames, per client.
    uint64_t emitted_file = 0;
    uint64_t dropped_ring_full = 0;
    uint64_t dropped_socket_backpressure = 0;
    uint64_t dropped_oversize = 0;
    uint64_t connected_clients = 0;
    uint64_t dropped_file = 0;
    uint64_t dropped_invalid = 0;
    uint64_t dropped_dma = 0;
    uint64_t completed_dma = 0;
};

#if CE_ENABLE_TELEMETRY == 1
struct TapRecorderConfig {
    TelemetryPlan plan = TelemetryPlan::Production;
    std::string unix_socket_path{};
    std::filesystem::path capture_file_path{};
    std::vector<uint32_t> enabled_blocks{kDefaultLiveBlocks.begin(), kDefaultLiveBlocks.end()};
    uint32_t ring_slots = 64;
    uint32_t max_payload_bytes = 6656 * sizeof(uint16_t);
    uint64_t session_id = 1;
    uint64_t max_capture_bytes = 64ULL << 20;
#ifdef CE_TELEMETRY_GPU
    // Borrow until stop(). By default the drain thread uses copy_queue().
    // An optional dedicated immediate list must also use the copy group.
    ze::ZeContext *context = nullptr;
    ze::ze_command_list_handle_t bcs_list = nullptr;
#endif
};

// SPSC. Start/stop only at quiescent boundaries. Stop drains accepted frames.
// Nonzero caller session and sample IDs are preserved. Zero selects the
// configured session and the zero-based enqueue index. Block filters exclude
// neither ITOK nor non-block taps. A false return means no slot was consumed.
class TapRecorder {
  public:
    TapRecorder();
    ~TapRecorder();
    TapRecorder(const TapRecorder &) = delete;
    TapRecorder &operator=(const TapRecorder &) = delete;
    Result<void> start(const TapRecorderConfig &config);
    bool try_record_host(const TapRecordHeader &hdr, std::span<const uint8_t> payload) noexcept;
    bool try_record_token(uint32_t seq_id, uint32_t logical_pos, int32_t token_id, uint8_t flags) noexcept;
#ifdef CE_TELEMETRY_GPU
    // hdr.payload_bytes is the DMA size. Keep the reserved device slot and
    // optional compute-ready event alive and unchanged through its FIFO completed_dma
    // ticket (one per accepted device sample). On DMA error retire the session
    // and synchronize the external list before recycling failed device sources.
    // A null event requires a source already synchronized before enqueue.
    bool try_record_device(const TapRecordHeader &hdr, const void *source,
                           ze::ze_event_handle_t ready) noexcept;
#endif
    [[nodiscard]] TapStats stats() const noexcept;
    void stop() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    TapStats last_{};
};
#else
struct TapRecorderConfig {};
struct TapRecorder {
    constexpr Result<void> start(const TapRecorderConfig &) noexcept { return {}; }
    constexpr bool try_record_host(const TapRecordHeader &, std::span<const uint8_t>) noexcept {
        return false;
    }
    constexpr bool try_record_token(uint32_t, uint32_t, int32_t, uint8_t) noexcept { return false; }
    [[nodiscard]] constexpr TapStats stats() const noexcept { return {}; }
    constexpr void stop() noexcept {}
};
static_assert(std::is_empty_v<TapRecorder>);
#endif
} // namespace ce
