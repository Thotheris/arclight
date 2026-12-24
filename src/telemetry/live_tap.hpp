#pragma once

#if CE_ENABLE_TELEMETRY
#include "telemetry/tap_recorder.hpp"
#include "xpu/ze_memory.hpp"
#include <atomic>

namespace ce {
// Borrowed by one serial runner. The drain thread must join before any
// staging allocation is freed, even if the runner itself is destroyed first.
class LiveTap {
  public:
    LiveTap(ze::ZeContext &, std::string socket_path);
    void bind(const std::shared_ptr<ze::ZeContext> &);
    uint32_t reserve();
    uint16_t *destination(uint32_t slot, uint32_t block);
    void commit(uint32_t slot, uint32_t sequence, uint32_t pos, uint32_t token);
    TapStats stats() const;
    void stop() { recorder.stop(); }

  private:
    ze::ZeContext &context;
    std::optional<ze::ZeBuffer> staging;
    std::array<uint64_t, 2> tickets{};
    uint64_t submitted = 0;
    std::atomic<uint64_t> dropped{0};
    TapRecorder recorder;
};
} // namespace ce
#endif
