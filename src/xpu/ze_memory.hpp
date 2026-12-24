#pragma once

#include "xpu/ze_device.hpp"

namespace ce::ze {

enum class MemoryKind { Device, HostPinned, Shared };

class ZeBuffer {
public:
    static Result<ZeBuffer> allocate(std::shared_ptr<ZeContext> context, uint64_t bytes,
                                     MemoryKind kind = MemoryKind::Device, uint64_t alignment = 256,
                                     bool uncompressed = false);
    [[nodiscard]] void* data() const { return memory_.get(); }
    [[nodiscard]] uint64_t size() const { return memory_ ? bytes_ : 0; }

private:
    struct Free {
        std::shared_ptr<ZeContext> context;
        void operator()(void* ptr) const;
    };
    ZeBuffer(void* ptr, uint64_t bytes, std::shared_ptr<ZeContext> context)
        : memory_(ptr, Free{std::move(context)}), bytes_(bytes) {}
    std::unique_ptr<void, Free> memory_;
    uint64_t bytes_;
};

// Monotonic device pool. Slices are valid until the pool is destroyed.
class SlabAllocator {
public:
    explicit SlabAllocator(std::shared_ptr<ZeContext> context, bool uncompressed = false)
        : context_(std::move(context)), uncompressed_(uncompressed) {}
    static constexpr uint64_t slab_bytes = 1ULL << 30;
    [[nodiscard]] Result<void*> allocate(uint64_t bytes, uint64_t alignment = 256);
    [[nodiscard]] size_t slab_count() const { return slabs_.size(); }

private:
    std::shared_ptr<ZeContext> context_;
    bool uncompressed_;
    std::vector<ZeBuffer> slabs_;
    uint64_t used_ = 0;
};

// Lower bound on simultaneous successful device allocations, limited by the
// caller's safe ceiling. All allocations are released before returning.
[[nodiscard]] Result<uint64_t> probe_real_vram_cap(const std::shared_ptr<ZeContext>& context, uint64_t ceiling,
                                                   uint64_t chunk = 256ULL << 20);

} // namespace ce::ze
