#include "xpu/ze_memory.hpp"

#include <algorithm>
#include <bit>

namespace ce::ze {

void ZeBuffer::Free::operator()(void* ptr) const { context->api().zeMemFree(context->handle(), ptr); }

Result<ZeBuffer> ZeBuffer::allocate(std::shared_ptr<ZeContext> context, uint64_t bytes, MemoryKind kind,
                                    uint64_t alignment, bool uncompressed) {
    if (!context || !bytes || !std::has_single_bit(alignment))
        return Error::make(ErrorCode::InvalidArgument, "allocation", "invalid context, size or alignment");
    const auto& device = context->device();
    if (uncompressed &&
        (kind == MemoryKind::HostPinned || !device.advertises("ZE_extension_memory_compression_hints")))
        return Error::make(ErrorCode::InvalidArgument, "compression", "unsupported uncompressed hint");
    const ze_memory_compression_hints_ext_desc_t hint{ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC,
                                                      nullptr,
                                                      ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED};
    const ze_device_mem_alloc_desc_t dev{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
                                         uncompressed ? &hint : nullptr, 0, 0};
    const ze_host_mem_alloc_desc_t host{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
    const auto& api = context->api();
    auto handle = context->handle();
    void* ptr = nullptr;
    ze_result_t rc{};
    switch (kind) {
        case MemoryKind::Device:
            rc = api.zeMemAllocDevice(handle, &dev, bytes, alignment, device.handle, &ptr);
            break;
        case MemoryKind::HostPinned:
            rc = api.zeMemAllocHost(handle, &host, bytes, alignment, &ptr);
            break;
        case MemoryKind::Shared:
            rc = api.zeMemAllocShared(handle, &dev, &host, bytes, alignment, device.handle, &ptr);
            break;
        default:
            return Error::make(ErrorCode::InvalidArgument, "allocation", "unknown memory kind");
    }
    if (rc) return ze_error("zeMemAlloc", rc);
    ZeBuffer buffer(ptr, bytes, std::move(context));
    const auto base = reinterpret_cast<uintptr_t>(ptr);
    if (!ptr || base % alignment || base > UINTPTR_MAX - (bytes - 1))
        return Error::make(ErrorCode::DeviceError, "zeMemAlloc", "invalid allocation address");
    return buffer;
}

Result<void*> SlabAllocator::allocate(uint64_t bytes, uint64_t alignment) {
    if (!bytes || bytes > slab_bytes || !std::has_single_bit(alignment) || alignment > slab_bytes)
        return Error::make(ErrorCode::InvalidArgument, "slab", "invalid slice size or alignment");
    // used_ and alignment are both bounded by 1 GiB. Compute padding from
    // the actual address since a later slice can request greater alignment.
    if (!slabs_.empty() && used_ < slab_bytes) {
        auto base = reinterpret_cast<uintptr_t>(slabs_.back().data());
        const uint64_t padding = (0 - (base + used_)) & (alignment - 1);
        const uint64_t offset = used_ + padding;
        if (offset <= slab_bytes - bytes) {
            used_ = offset + bytes;
            return reinterpret_cast<void*>(base + offset);
        }
    }
    auto slab = ZeBuffer::allocate(context_, slab_bytes, MemoryKind::Device, std::max<uint64_t>(256, alignment),
                                   uncompressed_);
    if (!slab) return slab.error();
    slabs_.push_back(std::move(*slab));
    used_ = bytes;
    return slabs_.back().data();
}

Result<uint64_t> probe_real_vram_cap(const std::shared_ptr<ZeContext>& context, uint64_t ceiling,
                                     uint64_t chunk) {
    if (!context || chunk < (1ULL << 20) || chunk > SlabAllocator::slab_bytes)
        return Error::make(ErrorCode::InvalidArgument, "probe",
                           "invalid context or chunk outside 1 MiB..1 GiB");
    ceiling = std::min(ceiling, context->device().vram_bytes);
    chunk = std::min(chunk, context->device().properties.maxMemAllocSize);
    if (!chunk) return Error::make(ErrorCode::DeviceError, "probe", "zero allocation limit");

    std::vector<ZeBuffer> held;
    uint64_t total = 0;
    while (total < ceiling) {
        const auto bytes = std::min(chunk, ceiling - total);
        auto block = ZeBuffer::allocate(context, bytes);
        if (!block) {
            if (block.error().code == ErrorCode::OutOfMemory) break;
            return block.error();
        }
        held.push_back(std::move(*block));
        total += bytes;
    }
    return total;
}
} // namespace ce::ze
