#pragma once
#include "xpu/ze_memory.hpp"
#include "microbench.hpp"
#include "micro_lsc1.hpp"
#include "micro_lsc5.hpp"

#include <array>
#include <stdexcept>

namespace bench {
using namespace ce::ze;
using ce::xpu::OclocBinary;
struct Variant {
    const char *name;
    const OclocBinary &binary;
};
inline constexpr std::array variants{Variant{"default", ce::xpu::microbench},
                                     Variant{"uc.uc", ce::xpu::micro_lsc1},
                                     Variant{"st.uc", ce::xpu::micro_lsc5}};
inline constexpr std::array stream_names{"read4", "read8", "block4", "block8"};
inline constexpr std::array compute_names{"dp4a", "bf16", "f16", "s8_s8", "s8_s4"};
inline constexpr std::array linear_names{"linear_s8_s4", "linear_s8_s8"};
inline constexpr uint32_t group_size = 128;
inline constexpr uint32_t in_order_queue = 1u << 1, in_order_list = 1u << 3;
inline constexpr uint32_t host_visible = 1, timestamp_pool = 4, host_scope = 4;

template <class T> T take(ce::Result<T> r) {
    if (!r)
        throw std::runtime_error(r.error().format());
    return std::move(*r);
}
inline void check(ze_result_t rc, const char *name) {
    if (rc)
        throw std::runtime_error(ze_error(name, rc).format());
}
template <class H> using Handle = std::unique_ptr<std::remove_pointer_t<H>, ze_result_t (*)(H)>;

struct Device {
    std::shared_ptr<ZeContext> ctx = take(ZeContext::create(take(ZeLoader::open())));
    const ZeDevice &gpu = ctx->device();
    const ZeLoader &api = ctx->api();

    Device() {
        if (gpu.properties.deviceId != 0xe223)
            throw std::runtime_error("expected BMG-G31");
    }

    Handle<ze_module_handle_t> module(const OclocBinary &b) const {
        ze_module_desc_t desc{ZE_STRUCTURE_TYPE_MODULE_DESC,
                              nullptr,
                              ZE_MODULE_FORMAT_NATIVE,
                              b.size,
                              b.data,
                              nullptr,
                              nullptr};
        ze_module_handle_t h{};
        check(api.zeModuleCreate(ctx->handle(), gpu.handle, &desc, &h, nullptr), "create module");
        return {h, api.zeModuleDestroy};
    }
    Handle<ze_command_list_handle_t> list(bool immediate = false) const {
        ze_command_list_handle_t h{};
        if (immediate) {
            ze_command_queue_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                         nullptr,
                                         gpu.compute_group,
                                         0,
                                         in_order_queue,
                                         ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                         ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
            check(api.zeCommandListCreateImmediate(ctx->handle(), gpu.handle, &desc, &h), "immediate list");
        } else {
            ze_command_list_desc_t desc{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, gpu.compute_group,
                                        in_order_list};
            check(api.zeCommandListCreate(ctx->handle(), gpu.handle, &desc, &h), "regular list");
        }
        return {h, api.zeCommandListDestroy};
    }
    void execute(ze_command_list_handle_t list) const {
        check(api.zeCommandQueueExecuteCommandLists(ctx->queue(), 1, &list, nullptr), "execute");
        check(api.zeCommandQueueSynchronize(ctx->queue(), UINT64_MAX), "sync");
    }
    void copy(void *dst, const void *src, size_t bytes) const {
        auto commands = list();
        check(api.zeCommandListAppendMemoryCopy(commands.get(), dst, src, bytes, nullptr, 0, nullptr),
              "copy");
        check(api.zeCommandListClose(commands.get()), "close copy");
        execute(commands.get());
    }
    ZeBuffer buffer(size_t bytes) const {
        return take(ZeBuffer::allocate(ctx, bytes, MemoryKind::Device, 256, true));
    }
};

struct Grid {
    uint32_t groups, width;
};

struct Kernel {
    const Device &device;
    Handle<ze_kernel_handle_t> handle;
    ze_group_count_t groups;

    template <class... Args>
    Kernel(const Device &dev, ze_module_handle_t mod, const char *name, uint32_t threads, const Args &...args)
        : Kernel(dev, mod, name, Grid{(threads + group_size - 1) / group_size, group_size}, args...) {}
    template <class... Args>
    Kernel(const Device &dev, ze_module_handle_t mod, const char *name, Grid grid, const Args &...args)
        : device(dev), handle(nullptr, dev.api.zeKernelDestroy), groups{grid.groups, 1, 1} {
        const auto &api = device.api;
        ze_kernel_desc_t desc{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t h{};
        check(api.zeKernelCreate(mod, &desc, &h), name);
        handle.reset(h);
        check(api.zeKernelSetGroupSize(h, grid.width, 1, 1), "group size");
        uint32_t i = 0;
        (check(api.zeKernelSetArgumentValue(h, i++, sizeof(args), &args), name), ...);
    }
    void append(ze_command_list_handle_t list, ze_event_handle_t event = nullptr) const {
        check(device.api.zeCommandListAppendLaunchKernel(list, handle.get(), &groups, event, 0, nullptr),
              "launch");
    }
    Handle<ze_command_list_handle_t> record(uint32_t count, ze_event_handle_t event = nullptr) const {
        auto list = device.list();
        for (uint32_t i = 0; i < count; ++i)
            append(list.get(), i + 1 == count ? event : nullptr);
        check(device.api.zeCommandListClose(list.get()), "close list");
        return list;
    }
};
} // namespace bench
