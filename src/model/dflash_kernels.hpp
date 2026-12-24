#pragma once
#include "model/dflash2.hpp"
#include <map>

namespace ce::model::draft {
using namespace ze;
inline void check(ze_result_t rc, const char *msg) {
    if (rc)
        throw ze_error(msg, rc);
}
template <class T> using Handle = std::unique_ptr<std::remove_pointer_t<T>, ze_result_t (*)(T)>;
struct DFlashKernels {
    const ZeLoader &api;
    Handle<ze_module_handle_t> module;
    std::map<std::string_view, Handle<ze_kernel_handle_t>> handles;
    DFlashKernels(ZeContext &ctx, const auto &bin, std::initializer_list<const char *> names)
        : api(ctx.api()), module(nullptr, api.zeModuleDestroy) {
        ze_module_desc_t d{ZE_STRUCTURE_TYPE_MODULE_DESC,
                           nullptr,
                           ZE_MODULE_FORMAT_NATIVE,
                           bin.size,
                           bin.data,
                           nullptr,
                           nullptr};
        ze_module_handle_t raw{};
        check(api.zeModuleCreate(ctx.handle(), ctx.device().handle, &d, &raw, nullptr), "DFlash2 module");
        module.reset(raw);
        for (auto name : names) {
            ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
            ze_kernel_handle_t k{};
            check(api.zeKernelCreate(raw, &kd, &k), name);
            handles.emplace(name, Handle<ze_kernel_handle_t>(k, api.zeKernelDestroy));
            check(api.zeKernelSetGroupSize(k, dflash_group_size(name), 1, 1), name);
        }
    }
    void indirect_device(const char *name) {
        check(
            api.zeKernelSetIndirectAccess(handles.at(name).get(), ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE),
            name);
    }
    void run(ze_command_list_handle_t list, const char *name, uint32_t groups, const auto &...args) {
        auto k = handles.at(name).get();
        uint32_t i = 0;
        (check(api.zeKernelSetArgumentValue(k, i++, sizeof(args), &args), name), ...);
        ze_group_count_t grid{groups, 1, 1};
        check(api.zeCommandListAppendLaunchKernel(list, k, &grid, nullptr, 0, nullptr), name);
    }
};
} // namespace ce::model::draft
