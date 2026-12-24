#pragma once
#include "xpu/ze_memory.hpp"

namespace ce::model {
template <typename T> T take(Result<T> r) {
    if (!r)
        throw r.error();
    return std::move(*r);
}

// A synchronous submission boundary for a single ordered stream.
class Commands {
    ze::ZeContext &ctx;
    const ze::ZeLoader &api;
    ze::ze_command_list_handle_t list{};
    static void check(ze::ze_result_t rc) {
        if (rc)
            throw ze::ze_error("Glimmer commands", rc);
    }

  public:
    explicit Commands(ze::ZeContext &c) : ctx(c), api(c.api()) {
        ze::ze_command_list_desc_t d{ze::ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                                     c.device().compute_group, 1u << 3};
        check(api.zeCommandListCreate(c.handle(), c.device().handle, &d, &list));
    }
    Commands(const Commands &) = delete;
    ~Commands() { api.zeCommandListDestroy(list); }
    auto get() const { return list; }
    void copy(void *dst, const void *src, size_t len) {
        check(api.zeCommandListAppendMemoryCopy(list, dst, src, len, nullptr, 0, nullptr));
    }
    // Copies can execute on the copy engine unordered vs kernels in the
    // same list; barrier makes a preceding copy visible to later kernels.
    void barrier() { check(api.zeCommandListAppendBarrier(list, nullptr, 0, nullptr)); }
    void flush() {
        check(api.zeCommandListClose(list));
        check(api.zeCommandQueueExecuteCommandLists(ctx.queue(), 1, &list, nullptr));
        check(api.zeCommandQueueSynchronize(ctx.queue(), UINT64_MAX));
        check(api.zeCommandListReset(list));
    }
};
} // namespace ce::model
