#pragma once
#include "contract_gates.hpp"
#include "core/manifest.hpp"
#ifdef CE_DFLASH_GPU
#include "dflash2_kernels.hpp"
#include "spec_round.hpp"
#endif
#include "model/commands.hpp"
#include "model/dflash2.hpp"
#include "model/glimmer_ops.hpp"
#include "model/glimmer_runner.hpp"
#include "model/suffix_cache.hpp"
#include "quant/qat_backend.hpp"
#include "quant/ref_cpu.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>

using namespace ce;
using namespace ce::ze;
using namespace ce::contract;
using model::take;

namespace {
using Clock = std::chrono::steady_clock;
using BF = uint16_t;
[[maybe_unused]] constexpr unsigned H = 6656, V = 202048;
inline void ensure(bool ok, const char *msg) {
    if (!ok)
        throw Violation(msg);
}

#ifdef CE_DFLASH_GPU
using Token = TopToken;
struct Device {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader &api = ctx->api();
    ze_module_handle_t mod{};
    model::Commands cmd{*ctx};
    static void check(ze_result_t rc) {
        if (rc)
            throw ze_error("draft test", rc);
    }
    explicit Device(std::shared_ptr<ZeContext> c, const xpu::OclocBinary &b = xpu::dflash2) : ctx(c) {
        ze_module_desc_t d{ZE_STRUCTURE_TYPE_MODULE_DESC,
                           nullptr,
                           ZE_MODULE_FORMAT_NATIVE,
                           b.size,
                           b.data,
                           nullptr,
                           nullptr};
        check(api.zeModuleCreate(ctx->handle(), ctx->device().handle, &d, &mod, nullptr));
    }
    ~Device() { api.zeModuleDestroy(mod); }
    void run(const char *name, unsigned groups, const auto &...args) {
        ze_kernel_desc_t desc{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t k{};
        check(api.zeKernelCreate(mod, &desc, &k));
        std::unique_ptr<std::remove_pointer_t<decltype(k)>, decltype(api.zeKernelDestroy)> guard(
            k, api.zeKernelDestroy);
        check(api.zeKernelSetGroupSize(k, dflash_group_size(name), 1, 1));
        if (std::string_view(name) == "kv_compact_all")
            check(api.zeKernelSetIndirectAccess(k, 1u << 2)); // Shared guard allocations in this test.
        unsigned i = 0;
        (check(api.zeKernelSetArgumentValue(k, i++, sizeof(args), &args)), ...);
        ze_group_count_t grid{groups, 1, 1};
        check(api.zeCommandListAppendLaunchKernel(cmd.get(), k, &grid, nullptr, 0, nullptr));
        cmd.flush();
    }
};
template <typename T> struct Buffer {
    size_t n;
    ZeBuffer buf;
    T *ptr;
    std::vector<uint8_t> first;
    Buffer(Device &d, size_t count)
        : n(count), buf(take(ZeBuffer::allocate(d.ctx, n * sizeof(T) + 512, MemoryKind::Shared))),
          ptr(reinterpret_cast<T *>(static_cast<uint8_t *>(buf.data()) + 256)) {
        std::memset(buf.data(), 0xa5, buf.size());
        std::fill_n(ptr, n, T{});
    }
    void save() {
        auto start = static_cast<uint8_t *>(buf.data());
        first.assign(start, start + buf.size());
    }
    void verify() {
        auto start = static_cast<uint8_t *>(buf.data());
        for (size_t j = 0; j < 256; ++j)
            ensure(start[j] == 0xa5 && start[buf.size() - 1 - j] == 0xa5, "guard bytes");
        if (first.empty())
            save();
        else
            ensure(std::memcmp(first.data(), start, buf.size()) == 0, "repeatability / input clobber");
    }
    void poison(int i) { std::memset(static_cast<void *>(ptr), 0x11 + i, n * sizeof(T)); }
    T &operator[](size_t i) { return ptr[i]; }
};
inline void repeat(auto run, auto &...out) {
    for (int i = 0; i < 5; ++i) {
        (out.poison(i), ...);
        run();
        (out.verify(), ...);
    }
}
inline void match(float v, double ref, double eps = 0) {
    ensure(same_class(v, ref), "nonfinite class");
    if (std::isfinite(ref))
        ensure(std::abs(v - ref) <= eps, "edge oracle");
}
#endif
} // namespace
