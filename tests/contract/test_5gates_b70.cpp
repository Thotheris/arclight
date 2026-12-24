#include "contract/dpas_controls.hpp"
#include "xpu/ze_memory.hpp"

#include "contract_dpas.hpp"
#include "contract_planted.hpp"
#include "contract_smoke.hpp"
#include "contract_spill.hpp"

#include <iostream>
#include <random>

namespace {
using namespace ce::contract;
using namespace ce::xpu;
using namespace ce::ze;

template<class T>
T take(ce::Result<T> result) {
    if (!result) throw std::runtime_error(result.error().format());
    return std::move(*result);
}

void check(ze_result_t rc, const char* operation) {
    if (rc) throw std::runtime_error(ze_error(operation, rc).format());
}

class Module {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader& api;
    ze_module_handle_t handle{};

public:
    Module(std::shared_ptr<ZeContext> context, const OclocBinary& binary)
        : ctx(std::move(context)), api(ctx->api()) {
        ze_module_desc_t desc{ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr, ZE_MODULE_FORMAT_NATIVE,
                              binary.size, binary.data, nullptr, nullptr};
        check(api.zeModuleCreate(ctx->handle(), ctx->device().handle, &desc, &handle, nullptr),
              "zeModuleCreate");
    }
    Module(const Module&) = delete;
    Module& operator=(const Module&) = delete;
    ~Module() { api.zeModuleDestroy(handle); }

    // Shared USM keeps the complete input and both output guards observable
    // after queue synchronization. The DPAS entry points have fixed shapes.
    template<class Out = float, class In>
    std::vector<Out> run(const char* name, std::span<const In> input, size_t count,
                         bool fixed = false) const {
        constexpr auto guard = guard_elements<Out>;
        auto x = take(ZeBuffer::allocate(ctx, input.size_bytes(), MemoryKind::Shared));
        auto y = take(ZeBuffer::allocate(ctx, (count + 2 * guard) * sizeof(Out), MemoryKind::Shared));
        void* src = x.data();
        void* dst = static_cast<Out*>(y.data()) + guard;
        ze_kernel_handle_t kernel{};
        ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        check(api.zeKernelCreate(handle, &kd, &kernel), name);
        std::unique_ptr<std::remove_pointer_t<ze_kernel_handle_t>, decltype(api.zeKernelDestroy)>
            release_kernel(kernel, api.zeKernelDestroy);
        check(api.zeKernelSetArgumentValue(kernel, 0, sizeof(src), &src), "set input");
        check(api.zeKernelSetArgumentValue(kernel, 1, sizeof(dst), &dst), "set output");
        const uint32_t n = input.size();
        if (!fixed) check(api.zeKernelSetArgumentValue(kernel, 2, sizeof(n), &n), "set length");
        check(api.zeKernelSetGroupSize(kernel, 16, 1, 1), "set group size");
        ze_group_count_t groups{fixed ? 1u : uint32_t((count + 15) / 16), 1, 1};
        ze_command_list_desc_t ld{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr,
                                  ctx->device().compute_group, 0};
        ze_command_list_handle_t list{};
        check(api.zeCommandListCreate(ctx->handle(), ctx->device().handle, &ld, &list), "create list");
        std::unique_ptr<std::remove_pointer_t<ze_command_list_handle_t>, decltype(api.zeCommandListDestroy)>
            release_list(list, api.zeCommandListDestroy);
        check(api.zeCommandListAppendLaunchKernel(list, kernel, &groups, nullptr, 0, nullptr), name);
        check(api.zeCommandListClose(list), "close list");

        std::vector<Out> result(count);
        gate2_repeatability<Out>(input, count, [&](auto in, auto out) {
            auto* base = out.data() - guard;
            std::memcpy(src, in.data(), in.size_bytes());
            std::memcpy(y.data(), base, y.size());
            check(api.zeCommandQueueExecuteCommandLists(ctx->queue(), 1, &list, nullptr), name);
            check(api.zeCommandQueueSynchronize(ctx->queue(), UINT64_MAX), "synchronize");
            std::memcpy(in.data(), src, in.size_bytes());
            std::memcpy(base, y.data(), y.size());
            std::copy(out.begin(), out.end(), result.begin());
        });
        return result;
    }
};

// A fault must reach its intended gate, even when other checks run first.
template<class Check>
void reject(const char* name, std::string_view reason, Check run) {
    expect_planted_control_fails(name, [&] {
        try {
            run();
        } catch (const Violation& error) {
            if (!std::string_view(error.what()).starts_with(reason))
                throw std::runtime_error(std::string(name) + " failed unexpectedly: " + error.what());
            std::cout << "REJECT " << name << " " << error.what() << '\n';
            throw;
        }
    });
}

void smoke_tests(const Module& clean, const Module& planted) {
    auto unary = [](const Module& mod, const char* name) {
        auto out = mod.run(name, std::span<const float>(class_inputs), class_inputs.size());
        size_t i = 0;
        gate1_nonfinite([&](float) { return out.at(i++); }, [](double x) { return -x; });
    };
    unary(clean, "unary");
    reject("drop_nan", "Gate 1", [&] { unary(planted, "drop_nan"); });

    const std::vector<float> input(257, 2.0f);
    auto add = [&](const Module& mod, const char* name) {
        return mod.run(name, std::span(input), input.size());
    };
    if (add(clean, "add_one") != std::vector<float>(257, 3.0f)) throw Violation("add_one mismatch");
    reject("clobber_guard", "Gate 2 output guard modified", [&] { add(planted, "clobber_guard"); });
    reject("clobber_input", "Gate 2 input modified", [&] { add(planted, "clobber_input"); });

    auto edges = [](const Module& mod, const char* name) {
        gate3_edges({1, 16, 1, 257}, [&](size_t n) {
            std::vector<float> x(n);
            for (size_t i = 0; i < n; ++i) x[i] = float(i) / 4;
            return mod.run(name, std::span<const float>(x), n);
        }, [](size_t n) {
            std::vector<double> ref(n);
            for (size_t i = 0; i < n; ++i) ref[i] = double(i) / 2 - 1;
            return ref;
        });
    };
    edges(clean, "transform");
    reject("drop_tail", "Gate 3", [&] { edges(planted, "drop_tail"); });

    gate4_accumulation([&](auto x) { return clean.run("reduce_fp32", x, 1).front(); });
    reject("reduce_fp16", "Gate 4", [&] {
        gate4_accumulation([&](auto x) { return planted.run("reduce_fp16", x, 1).front(); });
    });
}

uint32_t float_row(const Module& module, DpasCase c) {
    const char* name = c.kind == DpasKind::Bf16 ? "bf16" : c.kind == DpasKind::F16 ? "f16" : "tf32";
    std::array<uint32_t, 16 + 16 * 16 + 16> input{};
    std::copy(c.a.begin(), c.a.end(), input.begin());
    // Lane zero is the original witness. Rotate the other columns to
    // expose lane or K permutations that a broadcast could conceal.
    std::array<uint32_t, 16> expected;
    for (size_t lane = 0; lane < 16; ++lane) {
        std::copy(c.b.begin(), c.b.end(), input.begin() + 16 + 16 * lane);
        input[272 + lane] = std::bit_cast<uint32_t>(c.acc);
        expected[lane] = c.bits();
        std::rotate(c.b.begin(), c.b.begin() + 1, c.b.begin() + dpas_depth(c.kind));
        c.acc = -c.acc;
    }
    auto out = module.run<uint32_t>(name, std::span<const uint32_t>(input), 16, true);
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != expected[i]) {
            std::cerr << name << " lane " << i << " expected 0x" << std::hex << expected[i]
                      << " observed 0x" << out[i] << std::dec << '\n';
            throw Violation("DPAS float mismatch");
        }
    }
    return out.front();
}

template<class B>
void integer_tile(const Module& module, const char* name, const DpasA8& a, const B& b,
                  const DpasC32& c, const DpasC32& expected) {
    struct Tile { DpasA8 a; B b; DpasC32 c; };
    static_assert(sizeof(Tile) == sizeof(a) + sizeof(b) + sizeof(c));
    const Tile input{a, b, c};
    auto out = module.run<int32_t>(name, std::span(&input, 1), c.size(), true);
    for (size_t i = 0; i < out.size(); ++i) {
        if (out[i] != expected[i])
            throw Violation(std::string(name) + " mismatch at " + std::to_string(i) + " expected " +
                            std::to_string(expected[i]) + " observed " + std::to_string(out[i]));
    }
}

void dpas_tests(const Module& module) {
    check_dpas_controls([&](const DpasCase& c) { return float_row(module, c); });
    std::cout << "PASS 18/18 DPAS faults rejected against live hardware\n";
    std::mt19937 rng(42);
    for (auto kind : {DpasKind::Bf16, DpasKind::F16, DpasKind::Tf32}) {
        const uint32_t mask = kind == DpasKind::Tf32 ? UINT32_MAX : 0xffff;
        for (int i = 0; i < 32; ++i) {
            DpasCase c{kind};
            for (auto& a : c.a) a = rng() & mask;
            for (auto& b : c.b) b = rng() & mask;
            c.acc = std::bit_cast<float>(uint32_t(rng()));
            float_row(module, c);
        }
    }
    std::cout << "PASS bf16, f16, tf32 bit-exact (32 random rows x 16 lanes each plus witnesses)\n";
    for (int i = 0; i < 8; ++i) {
        DpasA8 a;
        DpasB8 b;
        DpasB4 packed;
        DpasC32 c;
        for (auto& x : a) x = int8_t(rng());
        for (auto& x : b) x = int8_t(rng());
        for (auto& x : packed) x = uint8_t(rng()) ^ 0x88;
        for (auto& x : c) x = i ? int32_t(rng()) : INT32_MAX;
        integer_tile(module, "s8_s8", a, b, c, dpas_s8_s8_s32(a, b, c));
        integer_tile(module, "s8_s4", a, packed, c, dpas_s8_s4_s32(a, packed, c));
    }
    std::cout << "PASS s8_s8, s8_s4 bit-exact (8 tiles x 128 outputs each)\n";
}

void report(const char* name, const OclocBinary& b) {
    std::cout << name << " sha256_hex=" << b.sha256_hex << " grf_mode=" << b.grf_mode
              << " spill_bytes=" << b.spill_bytes << " slm_bytes=" << b.slm_bytes << '\n';
}
} // namespace

int main() {
    try {
        auto ctx = take(ZeContext::create(take(ZeLoader::open())));
        if (ctx->device().properties.deviceId != 0xe223) throw std::runtime_error("expected BMG-G31");
        report("contract_smoke [unary add_one transform reduce_fp32]", contract_smoke);
        report("contract_dpas [bf16 f16 tf32 s8_s8 s8_s4]", contract_dpas);
        if (contract_smoke.grf_mode != 128 || contract_dpas.grf_mode != 256)
            throw Violation("Expected both 128 and 256 GRF binaries");
        report("contract_planted", contract_planted);
        report("contract_spill", contract_spill);
        gate5_hardware(contract_smoke);
        gate5_hardware(contract_dpas);
        gate5_hardware(contract_planted);
        if (!contract_spill.spill_bytes) throw std::runtime_error("spill control did not spill");
        // Exercise the same single-kernel binary whose metadata must fail.
        std::array<uint32_t, 192 * 16> words;
        std::array<uint32_t, 16> sums{};
        for (size_t i = 0; i < words.size(); ++i) {
            words[i] = i * 0x9e3779b9u;
            sums[i % 16] ^= words[i];
        }
        auto spilled = Module(ctx, contract_spill).run<uint32_t>(
            "spill", std::span<const uint32_t>(words), 16, true);
        if (!std::equal(spilled.begin(), spilled.end(), sums.begin())) throw Violation("spill XOR mismatch");
        reject("spill", "Gate 5 register spill", [] { gate5_hardware(contract_spill); });
        smoke_tests(Module(ctx, contract_smoke), Module(ctx, contract_planted));
        std::cout << "PASS gates 1-5 and six planted controls\n";
        dpas_tests(Module(ctx, contract_dpas));
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
