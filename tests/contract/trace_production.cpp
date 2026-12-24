// Standalone audit only. The runner and arclight-verify never link the interceptors.
#include "model/commands.hpp"
#include "model/glimmer_runner.hpp"
#include "model/spec_runner.hpp"
#include "text/chat_template.hpp"
#include "text/tokenizer.hpp"
#include <iostream>

namespace {
using namespace ce;
using namespace ce::ze;
using namespace ce::model;
decltype(ZeLoader::zeKernelCreate) create_kernel;
decltype(ZeLoader::zeKernelSetGroupSize) set_group;
decltype(ZeLoader::zeCommandListAppendLaunchKernel) launch;
decltype(ZeLoader::zeMemAllocDevice) alloc_device;
decltype(ZeLoader::zeMemAllocHost) alloc_host;
decltype(ZeLoader::zeMemAllocShared) alloc_shared;
std::map<ze_kernel_handle_t, std::string> kernels;
void intercept(ZeLoader &api) {
    create_kernel = api.zeKernelCreate;
    api.zeKernelCreate = [](auto module, auto desc, auto out) {
        auto rc = create_kernel(module, desc, out);
        if (!rc)
            kernels[*out] = desc->pKernelName;
        return rc;
    };
    set_group = api.zeKernelSetGroupSize;
    api.zeKernelSetGroupSize = [](auto k, auto x, auto y, auto z) {
        std::cout << "group " << kernels.at(k) << ' ' << x << ' ' << y << ' ' << z << '\n';
        return set_group(k, x, y, z);
    };
    launch = api.zeCommandListAppendLaunchKernel;
    api.zeCommandListAppendLaunchKernel = [](auto list, auto k, auto grid, auto event, auto n, auto wait) {
        std::cout << "launch " << kernels.at(k) << ' ' << grid->groupCountX << ' ' << grid->groupCountY
                  << ' ' << grid->groupCountZ << ' ' << n << ' ' << bool(event) << '\n';
        return launch(list, k, grid, event, n, wait);
    };
    alloc_device = api.zeMemAllocDevice;
    api.zeMemAllocDevice = [](auto ctx, auto d, auto size, auto align, auto dev, auto out) {
        std::cout << "alloc device " << size << ' ' << align << '\n';
        return alloc_device(ctx, d, size, align, dev, out);
    };
    alloc_host = api.zeMemAllocHost;
    api.zeMemAllocHost = [](auto ctx, auto d, auto size, auto align, auto out) {
        std::cout << "alloc host " << size << ' ' << align << '\n';
        return alloc_host(ctx, d, size, align, out);
    };
    alloc_shared = api.zeMemAllocShared;
    api.zeMemAllocShared = [](auto ctx, auto d, auto h, auto size, auto align, auto dev, auto out) {
        std::cout << "alloc shared " << size << ' ' << align << '\n';
        return alloc_shared(ctx, d, h, size, align, dev, out);
    };
}
} // namespace

int main(int argc, char **argv) try {
    if (argc != 2 && argc != 3)
        throw std::invalid_argument("expected target directory and optional drafter directory");
    auto manifest = take(Manifest::open(argv[1]));
    auto tok = take(text::Tokenizer::load(std::filesystem::path(argv[1]) / "tokenizer.json"));
    text::ChatMessage user{"user", "Write a concise C++20 function to check if a number is prime."};
    text::ChatOptions opt;
    opt.current_date = "";
    opt.add_generation_prompt = true;
    opt.reasoning_strength = text::ReasoningStrength::Low;
    auto ids = tok.encode(take(text::render_chat({&user, 1}, opt)), false);
    auto loader = take(ZeLoader::open());
    auto ctx = take(ZeContext::create(loader));
    intercept(*loader);
    GlimmerWeights weights(ctx, manifest);
    std::cout << "runner\n";
    if (argc == 3) {
        SpecRunner r(weights, KvFormat::BF16, argv[2]);
        std::cout << "prefill\n";
        auto id = r.prefill(ids, {});
        std::cout << "token " << id << '\n';
        for (unsigned remaining = 31; remaining && id != 200001 && id != 200008;) {
            auto path = r.step(remaining);
            for (unsigned i = 0; i < path.keep; ++i) {
                id = path.emitted[i];
                std::cout << "token " << id << '\n';
            }
            remaining -= path.keep;
        }
#if CE_ENABLE_TELEMETRY
        std::cerr << "capture_capacity " << r.capture_capacity() << '\n';
        if (r.capture_capacity())
            return 1;
#endif
        return 0;
    }
    GlimmerRunner r(weights);
#if CE_ENABLE_TELEMETRY
    r.set_plan(TelemetryPlan::Production);
#endif
    std::cout << "prefill\n";
    auto p = r.prefill(ids);
    for (int i = 0; i < 32; ++i) {
        std::cout << "token " << p.top[0].token_id << '\n';
        if (i < 31)
            p = r.decode_step(p.top[0].token_id);
    }
#if CE_ENABLE_TELEMETRY
    std::cerr << "capture_capacity " << r.captures().capacity() << '\n';
    if (r.captures().capacity())
        return 1;
#endif
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
