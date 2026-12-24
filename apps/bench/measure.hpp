#pragma once
#include "bench_ze.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <numeric>
#include <sstream>
#include <thread>

namespace bench {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct Event {
    Handle<ze_event_pool_handle_t> pool;
    Handle<ze_event_handle_t> signal;
    bool counter = false;
    Event(const Device &d, bool timestamp)
        : pool(nullptr, d.api.zeEventPoolDestroy), signal(nullptr, d.api.zeEventDestroy) {
        const auto &f = d.gpu.functions;
        if (!timestamp && f.zeEventCounterBasedCreate && d.gpu.version >= ZE_API_VERSION_1_18) {
            constexpr uint32_t immediate_host_visible = 1 | 4;
            ze_event_counter_based_desc_t desc{ZE_STRUCTURE_TYPE_EVENT_COUNTER_BASED_DESC, nullptr,
                                               immediate_host_visible, host_scope, 0};
            ze_event_handle_t h{};
            if (!f.zeEventCounterBasedCreate(d.ctx->handle(), d.gpu.handle, &desc, &h)) {
                counter = true;
                signal.reset(h);
                return;
            }
        }
        ze_event_pool_counter_based_exp_desc_t ext{ZE_STRUCTURE_TYPE_COUNTER_BASED_EVENT_POOL_EXP_DESC,
                                                   nullptr, ZE_EVENT_POOL_COUNTER_BASED_EXP_FLAG_IMMEDIATE};
        counter = !timestamp && d.gpu.advertises("ZE_experimental_event_pool_counter_based");
        ze_event_pool_desc_t pd{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, counter ? &ext : nullptr,
                                host_visible | (timestamp ? timestamp_pool : 0), 1};
        ze_event_pool_handle_t p{};
        auto gpu = d.gpu.handle;
        check(d.api.zeEventPoolCreate(d.ctx->handle(), &pd, 1, &gpu, &p), "event pool");
        pool.reset(p);
        ze_event_desc_t desc{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, 0, host_scope, 0};
        ze_event_handle_t h{};
        check(d.api.zeEventCreate(p, &desc, &h), "event");
        signal.reset(h);
    }
};

struct Stats {
    double median, min, mean;
    explicit Stats(std::vector<double> samples) {
        std::sort(samples.begin(), samples.end());
        min = samples.front();
        size_t n = samples.size();
        median = (samples[n / 2] + samples[(n - 1) / 2]) / 2;
        mean = std::accumulate(samples.begin(), samples.end(), 0.0) / n;
        if (!(min > 0))
            throw std::runtime_error("invalid duration");
    }
    void write(std::ostream &out) const {
        out << "{\"median\":" << median << ",\"min\":" << min << ",\"mean\":" << mean << "}";
    }
};

struct Sensors {
    std::filesystem::path freq, hwmon;
    static double read(const std::filesystem::path &path) {
        double value;
        if (!(std::ifstream(path) >> value))
            throw std::runtime_error("sensor unavailable " + path.string());
        return value;
    }
    explicit Sensors(uint32_t id) {
        for (auto &card : std::filesystem::directory_iterator("/sys/class/drm")) {
            auto path = card.path() / "device";
            uint32_t device;
            if (!card.path().filename().string().starts_with("card") ||
                !(std::ifstream(path / "device") >> std::hex >> device) || device != id)
                continue;
            freq = path / "tile0/gt0/freq0/act_freq";
            for (auto &entry : std::filesystem::directory_iterator(path / "hwmon")) {
                auto root = entry.path();
                std::string energy, pkg, vram;
                if (std::ifstream(root / "energy1_label") >> energy && energy == "card" &&
                    std::ifstream(root / "temp2_label") >> pkg && pkg == "pkg" &&
                    std::ifstream(root / "temp3_label") >> vram && vram == "vram") {
                    hwmon = root;
                    return;
                }
            }
        }
        throw std::runtime_error("missing B70 sensors");
    }
    // Sample only while replaying this exact kernel under sustained load.
    // Keep polling and batching out of the hardware timestamp measurements.
    template <class Submit> void sample(Submit submit, std::ostream &out, bool compute) const {
        submit();
        auto poll = std::async(std::launch::async, [&] {
            std::this_thread::sleep_for(compute ? 500ms : 30ms);
            double first = read(hwmon / "energy1_input"), sum = 0;
            auto start = Clock::now();
            int count = 0;
            do {
                sum += read(freq);
                ++count;
                std::this_thread::sleep_for(4ms);
            } while (Clock::now() - start < (compute ? 1500ms : 160ms));
            double last = read(hwmon / "energy1_input");
            double seconds = std::chrono::duration<double>(Clock::now() - start).count();
            if (last <= first || sum <= 0)
                throw std::runtime_error("invalid load sensors");
            out << ",\"sensor_window_ms\":" << seconds * 1000 << ",\"gpu_mhz\":" << sum / count
                << ",\"board_w\":" << (last - first) / 1e6 / seconds
                << ",\"package_c\":" << read(hwmon / "temp2_input") / 1e3
                << ",\"vram_c\":" << read(hwmon / "temp3_input") / 1e3;
        });
        while (poll.wait_for(0ms) != std::future_status::ready)
            submit();
        poll.get();
    }
};

struct Report {
    const Device &d;
    const Sensors &sensors;
    std::ostream &out;
    uint32_t reps;
    bool first = true;

    void begin(const char *name) {
        if (!first)
            out << ",";
        first = false;
        out << "\n    {\"name\":\"" << name << "\"";
    }

    double time(const Kernel &k, double bytes = 0, double ops = 0, bool floating = false) {
        Event timer(d, true);
        auto signal = timer.signal.get();
        auto list = k.record(1, signal);
        const auto &p = d.gpu.properties;
        if (!p.timerResolution || !p.kernelTimestampValidBits || p.kernelTimestampValidBits > 64)
            throw std::runtime_error("invalid timestamp properties");
        uint64_t mask = UINT64_MAX >> (64 - p.kernelTimestampValidBits);
        auto batch = k.record(8);
        sensors.sample([&] { d.execute(batch.get()); }, out, bytes == 0);
        std::vector<double> times;
        for (uint32_t i = 0; i <= reps; ++i) {
            if (i)
                check(d.api.zeEventHostReset(signal), "reset timestamp");
            d.execute(list.get());
            ze_kernel_timestamp_result_t result{};
            check(d.api.zeEventQueryKernelTimestamp(signal, &result), "kernel timestamp");
            const auto ticks = (result.global.kernelEnd - result.global.kernelStart) & mask;
            if (i)
                times.push_back(ticks * p.timerResolution / 1e6);
        }
        Stats ms(times);
        out << ",\"ms\":";
        ms.write(out);
        auto rates = [&](const char *unit, double work) {
            out << ",\"" << unit << "\":{\"median\":" << work / ms.median << ",\"pooled\":" << work / ms.mean
                << "}";
        };
        if (bytes)
            rates("GB_s", bytes / 1e6);
        if (ops)
            rates(floating ? "TFLOPS" : "TOPS", ops / 1e9);
        return ms.median;
    }

    void launches(ze_module_handle_t mod) {
        constexpr uint32_t count = 200;
        auto value = d.buffer(sizeof(uint32_t));
        Kernel kernel(d, mod, "launch", group_size, value.data());
        auto regular = kernel.record(count);
        auto immediate = d.list(true);
        Event done(d, false);
        auto event = done.signal.get();
        auto measure = [&](const char *name, auto submit) {
            uint32_t total = 0;
            d.copy(value.data(), &total, sizeof(total));
            // Keep the clocks warm for each path. Count warmup submissions too
            // so missing work in capture, replay or event reuse fails the run.
            begin(name);
            uint32_t warm_chains = 0;
            sensors.sample([&] {
                submit();
                ++warm_chains;
            }, out, false);
            std::vector<double> times;
            for (uint32_t i = 0; i <= reps; ++i) {
                auto start = Clock::now();
                submit();
                if (i)
                    times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count() /
                                    count);
            }
            d.copy(&total, value.data(), sizeof(total));
            if (total != (reps + 1 + warm_chains) * count)
                throw std::runtime_error(std::string(name) + " launch count " + std::to_string(total));
            out << ",\"chain\":" << count << ",\"us_per_launch\":";
            Stats(times).write(out);
            out << "}";
        };
        auto wait = [&] {
            check(d.api.zeEventHostSynchronize(event, UINT64_MAX), "event sync");
            if (!done.counter)
                check(d.api.zeEventHostReset(event), "reset");
        };
        measure("regular_submit_sync", [&] { d.execute(regular.get()); });
        measure(done.counter ? "immediate_counter" : "immediate_event", [&] {
            for (uint32_t i = 0; i < count; ++i)
                kernel.append(immediate.get(), i + 1 == count ? event : nullptr);
            wait();
        });
        const auto &f = d.gpu.functions;
        if (!d.gpu.advertises("ZE_extension_record_replay_graph") || !f.zeGraphCreateExt ||
            !f.zeCommandListBeginCaptureIntoGraphExt || !f.zeCommandListEndGraphCaptureExt ||
            !f.zeGraphInstantiateExt || !f.zeCommandListAppendGraphExt || !f.zeGraphDestroyExt ||
            !f.zeExecutableGraphDestroyExt)
            throw std::runtime_error("missing graph API");
        ze_graph_handle_t graph{}, captured{};
        check(f.zeGraphCreateExt(d.ctx->handle(), nullptr, &graph), "create graph");
        Handle<ze_graph_handle_t> release(graph, f.zeGraphDestroyExt);
        check(f.zeCommandListBeginCaptureIntoGraphExt(immediate.get(), graph, nullptr), "capture into graph");
        for (uint32_t i = 0; i < count; ++i)
            kernel.append(immediate.get());
        check(f.zeCommandListEndGraphCaptureExt(immediate.get(), nullptr, &captured), "end capture");
        if (captured != graph)
            throw std::runtime_error("graph identity changed");
        ze_executable_graph_handle_t exec{};
        check(f.zeGraphInstantiateExt(graph, nullptr, &exec), "instantiate");
        Handle<ze_executable_graph_handle_t> destroy(exec, f.zeExecutableGraphDestroyExt);
        measure("graph_replay", [&] {
            check(f.zeCommandListAppendGraphExt(immediate.get(), exec, nullptr, event, 0, nullptr), "replay");
            wait();
        });
    }
};
} // namespace bench
