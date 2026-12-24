#include "measure.hpp"
#include <bit>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <random>

namespace bench {
std::string phase2(const std::vector<std::filesystem::path> &dirs);
void stream(Report &report) {
    constexpr uint32_t bytes = 512u << 20, threads = 65536;
    const auto &d = report.d;
    auto data = d.buffer(bytes), sums = d.buffer(threads * 4);
    std::vector<uint32_t> input(bytes / 4), output(threads);
    std::mt19937 rng(42);
    std::generate(input.begin(), input.end(), [&] { return rng(); });
    auto expected = std::accumulate(input.begin(), input.end(), 0u);
    d.copy(data.data(), input.data(), bytes);
    for (auto &[hint, binary] : variants) {
        auto module = d.module(binary);
        for (auto name : stream_names) {
            uint32_t width = std::string_view(name).back() - '0';
            Kernel k(d, module.get(), name, threads, data.data(), sums.data(), bytes / 4 / threads / width);
            report.begin(name);
            report.out << ",\"lsc\":\"" << hint << "\",\"bytes\":" << bytes;
            report.time(k, bytes);
            d.copy(output.data(), sums.data(), sums.size());
            uint32_t checksum = std::accumulate(output.begin(), output.end(), 0u);
            if (checksum != expected)
                throw std::runtime_error("stream checksum mismatch");
            report.out << ",\"checksum_u32\":" << checksum << "}";
        }
    }
}

// Each SIMD16 subgroup multiplies the same seeded tile. Vary both operands
// across lanes and chains to exercise switching under load. Integer-valued
// floating inputs and bounded bytes keep every intermediate exactly representable.
void compute(Report &report, ze_module_handle_t mod) {
    constexpr uint32_t threads = 131072;
    const auto &d = report.d;
    auto x = d.buffer(threads * 64), w = d.buffer(threads * 128), y = d.buffer(threads * 128);
    std::mt19937 rng(99);
    for (auto name : compute_names) {
        std::string_view mode = name;
        bool dot = mode == "dp4a", floating = mode == "bf16" || mode == "f16";
        uint32_t rounds = dot ? 32768 : 8192, outputs = dot ? 8 : 32, depth = dot ? 4 : floating ? 16 : 32;
        // Reference matrices are row-major. dp4a has independent operands
        // per work item and vector component, with no subgroup exchange.
        int a[16][8][32]{}, b[16][8][32]{};
        std::vector<uint32_t> expected(16 * outputs);
        std::vector<uint8_t> lhs(dot ? 1024 : 256), rhs(mode == "s8_s4" ? 1024 : 2048);
        auto pack = [&](auto &buf, unsigned index, int v) {
            if (!floating) {
                buf[index] = uint8_t(v);
                return;
            }
            // Exact signed 1..8 in the input precision.
            uint32_t fp32 = std::bit_cast<uint32_t>(float(v));
            uint16_t bits = mode == "bf16"
                                ? fp32 >> 16
                                : ((fp32 >> 16) & 0x8000) | (((fp32 & 0x7fffffff) >> 13) - (112 << 10));
            buf[2 * index] = uint8_t(bits);
            buf[2 * index + 1] = uint8_t(bits >> 8);
        };
        auto sample = [&] {
            if (floating)
                return (rng() & 1 ? 1 : -1) * int(1 + rng() % 8);
            return int(rng() % 128) - 64;
        };
        for (unsigned lane = 0; lane < 16; ++lane) {
            for (unsigned r = 0; r < 8; ++r) {
                for (unsigned t = 0; t < depth; ++t) {
                    if (dot || !lane) {
                        int value = a[lane][r][t] = sample();
                        unsigned idx = dot        ? lane * 64 + r * 4 + t
                                       : floating ? t * 8 + r
                                                  : (t / 2 * 8 + r) * 2 + t % 2;
                        pack(lhs, idx, value);
                    }
                    if (!dot && r >= 4)
                        continue;
                    int value = b[lane][r][t] = mode == "s8_s4" ? int(rng() % 16) - 8 : sample();
                    unsigned idx = (lane * 4 + r) * depth + t;
                    if (dot)
                        pack(lhs, lane * 64 + 32 + r * 4 + t, value);
                    else if (mode == "s8_s4")
                        rhs[idx / 2] |= (value & 15) << (4 * (idx % 2));
                    else
                        pack(rhs, idx, value);
                }
            }
            for (unsigned j = 0; j < outputs; ++j) {
                int sum = 0;
                for (unsigned t = 0; t < depth; ++t)
                    sum += a[dot ? lane : 0][j % 8][t] * b[lane][dot ? j : j / 8][t];
                int total = sum * int(rounds);
                expected[lane * outputs + j] =
                    floating ? std::bit_cast<uint32_t>(float(total)) : uint32_t(total);
            }
        }
        auto upload = [&](const ZeBuffer &buffer, const auto &tile) {
            std::vector<uint8_t> bytes(threads / 16 * tile.size());
            for (size_t i = 0; i < bytes.size(); i += tile.size())
                std::copy(tile.begin(), tile.end(), bytes.begin() + i);
            d.copy(buffer.data(), bytes.data(), bytes.size());
        };
        upload(x, lhs);
        if (!dot)
            upload(w, rhs);
        Kernel k = dot ? Kernel(d, mod, name, threads, x.data(), y.data(), rounds)
                       : Kernel(d, mod, name, threads, x.data(), w.data(), y.data(), rounds);
        report.begin(name);
        report.out << ",\"threads\":" << threads << ",\"rounds\":" << rounds;
        report.time(k, 0, 2.0 * threads * outputs * depth * rounds, floating);
        std::vector<uint32_t> actual(threads * outputs);
        d.copy(actual.data(), y.data(), actual.size() * 4);
        for (size_t i = 0; i < actual.size(); ++i)
            if (actual[i] != expected[i % expected.size()])
                throw std::runtime_error(std::string(name) + " compute mismatch");
        report.out << "}";
    }
}

// Synthetic native DPAS operands. No scales, fractional correction, trellis
// decoding or epilogue. This isolates packed traffic and the multiply itself.
void linear(Report &report, ze_module_handle_t mod) {
    constexpr uint32_t K = 6656, N = 19968, depth = K / 32;
    const auto &d = report.d;
    std::vector<int8_t> a(512 * K);
    std::mt19937 rng(23);
    for (auto &v : a)
        v = int8_t(rng());
    auto x = d.buffer(a.size()), y = d.buffer(512 * N * 4);
    d.copy(x.data(), a.data(), a.size());
    for (auto name : linear_names) {
        uint32_t bits = std::string_view(name).ends_with("s4") ? 4 : 8;
        std::vector<uint8_t> b(N * K * bits / 8);
        for (auto &v : b)
            v = uint8_t(rng()) ^ (bits == 4 ? 0x88 : 0);
        auto w = d.buffer(b.size());
        d.copy(w.data(), b.data(), b.size());
        double previous = 0;
        uint32_t prev_m = 0;
        for (uint32_t m : {1, 8, 15, 16, 17, 23, 24, 25, 31, 32, 33, 64, 512}) {
            uint32_t tiles = (m + 7) / 8;
            Kernel k(d, mod, name, N * tiles, x.data(), w.data(), y.data(), m, N, depth);
            report.begin(name);
            report.out << ",\"M\":" << m << ",\"K\":" << K << ",\"N\":" << N
                       << ",\"weight_bytes\":" << b.size() << ",\"row_tiles\":" << tiles;
            double ms = report.time(k, b.size(), 2.0 * m * K * N);
            if (prev_m + 1 == m && previous > 0)
                report.out << ",\"latency_ratio_vs_previous_m\":" << ms / previous;
            prev_m = m;
            previous = ms;
            // Independent signed CPU reference at both tails and an interior point.
            for (uint32_t row : {0u, m / 2, m - 1}) {
                for (uint32_t col : {0u, 17u, N / 2 + 5, N - 1}) {
                    int32_t expected = 0, actual;
                    for (uint32_t t = 0; t < K; ++t) {
                        auto ai = (((row / 8 * depth + t / 32) * 16 + t % 32 / 2) * 8 + row % 8) * 2 + t % 2;
                        auto bi = ((col / 16 * depth + t / 32) * 16 + col % 16) * 32 + t % 32;
                        int v = bits == 8 ? int8_t(b[bi]) : int((b[bi / 2] >> (4 * (bi % 2))) & 15);
                        if (bits == 4 && v >= 8)
                            v -= 16;
                        expected += a[ai] * v;
                    }
                    d.copy(&actual, static_cast<int32_t *>(y.data()) + row * N + col, 4);
                    if (actual != expected)
                        throw std::runtime_error(std::string(name) + " spot check failed");
                }
            }
            report.out << ",\"spot_check\":true}";
        }
    }
}

std::string run(uint32_t reps, bool allow) {
    Device d;
    auto vram = d.ctx->sysman_vram();
    if (!vram || vram->free < (24ull << 30)) {
        if (!allow)
            throw std::runtime_error("Sysman cannot confirm 24 GiB free (override with --allow-contended)");
        std::cerr << "Warning: unverified or contended VRAM\n";
    }
    const auto &p = d.gpu.properties;
    Sensors sensors(p.deviceId);
    ze_driver_properties_t driver{};
    driver.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    check(d.api.zeDriverGetProperties(d.gpu.driver, &driver), "driver version");
    std::string host;
    std::ifstream("/proc/sys/kernel/hostname") >> host;
    std::ostringstream out;
    out << std::setprecision(10) << "{\n  \"host\":" << std::quoted(host)
        << ",\"device\":" << std::quoted(p.name) << ",\"device_id\":" << p.deviceId
        << ",\"vendor_id\":" << p.vendorId << ",\"driver_version\":" << driver.driverVersion
        << ",\"level_zero_api\":\"" << (d.gpu.version >> 16) << "." << (d.gpu.version & 65535)
        << "\",\"xe_cores\":" << d.gpu.xe_cores() << ",\"eus\":" << d.gpu.eus()
        << ",\"l2_bytes\":" << d.gpu.l2_bytes << ",\"vram_bytes\":" << d.gpu.vram_bytes
        << ",\"sysman_free_bytes\":" << (vram ? std::to_string(vram->free) : "null")
        << ",\"timer_ns\":" << p.timerResolution
        << ",\"power_cap_w\":" << Sensors::read(sensors.hwmon / "power1_cap") / 1e6
        << ",\"warm_reps\":" << reps << ",\"warmups\":1,\n"
        << "  \"tokens_per_s_median\":null,\"tokens_per_s_pooled\":null,\"token_sha256\":null,\n"
        << "  \"linear_scope\":\"Synthetic packed s4 or decoded s8, unique weight GB/s, useful TOPS, no "
           "codec or correction\",\n"
        << "  \"binaries\":[";
    for (auto &[name, b] : variants) {
        if (&b != &variants.front().binary)
            out << ",";
        out << "\n    {\"lsc\":\"" << name << "\",\"sha256_hex\":\"" << b.sha256_hex
            << "\",\"grf_mode\":" << b.grf_mode << ",\"spill_bytes\":" << b.spill_bytes
            << ",\"slm_bytes\":" << b.slm_bytes << "}";
    }
    out << "\n  ],\n  \"results\":[";
    Report report{d, sensors, out, reps};
    auto mod = d.module(variants.front().binary);
    report.launches(mod.get());
    stream(report);
    compute(report, mod.get());
    linear(report, mod.get());
    out << "\n  ]\n}\n";
    return out.str();
}
} // namespace bench

int main(int argc, char **argv) try {
    auto usage = [] {
        throw std::invalid_argument("arclight-bench --micro [--json PATH] [--reps N] [--allow-contended] or "
                                    "--phase2 [--exl3-dir PATH] [--json PATH]");
    };
    bool phase2 = argc >= 2 && std::string_view(argv[1]) == "--phase2";
    std::vector<std::filesystem::path> dirs;
    if (argc < 2 || (!phase2 && std::string_view(argv[1]) != "--micro"))
        usage();
    uint32_t reps = 9;
    std::filesystem::path file;
    bool allow = false;
    for (int i = 2; i < argc; ++i) {
        std::string_view arg = argv[i];
        if (phase2 && arg == "--exl3-dir" && i + 1 < argc)
            dirs.emplace_back(argv[++i]);
        else if (!phase2 && arg == "--allow-contended")
            allow = true;
        else if (arg == "--json" && i + 1 < argc) {
            file = argv[++i];
            if (file.empty())
                usage();
        } else if (!phase2 && arg == "--reps" && i + 1 < argc) {
            std::string_view value = argv[++i];
            auto end = value.data() + value.size();
            auto [ptr, ec] = std::from_chars(value.data(), end, reps);
            if (ec != std::errc{} || ptr != end || !reps || reps >= UINT32_MAX / 200)
                usage();
        } else
            usage();
    }
    auto json = phase2 ? bench::phase2(dirs) : bench::run(reps, allow);
    if (file.empty())
        std::cout << json;
    else {
        if (file.has_parent_path())
            std::filesystem::create_directories(file.parent_path());
        std::ofstream out;
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(file);
        out << json;
        out.close();
    }
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << "arclight-bench: " << e.what() << '\n';
    return 1;
}
