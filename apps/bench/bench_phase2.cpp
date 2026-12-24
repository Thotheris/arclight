#include <cstring>
#include "measure.hpp"
#include "quant/exl3_backend.hpp"
#include "quant/qat_backend.hpp"
#include "quant/ref_cpu.hpp"
#include "qat_gemv.hpp"
#include "qat_gemm.hpp"
#include "int8_gemm.hpp"
#include "exl3_gemv.hpp"
#include "exl3_fixed.hpp"
#include "repack_qat.hpp"
#include "repack_exl3.hpp"
#include "fwht_a8.hpp"
#include <deque>
#include <iomanip>
#include <random>
#include <cmath>

namespace bench {
namespace {
using namespace ce;
constexpr uint32_t k = 6656;
constexpr uint32_t rows[]{1, 8, 16, 24, 32, 128, 512, 2048};
constexpr auto projection = "model.language_model.layers.0.mlp.gate_proj";

void rates(std::ostream &out, const std::vector<double> &samples, double bytes, double ops) {
    Stats ms(samples);
    out << "{\"ms\":";
    ms.write(out);
    auto write = [&](const char *key, double work) {
        out << ",\"" << key << "\":{\"median\":" << work / ms.median << ",\"pooled\":" << work / ms.mean
            << "}";
    };
    write("GB_s", bytes / 1e6);
    write("TOPS", ops / 1e9);
    out << "}";
}

// Benchmark-only timestamp events. Keep the production launchers event-free.
// Replay the entire in-order pipeline. Sum only dot kernel times for raw
// linear, and span the first start to last end for end-to-end latency.
struct Pipeline {
    const Device &d;
    std::deque<Kernel> kernels;
    std::deque<Event> events;
    std::vector<bool> linear;
    Handle<ze_command_list_handle_t> list;
    explicit Pipeline(const Device &d) : d(d), list(d.list()) {}
    template <class... Args>
    void add(ze_module_handle_t mod, const char *name, bool dot, uint32_t groups, uint32_t width,
             const Args &...args) {
        auto &kernel = kernels.emplace_back(d, mod, name, Grid{groups, width}, args...);
        linear.push_back(dot);
        kernel.append(list.get(), events.emplace_back(d, true).signal.get());
    }
    void time(std::ostream &out, const Sensors &sensors, double bytes, double ops) {
        check(d.api.zeCommandListClose(list.get()), "close phase2");
        auto load = d.list();
        for (auto &kernel : kernels)
            kernel.append(load.get());
        check(d.api.zeCommandListClose(load.get()), "close load");
        sensors.sample([&] { d.execute(load.get()); }, out, false);
        const auto &p = d.gpu.properties;
        if (!p.timerResolution || !p.kernelTimestampValidBits || p.kernelTimestampValidBits > 64)
            throw std::runtime_error("invalid device timestamps");
        uint64_t mask = UINT64_MAX >> (64 - p.kernelTimestampValidBits);
        std::vector<double> raw, full;
        for (int i = 0; i <= 9; ++i) {
            if (i)
                for (auto &e : events)
                    check(d.api.zeEventHostReset(e.signal.get()), "reset");
            d.execute(list.get());
            uint64_t total = 0, start = 0, end = 0;
            for (size_t j = 0; j < events.size(); ++j) {
                ze_kernel_timestamp_result_t ts{};
                check(d.api.zeEventQueryKernelTimestamp(events[j].signal.get(), &ts), "timestamp");
                if (!j)
                    start = ts.global.kernelStart;
                end = ts.global.kernelEnd;
                if (linear[j])
                    total += (end - ts.global.kernelStart) & mask;
            }
            if (i) {
                raw.push_back(total * p.timerResolution / 1e6);
                full.push_back(((end - start) & mask) * p.timerResolution / 1e6);
                if (full.back() < raw.back())
                    throw std::runtime_error("overlapping pipeline");
            }
        }
        out << ",\"linear\":";
        rates(out, raw, bytes, ops);
        out << ",\"end_to_end\":";
        rates(out, full, bytes, ops);
    }
};

struct Sweep {
    Device d;
    Sensors sensors{d.gpu.properties.deviceId};
    std::ostringstream out;
    bool first = true;
    void begin(const char *format, uint32_t m, uint32_t n) {
        if (!first)
            out << ",";
        first = false;
        out << "\n    {\"format\":\"" << format << "\",\"M\":" << m << ",\"N\":" << n << ",\"K\":" << k;
    }
    ZeBuffer inputs() {
        std::mt19937 gen(279);
        std::vector<uint16_t> x(2048 * k);
        for (auto &v : x)
            v = ref_cpu::to_bf16((int(gen() % 2049) - 1024) / 1024.);
        auto buf = d.buffer(2 * x.size());
        d.copy(buf.data(), x.data(), buf.size());
        return buf;
    }
    void verify(ILinearKernel &b, RotatedAct a, const QuantTensor &w, void *x, void *y) {
        size_t elements = a.M * w.out_features;
        std::vector<float> measured(elements), reference(elements);
        d.copy(measured.data(), y, elements * 4);
        if (!std::all_of(measured.begin(), measured.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("nonfinite phase2 output");
        auto list = d.list();
        CommandQueue q{list.get()};
        auto expected = d.buffer(elements * 4);
        b.prepare_input(x, a.M, w.rot, a.domain, a, q);
        b.gemm(a, w, expected.data(), q);
        check(d.api.zeCommandListClose(q.list), "close parity");
        d.execute(q.list);
        d.copy(reference.data(), expected.data(), elements * 4);
        if (std::memcmp(measured.data(), reference.data(), elements * 4))
            throw std::runtime_error("benchmark differs from backend");
        out << ",\"backend_bit_exact\":true}";
    }
    void qat() {
        QatLinearBackend b(d.ctx);
        auto mv = d.module(xpu::qat_gemv), mm = d.module(xpu::qat_gemm);
        auto x = inputs(), scratch = d.buffer(b.scratch_bytes(2048, k));
        for (uint32_t n : {19968, 8704}) {
            std::mt19937 gen(846);
            std::vector<uint8_t> packed(n * k / 2);
            std::vector<uint16_t> scale(n * (k / 256)), offset(scale.size());
            for (auto &v : packed)
                v = gen();
            for (auto &v : scale)
                v = 0x2400 + gen() % 2048;
            for (auto &v : offset)
                v = 0xc740 + gen() % 384;
            auto meta = [&](const auto &v) {
                return TensorView{
                    "F16", {n, k / 256}, {reinterpret_cast<const uint8_t *>(v.data()), v.size() * 2}};
            };
            QatLinear t{n, k, {"U8", {n, k / 2}, packed}, meta(scale), meta(offset)};
            auto w = b.load({&t, 1});
            auto &desc = *static_cast<const FracQ4G256Desc *>(w.codec_desc);
            auto y = d.buffer(2048 * n * 4);
            for (auto m : rows) {
                begin("FRAC_Q4_256", m, n);
                auto a = b.bind_input(scratch.data(), scratch.size(), m, k);
                Pipeline p(d);
                auto mod = m <= 32 ? mv.get() : mm.get();
                auto quant = m <= 32 ? "qat_quant_g256" : "qat_quant_g256_prefill";
                p.add(mod, quant, false, ((m + 7) / 8) * (k / 256), 128, x.data(), a.data, a.tok_scale,
                      a.group_rowsum_bf16, m, k / 256);
                auto name = m <= 32 ? "qat_linear_s8s4_" + std::to_string((m + 7) / 8) : "qat_gemm";
                auto width = m <= 32 ? b.linear_group_size : b.gemm_wg_size;
                auto groups = m <= 32 ? (n + width - 1) / width : b.gemm_groups(m, n);
                p.add(mod, name.c_str(), true, groups, width, a.data, w.stream_ptr, a.tok_scale,
                      a.group_rowsum_bf16, desc.weight_scale_f16, desc.corr_bf16, y.data(), m, n, k / 256);
                p.time(out, sensors, double(n) * k / 256 * 132, 2. * m * n * k);
                verify(b, a, w, x.data(), y.data());
            }
        }
    }
    void exl3(const std::filesystem::path &dir) {
        auto files = take(Safetensors::open(dir));
        auto layers = take(read_exl3(dir, files));
        const auto &t = layers.at(projection);
        if (t.n != 19968 || t.k != k || t.codebook != Exl3Codebook::Mul1 || t.half_bit ||
            (t.bits != 4 && t.bits != 5))
            throw std::runtime_error("expected Muse 4 or 5 bpw mul1 gate projection");
        Exl3LinearBackend b(d.ctx);
        auto w = b.load(t, &files);
        auto fw = d.module(xpu::fwht_a8), mv = d.module(xpu::exl3_fixed), mm = d.module(xpu::int8_gemm),
             decode = d.module(xpu::exl3_gemv);
        auto x = inputs(), scratch = d.buffer(b.scratch_bytes(2048, k, w.preferred_domain)),
             slice = d.buffer(b.slice_bytes), y = d.buffer(2048 * t.n * 4);
        for (auto m : rows) {
            auto n = t.n;
            auto a = b.bind_input(scratch.data(), scratch.size(), m, k, w.preferred_domain);
            begin("EXL3", m, n);
            out << ",\"bpw\":" << t.bits << ",\"tensor\":\"" << projection << "\"";
            Pipeline p(d);
            const void *none = nullptr;
            p.add(fw.get(), "fwht128_in_suh_a8", false, m, 256, x.data(), w.rot.in_signs, none, a.data,
                  a.tok_scale, a.tok_sum_a, none, none, k);
            p.add(fw.get(), "pack_a8", false, ((m + 7) / 8) * (k / 128), 64, a.data, a.packed_a8, m, k);
            if (m <= 32) {
                auto name = "exl3_b" + std::to_string(t.bits) + "_" + std::to_string((m + 7) / 8);
                out << ",\"k_splits\":" << b.split_threads / 16;
                p.add(mv.get(), name.c_str(), true, n / 16, b.split_threads, w.stream_ptr, a.packed_a8,
                      a.tok_scale, y.data(), m, n, k, w.unit);
                if (m == 1) {
                    auto prep = d.list();
                    CommandQueue q{prep.get()};
                    b.prepare_shared(x.data(), w, a, q);
                    check(d.api.zeCommandListClose(q.list), "prepare split test");
                    d.execute(q.list);
                    out << ",\"split_sweep\":[";
                    std::vector<float> baseline;
                    for (uint32_t splits : {1, 2, 4, 8, 16}) {
                        Kernel kernel(d, mv.get(), name.c_str(), Grid{n / 16, splits * 16}, w.stream_ptr,
                                      a.packed_a8, a.tok_scale, y.data(), m, n, k, w.unit);
                        if (splits > 1)
                            out << ",";
                        out << "{\"k_splits\":" << splits;
                        Report report{d, sensors, out, 9};
                        report.time(kernel, t.trellis.bytes.size(), 2. * m * n * k);
                        std::vector<float> result(n);
                        d.copy(result.data(), y.data(), 4 * n);
                        if (!baseline.empty() && std::memcmp(baseline.data(), result.data(), 4 * n))
                            throw std::runtime_error("split changed bits");
                        baseline = std::move(result);
                        out << "}";
                    }
                    out << "]";
                }
            } else {
                out << ",\"slice_columns\":" << b.slice_width(k);
                for (uint32_t first = 0; first < n; first += b.slice_width(k)) {
                    auto count = std::min(b.slice_width(k), n - first);
                    p.add(decode.get(), "exl3_reconstruct_i8_slice", false, (count / 16) * (k / 32), 16,
                          w.stream_ptr, slice.data(), first / 16, k, t.bits * 2);
                    p.add(mm.get(), "int8_gemm", true, (m / 64) * (count / 128), 128, a.packed_a8,
                          slice.data(), a.tok_scale, static_cast<float *>(y.data()) + first, m, n, k, count,
                          w.unit);
                }
            }
            p.add(fw.get(), "fwht128_out_svh", false, m * (n / 128), 16, y.data(), w.rot.out_signs, w.bias,
                  y.data(), n);
            p.time(out, sensors, t.trellis.bytes.size(), 2. * m * n * k);
            verify(b, a, w, x.data(), y.data());
        }
    }
};
} // namespace

std::string phase2(const std::vector<std::filesystem::path> &dirs) {
    Sweep sweep;
    auto &d = sweep.d;
    auto vram = d.ctx->sysman_vram();
    if (!vram || vram->free < (24ull << 30))
        throw std::runtime_error("B70 unknown/contended VRAM");
    auto &out = sweep.out;
    std::string host;
    std::ifstream("/proc/sys/kernel/hostname") >> host;
    ze_driver_properties_t driver{};
    driver.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
    check(d.api.zeDriverGetProperties(d.gpu.driver, &driver), "driver properties");
    out << std::setprecision(10) << "{\n  \"host\":" << std::quoted(host)
        << ",\"device\":" << std::quoted(d.gpu.properties.name) << ",\"sysman_free_bytes\":" << vram->free
        << ",\"driver_version\":" << driver.driverVersion << ",\"xe_cores\":" << d.gpu.xe_cores()
        << ",\"telemetry_build\":" << CE_ENABLE_TELEMETRY
        << ",\"qat_tile\":\"" << CE_QAT_TILE << "\",\"qat_interleave\":" << CE_QAT_INTERLEAVE
        << ",\"qat_prefetch\":" << CE_QAT_PREFETCH
        << ",\"power_cap_w\":" << Sensors::read(sweep.sensors.hwmon / "power1_cap") / 1e6
        << ",\"timer_ns\":" << d.gpu.properties.timerResolution << ",\"warm_reps\":9,\"warmups\":1,"
        << "\"tokens_per_s_median\":null,\"tokens_per_s_pooled\":null,\"token_sha256\":null,"
        << "\n  \"scope\":\"Synthetic QAT and checkpoint EXL3. GB/s counts unique packed bytes (including "
           "QAT metadata). Linear sums dot times. End-to-end spans input preparation through final output. "
           "Sensors cover uninstrumented pipeline replay.\","
        << "\n  \"binaries\":[";
    bool first = true;
    for (auto &[name, bin] :
         {Variant{"repack_qat", xpu::repack_qat}, Variant{"qat_gemv", xpu::qat_gemv},
          Variant{"qat_gemm", xpu::qat_gemm}, Variant{"repack_exl3", xpu::repack_exl3},
          Variant{"fwht_a8", xpu::fwht_a8}, Variant{"exl3_gemv", xpu::exl3_gemv},
          Variant{"exl3_fixed", xpu::exl3_fixed}, Variant{"int8_gemm", xpu::int8_gemm}}) {
        if (!first)
            out << ",";
        first = false;
        out << "\n    {\"name\":\"" << name << "\",\"sha256_hex\":\"" << bin.sha256_hex
            << "\",\"grf_mode\":" << bin.grf_mode << ",\"spill_bytes\":" << bin.spill_bytes
            << ",\"slm_bytes\":" << bin.slm_bytes << "}";
    }
    out << "\n  ],\n  \"results\":[";
    sweep.qat();
    for (auto &dir : dirs) {
        if (std::filesystem::exists(dir / "quantization_config.json"))
            sweep.exl3(dir);
        else
            for (auto bits : {"4.0", "5.0"})
                sweep.exl3(dir / ("Muse-Glimmer-1.5-30B-exl3-" + std::string(bits) + "bpw"));
    }
    out << "\n  ]\n}\n";
    return out.str();
}
} // namespace bench
