#include "contract/contract_gates.hpp"
#include "measure.hpp"
#include "qat_gemv.hpp"
#include "qat_gemm.hpp"
#include "qat_stream.hpp"
#include "quant/qat_backend.hpp"
#include "quant/ref_cpu.hpp"
#include "repack_qat.hpp"
#include <cstdio>
#include <iostream>
#include <random>
#include <unistd.h>
namespace {
using namespace ce;
using namespace ce::contract;
using namespace bench;

struct Weights {
    uint32_t n, k;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale, offset;
    Weights(uint32_t n, uint32_t k, unsigned seed = 846)
        : n(n), k(k), packed(size_t(n) * k / 2), scale(size_t(n) * (k / 256)), offset(scale.size()) {
        std::mt19937 gen(seed);
        for (auto &b : packed)
            b = gen();
        for (auto &s : scale)
            s = 0x2400 + gen() % 2048;
        for (auto &o : offset)
            o = 0xc740 + gen() % 384;
    }
    QatLinear view() const {
        auto meta = [&](auto &v) {
            return TensorView{
                "F16", {n, k / 256}, {reinterpret_cast<const uint8_t *>(v.data()), v.size() * 2}};
        };
        return {n, k, {"U8", {n, k / 2}, packed}, meta(scale), meta(offset)};
    }
};
void run(const Device &d, auto record) {
    auto list = d.list();
    CommandQueue q{list.get()};
    record(q);
    check(d.api.zeCommandListClose(q.list), "close");
    d.execute(q.list);
}
RotatedAct prepare(const Device &d, QatLinearBackend &b, ZeBuffer &input, ZeBuffer &workspace, uint32_t m,
                   uint32_t k) {
    auto a = b.bind_input(workspace.data(), workspace.size(), m, k);
    run(d, [&](auto &q) { b.prepare_input(input.data(), m, {}, a.domain, a, q); });
    return a;
}
using namespace ref_cpu;
void ensure(bool cond, const std::string &msg) {
    if (!cond)
        throw Violation(msg);
}

struct Guarded {
    ZeBuffer storage;
    uint8_t *data;
    size_t bytes;
    std::vector<uint8_t> first;
    Guarded(const Device &d, size_t bytes)
        : storage(take(ZeBuffer::allocate(d.ctx, bytes + 128, MemoryKind::Shared))),
          data(static_cast<uint8_t *>(storage.data()) + 64), bytes(bytes) {}
    void reset(int run) {
        std::memset(data - 64, 0xa5, bytes + 128);
        std::memset(data, 0x11 + run, bytes);
    }
    void verify() {
        for (int i = 0; i < 64; i++)
            ensure(data[i - 64] == 0xa5 && data[bytes + i] == 0xa5, "Gate 2 guard");
        if (first.empty())
            first.assign(data, data + bytes);
        else
            ensure(!std::memcmp(data, first.data(), bytes), "Gate 2 nondeterminism");
    }
};

template <class T> std::vector<T> read(const Device &d, const void *p, size_t n) {
    std::vector<T> out(n);
    d.copy(out.data(), p, n * sizeof(T));
    return out;
}

void check_pack(const Weights &data, const uint8_t *w, const uint16_t *s, const uint16_t *c) {
    auto groups = data.k / 256;
    for (size_t row = 0; row < data.n; row++) {
        for (size_t g = 0; g < groups; g++) {
            size_t src = row * groups + g, tile = row / 16 * groups + g, dst = tile * 16 + row % 16;
            ensure(s[dst] == data.scale[src], "Gate 3 scale");
            auto corr = (from_f16(data.offset[src]) + 8) * from_f16(data.scale[src]);
            ensure(same_class(from_bf16(c[dst]), corr), "Gate 1 correction");
            if (std::isfinite(corr))
                ensure(c[dst] == to_bf16(corr), "Gate 3 correction");
            for (size_t j = 0; j < 128; j++) {
                auto p = ((tile * 8 + j / 16) * 16 + row % 16) * 16 + j % 16;
                if (w[p] != (data.packed[src * 128 + j] ^ 0x88))
                    throw Violation("Gate 3 nibble");
            }
        }
    }
}

void repack_contract(const Device &d) {
    Weights data(128, 768);
    data.offset[0] = 0x7e00;
    data.offset[1] = 0x7c00;
    data.offset[2] = 0xfc00;
    data.scale[3] = 0x7e00;
    data.scale[4] = 0x7c00;
    data.scale[5] = 0xfc00;
    auto v = data.view();
    auto mod = d.module(xpu::repack_qat);
    Guarded x(d, data.packed.size()), s(d, data.scale.size() * 2), o(d, data.offset.size() * 2);
    Guarded w(d, x.bytes), scale(d, s.bytes), corr(d, s.bytes);
    Kernel kernel(d, mod.get(), "repack_qat", data.scale.size(), x.data, s.data, o.data, w.data, scale.data,
                  corr.data, data.k / 256);
    auto list = kernel.record(1);
    for (int i = 0; i < 5; i++) {
        for (auto p : {&x, &s, &o, &w, &scale, &corr})
            p->reset(i);
        std::memcpy(x.data, v.packed.bytes.data(), x.bytes);
        std::memcpy(s.data, v.scale.bytes.data(), s.bytes);
        std::memcpy(o.data, v.offset.bytes.data(), o.bytes);
        d.execute(list.get());
        for (auto p : {&x, &s, &o, &w, &scale, &corr})
            p->verify();
        ensure(!std::memcmp(x.data, v.packed.bytes.data(), x.bytes) &&
                   !std::memcmp(s.data, v.scale.bytes.data(), s.bytes) &&
                   !std::memcmp(o.data, v.offset.bytes.data(), o.bytes),
               "Gate 2 repack input modified");
        check_pack(data, w.data, reinterpret_cast<uint16_t *>(scale.data),
                   reinterpret_cast<uint16_t *>(corr.data));
    }
    expect_planted_control_fails("clobber guard", [&] {
        w.data[-1] = 0;
        w.verify();
    });
    expect_planted_control_fails("wrong sign bit", [&] {
        w.data[0] ^= 8;
        check_pack(data, w.data, reinterpret_cast<uint16_t *>(scale.data),
                   reinterpret_cast<uint16_t *>(corr.data));
    });
}

void check_a(const RotatedAct &a, std::span<const uint16_t> x) {
    auto codes = static_cast<const int8_t *>(a.data);
    auto sums = static_cast<const uint16_t *>(a.group_rowsum_bf16);
    for (size_t row = 0; row < a.M; row++) {
        for (size_t g = 0; g < a.K / 256; g++) {
            size_t idx = row * (a.K / 256) + g;
            double peak = 0, sum = 0;
            auto input = x.subspan(idx * 256, 256);
            for (auto v : input) {
                double f = from_bf16(v);
                sum += f;
                peak = std::max(peak, std::abs(f));
            }
            ensure(same_class(from_bf16(sums[idx]), sum), "Gate 1 rowsum");
            if (std::isfinite(sum))
                ensure(sums[idx] == to_bf16(sum), "Gate 3 rowsum");
            ensure(same_class(a.tok_scale[idx], peak / 127), "Gate 1 activation scale");
            ensure(a.tok_scale[idx] == float(peak / 127), "Gate 3 activation scale");
            for (size_t j = 0; j < 256; j++) {
                size_t pair = (row / 8 * a.K / 2 + g * 128 + j / 2);
                int q = peak && std::isfinite(sum)
                            ? int(std::nearbyint(double(from_bf16(input[j])) * 127 / peak))
                            : 0;
                ensure(codes[(pair * 8 + row % 8) * 2 + j % 2] == q, "Gate 3 A fragment");
            }
        }
    }
    for (size_t row = a.M; row < ((a.M + 7) & ~7u); ++row) {
        for (size_t j = 0; j < a.K / 2; ++j) {
            size_t pos = ((row / 8 * a.K / 2 + j) * 8 + row % 8) * 2;
            ensure(!codes[pos] && !codes[pos + 1], "Gate 3 A padding");
        }
    }
}

std::vector<float> evaluate(const Device &d, QatLinearBackend &b, const QuantTensor &w,
                            std::span<const uint16_t> input, int repeats = 1) {
    uint32_t k = w.in_features, m = input.size() / k;
    Guarded x(d, input.size_bytes()), codes(d, ((m + 7) & ~7u) * k), scales(d, m * (k / 256) * 4),
        sums(d, m * (k / 256) * 2), y(d, m * w.out_features * 4);
    RotatedAct act{.domain = w.preferred_domain,
                   .data = codes.data,
                   .tok_scale = reinterpret_cast<float *>(scales.data),
                   .group_rowsum_bf16 = sums.data,
                   .M = m,
                   .K = k,
                   .act_group_size = 256};
    for (int i = 0; i < repeats; i++) {
        for (auto p : {&x, &codes, &scales, &sums, &y})
            p->reset(i);
        std::memcpy(x.data, input.data(), x.bytes);
        run(d, [&](auto &q) { b.prepare_input(x.data, m, {}, act.domain, act, q); });
        for (auto p : {&x, &codes, &scales, &sums})
            p->verify();
        ensure(!std::memcmp(x.data, input.data(), x.bytes), "Gate 2 activation input modified");
        check_a(act, input);
        run(d, [&](auto &q) { b.gemm(act, w, y.data, q); });
        for (auto p : {&codes, &scales, &sums, &y})
            p->verify();
    }
    std::vector<float> out(m * w.out_features);
    std::memcpy(out.data(), y.data, y.bytes);
    return out;
}

void close_to(double actual, double expected) {
    ensure(same_class(actual, expected), "Gate 1 linear");
    if (std::isfinite(expected) && std::abs(actual - expected) > 2e-5 + 2e-6 * std::abs(expected))
        throw Violation("Gate 3 linear " + std::to_string(actual) + " expected " +
                        std::to_string(expected));
}

void edge_contract(const Device &d, QatLinearBackend &b) {
    std::mt19937 gen(123);
    size_t checked = 0;
    double worst = 0;
    struct Shape {
        uint32_t n, k, rows;
    };
    for (auto [n, k, rows] : {Shape{144, 256, 1025}, Shape{48, 768, 512}, Shape{48, 6656, 512},
                              Shape{272, 768, 1025}}) {
        Weights data(n, k);
        data.scale[0] = 0;
        if (k == 768) {
            data.offset[3] = 0x7e00;
            data.offset[6] = 0x7c00;
            data.offset[9] = 0xfc00;
        }
        auto v = data.view();
        auto w = b.load({&v, 1});
        std::vector<uint16_t> x(rows * k);
        for (auto &val : x)
            val = to_bf16((int(gen() % 521) - 260) / 64.);
        std::fill_n(x.begin() + k, 256, 0);
        x[0] = to_bf16(8);
        x[1] = to_bf16(4);
        x[2] = to_bf16(-4);
        if (k == 768) {
            x[4 * k] = 0x7fc0;
            x[5 * k] = 0x7f80;
            x[6 * k] = 0xff80;
            if (n == 272) {
                // Even M=1 reaches all three activation classes in this case.
                x[0] = 0x7fc0;
                x[256] = 0x7f80;
                x[512] = 0xff80;
            }
        }
        Matrix xd;
        for (auto val : x)
            xd.push_back(from_bf16(val));
        auto expected = qat_matmul(v, xd, QatMode::A8Bf16);
        std::vector<float> full;
        std::vector<uint32_t> cases{512, 257, 128, 65, 64, 63, 33};
        if (rows > 512)
            cases.insert(cases.begin(), rows);
        for (uint32_t m = 32; m; --m)
            cases.push_back(m);
        for (uint32_t m : cases) {
            auto y = evaluate(d, b, w, std::span(x).first(m * k), 5);
            if (full.empty())
                full = y;
            ensure(!std::memcmp(y.data(), full.data(), y.size() * 4), "row count changed output bits");
            for (size_t i = 0; i < y.size(); i++) {
                close_to(y[i], expected[i]);
                if (std::isfinite(expected[i]))
                    worst = std::max(worst, std::abs(y[i] - expected[i]));
                checked++;
            }
        }
    }
    expect_planted_control_fails("missing group correction", [] { close_to(0, 1); });
    expect_planted_control_fails("drop NaN", [] { close_to(0, NAN); });
    std::cout.precision(10);
    std::cout << "Run B M=1..32 and prefill edges: " << checked << " values, max absolute error " << worst
              << '\n';
}
// Check every output against independent decode launches, including the
// final partial tile. Bound the FP64 oracle work to the last SIMD16 stripe.
void wide_contract(const Device &d, QatLinearBackend &b) {
    struct Shape {
        uint32_t m, n, k;
    };
    for (auto [m, n, k] : {Shape{33, 202048, 6656}, Shape{65, 6656, 19968}, Shape{65, 6656, 4096}}) {
        Weights data(n, k);
        auto v = data.view();
        auto w = b.load({&v, 1});
        std::mt19937 gen(241);
        std::vector<uint16_t> x(m * k);
        for (auto &val : x)
            val = to_bf16((int(gen() % 513) - 256) / 512.);
        auto y = evaluate(d, b, w, x, 5);
        for (uint32_t first = 0; first < m; first += 32) {
            auto chunk = std::span(x).subspan(first * k, std::min(32u, m - first) * k);
            auto decode = evaluate(d, b, w, chunk);
            ensure(!std::memcmp(y.data() + first * n, decode.data(), decode.size() * sizeof(float)),
                   "Gate 3 wide prefill differs from decode");
        }
        v.n = 16;
        for (auto t : {&v.packed, &v.scale, &v.offset}) {
            t->shape[0] = v.n;
            t->bytes = t->bytes.last(t->bytes.size() / n * v.n);
        }
        Matrix xd(x.size());
        std::transform(x.begin(), x.end(), xd.begin(), from_bf16);
        auto expected = qat_matmul(v, xd, QatMode::A8Bf16);
        for (uint32_t r = 0; r < m; ++r)
            for (uint32_t j = 0; j < v.n; ++j)
                close_to(y[(r + 1) * n - v.n + j], expected[r * v.n + j]);
    }
}

void stack_contract(const Device &d, QatLinearBackend &b, std::initializer_list<uint32_t> rows) {
    std::vector<Weights> storage;
    for (auto n : rows)
        storage.emplace_back(n, 6656, 100 + storage.size());
    std::vector<QatLinear> parts;
    for (auto &data : storage)
        parts.push_back(data.view());
    auto fused = b.load(parts);
    std::vector<uint16_t> x(9 * 6656);
    for (size_t i = 0; i < x.size(); i++)
        x[i] = to_bf16((int(i % 147) - 71) / 16.);
    auto y = evaluate(d, b, fused, x);
    size_t start = 0;
    for (auto &part : parts) {
        auto split = b.load({&part, 1});
        auto z = evaluate(d, b, split, x);
        for (size_t r = 0; r < 9; r++)
            ensure(
                !std::memcmp(z.data() + r * part.n, y.data() + r * fused.out_features + start, part.n * 4),
                "stack differs from split");
        start += part.n;
    }
    ensure(start == fused.out_features, "stack size");
}

// MADV_DONTNEED removes this process's PTE even if the file remains cached.
// Only inspect the present bit. No physical frame number is needed.
bool present(const void *p) {
    std::unique_ptr<FILE, int (*)(FILE *)> map(std::fopen("/proc/self/pagemap", "rb"), std::fclose);
    uint64_t entry{};
    off_t off = uintptr_t(p) / sysconf(_SC_PAGESIZE) * sizeof(entry);
    if (!map || pread(fileno(map.get()), &entry, sizeof(entry), off) != sizeof(entry))
        throw std::runtime_error("pagemap");
    return entry >> 63;
}

void mapped_contract(const Device &d, QatLinearBackend &b) {
    Weights data(4096, 8192);
    ensure(b.staging_bytes() <= 16u << 20 && b.staging_bytes() < data.packed.size() + 4 * data.scale.size(),
           "staging bound");
    auto v = data.view();
    std::unique_ptr<FILE, int (*)(FILE *)> file(std::tmpfile(), std::fclose);
    if (!file)
        throw std::runtime_error("tmpfile");
    std::string header = R"({"w":{"dtype":"U8","shape":[4096,4096],"data_offsets":[0,16777216]},
        "s":{"dtype":"F16","shape":[4096,32],"data_offsets":[16777216,17039360]},
        "o":{"dtype":"F16","shape":[4096,32],"data_offsets":[17039360,17301504]}})";
    uint64_t h = header.size();
    auto write = [&](const void *ptr, size_t len) {
        if (std::fwrite(ptr, 1, len, file.get()) != len)
            throw std::runtime_error("write mmap fixture");
    };
    write(&h, sizeof(h));
    write(header.data(), h);
    for (auto t : {v.packed, v.scale, v.offset})
        write(t.bytes.data(), t.bytes.size());
    if (std::fflush(file.get()))
        throw std::runtime_error("flush mmap fixture");
    auto files = take(Safetensors::open("/proc/self/fd/" + std::to_string(fileno(file.get()))));
    QatLinear mapped{data.n, data.k, files.at("w"), files.at("s"), files.at("o")};
    auto p = mapped.packed.bytes.data() + 8192;
    ensure(*p == data.packed[8192] && present(p), "fixture not mapped");
    auto w = b.load({&mapped, 1}, &files);
    ensure(!present(p), "mmap not evicted");
    const auto &desc = *static_cast<const FracQ4G256Desc *>(w.codec_desc);
    for (auto ptr : {w.stream_ptr, desc.weight_scale_f16, desc.corr_bf16})
        ensure(!(uintptr_t(ptr) % 256), "slab alignment");
    auto bytes = read<uint8_t>(d, w.stream_ptr, data.packed.size());
    auto s = read<uint16_t>(d, desc.weight_scale_f16, data.scale.size());
    auto c = read<uint16_t>(d, desc.corr_bf16, data.scale.size());
    check_pack(data, bytes.data(), s.data(), c.data());
}

void accumulation_contract(const Device &d, QatLinearBackend &b) {
    // q=8 eliminates the signed dot. Every output is exactly the sum of
    // unquantized group sums. Exercise cancellation within and across groups.
    Weights data(16, 1u << 20);
    std::fill(data.packed.begin(), data.packed.end(), 0x88);
    std::fill(data.scale.begin(), data.scale.end(), 0x3c00);
    std::fill(data.offset.begin(), data.offset.end(), 0xc700);
    auto v = data.view();
    auto w = b.load({&v, 1});
    auto reduce = [&](std::span<const float> x, bool across) {
        std::vector<uint16_t> input(x.size());
        for (size_t i = 0; i < x.size(); i++)
            input[i] = to_bf16(across ? x[i / 256] : x[i]);
        auto y = evaluate(d, b, w, input);
        ensure(std::all_of(y.begin(), y.end(), [&](auto f) { return f == y[0]; }),
               "Gate 4 inconsistent lanes");
        return y[0];
    };
    for (bool across : {false, true})
        gate4_accumulation([&](auto x) { return reduce(x, across); });
    Weights prefill(16, 16384);
    std::fill(prefill.packed.begin(), prefill.packed.end(), 0x88);
    std::fill(prefill.scale.begin(), prefill.scale.end(), 0x3c00);
    std::fill(prefill.offset.begin(), prefill.offset.end(), 0xc700);
    auto pv = prefill.view();
    auto pw = b.load({&pv, 1});
    // The first 64 rows cover 2^20 terms. Repeat the pattern in a 65th
    // row to exercise the next M tile and check every lane independently.
    for (uint32_t m : {64, 65}) {
        gate4_accumulation([&](auto terms) {
            std::vector<uint16_t> input(m * prefill.k);
            for (size_t i = 0; i < input.size(); ++i)
                input[i] = to_bf16(terms[i / 256]);
            auto out = evaluate(d, b, pw, input);
            double sum = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                ensure(out[i] == prefill.k / 4, "Gate 4 prefill cancellation");
                if (i % prefill.n == 0 && i / prefill.n < 64)
                    sum += out[i];
            }
            return sum;
        });
    }
    expect_planted_control_fails("bf16 accumulator", [] {
        gate4_accumulation([](auto x) {
            float y = 0;
            for (float term : x)
                y = from_bf16(to_bf16(y + term));
            return y;
        });
    });
}

void hardware_contract() {
    for (auto bin : {xpu::repack_qat, xpu::qat_gemv, xpu::qat_stream, xpu::qat_gemm}) {
        gate5_hardware(bin);
        ensure(bin.slm_bytes <= 65536, "Gate 5 SLM");
        ensure(bin.grf_mode == (bin.data == xpu::repack_qat.data ? 128u : 256u), "unexpected GRF");
        std::cout << "GRF " << bin.grf_mode << " spill " << bin.spill_bytes << " SLM " << bin.slm_bytes
                  << " SHA256 " << bin.sha256_hex << '\n';
        expect_planted_control_fails("register spill", [&] {
            bin.spill_bytes = 64;
            gate5_hardware(bin);
        });
    }
}
void sweep(const Device &d, QatLinearBackend &b) {
    Sensors sensors(d.gpu.properties.deviceId);
    constexpr uint32_t k = 6656;
    auto input = d.buffer(32 * k * 2), scratch = d.buffer(b.scratch_bytes(32, k));
    std::vector<uint16_t> x(32 * k);
    std::mt19937 gen(341);
    for (auto &v : x)
        v = ref_cpu::to_bf16((int(gen() % 501) - 250) / 64.);
    d.copy(input.data(), x.data(), input.size());
    for (uint32_t n : {19968, 8704}) {
        Weights data(n, k);
        auto view = data.view();
        auto w = b.load({&view, 1});
        auto &desc = *static_cast<const FracQ4G256Desc *>(w.codec_desc);
        auto y = d.buffer(n * 32 * 4);
        std::vector<float> baseline;
        for (Variant v : {Variant{"default", xpu::qat_gemv}, Variant{"st.uc", xpu::qat_stream}}) {
            auto mod = d.module(v.binary);
            std::vector<float> previous;
            for (uint32_t m : {1, 8, 15, 16, 23, 24, 25, 32}) {
                auto a = prepare(d, b, input, scratch, m, k);
                auto name = "qat_linear_s8s4_" + std::to_string((m + 7) / 8);
                Kernel kernel(d, mod.get(), name.c_str(), n, a.data, w.stream_ptr, a.tok_scale,
                              a.group_rowsum_bf16, desc.weight_scale_f16, desc.corr_bf16, y.data(), m, n,
                              k / 256);
                constexpr auto width = QatLinearBackend::linear_group_size;
                check(d.api.zeKernelSetGroupSize(kernel.handle.get(), width, 1, 1), "QAT group size");
                kernel.groups.groupCountX = (n + width - 1) / width;
                std::ostringstream out;
                Report report{d, sensors, out, 15};
                double bytes = double(n) * k / 256 * 132;
                out << "{\"policy\":\"" << v.name << "\",\"N\":" << n << ",\"K\":" << k << ",\"M\":" << m;
                double ms = report.time(kernel, bytes, 2. * n * k * m);
                auto current = read<float>(d, y.data(), m * n);
                ensure(std::all_of(current.begin(), current.end(), [](auto f) { return std::isfinite(f); }),
                       "nonfinite timed output");
                ensure(std::equal(previous.begin(), previous.end(), current.begin()), "timed row changed");
                previous = std::move(current);
                if (m == 32) {
                    if (baseline.empty())
                        baseline = previous;
                    else
                        ensure(!std::memcmp(baseline.data(), previous.data(), y.size()),
                               "cache policy changed bits");
                }
                out << ",\"pct605\":" << 100 * bytes / 1e6 / ms / 605 << "}";
                std::cout << out.str() << std::endl;
            }
        }
    }
}
} // namespace
int main() try {
    Device d;
    auto free = d.ctx->sysman_vram();
    if (!free || free->free < (24ull << 30))
        throw std::runtime_error("B70 VRAM unavailable or contended");
    QatLinearBackend b(d.ctx);
    hardware_contract();
    repack_contract(d);
    edge_contract(d, b);
    wide_contract(d, b);
    mapped_contract(d, b);
    accumulation_contract(d, b);
    stack_contract(d, b, {4096, 256, 256, 4096});
    stack_contract(d, b, {19968, 19968});
    sweep(d, b);
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
