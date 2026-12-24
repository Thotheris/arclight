#include "contract/contract_gates.hpp"
#include "quant/exl3_backend.hpp"
#include "quant/ref_cpu.hpp"
#include "exl3_gemv.hpp"
#include "exl3_fixed.hpp"
#include "int8_gemm.hpp"
#include "fwht_a8.hpp"
#include "repack_exl3.hpp"
#include <future>
#include <iostream>
#include <numeric>
#include <random>

namespace {
using namespace ce;
using namespace ce::ze;
using namespace ce::contract;
using namespace ce::ref_cpu;
using Backend = Exl3LinearBackend;
using Clock = std::chrono::steady_clock;
constexpr auto a8 = ComputeDomain::A8_W8_XMX, a16 = ComputeDomain::A16_W16_XMX;
constexpr auto mul = Exl3Codebook::Mul1;

template <class T> T take(Result<T> r) {
    if (!r)
        throw r.error();
    return std::move(*r);
}
void check(ze_result_t rc) {
    if (rc)
        throw ze_error("EXL3 test", rc);
}
void demand(bool ok, const std::string &msg) {
    if (!ok)
        throw Violation(msg);
}
struct List {
    const ZeContext &ctx;
    CommandQueue q{};
    explicit List(const ZeContext &c) : ctx(c) {
        ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, c.device().compute_group,
                                 1u << 3};
        check(c.api().zeCommandListCreate(c.handle(), c.device().handle, &d, &q.list));
    }
    List(const List &) = delete;
    ~List() { ctx.api().zeCommandListDestroy(q.list); }
    void copy(void *dst, const void *src, size_t len) {
        check(ctx.api().zeCommandListAppendMemoryCopy(q.list, dst, src, len, nullptr, 0, nullptr));
    }
    void close() { check(ctx.api().zeCommandListClose(q.list)); }
    void run() {
        check(ctx.api().zeCommandQueueExecuteCommandLists(ctx.queue(), 1, &q.list, nullptr));
        check(ctx.api().zeCommandQueueSynchronize(ctx.queue(), UINT64_MAX));
    }
};
struct Fixture {
    std::shared_ptr<ZeContext> ctx;
    Backend backend;
    ZeBuffer buffer(size_t bytes, MemoryKind kind = MemoryKind::Shared) {
        return take(ZeBuffer::allocate(ctx, bytes, kind));
    }
    void copy(void *dst, const void *src, size_t len) {
        List l(*ctx);
        l.copy(dst, src, len);
        l.close();
        l.run();
    }
};

template <class T> struct Guard {
    ZeBuffer buf;
    size_t size;
    T *data;
    Guard(Fixture &f, size_t count)
        : buf(f.buffer(count * sizeof(T) + 128)), size(count),
          data(reinterpret_cast<T *>(static_cast<uint8_t *>(buf.data()) + 64)) {
        reset(0);
    }
    void reset(int i) {
        std::memset(buf.data(), 0xa5, buf.size());
        std::memset(data, 0x10 + i, size * sizeof(T));
    }
    void verify() const {
        auto p = static_cast<const uint8_t *>(buf.data());
        for (size_t i = 0; i < 64; ++i)
            demand(p[i] == 0xa5 && p[buf.size() - 1 - i] == 0xa5, "Gate 2 guard overwritten");
    }
    auto span() const { return std::span(data, size); }
    void repeat(int i, std::vector<T> &base) const {
        verify();
        if (!i)
            base.assign(data, data + size);
        else
            demand(!std::memcmp(base.data(), data, size * sizeof(T)), "Gate 2 nonrepeatable");
    }
};
TensorView view(const std::vector<uint16_t> &data, std::string type, Shape shape = {}) {
    if (shape.empty())
        shape = {data.size()};
    return {std::move(type),
            std::move(shape),
            {reinterpret_cast<const uint8_t *>(data.data()), data.size() * 2}};
}

struct Sample {
    std::vector<uint16_t> stream, su, sv;
    Exl3Linear t;
    Sample(uint32_t rate, Exl3Codebook cb, uint32_t k = 256, uint32_t n = 256)
        : stream(size_t(k) * n * rate / 32), su(k / 16), sv(n / 16),
          t{n,
            k,
            rate / 2,
            bool(rate % 2),
            cb,
            view(stream, "I16", {k / 16, n / 16, rate * 8}),
            view(su, "I16"),
            view(sv, "I16")} {
        std::mt19937 rng(37 + rate);
        for (auto *v : {&su, &sv, &stream})
            for (auto &word : *v)
                word = rng();
    }
};

struct ErrorStats {
    double maximum = 0, relative = 0;
};
ErrorStats compare(std::span<const float> actual, std::span<const double> ref, double tolerance) {
    demand(actual.size() == ref.size(), "Gate 3 shape");
    double diff = 0, norm = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!same_class(actual[i], ref[i]))
            throw Violation("Gate 1 class at " + std::to_string(i));
        if (!std::isfinite(ref[i]))
            continue;
        double e = actual[i] - ref[i];
        mx = std::max(mx, std::abs(e));
        diff += e * e;
        norm += ref[i] * ref[i];
    }
    double rel = std::sqrt(diff / std::max(1.0, norm));
    demand(rel <= tolerance, "Gate 3 rel=" + std::to_string(rel) + " max=" + std::to_string(mx) +
                                 " first=" + std::to_string(actual.front()) +
                                 " ref=" + std::to_string(ref.front()));
    return {mx, rel};
}

// Verify the physical 16-column tile permutation including the word endianness.
void check_pack(Fixture &f, const Exl3Linear &t, const QuantTensor &w) {
    std::vector<uint8_t> got(t.trellis.bytes.size());
    f.copy(got.data(), w.stream_ptr, got.size());
    size_t step = t.trellis.shape[2] * 2;
    for (size_t k = 0; k < t.k / 16; ++k)
        for (size_t n = 0; n < t.n / 16; ++n)
            demand(!std::memcmp(got.data() + (n * (t.k / 16) + k) * step,
                                t.trellis.bytes.data() + (k * (t.n / 16) + n) * step, step),
                   "Gate 3 strip order");
    for (auto [vec, addr] : {std::pair{&t.su, w.rot.in_signs}, std::pair{&t.sv, w.rot.out_signs}}) {
        size_t count = vec->dtype == "I16" ? vec->bytes.size() * 8 : vec->bytes.size() / 2;
        std::vector<uint16_t> ch(count);
        f.copy(ch.data(), addr, 2 * count);
        for (size_t i = 0; i < count; ++i) {
            uint16_t expected;
            if (vec->dtype == "I16")
                expected = (vec->bytes[i / 8] >> (i % 8)) & 1 ? 0xbc00 : 0x3c00;
            else
                std::memcpy(&expected, vec->bytes.data() + 2 * i, 2);
            demand(ch[i] == expected, "Gate 3 channels");
        }
    }
}
void slice(Fixture &f, const Exl3Linear &t, const QuantTensor &w, uint32_t first) {
    uint32_t count = t.n - first;
    Guard<int8_t> out(f, count * t.k);
    List l(*f.ctx);
    f.backend.reconstruct_i8_slice(w, first, count, out.data, l.q);
    l.close();
    std::vector<int8_t> baseline;
    for (int r = 0; r < 5; ++r) {
        out.reset(r);
        l.run();
        out.repeat(r, baseline);
    }
    for (size_t tn = 0; tn < count / 16; ++tn)
        for (size_t tk = 0; tk < t.k / 16; ++tk) {
            auto tile = exl3_tile(t, tk, tn + first / 16, true);
            for (size_t k = 0; k < 16; ++k)
                for (size_t n = 0; n < 16; ++n) {
                    auto i = ((tn * (t.k / 32) + tk / 2) * 16 + n) * 32 + 16 * (tk % 2) + k;
                    if (out.data[i] * mul1_scale != tile[16 * k + n])
                        throw Violation("Gate 3 slice at " + std::to_string(i) + " got " +
                                        std::to_string(out.data[i]) + " expected " +
                                        std::to_string(tile[16 * k + n] / mul1_scale));
                }
        }
    check_pack(f, t, w);
}

void linear(Fixture &f, const Exl3Linear &t, const QuantTensor &w, uint32_t m, ComputeDomain domain,
            bool nonfinite = false) {
    size_t k = t.k;
    Guard<uint16_t> x(f, m * k);
    Guard<uint8_t> scratch(f, Backend::scratch_bytes(m, k, domain));
    Guard<float> out(f, m * t.n);
    Matrix input(m * k);
    // Exact A8 lattice (scale one). Use multiple signed impulses per block.
    for (size_t r = 0; r < m; ++r) {
        input[r * k + r % 128] = 127;
        if (k > 128) {
            input[r * k + 128 + (7 * r + 1) % 128] = -31;
            input[r * k + 128 + (13 * r + 4) % 128] = 27;
        }
        if (nonfinite)
            input[r * k] = class_inputs[r % class_inputs.size()];
    }
    std::transform(input.begin(), input.end(), x.data, to_bf16);
    std::vector<uint16_t> original(x.data, x.data + x.size);
    std::transform(original.begin(), original.end(), input.begin(), from_bf16);
    auto ref = exl3_matmul(t, input, domain == a8);
    auto a = Backend::bind_input(scratch.data, scratch.size, m, k, domain);
    List l(*f.ctx);
    f.backend.prepare_shared(x.data, w, a, l.q);
    f.backend.prepare_shared(x.data, w, a, l.q);
    f.backend.gemm(a, w, out.data, l.q);
    l.close();
    std::vector<float> y;
    std::vector<uint8_t> rot;
    for (int r = 0; r < 5; ++r) {
        scratch.reset(r);
        out.reset(r);
        l.run();
        x.verify();
        demand(std::equal(original.begin(), original.end(), x.data), "Gate 2 input overwritten");
        scratch.repeat(r, rot);
        out.repeat(r, y);
    }
    if (nonfinite) {
        for (size_t i = 0; i < y.size(); ++i)
            demand(same_class(y[i], ref[i]), "Gate 1 mixed row");
    } else
        compare(y, ref, domain == a8 ? 1e-6 : 3e-6);
}

void rotations(Fixture &f) {
    for (uint32_t r : {128, 256, 512, 1024, 2048, 4096}) {
        uint32_t k = r * 2, m = 3;
        Guard<uint16_t> x(f, k * m);
        Guard<uint32_t> signs(f, k / 32);
        Guard<float> work(f, k * m);
        Guard<uint8_t> scratch(f, Backend::scratch_bytes(m, k, a8));
        Guard<uint16_t> half(f, k * m);
        Guard<int8_t> residual(f, k * m);
        std::mt19937 rng(r);
        for (auto &v : signs.span())
            v = rng();
        Matrix h(k * m);
        for (size_t i = 0; i < h.size(); ++i) {
            int value = i < k ? 0 : int(rng() % 63) - 31;
            x.data[i] = to_bf16(value);
            uint32_t j = i % k;
            h[i] = (signs.data[j / 32] >> (j % 32)) & 1 ? -value : value;
        }
        for (size_t d = 1; d < r; d *= 2)
            for (size_t i = 0; i < h.size(); i += 2 * d)
                for (size_t j = i; j < i + d; ++j) {
                    double a = h[j], b = h[j + d];
                    h[j] = a + b;
                    h[j + d] = a - b;
                }
        auto a = Backend::bind_input(scratch.data, scratch.size, m, k, a8);
        List list(*f.ctx);
        RotationSpec rot{uint16_t(r), 1, signs.data};
        f.backend.rotate_a8(x.data, rot, a, list.q, r == 128 ? residual.data : nullptr,
                            r == 128 ? half.data : nullptr, work.data);
        list.close();
        std::vector<uint8_t> baseline;
        std::vector<float> intermediate;
        std::vector<int8_t> rem;
        std::vector<uint16_t> f16;
        for (int run = 0; run < 5; ++run) {
            scratch.reset(run);
            work.reset(run);
            residual.reset(run);
            half.reset(run);
            list.run();
            scratch.repeat(run, baseline);
            if (r == 128) {
                half.repeat(run, f16);
                residual.repeat(run, rem);
            } else
                work.repeat(run, intermediate);
            x.verify();
            signs.verify();
        }
        for (uint32_t b = 0; b < m; ++b) {
            double peak = 0;
            for (uint32_t j = b * k; j < (b + 1) * k; ++j) {
                if (r > 128)
                    h[j] /= std::sqrt(double(r));
                double v = r == 128 ? from_f16(half.data[j]) : work.data[j];
                demand(std::abs(h[j] - v) <= std::max(1.0, std::abs(h[j])) * (r == 128 ? 0.0005 : 1e-6),
                       "Gate 3 butterfly R=" + std::to_string(r));
                peak = std::max(peak, std::abs(h[j]));
            }
            demand(std::abs(a.tok_scale[b] - peak / 127) <= peak * 1e-8, "Gate 3 token scale");
            int sum = 0;
            for (uint32_t j = b * k; j < (b + 1) * k; ++j) {
                int q = static_cast<const int8_t *>(a.data)[j];
                auto pair = (b / 8 * k + j % k) / 2;
                auto packed = (pair * 8 + b % 8) * 2 + j % 2;
                demand(static_cast<const int8_t *>(a.packed_a8)[packed] == q, "Gate 3 A8 fragment");
                double z = peak ? h[j] * 127 / peak : 0;
                demand(std::abs(z - q) <= 0.50003, "Gate 3 A8 rounding");
                if (r == 128)
                    demand(std::abs(z - q - residual.data[j] / 254.) <= 0.002, "Gate 3 residual");
                sum += q;
            }
            demand(a.tok_sum_a[b] == sum, "Gate 3 token sum");
        }
    }
}

// 0xeaea at 8 bpw decodes to exactly -1.9375. Each output has the
// same dot product, so the DC coefficient after H128/128 equals that dot.
void cancellation(Fixture &f) {
    constexpr uint32_t m = 32, k = 32768, n = 128;
    Sample s(16, mul, k, n);
    std::fill(s.stream.begin(), s.stream.end(), 0xeaea);
    std::fill(s.su.begin(), s.su.end(), 0);
    std::fill(s.sv.begin(), s.sv.end(), 0);
    auto w = f.backend.load(s.t);
    Guard<uint16_t> input(f, m * k), rot(f, m * k);
    Guard<float> y(f, m * n);
    auto a = Backend::bind_input(rot.data, rot.size * 2, m, k, a16);
    gate4_accumulation([&](std::span<const float> terms) {
        std::transform(terms.begin(), terms.end(), input.data, to_bf16);
        List l(*f.ctx);
        f.backend.prepare_input(input.data, m, w.rot, a16, a, l.q);
        l.close();
        l.run();
        double dc = 0;
        for (size_t i = 0; i < rot.size; i += 128)
            dc += from_f16(rot.data[i]);
        return dc;
    });
    gate4_accumulation([&](std::span<const float> terms) {
        for (size_t i = 0; i < terms.size(); ++i)
            rot.data[i] = terms[i] == 32768    ? 0x7800
                          : terms[i] == -32768 ? 0xf800
                          : terms[i] == 1      ? 0x3c00
                                               : 0;
        List l(*f.ctx);
        f.backend.gemv(a, w, y.data, l.q);
        l.close();
        l.run();
        double total = 0;
        for (size_t i = 0; i < y.size; i += n)
            total += y.data[i] / -1.9375;
        return total;
    });
    gate4_accumulation([&](std::span<const float> terms) {
        std::transform(terms.begin(), terms.end(), input.data, to_bf16);
        Guard<float> work(f, m * k);
        Guard<uint8_t> codes(f, Backend::scratch_bytes(m, k, a8));
        auto act = Backend::bind_input(codes.data, codes.size, m, k, a8);
        List l(*f.ctx);
        f.backend.rotate_a8(input.data, RotationSpec{1024}, act, l.q, nullptr, nullptr, work.data);
        l.close();
        l.run();
        work.verify();
        codes.verify();
        double total = 0;
        for (size_t i = 0; i < work.size; i += 1024)
            total += work.data[i] * 32;
        return total;
    });
    rot.verify();
    y.verify();
}
// At 8 bpw the repeated byte 0x3e maps to +1. Arrange a million
// signed terms in four runs per row to force large cancelling partials.
void integer_cancellation(Fixture &f) {
    constexpr uint32_t m = 64, k = 16384, n = 128;
    Sample s(16, mul, k, n);
    std::fill(s.stream.begin(), s.stream.end(), 0x3e3e);
    std::fill(s.sv.begin(), s.sv.end(), 0);
    auto w = f.backend.load(s.t);
    w.unit = 1;
    Guard<uint8_t> storage(f, Backend::scratch_bytes(m, k, a8));
    auto a = Backend::bind_input(storage.data, storage.size, m, k, a8);
    a.sign_key = w.rot.in_signs;
    Guard<float> y(f, m * n);
    gate4_accumulation([&](auto terms) {
        auto *codes = reinterpret_cast<int8_t *>(storage.data + m * k);
        for (uint32_t row = 0; row < m; ++row) {
            const_cast<float *>(a.tok_scale)[row] = 1;
            for (uint32_t j = 0; j < k; ++j) {
                auto v = terms[row * k + 4 * (j % (k / 4)) + j / (k / 4)];
                codes[((row / 8 * k / 2 + j / 2) * 8 + row % 8) * 2 + j % 2] = std::clamp(v, -127.f, 127.f);
            }
        }
        List l(*f.ctx);
        f.backend.gemm(a, w, y.data, l.q);
        l.close();
        l.run();
        storage.verify();
        y.verify();
        double total = 0;
        for (size_t i = 0; i < y.size; i += n)
            total += y.data[i];
        return total;
    });
}

void controls(Fixture &f) {
    expect_planted_control_fails("drop NaN", [] {
        gate1_nonfinite([](float v) { return std::isnan(v) ? 0 : v; }, [](double v) { return v; });
    });
    Guard<float> g(f, 16);
    expect_planted_control_fails("overrun", [&] {
        g.data[g.size] = 1;
        g.verify();
    });
    expect_planted_control_fails("nonrepeatable", [&] {
        std::vector<float> baseline;
        g.reset(0);
        g.repeat(0, baseline);
        g.data[0] = 1;
        g.repeat(1, baseline);
    });
    expect_planted_control_fails(
        "wrong column", [] { compare(std::array<float, 2>{2, 1}, std::array<double, 2>{1, 2}, 1e-6); });
    expect_planted_control_fails("narrow accumulation", [] {
        gate4_accumulation([](std::span<const float> terms) {
            _Float16 total = 0;
            for (auto x : terms)
                total = static_cast<_Float16>(total + x);
            return total;
        });
    });
}

// Load normally targets a private slab. Replay the same pack kernels
// directly on guarded USM so writes just outside a slice are observable.
void pack_guards(Fixture &f) {
    auto &ctx = *f.ctx;
    auto &api = ctx.api();
    auto &bin = xpu::repack_exl3;
    ze_module_desc_t desc{ZE_STRUCTURE_TYPE_MODULE_DESC,
                          nullptr,
                          ZE_MODULE_FORMAT_NATIVE,
                          bin.size,
                          bin.data,
                          nullptr,
                          nullptr};
    ze_module_handle_t mod{};
    check(api.zeModuleCreate(ctx.handle(), ctx.device().handle, &desc, &mod, nullptr));
    std::unique_ptr<std::remove_pointer_t<ze_module_handle_t>, decltype(api.zeModuleDestroy)> module(
        mod, api.zeModuleDestroy);
    auto run = [&](const char *name, const std::vector<uint16_t> &in, size_t count, uint32_t groups,
                   auto... args) {
        Guard<uint16_t> x(f, in.size()), y(f, count);
        std::copy(in.begin(), in.end(), x.data);
        ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t h{};
        check(api.zeKernelCreate(mod, &kd, &h));
        std::unique_ptr<std::remove_pointer_t<ze_kernel_handle_t>, decltype(api.zeKernelDestroy)> kernel(
            h, api.zeKernelDestroy);
        uint32_t i = 0;
        auto bind = [&](auto arg) { check(api.zeKernelSetArgumentValue(h, i++, sizeof(arg), &arg)); };
        bind(x.data);
        bind(y.data);
        (bind(args), ...);
        check(api.zeKernelSetGroupSize(h, 128, 1, 1));
        List l(ctx);
        ze_group_count_t gc{groups, 1, 1};
        check(api.zeCommandListAppendLaunchKernel(l.q.list, h, &gc, nullptr, 0, nullptr));
        l.close();
        std::vector<uint16_t> result;
        for (int r = 0; r < 5; ++r) {
            y.reset(r);
            l.run();
            y.repeat(r, result);
            x.verify();
            demand(std::equal(in.begin(), in.end(), x.data), "Gate 2 repacker modified input");
        }
        return result;
    };
    Sample s(5, mul, 128, 128);
    uint32_t words = s.stream.size() / 2;
    auto tiles = run("repack_exl3", s.stream, s.stream.size(), words / 128, 0u, words, 8u, 8u, 20u);
    for (size_t i = 0; i < 64; ++i)
        demand(!std::memcmp(tiles.data() + 40 * i, s.stream.data() + 40 * (i % 8 * 8 + i / 8), 80),
               "Gate 3 tile");
    auto expanded = run("exl3_channels", s.su, 128, 1, 1u);
    for (uint32_t i = 0; i < 128; ++i)
        demand(expanded[i] == (((s.su[i / 16] >> (i % 16)) & 1) ? 0xbc00 : 0x3c00), "Gate 3 bitfield");
    expanded[0] = 0x7c00;
    expanded[1] = 0xfc00;
    expanded[2] = 0x7e01;
    demand(run("exl3_channels", expanded, 128, 1, 0u) == expanded, "Gate 1 channel bits");
}

void synthetic(Fixture &f) {
    Sample edge(8, mul, 128, 128);
    auto ew = f.backend.load(edge.t);
    for (uint32_t m = 1; m <= 32; ++m) {
        linear(f, edge.t, ew, m, a8);
        linear(f, edge.t, ew, m, a16);
    }
    std::vector<uint16_t> bias(128, 0x3800);
    bias[0] = 0x7c00;
    bias[1] = 0xfc00;
    bias[2] = 0x7e01;
    auto bv = view(bias, "F16");
    auto biased = f.backend.load(edge.t, nullptr, &bv);
    demand(biased.rot.in_signs == ew.rot.in_signs, "identical suh not interned");
    Guard<uint16_t> zeros(f, 128);
    std::fill_n(zeros.data, 128, 0);
    Guard<uint8_t> scratch(f, Backend::scratch_bytes(1, 128, a8));
    Guard<float> output(f, 128);
    auto act = Backend::bind_input(scratch.data, scratch.size, 1, 128, a8);
    List l(*f.ctx);
    f.backend.prepare_shared(zeros.data, ew, act, l.q);
    f.backend.prepare_shared(zeros.data, biased, act, l.q);
    f.backend.gemv(act, biased, output.data, l.q);
    l.close();
    l.run();
    for (size_t i = 0; i < 128; ++i)
        demand(i < 3 ? same_class(output.data[i], from_f16(bias[i])) : output.data[i] == 0.5f,
               "Gate 1/3 output bias");
    output.verify();
    for (auto cb : {mul, Exl3Codebook::Mcg, Exl3Codebook::Legacy3Inst}) {
        for (uint32_t rate : {8, 10, 12, 5, 7, 3, 2, 4, 6, 14, 16}) {
            if (cb != mul && rate % 2)
                continue;
            std::cout << exl3_codebook_name(cb) << " bpw=" << rate / 2.0 << std::endl;
            Sample s(rate, cb);
            auto w = f.backend.load(s.t);
            check_pack(f, s.t, w);
            if (cb == mul)
                slice(f, s.t, w, 16);
            if (cb == mul && (rate == 8 || rate == 10 || rate == 12)) {
                for (auto m : {33, 64, 128, 512})
                    linear(f, s.t, w, m, a8);
                linear(f, s.t, w, 65, a8, true);
                linear(f, s.t, w, 577, a8);
            }
            for (uint32_t m : {1, 7, 8, 9, 16, 23, 24, 25, 32}) {
                linear(f, s.t, w, m, a16);
                if (cb == mul)
                    linear(f, s.t, w, m, a8);
            }
            if (rate == 8) {
                linear(f, s.t, w, class_inputs.size(), a16, true);
                if (cb == mul)
                    linear(f, s.t, w, class_inputs.size(), a8, true);
            }
        }
    }
}

// End-to-end GEMV timing includes the output transform. The caller has
// already prepared shared input. Count only unique packed weight bytes.
void measure(List &list, uint32_t m, size_t bytes) {
    auto start = Clock::now();
    do
        list.run();
    while (Clock::now() - start < std::chrono::milliseconds(120));
    auto sensor = std::async(std::launch::async, [] { return read_gpu_telemetry(); });
    std::vector<double> ms;
    start = Clock::now();
    do {
        auto t = Clock::now();
        list.run();
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t).count());
    } while (ms.size() < 9 || Clock::now() - start < std::chrono::milliseconds(160));
    auto gpu = sensor.get();
    std::sort(ms.begin(), ms.end());
    double med = (ms[ms.size() / 2] + ms[(ms.size() - 1) / 2]) / 2;
    double gb = bytes / med / 1e6;
    std::cout << "M=" << m << " median_ms=" << med << " GB/s=" << gb << " pct605=" << gb * 100 / 605
              << " pooled_GB/s=" << bytes * ms.size() / std::accumulate(ms.begin(), ms.end(), 0.0) / 1e6
              << " MHz=" << gpu.mhz.value() << " W=" << gpu.board_watts.value()
              << " pkg_C=" << gpu.package_c.value() << " vram_C=" << gpu.vram_c.value() << std::endl;
}

// Compare every real output with the CPU oracle at the represented A8
// input. Reuse the largest reference across prefixes, including slice tails.
void prefill_live(Fixture &f, const Exl3Linear &t, const QuantTensor &w) {
    constexpr uint32_t rows = 512;
    Guard<uint16_t> input(f, rows * t.k);
    std::mt19937 rng(279);
    for (auto &v : input.span())
        v = to_bf16((int(rng() % 2049) - 1024) / 1024.);
    std::vector<uint16_t> original(input.data, input.data + input.size);
    Matrix ref;
    std::vector<float> full;
    for (uint32_t m : {512, 128, 64, 33}) {
        Guard<uint8_t> scratch(f, Backend::scratch_bytes(m, t.k, a8));
        Guard<float> output(f, m * t.n);
        auto act = Backend::bind_input(scratch.data, scratch.size, m, t.k, a8);
        List list(*f.ctx);
        f.backend.prepare_shared(input.data, w, act, list.q);
        f.backend.gemm(act, w, output.data, list.q);
        list.close();
        std::vector<uint8_t> rot;
        std::vector<float> actual;
        for (int i = 0; i < 5; ++i) {
            scratch.reset(i);
            output.reset(i);
            list.run();
            input.verify();
            demand(std::equal(original.begin(), original.end(), input.data), "input modified");
            scratch.repeat(i, rot);
            output.repeat(i, actual);
        }
        if (m == rows) {
            auto identity = t;
            std::vector<uint16_t> signs(t.k / 16);
            identity.su = view(signs, "I16");
            Matrix represented(m * t.k);
            for (size_t i = 0; i < represented.size(); ++i)
                represented[i] =
                    double(static_cast<const int8_t *>(act.data)[i]) * act.tok_scale[i / t.k] / 128;
            hadamard128(represented);
            ref = exl3_matmul(identity, represented, true);
            full = actual;
        }
        demand(!std::memcmp(actual.data(), full.data(), actual.size() * 4), "prefill prefix mismatch");
        auto e = compare(actual, std::span(ref).first(actual.size()), 5e-7);
        std::cout << "prefill M=" << m << " represented-input rel_L2=" << e.relative
                  << " max_abs=" << e.maximum << std::endl;
    }
}

void live(Fixture &f, const std::filesystem::path &dir) {
    auto files = take(Safetensors::open(dir));
    auto layers = take(read_exl3(dir, files));
    auto found = std::find_if(layers.begin(), layers.end(), [](const auto &entry) {
        const auto &t = entry.second;
        return entry.first.ends_with(".layers.0.mlp.gate_proj") && t.n == 19968 && t.k == 6656 &&
               t.codebook == mul;
    });
    demand(found != layers.end(), "no Muse mul1 MLP tensor");
    auto &[name, t] = *found;
    std::cout << dir << " " << name << " bpw=" << t.bpw() << std::endl;
    auto w = f.backend.load(t, &files);
    slice(f, t, w, 0);
    std::cout << "INT8 slice exact weights=" << size_t(t.k) * t.n << std::endl;
    constexpr uint32_t rows = 32;
    std::mt19937 rng(279);
    std::vector<uint16_t> host(rows * t.k);
    Matrix input(host.size());
    for (size_t i = 0; i < host.size(); ++i) {
        host[i] = to_bf16((int(rng() % 2049) - 1024) / 1024.0);
        input[i] = from_bf16(host[i]);
    }
    auto x = f.buffer(2 * host.size(), MemoryKind::Device),
         y = f.buffer(rows * t.n * 4, MemoryKind::Device);
    auto scratch = f.buffer(Backend::scratch_bytes(rows, t.k, a8), MemoryKind::Device);
    auto rem = f.buffer(host.size(), MemoryKind::Device);
    f.copy(x.data(), host.data(), 2 * host.size());
    for (auto domain : {a16, a8}) {
        bool quant = domain == a8;
        auto ref = exl3_matmul(t, input, quant);
        std::vector<float> actual(ref.size()), residual(ref.size());
        for (uint32_t m : {32, 1, 8, 16, 24}) {
            auto a = Backend::bind_input(scratch.data(), scratch.size(), m, t.k, domain);
            List prepare(*f.ctx);
            if (quant)
                f.backend.rotate_a8(x.data(), w.rot, a, prepare.q, rem.data());
            else
                f.backend.prepare_input(x.data(), m, w.rot, domain, a, prepare.q);
            prepare.close();
            prepare.run();
            List l(*f.ctx);
            f.backend.gemv(a, w, y.data(), l.q);
            l.close();
            l.run();
            std::vector<float> result(m * t.n);
            f.copy(result.data(), y.data(), 4 * result.size());
            if (m == rows) {
                actual = result;
                auto e = compare(actual, ref, quant ? 0.025 : 0.001);
                std::cout << (quant ? "A8" : "F16") << " RunB max_abs=" << e.maximum
                          << " rel_L2=" << e.relative << std::endl;
                if (quant) {
                    List second(*f.ctx);
                    f.backend.gemv_residual(a, rem.data(), w, y.data(), second.q);
                    second.close();
                    second.run();
                    f.copy(residual.data(), y.data(), 4 * residual.size());
                    auto err = compare(residual, ref, 0.0002);
                    std::cout << "A8+residual RunB max_abs=" << err.maximum << " rel_L2=" << err.relative
                              << std::endl;
                }
                // Isolate decode arithmetic from the precision of the input seam.
                // Undo H128 on the actual rotated activation and set su to +1.
                auto identity = t;
                std::vector<uint16_t> signs(t.k / 16, 0);
                identity.su = view(signs, "I16");
                Matrix represented(host.size());
                if (quant) {
                    std::vector<int8_t> codes(host.size());
                    std::vector<float> scales(m);
                    f.copy(codes.data(), a.data, codes.size());
                    f.copy(scales.data(), a.tok_scale, m * 4);
                    for (size_t i = 0; i < codes.size(); ++i)
                        represented[i] = double(codes[i]) * scales[i / t.k] / 128;
                } else {
                    std::vector<uint16_t> halves(host.size());
                    f.copy(halves.data(), a.data, 2 * halves.size());
                    for (size_t i = 0; i < halves.size(); ++i)
                        represented[i] = from_f16(halves[i]) / 128;
                }
                hadamard128(represented);
                auto exact = exl3_matmul(identity, represented, quant);
                e = compare(actual, exact, quant ? 5e-7 : 5e-6);
                std::cout << "represented-input max_abs=" << e.maximum << " rel_L2=" << e.relative
                          << std::endl;
            } else {
                demand(!std::memcmp(actual.data(), result.data(), result.size() * 4), "row invariance");
            }
            if (quant)
                measure(l, m, t.trellis.bytes.size());
        }
    }
    prefill_live(f, t, w);
    if (auto r = files.evict_mmap(); !r)
        throw r.error();
}

void hardware() {
    for (auto b : {xpu::fwht_a8, xpu::repack_exl3, xpu::exl3_gemv, xpu::exl3_fixed, xpu::int8_gemm}) {
        gate5_hardware(b);
        std::cout << "GRF=" << b.grf_mode << " spill=" << b.spill_bytes << " SLM=" << b.slm_bytes << '\n';
        b.spill_bytes = 1;
        expect_planted_control_fails("spill", [&] { gate5_hardware(b); });
    }
    auto bad = xpu::int8_gemm;
    bad.slm_bytes = 131073;
    expect_planted_control_fails("SLM", [&] { gate5_hardware(bad); });
    demand(xpu::fwht_a8.grf_mode == 128 && xpu::repack_exl3.grf_mode == 128 &&
               xpu::exl3_fixed.grf_mode == 128 && xpu::exl3_fixed.slm_bytes <= 16384 &&
               xpu::int8_gemm.grf_mode == 256 && xpu::int8_gemm.slm_bytes <= 65536 &&
               xpu::exl3_gemv.grf_mode == 256 && xpu::exl3_gemv.slm_bytes == 0 &&
               xpu::repack_exl3.slm_bytes == 0 && xpu::fwht_a8.slm_bytes <= 16384,
           "Gate 5 budgets");
}
} // namespace

// Optional arguments are EXL3 checkpoint directories for full live parity and timing.
int main(int argc, char **argv) try {
    hardware();
    auto ctx = take(ZeContext::create(take(ZeLoader::open())));
    auto v = ctx->sysman_vram();
    if (!v || v->free < (24ull << 30))
        throw std::runtime_error("B70 free VRAM unknown or below 24 GiB");
    std::cout << "free VRAM=" << v->free << std::endl;
    take(probe_real_vram_cap(ctx, 2ull << 30));
    Fixture f{ctx, Backend(ctx)};
    controls(f);
    pack_guards(f);
    rotations(f);
    cancellation(f);
    integer_cancellation(f);
    synthetic(f);
    std::cout << "PASS gates 1-5 and planted controls" << std::endl;
    for (int i = 1; i < argc; ++i)
        live(f, argv[i]);
    return 0;
} catch (const ce::Error &e) {
    std::cerr << "FAIL " << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
