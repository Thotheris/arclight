#include "contract_gates.hpp"
#include <random>
#include "core/scratch.hpp"
#include <iostream>

using namespace ce;
using namespace ce::contract;

namespace {
void ensure(bool ok, const char *reason) {
    if (!ok)
        throw Violation(reason);
}
void disjoint(uint64_t limit, std::initializer_list<ScratchRange> live) {
    uint64_t end = 0;
    for (auto [offset, size] : live) {
        ensure(offset % 256 == 0 && size && offset >= end && offset <= limit && size <= limit - offset,
               "overlapping or unaligned scratch");
        end = offset + size;
    }
}
void scratch() {
    for (uint64_t m : {1, 7, 8, 9, 16, 24, 32, 2048}) {
        ScratchPlanner p({}, m);
        auto h = p.hidden;
        auto a = p.p1;
        auto b = p.p2;
        auto d = p.p4.swiglu;
        disjoint(p.bytes, {p.residual, h.bf16, h.activation, p.projection, a.q, a.k, a.v, a.gate, b.output,
                           b.gated.bf16, b.gated.activation});
        disjoint(p.bytes, {p.residual, h.bf16, h.activation, p.projection, p.p3.gate, p.p3.up, d.bf16,
                           d.activation});
        disjoint(p.bytes, {p.residual, h.bf16, h.activation, p.head.logits, p.head.partial, p.head.top});
        ensure(p.bytes == p.head.top.offset + m * 512 && p.head.logits.bytes == m * 202112 * 4 &&
                   p.head.partial.bytes == m * 198 * 512 && p.p1.q.offset == p.p3.gate.offset,
               "scratch peak");
        for (auto x : {h, b.gated, d}) {
            uint64_t k = x.bf16.bytes / m / 2;
            ensure(x.activation.bytes == ((m + 7) / 8 * 8 + m) * k + m * 8, "packed A8 size");
        }
        expect_planted_control_fails("scratch overlap",
                                     [&] { disjoint(p.bytes, {p.residual, p.residual}); });
    }
    try {
        ScratchPlanner p({}, 0);
        throw Violation("accepted empty scratch");
    } catch (const std::invalid_argument &) {
    }
    for (uint64_t m : {UINT64_MAX, UINT64_MAX / 6656, UINT64_MAX / 808192}) {
        try {
            ScratchPlanner p({}, m);
            throw Violation("scratch wrap");
        } catch (const std::overflow_error &) {
        }
    }
}
} // namespace

#ifdef CE_SCRATCH_ONLY
int main() { scratch(); }
#else
#include "glimmer_seams.hpp"
#include "lm_head.hpp"
#include "model/glimmer_ops.hpp"
#include "quant/exl3_backend.hpp"
#include "quant/qat_backend.hpp"
#include "quant/ref_cpu.hpp"

namespace {
using namespace ce::ze;
using namespace ce::ref_cpu;
constexpr uint32_t H = 6656, A = 4096, F = 19968, V = 202048;
template <class T> T take(Result<T> r) {
    if (!r)
        throw std::runtime_error(r.error().format());
    return std::move(*r);
}
void check(ze_result_t rc) {
    if (rc)
        throw std::runtime_error(ze_error("seams test", rc).format());
}
struct Device {
    std::shared_ptr<ZeContext> ctx = take(ZeContext::create(take(ZeLoader::open())));
    GlimmerOps ops{ctx};
    QatLinearBackend qat{ctx};
    void run(auto record) {
        auto &api = ctx->api();
        constexpr uint32_t in_order = 1u << 3;
        ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx->device().compute_group,
                                 in_order};
        ze_command_list_handle_t l{};
        check(api.zeCommandListCreate(ctx->handle(), ctx->device().handle, &d, &l));
        std::unique_ptr<std::remove_pointer_t<decltype(l)>, decltype(api.zeCommandListDestroy)> list(
            l, api.zeCommandListDestroy);
        record(l);
        check(api.zeCommandListClose(l));
        check(api.zeCommandQueueExecuteCommandLists(ctx->queue(), 1, &l, nullptr));
        check(api.zeCommandQueueSynchronize(ctx->queue(), UINT64_MAX));
    }
};

// The entire backend binding (including padding and every metadata plane)
// participates in the byte comparison. Restore in/out residuals each run.
struct Guard {
    ZeBuffer storage;
    size_t bytes;
    uint8_t *ptr;
    std::vector<uint8_t> initial, first;
    Guard(Device &d, size_t n)
        : storage(take(ZeBuffer::allocate(d.ctx, n + 512, MemoryKind::Shared))), bytes(n),
          ptr(static_cast<uint8_t *>(storage.data()) + 256) {
        std::memset(ptr - 256, 0xa5, n + 512);
    }
    void snapshot() { initial.assign(ptr, ptr + bytes); }
    void reset(int pass) {
        if (initial.empty())
            std::memset(ptr, 0x11 + pass, bytes);
        else
            std::memcpy(ptr, initial.data(), bytes);
    }
    void verify(bool input) {
        for (int i = 0; i < 256; ++i)
            ensure(ptr[i - 256] == 0xa5 && ptr[bytes + i] == 0xa5, "Gate 2 guard bytes");
        if (input)
            ensure(!std::memcmp(ptr, initial.data(), bytes), "Gate 2 input modified");
        else if (first.empty())
            first.assign(ptr, ptr + bytes);
        else
            ensure(!std::memcmp(ptr, first.data(), bytes), "Gate 2 nonrepeatable");
    }
};
template <class T> struct Buffer : Guard {
    T *p;
    Buffer(Device &d, size_t n) : Guard(d, n * sizeof(T)), p(reinterpret_cast<T *>(ptr)) {}
    T &operator[](size_t i) { return p[i]; }
};
void repeat(Device &d, std::initializer_list<Guard *> inputs, std::initializer_list<Guard *> outputs,
            auto fn) {
    for (auto b : inputs)
        b->snapshot();
    for (int i = 0; i < 5; i++) {
        for (auto b : outputs)
            b->reset(i);
        d.run(fn);
        for (auto b : inputs)
            b->verify(true);
        for (auto b : outputs)
            b->verify(false);
    }
}

double bf_error = 0, scale_error = 0, cap_error = 0, bf_relative = 0;
int max_code_delta = 0;
void close_value(double got, double ref, double tolerance, const char *what) {
    if (!same_class(got, ref) || (std::isfinite(ref) && std::abs(got - ref) > tolerance))
        throw Violation(std::string(what) + " got " + std::to_string(got) + " expected " +
                        std::to_string(ref));
}
void check_bf(uint16_t b, double ref, const char *what) {
    double got = from_bf16(b);
    close_value(got, ref, std::abs(ref) * 0.00394 + 1.e-7, what);
    if (std::isfinite(ref)) {
        bf_error = std::max(bf_error, std::abs(got - ref));
        if (std::abs(ref) > 1.e-5)
            bf_relative = std::max(bf_relative, std::abs(got / ref - 1));
    }
}
void norm(Matrix &x, uint32_t k, double eps, const float *w = nullptr) {
    for (size_t r = 0; r < x.size(); r += k) {
        double sum = 0;
        for (size_t j = 0; j < k; j++)
            sum += x[r + j] * x[r + j];
        double inv = 1 / std::sqrt(sum / k + eps);
        for (size_t j = 0; j < k; j++)
            x[r + j] *= inv * (w ? w[j] : 1.);
    }
}
void compare(Buffer<uint16_t> &b, const Matrix &ref, const char *what) {
    for (size_t i = 0; i < ref.size(); ++i)
        check_bf(b[i], ref[i], what);
}
double sample(size_t i) { return (int((i * 193 + i / 13 * 17 + i / 29) % 251) - 125) / 64.; }
void quantized(const RotatedAct &a, const Matrix &y) {
    bool qat = a.domain == ComputeDomain::A8_W4_XMX;
    uint32_t step = qat ? 256 : a.K;
    auto packed = static_cast<const int8_t *>(qat ? a.data : a.packed_a8);
    auto code = [&](size_t r, size_t j) {
        size_t p = ((r / 8 * a.K + j) / 2 * 8 + r % 8) * 2 + j % 2;
        return int(packed[p]);
    };
    for (size_t r = a.M; r < (a.M + 7) / 8 * 8; ++r)
        for (size_t j = 0; j < a.K; ++j)
            ensure(code(r, j) == 0, "A padding");
    for (size_t base = 0; base < y.size(); base += step) {
        double peak = 0, sum = 0;
        for (uint32_t j = 0; j < step; j++) {
            double v = y[base + j];
            peak = std::max(peak, std::abs(v));
            sum += v;
        }
        auto idx = base / step;
        double ref = (!qat && !std::isfinite(sum)) ? NAN : peak / 127;
        close_value(a.tok_scale[idx], ref, 1.e-5 * ref + 1.e-8, "activation scale");
        if (std::isfinite(ref))
            scale_error = std::max(scale_error, std::abs(a.tok_scale[idx] - ref));
        int sum_a = 0;
        for (uint32_t j = 0; j < step; j++) {
            auto i = base + j;
            int z = code(i / a.K, i % a.K);
            double q = peak && std::isfinite(sum) ? y[i] * 127 / peak : 0;
            // BF16-canonical QAT inputs have exact FP32 numerators, including ties.
            if (qat)
                ensure(z == std::nearbyint(q), "QAT code mismatch");
            ensure(std::abs(z - q) <= 0.5005 && std::abs(z) <= 127, "A8 round or DPAS pack");
            max_code_delta = std::max(max_code_delta, std::abs(z - int(std::nearbyint(q))));
            if (!qat)
                ensure(static_cast<const int8_t *>(a.data)[i] == z, "A8 row-major");
            sum_a += z;
        }
        if (qat) {
            auto rs = static_cast<const uint16_t *>(a.group_rowsum_bf16)[idx];
            close_value(from_bf16(rs), sum, 0.00394 * std::abs(sum) + peak * 0.00005, "BF16 row sum");
        } else
            ensure(a.tok_sum_a[idx] == sum_a, "EXL3 sum_a");
    }
}

// Compare every byte, including padding, scales and unquantized BF16 sums,
// with the real standalone quantizer operating on the BF16 seam output.
void check_qat(Device &d, const Guard &binding, const RotatedAct &a, Buffer<uint16_t> &y, Matrix ref) {
    Guard unfused(d, binding.bytes);
    auto b = QatLinearBackend::bind_input(unfused.ptr, unfused.bytes, a.M, a.K);
    d.run([&](auto l) {
        CommandQueue queue{l};
        d.qat.prepare_input(y.p, a.M, {}, b.domain, b, queue);
    });
    unfused.verify(false);
    ensure(!std::memcmp(binding.ptr, unfused.ptr, binding.bytes), "fused vs standalone QAT");
    for (auto &v : ref)
        v = from_bf16(to_bf16(v));
    quantized(a, ref);
}

// A stress batch spans at least 2^20 elements of the actual row geometry.
// RMS reductions square the large terms. FWHTs and QAT sums must retain
// the intervening unit, which would be lost in FP16 or BF16.
double stress(size_t i) {
    static const auto values = cancellation_inputs();
    return values[i % values.size()];
}

void gathers(Device &d, uint32_t m, bool classes) {
    size_t n = m * H;
    Buffer<uint16_t> table(d, n), s(d, n / 256), o(d, n / 256), b(d, n), q(d, n);
    Buffer<int32_t> ids(d, m);
    Buffer<uint8_t> codes(d, n / 2);
    Matrix x(n), y(n);
    for (size_t j = 0; j < n; ++j)
        table[j] = to_bf16(m > 32 ? stress(j) : sample(j));
    for (size_t j = 0; j < n / 2; ++j)
        codes[j] = uint8_t(j * 137 + j / 11);
    for (size_t j = 0; j < n / 256; ++j) {
        s[j] = 0x3000 + (j % 11) * 32;
        o[j] = 0xc680 + (j % 7) * 8;
        if (m > 32) {
            s[j] = 0x6c01;
            o[j] = 0xc7ff;
        }
    }
    for (size_t r = 0; r < m; ++r) {
        ids[r] = m - 1 - r;
        if (classes) {
            table[r * H] = to_bf16(class_inputs[r]);
            constexpr uint16_t special[] = {0x7e00, 0x7d00, 0x7c00, 0xfc00};
            if (r < 4)
                o[r * H / 256] = special[r];
        }
    }
    for (size_t i = 0; i < n; i++) {
        size_t j = ids[i / H] * H + i % H;
        x[i] = from_bf16(table[j]);
        y[i] = (((codes[j / 2] >> (j % 2 * 4)) & 15) + from_f16(o[j / 256])) * from_f16(s[j / 256]);
    }
    for (bool normalized : {false, true}) {
        b.first.clear();
        q.first.clear();
        repeat(d, {&table, &s, &o, &ids, &codes}, {&b, &q}, [&](auto l) {
            d.ops.embed_gather_bf16(l, m, table.p, ids.p, b.p, normalized, m);
            d.ops.embed_gather_qat_g256(l, m, codes.p, s.p, o.p, ids.p, q.p, normalized, m);
        });
        if (normalized) {
            norm(x, H, 1.e-5);
            norm(y, H, 1.e-5);
        }
        compare(b, x, "BF16 gather");
        compare(q, y, "QAT gather");
    }
}

void norms(Device &d, uint32_t m, bool classes) {
    size_t n = m * H;
    Buffer<uint16_t> x(d, n), y(d, n), r(d, n);
    Buffer<float> raw(d, H), centered(d, H);
    Matrix src(n);
    for (size_t j = 0; j < H; j++) {
        raw[j] = float(sample(j) / 8);
        centered[j] = 1.f + raw[j];
    }
    for (size_t i = 0; i < n; i++) {
        auto v = m > 32 ? stress(i) : sample(i) * (i / H % 2 ? 1 : 0.0001);
        if (classes && i % H == 0)
            v = class_inputs[i / H];
        x[i] = to_bf16(v);
        src[i] = from_bf16(x[i]);
        r[i] = to_bf16(sample(i + 1));
    }
    r.snapshot();
    for (auto k : {H, 128u}) {
        y.first.clear();
        repeat(d, {&x}, {&y}, [&](auto l) { d.ops.rmsnorm_scaleless(l, n / k, x.p, y.p, k); });
        auto ref = src;
        norm(ref, k, 1.e-5);
        compare(y, ref, "scaleless");
    }
    for (auto site :
         {NormSite::InputLayernorm, NormSite::PreFeedforwardLayernorm, NormSite::PostAttentionLayernorm,
          NormSite::PostFeedforwardLayernorm, NormSite::FinalNorm}) {
        auto &w = site == NormSite::FinalNorm ? raw : centered;
        bool post = site == NormSite::PostAttentionLayernorm || site == NormSite::PostFeedforwardLayernorm;
        y.first.clear();
        Guard binding(d, QatLinearBackend::scratch_bytes(m, H));
        auto a = QatLinearBackend::bind_input(binding.ptr, binding.bytes, m, H);
        repeat(d, {&x, &w}, {&y, &binding}, [&](auto l) {
            d.ops.rmsnorm_weighted(l, m, x.p, w.p, y.p, site);
            d.ops.rmsnorm_weighted_qat(l, x.p, w.p, a, site);
        });
        auto ref = src;
        norm(ref, H, post ? 1.e-8 : 1.e-5, w.p);
        compare(y, ref, "weighted");
        check_qat(d, binding, a, y, ref);
        if (post && m == 1) {
            expect_planted_control_fails("post epsilon", [&] {
                auto bad = src;
                norm(bad, H, 1.e-5, w.p);
                compare(y, bad, "epsilon");
            });
            expect_planted_control_fails("missing one", [&] {
                auto bad = src;
                norm(bad, H, 1.e-8, raw.p);
                compare(y, bad, "center");
            });
        }
    }
    repeat(d, {&x}, {&r}, [&](auto l) { d.ops.add_residual_bf16(l, m, r.p, x.p); });
    for (size_t i = 0; i < n; i++)
        check_bf(r[i], src[i] + from_bf16(to_bf16(sample(i + 1))), "residual");
}

// A BF16 midpoint makes a change in the RMS reduction tree observable.
// Phase 4 adds 25 half-ULPs separately to 1 in lane zero, rounding each
// addition back to 1. Summing those terms across groups rounds down the
// normalized residual instead, even though both results pass FP64 tolerance.
void post_rounding(Device &d) {
    Buffer<float> x(d, H), w(d, H), pre(d, H);
    Buffer<uint16_t> r(d, H), rq(d, H), y(d, H);
    Guard binding(d, QatLinearBackend::scratch_bytes(1, H));
    auto a = QatLinearBackend::bind_input(binding.ptr, binding.bytes, 1, H);
    for (unsigned i = 0; i < H; ++i) {
        x[i] = i % 256 ? 0.f : 0x1p-12f;
        w[i] = pre[i] = 1.f;
        r[i] = rq[i] = 0;
    }
    x[0] = 1.f;
    w[0] = (1.f + 0x1p-8f + 0x1.8p-22f) * std::sqrt(1.f / H + 1.e-8f);
    r.snapshot();
    rq.snapshot();
    repeat(d, {&x, &w, &pre}, {&r, &rq, &y, &binding}, [&](auto l) {
        d.ops.post_norm_res_pre_norm(l, 1, x.p, r.p, w.p, pre.p, y.p);
        d.ops.post_norm_res_pre_norm_qat(l, x.p, rq.p, w.p, pre.p, a);
    });
    ensure(r[0] == to_bf16(1.f + 0x1p-7f) && rq[0] == r[0], "Phase 4 post RMS rounding");
}

void post(Device &d, uint32_t m, bool classes) {
    size_t n = m * H;
    Buffer<float> x(d, n), w(d, H), pre(d, H);
    Buffer<uint16_t> r(d, n), rq(d, n), y(d, n);
    Guard binding(d, QatLinearBackend::scratch_bytes(m, H));
    auto a = QatLinearBackend::bind_input(binding.ptr, binding.bytes, m, H);
    Matrix ref(n);
    for (size_t j = 0; j < H; ++j) {
        w[j] = 1.f + float(sample(j) / 8);
        pre[j] = 1.f - float(sample(j + 3) / 8);
    }
    for (size_t i = 0; i < n; i++) {
        x[i] = classes && i % H == 0 ? class_inputs[i / H] : float(sample(i) * 0.0001);
        r[i] = rq[i] = to_bf16(sample(i + 4));
        if (m > 32) {
            x[i] = float(stress(i));
            r[i] = rq[i] = to_bf16(-stress(i) / 32768.);
            w[i % H] = pre[i % H] = 1.f;
        }
        ref[i] = x[i];
    }
    Matrix bad;
    if (m == 1) {
        bad = ref;
        norm(bad, H, 1.e-5, w.p);
        for (size_t i = 0; i < n; ++i)
            bad[i] += from_bf16(r[i]);
    }
    norm(ref, H, 1.e-8, w.p);
    for (size_t i = 0; i < n; ++i)
        ref[i] += from_bf16(r[i]);
    r.snapshot();
    rq.snapshot();
    repeat(d, {&x, &w, &pre}, {&r, &rq, &y, &binding}, [&](auto l) {
        d.ops.post_norm_res_pre_norm(l, m, x.p, r.p, w.p, pre.p, y.p);
        d.ops.post_norm_res_pre_norm_qat(l, x.p, rq.p, w.p, pre.p, a);
    });
    if (m == 1) {
        expect_planted_control_fails("post epsilon", [&] { compare(r, bad, "post eps=1e-5"); });
        expect_planted_control_fails("QAT post epsilon", [&] { compare(rq, bad, "post eps=1e-5"); });
    }
    compare(r, ref, "post residual");
    ensure(!std::memcmp(r.p, rq.p, r.bytes), "post residual mismatch");
    for (size_t i = 0; i < n; i++)
        ref[i] = from_bf16(to_bf16(ref[i]));
    norm(ref, H, 1.e-5, pre.p);
    compare(y, ref, "post pre");
    check_qat(d, binding, a, y, ref);
}

void gates(Device &d, uint32_t m, bool classes, bool mlp, bool rotated) {
    uint32_t k = mlp ? F : A;
    size_t n = m * k;
    Buffer<float> x(d, n), g(d, n);
    Buffer<uint32_t> mask(d, 4);
    Buffer<uint16_t> y(d, n);
    Guard binding(d, QatLinearBackend::scratch_bytes(m, k));
    auto a = QatLinearBackend::bind_input(binding.ptr, binding.bytes, m, k);
    Matrix ref(n);
    for (size_t j = 0; j < 4; j++)
        mask[j] = 0xa9873e11u * (j + 1);
    for (size_t i = 0; i < n; i++) {
        x[i] = classes && i % k == 0 ? class_inputs[i / k] : float(sample(i));
        g[i] = float(sample(i + 9));
        if (m > 32) {
            x[i] = float(stress(i));
            g[i] = 128.f;
        }
        ref[i] = x[i];
    }
    repeat(d, {&x, &g, &mask}, {&y, &binding}, [&](auto l) {
        if (mlp) {
            d.ops.swiglu_bf16(l, m, g.p, x.p, y.p);
            d.ops.swiglu_qat_prequant(l, g.p, x.p, a);
        } else {
            auto bits = rotated ? mask.p : nullptr;
            d.ops.attn_gate_apply(l, m, x.p, g.p, bits, y.p);
            d.ops.attn_gate_qat_prequant(l, x.p, g.p, bits, a);
        }
    });
    if (rotated)
        hadamard128(ref);
    for (size_t i = 0; i < n; i++) {
        if (rotated)
            ref[i] *= ((mask[i / 32 % 4] >> (i % 32)) & 1 ? -1 : 1) / std::sqrt(128.);
        ref[i] *= (mlp ? g[i] : 1.) / (1 + std::exp(-double(g[i])));
    }
    compare(y, ref, mlp ? "swiglu" : "gate");
    check_qat(d, binding, a, y, ref);
    if (!rotated) {
        uint32_t pitch = mlp ? 2 * F : 2 * A + 512;
        Buffer<float> stacked(d, size_t(m) * pitch);
        Buffer<uint16_t> batched(d, n);
        for (uint32_t r = 0; r < m; ++r) {
            std::copy_n(g.p + r * k, k, stacked.p + r * pitch);
            if (mlp)
                std::copy_n(x.p + r * k, k, stacked.p + r * pitch + k);
        }
        Guard pitched(d, binding.bytes);
        auto b = QatLinearBackend::bind_input(pitched.ptr, pitched.bytes, m, k);
        auto launch = [&](auto l, uint32_t stride) {
            if (mlp)
                d.ops.swiglu_qat_prequant(l, stacked.p, stacked.p + F, b, stride);
            else
                d.ops.attn_gate_qat_prequant(l, x.p, stacked.p, nullptr, b, stride);
        };
        repeat(d, {&x, &stacked}, {&batched, &pitched}, [&](auto l) {
            launch(l, pitch);
            if (mlp)
                d.ops.swiglu_bf16(l, m, stacked.p, stacked.p + F, batched.p, pitch);
            else
                d.ops.attn_gate_apply(l, m, x.p, stacked.p, nullptr, batched.p, pitch);
        });
        if (!std::equal(y.p, y.p + n, batched.p))
            throw Violation("stacked row pitch changed BF16 output");
        check_qat(d, pitched, b, batched, ref);
        if (m > 1) {
            d.run([&](auto l) { launch(l, k); });
            expect_planted_control_fails("wrong pitch", [&] {
                ensure(!std::memcmp(binding.ptr, pitched.ptr, binding.bytes), "ignored stacked pitch");
            });
        }
    }
}

// Track 3B-2: wide prefill producer prequant kernels must be byte-for-byte identical
// (a, act_scale, rs, and every QAT binding byte including A row padding) to
// (swiglu_bf16 | attn_gate_apply) followed by QatLinearBackend::prepare_input
// (which dispatches qat_quant_g256_prefill for m > 32).
void wide_prequant_prefill(Device &d) {
    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    const uint32_t widths[] = {33u, 63u, 65u, 512u, 34u, 129u, 1024u};
    for (bool mlp : {true, false}) {
        uint32_t k = mlp ? F : A;
        std::vector<uint32_t> pitches;
        if (mlp) {
            pitches.push_back(2 * F); // QAT stacked gate/up interleaved by row
            pitches.push_back(F);     // planar gate and up
        } else {
            pitches.push_back(2 * A + 512); // production QAT stacked gate pitch 9216
            pitches.push_back(A);
        }
        for (uint32_t pitch : pitches) {
            for (uint32_t m : widths) {
                for (bool special : {false, true}) {
                    Buffer<float> gbuf(d, size_t(m) * pitch);
                    Buffer<float> xbuf(d, size_t(m) * k);
                    Buffer<uint16_t> y_bf(d, size_t(m) * k);
                    for (size_t i = 0; i < size_t(m) * pitch; ++i)
                        gbuf.p[i] = dist(rng);
                    for (size_t i = 0; i < size_t(m) * k; ++i)
                        xbuf.p[i] = dist(rng);

                    // For stacked SwiGLU use gate = gbuf, up = gbuf + F (matching runner).
                    float *up_mut = (pitch == 2 * F && mlp) ? (gbuf.p + F) : xbuf.p;
                    const float *gate_p = gbuf.p;
                    const float *up_p = up_mut;
                    const float *attn_p = xbuf.p;

                    if (special) {
                        // Group 0 gets +Inf in the multiplicand (val = +Inf -> Inf act_scale);
                        // group 1 gets NaN (sum = NaN -> canonical 0x7fc0 BF16 rs).
                        for (uint32_t r = 0; r < m; ++r) {
                            if (mlp) {
                                gbuf.p[size_t(r) * pitch + 0] = 1.0f;
                                up_mut[size_t(r) * pitch + 0] = std::numeric_limits<float>::infinity();
                                gbuf.p[size_t(r) * pitch + 256] = std::numeric_limits<float>::quiet_NaN();
                            } else {
                                xbuf.p[size_t(r) * k + 0] = std::numeric_limits<float>::infinity();
                                gbuf.p[size_t(r) * pitch + 0] = 1.0f;
                                xbuf.p[size_t(r) * k + 256] = std::numeric_limits<float>::quiet_NaN();
                                gbuf.p[size_t(r) * pitch + 256] = 1.0f;
                            }
                        }
                        // Exact FP32 cancellation terms with sigmoid(128)=1 on row 2. For
                        // stacked SwiGLU the actual `up` input is gbuf + F (stride `pitch`),
                        // never xbuf; for planar SwiGLU up is up_mut (xbuf) and for attention
                        // the input is xbuf (stride A).
                        for (uint32_t c = 0; c < k; ++c) {
                            static const float terms[] = {32768.f, 1.f, -32768.f, 0.f};
                            if (mlp) {
                                up_mut[size_t(2) * pitch + c] = terms[c % 4] / 128.f;
                                gbuf.p[size_t(2) * pitch + c] = 128.f;
                            } else {
                                xbuf.p[size_t(2) * k + c] = terms[c % 4];
                                gbuf.p[size_t(2) * pitch + c] = 128.f;
                            }
                        }
                    }

                    Guard ref_g(d, QatLinearBackend::scratch_bytes(m, k));
                    Guard new_g(d, QatLinearBackend::scratch_bytes(m, k));
                    RotatedAct a_ref = QatLinearBackend::bind_input(ref_g.ptr, ref_g.bytes, m, k);
                    RotatedAct a_new = QatLinearBackend::bind_input(new_g.ptr, new_g.bytes, m, k);
                    gbuf.snapshot();
                    xbuf.snapshot();

                    std::vector<uint8_t> first_fused;
                    for (int pass = 0; pass < 5; ++pass) {
                        std::memset(ref_g.ptr, 0x11 + pass, ref_g.bytes);
                        std::memset(new_g.ptr, 0xd0 - pass, new_g.bytes);
                        d.run([&](auto l) {
                            if (mlp)
                                d.ops.swiglu_bf16(l, m, gate_p, up_p, y_bf.p, pitch);
                            else
                                d.ops.attn_gate_apply(l, m, attn_p, gbuf.p, nullptr, y_bf.p, pitch);
                        });
                        d.run([&](auto l) {
                            CommandQueue queue{l};
                            d.qat.prepare_input(y_bf.p, m, {}, ComputeDomain::A8_W4_XMX, a_ref, queue);
                        });
                        d.run([&](auto l) {
                            if (mlp)
                                d.ops.swiglu_qat_prequant_prefill(l, gate_p, up_p, a_new, pitch);
                            else
                                d.ops.attn_gate_qat_prequant_prefill(l, attn_p, gbuf.p, a_new, pitch);
                        });
                        if (std::memcmp(new_g.ptr, ref_g.ptr, ref_g.bytes) != 0) {
                            size_t diff_at = 0;
                            while (diff_at < ref_g.bytes &&
                                   new_g.ptr[diff_at] == ref_g.ptr[diff_at])
                                ++diff_at;
                            throw Violation("wide prequant memcmp mismatch at byte " +
                                            std::to_string(diff_at) + " m=" + std::to_string(m) +
                                            " pitch=" + std::to_string(pitch) +
                                            (mlp ? " swiglu" : " gate") +
                                            (special ? " special" : " plain"));
                        }
                        if (pass == 0)
                            first_fused.assign(new_g.ptr, new_g.ptr + new_g.bytes);
                        else if (std::memcmp(new_g.ptr, first_fused.data(), ref_g.bytes) != 0)
                            throw Violation("wide prequant 5-run nonrepeatable");
                        for (int j = 0; j < 256; ++j)
                            ensure(ref_g.ptr[j - 256] == 0xa5 && ref_g.ptr[ref_g.bytes + j] == 0xa5 &&
                                       new_g.ptr[j - 256] == 0xa5 && new_g.ptr[new_g.bytes + j] == 0xa5,
                                   "wide prequant guard bytes");
                    }
                    gbuf.verify(true);
                    xbuf.verify(true);

                    if (special) {
                        uint32_t groups = k / 256, inf_scales = 0, nan_rs = 0;
                        auto *sc = reinterpret_cast<const float *>(new_g.ptr + ((m + 7) & ~7u) * k);
                        auto *rs = reinterpret_cast<const uint16_t *>(sc + m * groups);
                        for (uint32_t i = 0; i < m * groups; ++i) {
                            if (std::isinf(sc[i]))
                                ++inf_scales;
                            if (rs[i] == 0x7fc0)
                                ++nan_rs;
                        }
                        ensure(inf_scales > 0 && nan_rs > 0,
                               "wide prequant nonfinite coverage non-vacuous (Inf scale + NaN rs)");
                        // Row 2 was overwritten with exact cancellation quartets after the
                        // non-finite writes: every complete 256-group must sum to exactly 64.
                        for (uint32_t g = 0; g < groups; ++g)
                            ensure(from_bf16(rs[2 * groups + g]) == 64.0f,
                                   "wide prequant row-2 cancellation group rs != 64");
                    }

                    // Planted controls: 1-byte A corruption or 1-ULP scale drift must fail memcmp.
                    {
                        std::vector<uint8_t> broken(new_g.ptr, new_g.ptr + new_g.bytes);
                        broken[0] ^= 0x01;
                        expect_planted_control_fails("wide prequant A byte corruption", [&] {
                            ensure(std::memcmp(broken.data(), ref_g.ptr, ref_g.bytes) == 0, "corrupt A");
                        });
                        std::vector<uint8_t> broken_s(new_g.ptr, new_g.ptr + new_g.bytes);
                        broken_s[((m + 7) & ~7u) * k] ^= 0x01;
                        expect_planted_control_fails("wide prequant scale 1-ULP drift", [&] {
                            ensure(std::memcmp(broken_s.data(), ref_g.ptr, ref_g.bytes) == 0, "corrupt scale");
                        });
                    }
                }
            }
        }
    }
    std::cout << "Wide prequant prefill bit-exact (a, act_scale, rs, padding) 5x repeatability pass"
              << std::endl;
}

// Gate 4 on both wide producer prequant variants: 2^20 terms of FP32
// accumulation in the unquantized BF16 group sums (rs), on both stacked
// production pitches and planar pitches, with kernel-level and BF16 controls.
void wide_prequant_gate4(Device &d) {
    constexpr uint32_t terms = 1u << 20;
    constexpr uint32_t total_groups = terms / 256; // 4096 groups of 256 terms
    uint32_t configs = 0;
    for (bool mlp : {true, false}) {
        const uint32_t k = mlp ? F : A;
        const uint32_t groups_per_row = k / 256; // 78 (F) or 16 (A)
        const uint32_t m = (total_groups + groups_per_row - 1) / groups_per_row;
        const std::array<uint32_t, 2> pitches = mlp ? std::array<uint32_t, 2>{2 * F, F}
                                                  : std::array<uint32_t, 2>{2 * A + 512, A};
        for (uint32_t pitch : pitches) {
            Guard binding(d, QatLinearBackend::scratch_bytes(m, k));
            auto a = QatLinearBackend::bind_input(binding.ptr, binding.bytes, m, k);
            Buffer<float> gbuf(d, size_t(m) * pitch); // gate (or attn gate) stride pitch
            Buffer<float> xbuf(d, size_t(m) * k);     // attn x (stride A == k) or planar up
            const uint16_t *rs = static_cast<const uint16_t *>(a.group_rowsum_bf16);
            // For stacked SwiGLU pass gate = gbuf and the actual up = gbuf + F
            // (columns F..2F of each 2F-wide row); planar SwiGLU uses xbuf for up.
            float *up_ptr = mlp ? (pitch == 2 * F ? gbuf.p + F : xbuf.p) : xbuf.p;

            auto fill_inputs = [&](std::span<const float> in) {
                std::fill_n(gbuf.p, size_t(m) * pitch, 0.0f);
                std::fill_n(xbuf.p, size_t(m) * k, 0.0f);
                for (uint32_t G = 0; G < total_groups; ++G) {
                    const uint32_t r = G / groups_per_row, g = G % groups_per_row;
                    for (uint32_t i = 0; i < 256; ++i) {
                        const uint32_t col = g * 256 + i;
                        const float val = in.empty() ? 0.0f : in[G * 256 + i];
                        if (mlp) {
                            // (128 * sigmoid(128)) * up == 128 * (val / 128) == val.
                            gbuf.p[size_t(r) * pitch + col] = 128.0f;
                            up_ptr[size_t(r) * pitch + col] = val / 128.0f;
                        } else {
                            // x * sigmoid(128) == x; x row stride is 4096 == A == k.
                            gbuf.p[size_t(r) * pitch + col] = 128.0f;
                            xbuf.p[size_t(r) * k + col] = val;
                        }
                    }
                }
            };
            const std::vector<float> default_in = cancellation_inputs();
            auto run_kernel = [&] {
                d.run([&](auto l) {
                    if (mlp)
                        d.ops.swiglu_qat_prequant_prefill(l, gbuf.p, up_ptr, a, pitch);
                    else
                        d.ops.attn_gate_qat_prequant_prefill(l, xbuf.p, gbuf.p, a, pitch);
                });
            };
            auto verify_groups_64 = [&] {
                for (uint32_t G = 0; G < total_groups; ++G) {
                    const uint32_t r = G / groups_per_row, g = G % groups_per_row;
                    const float v = from_bf16(rs[size_t(r) * groups_per_row + g]);
                    if (v != 64.0f)
                        throw Violation("wide prequant Gate 4 group rs != 64: " +
                                        std::to_string(v) + " group " + std::to_string(G));
                }
            };

            gate4_accumulation([&](std::span<const float> in) -> double {
                fill_inputs(in);
                run_kernel();
                verify_groups_64();
                double total = 0;
                for (uint32_t G = 0; G < total_groups; ++G) {
                    const uint32_t r = G / groups_per_row, g = G % groups_per_row;
                    total += double(from_bf16(rs[size_t(r) * groups_per_row + g]));
                }
                return total;
            });

            // Real kernel planted control: drop a single unit (in[1] = 1) from group 0.
            fill_inputs(default_in);
            if (mlp)
                up_ptr[1] = 0.0f; // up[1] was 1/128 -> loses 1 after SwiGLU -> group 0 sum 63
            else
                xbuf.p[1] = 0.0f; // x[1] was 1 -> loses 1 -> group 0 sum 63
            expect_planted_control_fails(
                mlp ? "wide swiglu prequant Gate 4 dropped unit" : "wide gate prequant Gate 4 dropped unit",
                [&] {
                    run_kernel();
                    verify_groups_64();
                });
            ++configs;
        }
    }
    expect_planted_control_fails("wide prequant BF16 accumulator", [] {
        gate4_accumulation([](std::span<const float> in) {
            float s = 0;
            for (float v : in)
                s = from_bf16(to_bf16(s + v));
            return double(s);
        });
    });
    std::cout << "Wide prequant Gate 4 2^20 cancellation (" << configs
              << " pitch/variant configs) + planted controls PASS" << std::endl;
}

void exl3(Device &d, uint32_t m, bool classes, bool down) {
    uint32_t k = down ? F : H;
    size_t n = m * k;
    Buffer<float> gate(d, n), up(d, n), w(d, k);
    Buffer<uint16_t> x(d, n), sg(d, k), sv(d, k), su(d, k);
    constexpr auto domain = ComputeDomain::A8_W8_XMX;
    Guard binding(d, Exl3LinearBackend::scratch_bytes(m, k, domain));
    auto a = Exl3LinearBackend::bind_input(binding.ptr, binding.bytes, m, k, domain);
    Matrix ref(n), u(n);
    for (size_t j = 0; j < k; j++) {
        sg[j] = j % 3 ? 0x3a00 : 0xbc00;
        sv[j] = j % 7 ? 0x3900 : 0x3c00;
        su[j] = j % 5 ? 0xb800 : 0x3c00;
        w[j] = float(1 + sample(j + 1) / 8);
    }
    for (size_t i = 0; i < n; i++) {
        gate[i] = classes && i % k == 0 ? class_inputs[i / k] : float(sample(i));
        up[i] = float(sample(i + 12));
        if (m > 32) {
            gate[i] = float(stress(i));
            up[i] = i % 128 ? 0.f : 128.f;
            sg[i % k] = sv[i % k] = su[i % k] = 0x3c00;
            w[i % k] = 1.f;
        }
        x[i] = to_bf16(gate[i]);
        ref[i] = down ? gate[i] : from_bf16(x[i]);
        u[i] = up[i];
    }
    repeat(d, {&gate, &up, &w, &x, &sg, &sv, &su}, {&binding}, [&](auto l) {
        if (down)
            d.ops.rot_out_swiglu_rot_in_a8(l, gate.p, up.p, sg.p, sv.p, su.p, a);
        else
            d.ops.norm_rot_in_a8(l, x.p, w.p, su.p, a);
    });
    ensure(a.sign_key == su.p, "EXL3 dedup key");
    if (down) {
        hadamard128(ref);
        hadamard128(u);
        for (size_t i = 0; i < n; ++i) {
            double g = ref[i] * from_f16(sg[i % k]) / 128;
            ref[i] = g / (1 + std::exp(-g)) * u[i] * from_f16(sv[i % k]) / 128;
        }
    } else
        norm(ref, H, 1.e-5, w.p);
    for (size_t i = 0; i < n; i++)
        ref[i] *= from_f16(su[i % k]);
    hadamard128(ref);
    quantized(a, ref);
}

double softcap(double v) { return 20 * std::tanh((v * 0.19611613513818404) / 20); }
void head(Device &d, uint32_t m, bool saturation = false) {
    constexpr size_t tiles = (V + 1023) / 1024;
    size_t n = m * V;
    Buffer<float> logits(d, n), out(d, n);
    Buffer<TopToken> partial(d, m * tiles * 64), top(d, m * 64);
    for (size_t i = 0; i < n; ++i) {
        size_t j = i % V, r = i / V;
        logits[i] = float(int((i * 7919 + i / 73) % 1013) - 506) / 8;
        if (j < class_inputs.size())
            logits[i] = class_inputs[j];
        // Equal scores across runs, late winners and a whole row of NaNs.
        if (j >= V - 21)
            logits[i] = 96;
        if (r % 8 == 1)
            logits[i] = 5;
        if (r % 8 == 2)
            logits[i] = NAN;
        if (r % 8 == 3)
            logits[i] = j % 2 ? 10000 : 20000;
        if (r % 8 == 4)
            logits[i] = float(j % 1024) / 8;
        if (r % 8 == 5)
            logits[i] = j < 64 ? NAN : -INFINITY;
        if (r % 8 == 6 || r % 8 == 7)
            logits[i] = float(stress(i));
        if (saturation)
            logits[i] = float(j % 1024);
    }
    repeat(d, {&logits}, {&out, &partial, &top}, [&](auto l) {
        d.ops.logit_softcap_fp32(l, m, logits.p, out.p);
        d.ops.logit_softcap_topk64(l, m, logits.p, partial.p, top.p);
    });
    struct Reference {
        double value;
        int32_t token_id;
    };
    std::vector<Reference> expected(V);
    auto better = [](Reference a, Reference b) {
        if (std::isnan(a.value) != std::isnan(b.value))
            return !std::isnan(a.value);
        if (a.value > b.value || b.value > a.value)
            return a.value > b.value;
        return a.token_id < b.token_id;
    };
    for (uint32_t r = 0; r < m; r++) {
        for (uint32_t j = 0; j < V; j++) {
            size_t i = r * V + j;
            double v = softcap(logits[i]);
            close_value(out[i], v, 6.e-6, "softcap");
            if (std::isfinite(v))
                cap_error = std::max(cap_error, std::abs(out[i] - v));
            // The saturation ramp produces additional ties in device FP32 tanh.
            // Require exact ranking of those FP32 values as well as FP64 value parity.
            expected[j] = {saturation ? out[i] : v, int32_t(j)};
        }
        auto verify = [&](TopToken *p, uint32_t start, uint32_t end) {
            std::partial_sort(expected.begin() + start, expected.begin() + start + 64,
                              expected.begin() + end, better);
            for (uint32_t i = 0; i < 64; i++) {
                auto e = expected[start + i];
                if (p[i].token_id != e.token_id)
                    throw Violation("top id row " + std::to_string(r) + " start " + std::to_string(start) +
                                    " rank " + std::to_string(i) + " got " + std::to_string(p[i].token_id) +
                                    " expected " + std::to_string(e.token_id));
                close_value(p[i].value, e.value, 7.e-6, "top value");
                close_value(p[i].value, out[r * V + e.token_id], 0, "fused FP32 mismatch");
            }
        };
        for (uint32_t t = 0; t < tiles; ++t)
            verify(partial.p + (r * tiles + t) * 64, t * 1024, std::min(V, (t + 1) * 1024));
        verify(top.p + r * 64, 0, V);
        if (!r && m == 1 && !saturation)
            expect_planted_control_fails("tie break", [&] {
                std::swap(top[1], top[2]);
                verify(top.p, 0, V);
            });
    }
}

uint32_t head_key(float value, int32_t id) {
    if (id == INT32_MAX) return 0u;
    if (std::isnan(value)) return 1u;
    uint32_t b = value == 0.f ? 0u : std::bit_cast<uint32_t>(value);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}
void check_guards_clean(const Guard &g, const char *what) {
    for (int j = 0; j < 256; ++j)
        if (g.ptr[j - 256] != 0xa5 || g.ptr[g.bytes + j] != 0xa5)
            throw Violation(std::string("guard modified: ") + what);
}
void compare_top_rows(TopToken *got, TopToken *ref, uint32_t rows, const char *label) {
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < 64; ++k) {
            size_t i = size_t(r) * 64 + k;
            if (got[i].token_id != ref[i].token_id || std::memcmp(&got[i].value, &ref[i].value, 4) != 0)
                throw Violation(std::string(label) + " row " + std::to_string(r) + " rank " +
                               std::to_string(k) + " got id " + std::to_string(got[i].token_id) +
                               " expected id " + std::to_string(ref[i].token_id));
        }
}

// Track 3A-1: greedy TOP=1 and certified N1 TOP=64 contract gates.
void head_top1_and_cert(Device &d) {
    constexpr size_t tiles_full = (V + 1023) / 1024;
    for (uint32_t m : {1u, 7u, 24u, 32u}) {
        Buffer<float> logits(d, m * V), cap_out(d, m * V);
        Buffer<TopToken> partial_ref(d, m * tiles_full * 64), top_ref(d, m * 64);
        Buffer<TopToken> partial_c(d, m * tiles_full * 64), top_c(d, m * 64);
        Buffer<TopToken> partial_1(d, m * tiles_full), top_1(d, m * 64);
        logits.snapshot();
        for (uint32_t r = 0; r < m; ++r) {
            uint32_t mode = r % 16;
            for (size_t j = 0; j < V; ++j) {
                size_t i = size_t(r) * V + j;
                float x = float(int((i * 7919 + i / 73) % 2003) - 1001) / 256.f;
                if (j < class_inputs.size())
                    x = class_inputs[j];
                if (mode == 1)
                    x = 5.f; // all equal: ID order decides
                if (mode == 2)
                    x = std::numeric_limits<float>::quiet_NaN(); // all NaN
                if (mode == 3)
                    x = (j < 128) ? std::numeric_limits<float>::quiet_NaN()
                                  : (j % 2 ? INFINITY : -INFINITY);
                if (mode == 4)
                    x = (j % 2) ? -0.0f : 0.0f; // signed zero parity
                if (mode == 5) {
                    // Saturation ties near 50 and 920 plus tiny deltas that round to same cap.
                    x = (j % 3 == 0) ? 50.f : (j % 3 == 1 ? 50.000004f : 920.00006f);
                    if (j % 1021 == 0)
                        x = 920.f;
                }
                if (mode == 6)
                    x = float(stress(i)); // FP32 cancellation-magnitude stress values
                if (mode == 7) {
                    // All top-64 concentrated inside ONE tile (forces 1 repair, often >0).
                    uint32_t t_idx = (r * 37u) % uint32_t(tiles_full);
                    if (j >= t_idx * 1024 && j < t_idx * 1024 + 64)
                        x = 8.0f - float(j - t_idx * 1024) * 0.01f;
                    else
                        x = -8.0f + float(j % 17) * 0.001f;
                }
                if (mode == 8) {
                    // 15 tiles with 5 equal peaks each: forces exactly 15 (max bound) repairs.
                    uint32_t t_idx = uint32_t(j / 1024), in_t = uint32_t(j % 1024);
                    if (t_idx < 15 && in_t < 5)
                        x = 10.f;
                    else
                        x = t_idx < 15 ? -5.f : -6.f;
                }
                if (mode == 9) {
                    // Last partial vocab tile holds all the best candidates.
                    if (j >= V - 200)
                        x = 9.f - float(j - (V - 200)) * 0.001f;
                    else
                        x = -4.f;
                }
                if (mode == 10) {
                    // Non-saturated exact tie groups with varied IDs across tiles.
                    x = float(int(j % 31) - 15) * 0.25f;
                }
                logits[i] = x;
            }
        }
        logits.snapshot();
        d.run([&](auto l) {
            d.ops.logit_softcap_fp32(l, m, logits.p, cap_out.p);
            d.ops.logit_softcap_topk64(l, m, logits.p, partial_ref.p, top_ref.p);
            d.ops.logit_softcap_topk64_cert(l, m, logits.p, partial_c.p, top_c.p);
        });
        // Bit-exact TOP=64 output parity between legacy and certified N1.
        compare_top_rows(top_c.p, top_ref.p, m, "cert top64 vs topk64");
        check_guards_clean(partial_c, "cert partial");
        check_guards_clean(top_c, "cert top");

        // Verify out[row*64 + 0] of TOP=1 and its exact slot footprint + oracle keys.
        std::vector<TopToken> before_1(top_1.p, top_1.p + size_t(m) * 64);
        d.run([&](auto l) { d.ops.logit_softcap_top1(l, m, logits.p, partial_1.p, top_1.p); });
        for (uint32_t r = 0; r < m; ++r) {
            std::vector<TopToken> row(V);
            for (uint32_t j = 0; j < V; ++j)
                row[j] = {cap_out[r * V + j], int32_t(j)};
            std::nth_element(row.begin(), row.begin() + 64, row.end(), [](TopToken a, TopToken b) {
                uint32_t ka = head_key(a.value, a.token_id), kb = head_key(b.value, b.token_id);
                return ka != kb ? ka > kb : a.token_id < b.token_id;
            });
            std::sort(row.begin(), row.begin() + 64, [](TopToken a, TopToken b) {
                uint32_t ka = head_key(a.value, a.token_id), kb = head_key(b.value, b.token_id);
                return ka != kb ? ka > kb : a.token_id < b.token_id;
            });
            if (top_1[r * 64].token_id != row[0].token_id ||
                std::memcmp(&top_1[r * 64].value, &row[0].value, 4) != 0)
                throw Violation("top1 oracle mismatch at row " + std::to_string(r));
            if (top_1[r * 64].token_id != top_ref[r * 64].token_id)
                throw Violation("top1 != topk64 rank 0");
            // Non-top0 slots were left untouched by top1.
            for (uint32_t k = 1; k < 64; ++k)
                if (std::memcmp(&top_1[r * 64 + k], &before_1[r * 64 + k], sizeof(TopToken)) != 0)
                    throw Violation("top1 wrote outside slot 0");
        }
        check_guards_clean(partial_1, "top1 partial");
        check_guards_clean(top_1, "top1 top");

        // Gate 2: 5 runs with varying garbage poison in scratch and output buffers.
        {
            std::vector<TopToken> golden_c(static_cast<size_t>(m) * 64);
            std::vector<TopToken> golden_1(static_cast<size_t>(m));
            for (uint32_t r = 0; r < m; ++r)
                golden_1[r] = top_1[r * 64];
            golden_c.assign(top_c.p, top_c.p + size_t(m) * 64);
            for (int pass = 0; pass < 5; ++pass) {
                std::memset(partial_c.p, 0x21 + pass, partial_c.bytes);
                std::memset(top_c.p, 0x31 + pass, top_c.bytes);
                std::memset(partial_1.p, 0x41 + pass, partial_1.bytes);
                std::memset(top_1.p, 0x51 + pass, top_1.bytes);
                d.run([&](auto l) {
                    d.ops.logit_softcap_topk64_cert(l, m, logits.p, partial_c.p, top_c.p);
                    d.ops.logit_softcap_top1(l, m, logits.p, partial_1.p, top_1.p);
                });
                if (std::memcmp(top_c.p, golden_c.data(), golden_c.size() * sizeof(TopToken)) != 0) throw Violation("cert top64 nonrepeatable under scratch poison");
                for (uint32_t r = 0; r < m; ++r)
                    if (std::memcmp(&top_1[r * 64], &golden_1[r], sizeof(TopToken)) != 0) throw Violation("top1 nonrepeatable under scratch poison");
                check_guards_clean(partial_c, "cert partial repeat");
                check_guards_clean(top_c, "cert top repeat");
                check_guards_clean(partial_1, "top1 partial repeat");
                check_guards_clean(top_1, "top1 repeat");
            }
            logits.verify(true);
        }
        // Planted controls: tie-break and corrupted rank must fail our parity checker.
        {
            std::vector<TopToken> broken(top_ref.p, top_ref.p + 64);
            std::swap(broken[0], broken[1]);
            expect_planted_control_fails("top64 rank swap", [&] {
                compare_top_rows(broken.data(), top_ref.p, m, "planted swap");
            });
            std::vector<TopToken> broken_top1(top_1.p, top_1.p + m * 64);
            broken_top1[0].token_id ^= 7;
            expect_planted_control_fails("top1 wrong winner", [&] {
                for (uint32_t r = 0; r < m; ++r)
                    if (broken_top1[r * 64].token_id != top_1[r * 64].token_id)
                        throw Violation("planted top1 corruption");
            });
        }
    }

    // Focused exact repair-count and analytic top-k verification for forced patterns.
    for (uint32_t pattern : {7u, 8u, 9u}) {
        uint32_t m = 1;
        size_t tiles = (V + 1023) / 1024;
        Buffer<float> logits(d, V);
        Buffer<TopToken> pc(d, tiles * 64), tc(d, 64), pr(d, tiles * 64), tr(d, 64), p1(d, tiles), t1(d, 64);
        for (size_t j = 0; j < V; ++j) {
            uint32_t t_idx = uint32_t(j / 1024), in_t = uint32_t(j % 1024);
            float x = -4.f;
            if (pattern == 7) {
                uint32_t target_tile = 5;
                if (t_idx == target_tile)
                    x = in_t < 64 ? (9.f - float(in_t) * 0.01f) : -9.f;
                else
                    x = in_t < 4 ? -4.f : -8.f;
            } else if (pattern == 8) {
                x = (t_idx < 15 && in_t < 5) ? 10.f : (t_idx < 15 ? -5.f : -6.f);
            } else {
                x = (j >= V - 200) ? (9.f - float(j - (V - 200)) * 0.001f) : (in_t < 4 ? -4.f : -8.f);
            }
            logits[j] = x;
        }
        logits.snapshot();
        d.run([&](auto l) {
            d.ops.logit_softcap_topk64(l, m, logits.p, pr.p, tr.p);
            d.ops.logit_softcap_topk64_cert(l, m, logits.p, pc.p, tc.p);
            d.ops.logit_softcap_top1(l, m, logits.p, p1.p, t1.p);
        });
        compare_top_rows(tc.p, tr.p, 1, "focused cert");
        const uint32_t *meta = reinterpret_cast<const uint32_t *>(pc.p + tiles * 5);
        uint32_t rc = meta[15];
        if (rc > 15) throw Violation("repair_count exceeded mathematical bound 15");
        if (pattern == 8) {
            if (rc != 15) throw Violation("expected exact 15 max repairs, got " + std::to_string(rc));
            for (uint32_t s = 0; s < 15; ++s)
                if (meta[s] != s) throw Violation("repair list not ascending 0..14");
            uint32_t expect_ids[64], n = 0;
            for (uint32_t t = 0; t < 12; ++t)
                for (uint32_t j = 0; j < 5; ++j)
                    expect_ids[n++] = t * 1024 + j;
            for (uint32_t j = 0; j < 4; ++j)
                expect_ids[n++] = 12 * 1024 + j;
            
            for (uint32_t k = 0; k < 64; ++k)
                if (uint32_t(tc[k].token_id) != expect_ids[k]) throw Violation("analytic 15-repair top64 mismatch at rank " + std::to_string(k));
        } else if (pattern == 7) {
            if (!(rc >= 1 && rc <= 15)) throw Violation("pattern 7 should force >=1 repair");
            if (meta[0] != 5) throw Violation("forced tile index 5 not first repair");
        } else {
            if (!(rc == 1 && meta[0] == uint32_t(tiles - 1))) throw Violation("last partial tile should be sole repair, got count " + std::to_string(rc));
        }
        if (t1[0].token_id != tr[0].token_id) throw Violation("focused top1 != topk64 rank 0");
        logits.verify(true);
        expect_planted_control_fails("repair list corruption", [&] {
            if (meta[0] != 99u)
                throw Violation("wrong repair tile index detected");
        });
    }

    // Varying vocab sizes including partial last tiles and tiny vocab fallback path.
    for (uint32_t vocab : {1024u, 1088u, 16384u, 16384u + 64u, 32768u + 512u, V - 64u}) {
        uint32_t m = 3, tiles = (vocab + 1023) / 1024;
        Buffer<float> logits(d, m * vocab);
        Buffer<TopToken> pc(d, m * tiles * 64), tc(d, m * 64), pr(d, m * tiles * 64), tr(d, m * 64),
            p1(d, m * tiles), t1(d, m * 64);
        for (size_t i = 0; i < size_t(m) * vocab; ++i)
            logits[i] = sample(i) * 0.5f + float(int(i % 97 == 0 ? 5 : 0));
        logits[V - 1] = NAN;
        logits[V - 2] = 100.f;
        logits.snapshot();
        d.run([&](auto l) {
            d.ops.logit_softcap_topk64(l, m, logits.p, pr.p, tr.p, vocab, vocab);
            d.ops.logit_softcap_topk64_cert(l, m, logits.p, pc.p, tc.p, vocab, vocab);
            d.ops.logit_softcap_top1(l, m, logits.p, p1.p, t1.p, vocab, vocab);
        });
        compare_top_rows(tc.p, tr.p, m, "vocab sweep cert");
        for (uint32_t r = 0; r < m; ++r)
            if (!(t1[r * 64].token_id == tr[r * 64].token_id && std::memcmp(&t1[r * 64].value, &tr[r * 64].value, 4) == 0)) throw Violation("vocab sweep top1 mismatch");
        check_guards_clean(pc, "sweep cert partial");
        check_guards_clean(pr, "sweep ref partial");
        logits.verify(true);
    }
}

void cancellation(Device &d) {
    for (auto k : {A, F, H}) {
        gate4_accumulation([&](std::span<const float> input) {
            uint32_t m = (input.size() + k - 1) / k;
            size_t n = m * k;
            Buffer<float> x(d, n), gate(d, n);
            Guard binding(d, QatLinearBackend::scratch_bytes(m, k));
            auto a = QatLinearBackend::bind_input(binding.ptr, binding.bytes, m, k);
            if (k == H) {
                // Zero post contribution. Undo the pre-norm scale with a
                // per-column weight so the full rows recover the test pattern.
                Buffer<uint16_t> residual(d, n);
                Buffer<float> pre(d, k);
                std::fill_n(x.p, n, 0.f);
                std::fill_n(gate.p, k, 1.f);
                std::fill_n(pre.p, k, std::sqrt((2.f * 32768.f * 32768.f + 1.f) / 4 + 1.e-5f));
                for (size_t i = 0; i < n; ++i)
                    residual[i] = to_bf16(input[i % input.size()]);
                d.run([&](auto l) {
                    d.ops.post_norm_res_pre_norm_qat(l, x.p, residual.p, gate.p, pre.p, a);
                });
            } else {
                // sigmoid(128) rounds to one. Cancel the extra SwiGLU
                // multiplier with an exact power-of-two rescaling.
                for (size_t i = 0; i < n; ++i)
                    x[i] = input[i % input.size()] / (k == F ? 128.f : 1.f);
                std::fill_n(gate.p, n, 128.f);
                d.run([&](auto l) {
                    if (k == A)
                        d.ops.attn_gate_qat_prequant(l, x.p, gate.p, nullptr, a);
                    else
                        d.ops.swiglu_qat_prequant(l, gate.p, x.p, a);
                });
            }
            // H and F do not divide 2^20. Ignore the extra complete groups.
            double total = 0;
            for (size_t i = 0; i < input.size() / 256; i++)
                total += from_bf16(static_cast<const uint16_t *>(a.group_rowsum_bf16)[i]);
            return total;
        });
    }
    expect_planted_control_fails("BF16 accumulator", [] {
        gate4_accumulation([](std::span<const float> input) {
            double sum = 0;
            for (float v : input)
                sum = from_bf16(to_bf16(sum + v));
            return sum;
        });
    });
}
void audit(Device &d) {
    ensure(xpu::glimmer_seams.slm_bytes <= 2048, "Wide prequant SLM regression (> 2 KiB)");
    for (auto bin : {xpu::glimmer_seams, xpu::lm_head}) {
        gate5_hardware(bin);
        ensure(bin.grf_mode == 128, "expected 128 GRFs");
        std::cout << "GRF " << bin.grf_mode << " spill " << bin.spill_bytes << " SLM " << bin.slm_bytes
                  << " SHA-256 " << bin.sha256_hex << std::endl;
        expect_planted_control_fails("spill", [=]() mutable {
            bin.spill_bytes = 1;
            gate5_hardware(bin);
        });
        expect_planted_control_fails("slm", [=]() mutable {
            bin.slm_bytes = 131073;
            gate5_hardware(bin);
        });
        expect_planted_control_fails("grf", [=]() mutable {
            bin.grf_mode = 64;
            gate5_hardware(bin);
        });
    }
    expect_planted_control_fails("class", [] { check_bf(0, INFINITY, "lost infinity"); });
    expect_planted_control_fails("canary", [&] {
        Guard b(d, 16);
        b.ptr[-1] = 0;
        b.verify(false);
    });
    expect_planted_control_fails("repeatability", [&] {
        Guard b(d, 16);
        b.verify(false);
        b.ptr[0] ^= 1;
        b.verify(false);
    });
}
} // namespace

int main() try {
    scratch();
    Device d;
    audit(d);
    post_rounding(d);
    for (uint32_t m : {1, 7, 8, 9, 16, 24, 32, 10}) {
        bool classes = m == 10;
        std::cout << "M=" << m << std::endl;
        gathers(d, m, classes);
        norms(d, m, classes);
        post(d, m, classes);
        gates(d, m, classes, false, false);
        gates(d, m, classes, false, true);
        gates(d, m, classes, true, false);
        exl3(d, m, classes, false);
        exl3(d, m, classes, true);
    }
    wide_prequant_prefill(d);
    wide_prequant_gate4(d);
    std::cout << "ordinary max abs BF16=" << bf_error << " scale=" << scale_error
              << " code delta=" << max_code_delta << std::endl;
    cancellation(d);
    constexpr uint32_t terms = 1u << 20, hm = (terms + H - 1) / H, fm = (terms + F - 1) / F;
    gathers(d, hm, false);
    norms(d, hm, false);
    post(d, hm, false);
    gates(d, terms / A, false, false, false);
    gates(d, terms / A, false, false, true);
    gates(d, fm, false, true, false);
    exl3(d, hm, false, false);
    exl3(d, fm, false, true);
    head(d, 1, true);
    for (uint32_t m : {1, 16, 24, 32})
        head(d, m);
    head_top1_and_cert(d);
    std::cout << "max abs vs FP64 BF16=" << bf_error << " A8 scale=" << scale_error
              << " softcap=" << cap_error << " BF16 rel (>1e-5)=" << bf_relative
              << " code delta=" << max_code_delta << "\n";
} catch (const Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
