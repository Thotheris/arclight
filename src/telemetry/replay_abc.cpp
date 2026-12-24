#include "telemetry/logit_metrics.hpp"
#include "telemetry/replay_abc.hpp"
#include "quant/glimmer_ref.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <numeric>
namespace ce {
void test_faults(GlimmerRunner &r, std::span<const uint32_t> ids) {
    auto run = [&](Fault f) {
        r.reset();
        r.set_plan(TelemetryPlan::Verification, f);
        r.prefill(ids);
    };
    run(Fault::None);
    auto base = r.captures();
    for (auto [f, layer, op] : {std::tuple{Fault::PostEps, 0u, TapPoint::PostAttnNorm},
                                {Fault::QScale, 1u, TapPoint::QPostScaleRope},
                                {Fault::GlobalRope, 3u, TapPoint::QPostScaleRope},
                                {Fault::Gate, 2u, TapPoint::AttnPostGate}}) {
        run(f);
        auto &t = r.captures();
        if (t.size() != base.size())
            throw std::runtime_error("incomplete replay");
        auto diff = std::mismatch(base.begin(), base.end(), t.begin(), [](auto &a, auto &b) {
                        return a.values == b.values;
                    }).second;
        if (diff == t.end())
            throw std::runtime_error("fault undetected");
        std::cout << "first divergence layer=" << diff->layer << " op=" << tap_point_name(diff->point)
                  << "\n";
        if (diff->layer != layer || diff->point != op)
            throw std::runtime_error("fault mislocalized");
    }
    std::cout << "4/4 localized\n";
}
namespace {
using Values = std::vector<float>;
struct Metrics {
    double max_abs = 0, rel_l2 = 0, cosine = 0;
    size_t different = 0;
    Metrics(const auto &a, const auto &b) {
        if (a.size() != b.size() || a.empty())
            throw std::runtime_error("invalid comparison");
        double aa = 0, bb = 0, ab = 0, dd = 0;
        for (size_t i = 0; i < a.size(); i++) {
            double x = a[i], y = b[i], d = x - y;
            if (!std::isfinite(d))
                throw std::runtime_error("non-finite replay");
            max_abs = std::max(max_abs, std::abs(d));
            different += d != 0;
            aa += x * x;
            bb += y * y;
            ab += x * y;
            dd += d * d;
        }
        rel_l2 = std::sqrt(dd / std::max(aa, 1.e-300));
        cosine = (aa > 0 && bb > 0) ? ab / std::sqrt(aa * bb) : double(!aa && !bb);
    }
    void print() const {
        std::cout << " max_abs=" << max_abs << " rel_l2=" << rel_l2 << " cosine=" << cosine
                  << " unequal=" << different << '\n';
    }
};
void compare(const char *name, const auto &a, const auto &b, unsigned ref) {
    Metrics metrics(a, b);
    auto [kl, nll_a, nll_b, x, y, overlap] = compare_logits(a, b, ref);
    std::cout << name << " vocab=" << a.size() << " KL=" << kl << " ref_token=" << ref
              << " NLL_ref=" << nll_a << " NLL_candidate=" << nll_b << " top1=" << x << "/"
              << y << " top1_overlap=" << (x == y) << " top5_overlap=" << overlap << "/5";
    metrics.print();
}
uint32_t argmax(const auto &x) {
    return std::max_element(x.begin(), x.end()) - x.begin();
}
Values residual(const std::vector<Capture> &taps, unsigned layer) {
    Values result;
    for (auto &t : taps)
        if (t.layer == layer && t.point == TapPoint::MlpResidual)
            result.insert(result.end(), t.values.begin(), t.values.end());
    return result;
}
} // namespace
std::array<uint32_t, 3> replay_abc(std::shared_ptr<ze::ZeContext> ctx, const Manifest &bf,
                                   const Manifest &quant, std::span<const uint32_t> ids, KvFormat fmt) {
    if (bf.format != CheckpointFormat::BF16)
        throw std::invalid_argument("expected BF16 golden");
    auto gpu = [&](const Manifest &m, KvFormat kv) {
        auto start = std::chrono::steady_clock::now();
        GlimmerWeights weights(ctx, m);
        GlimmerRunner runner(weights, kv);
        runner.set_plan(TelemetryPlan::Verification);
        runner.prefill(ids);
        std::cerr << m.format_name() << " seconds="
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << "\n";
        return runner.captures();
    };
    auto a = gpu(bf, KvFormat::BF16);
    auto c = gpu(quant, fmt);
    if (a.size() != c.size())
        throw std::runtime_error("missing taps");
    for (size_t j = 0; j < a.size(); j++) {
        auto &t = a[j];
        auto &u = c[j];
        if (t.layer != u.layer || t.point != u.point || t.position != u.position)
            throw std::runtime_error("tap alignment");
        std::cout << "A/C pos=" << t.position << " layer=" << t.layer << " op=" << tap_point_name(t.point);
        Metrics(t.values, u.values).print();
    }
    auto &la = a.back().values, &lc = c.back().values;
    auto ref = argmax(la);
    compare("A/C", la, lc, ref);
    std::cout << std::flush;
    ref_cpu::GlimmerReference oracle{quant, fmt};
    ref_cpu::GlimmerReference rounded{quant, fmt, true};
    auto x = oracle.embed(ids);
    for (unsigned i = 0; i < 52; i++) {
        if (i == 0 || i == 3) {
            auto input = i ? residual(c, i - 1) : Values{};
            auto local = i ? oracle.layer(i, {input.begin(), input.end()}) : oracle.layer(i, x);
            auto matched =
                rounded.layer(i, i ? ref_cpu::Matrix(input.begin(), input.end()) : rounded.embed(ids));
            std::cout << "B/C fixed_input fp32_seams layer=" << i << " op=MlpResidual";
            Metrics(matched, residual(c, i)).print();
            std::cout << "B/C fixed_input fp64 layer=" << i << " op=MlpResidual";
            Metrics(local, residual(c, i)).print();
            if (!i)
                x = std::move(local);
        }
        if (i)
            x = oracle.layer(i, std::move(x));
        std::cout << "B/C cumulative layer=" << i << " op=MlpResidual";
        Metrics(x, residual(c, i)).print();
        std::cout << std::flush;
    }
    auto lb = oracle.logits(x);
    compare("B/C", lb, lc, ref);
    compare("A/B", la, lb, ref);
    return {ref, argmax(lb), argmax(lc)};
}
} // namespace ce
