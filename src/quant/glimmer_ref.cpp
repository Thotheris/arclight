#include "quant/glimmer_ref.hpp"
#include <algorithm>
#include <cstring>
#include <numeric>
#include <thread>
namespace ce::ref_cpu {
namespace {
constexpr unsigned H = 6656, Q = 4096, K = 256, D = 128;
double bf(double x) {
    return from_bf16(to_bf16(x));
}
uint16_t read(const TensorView &t, size_t i) {
    uint16_t b;
    std::memcpy(&b, t.bytes.data() + 2 * i, 2);
    return b;
}
double sign(const TensorView &t, size_t i) {
    if (t.dtype == "F16")
        return from_f16(read(t, i));
    return 1 - 2 * ((read(t, i / 16) >> (i % 16)) & 1);
}
// Reproduce the FP32 FWHT and RNE activation boundaries. Dot products of
// integer digits use an exact FP64 accumulator and the on-disk tile oracle.
void fwht32(Matrix &a) {
    for (size_t step = 1; step < 128; step *= 2)
        for (size_t i = 0; i < a.size(); i += 2 * step)
            for (size_t j = i; j < i + step; j++) {
                float x = a[j], y = a[j + step];
                a[j] = x + y;
                a[j + step] = x - y;
            }
}
Matrix project(const Manifest &m, const std::string &key, const Matrix &x) {
    if (m.format == CheckpointFormat::FRAC_Q4_256)
        return qat_matmul(m.qat.at(key), x, QatMode::A8Bf16);
    auto &w = m.exl3.at(key);
    bool a8 = w.codebook == Exl3Codebook::Mul1;
    auto rows = x.size() / w.k;
    Matrix a = x, y(rows * w.n);
    for (size_t j = 0; j < a.size(); j++)
        a[j] *= sign(w.su, j % w.k);
    fwht32(a);
    std::vector<float> scales(rows, 1);
    for (size_t r = 0; r < rows; r++) {
        auto row = std::span(a).subspan(r * w.k, w.k);
        if (a8) {
            float peak = 0;
            for (float v : row)
                peak = std::max(peak, std::abs(v));
            float scale = peak / 127.f;
            scales[r] = scale * float(mul1_scale);
            for (double &v : row)
                v = scale ? std::nearbyint(float(v) / scale) : 0;
        } else
            for (double &v : row)
                v = float(_Float16(v));
    }
    // Partition N, keeping each accumulator's K traversal deterministic.
    auto threads = std::min({16u, std::max(1u, std::thread::hardware_concurrency()), w.n / 16});
    {
        std::vector<std::jthread> jobs;
        for (unsigned t = 0; t < threads; t++)
            jobs.emplace_back([&, t] {
                for (unsigned tk = 0; tk < w.k / 16; tk++)
                    for (unsigned tn = t * (w.n / 16) / threads; tn < (t + 1) * (w.n / 16) / threads; tn++) {
                        auto tile = exl3_tile(w, tk, tn, a8);
                        for (size_t r = 0; r < rows; r++) {
                            auto dst = &y[r * w.n + tn * 16];
                            for (unsigned i = 0; i < 16; i++) {
                                double digit = a[r * w.k + tk * 16 + i];
                                for (unsigned j = 0; j < 16; j++)
                                    dst[j] += digit * tile[i * 16 + j];
                            }
                        }
                    }
            });
    }
    for (size_t j = 0; j < y.size(); j++)
        y[j] = float(y[j] / (a8 ? mul1_scale : 1)) * scales[j / w.n];
    fwht32(y);
    for (size_t j = 0; j < y.size(); j++)
        y[j] = float(y[j] * sign(w.sv, j % w.n) / 128);
    return y;
}
// Reproduce the two SIMD16 reductions used by Glimmer's 256-thread RMSNorm.
float reduce16(float *v) {
    for (unsigned d = 8; d; d /= 2)
        for (unsigned j = 0; j < d; j++)
            v[j] += v[j + d];
    return v[0];
}
void norm(Matrix &x, unsigned width, double eps, const TensorView *weights = nullptr, bool centered = false,
          bool fp32 = false) {
    for (size_t i = 0; i < x.size(); i += width) {
        auto row = std::span(x).subspan(i, width);
        if (fp32) {
            float lanes[256]{}, groups[16]{};
            for (unsigned j = 0; j < width; j++)
                lanes[j % 256] += float(row[j]) * float(row[j]);
            for (unsigned j = 0; j < 16; j++)
                groups[j] = reduce16(lanes + j * 16);
            float inv = 1.f / std::sqrt(reduce16(groups) / width + float(eps));
            for (unsigned j = 0; j < width; j++)
                row[j] = float(row[j]) * inv * (weights ? from_bf16(read(*weights, j)) + centered : 1.f);
            continue;
        }
        double sum = std::inner_product(row.begin(), row.end(), row.begin(), 0.);
        double scale = 1 / std::sqrt(sum / width + eps);
        for (unsigned j = 0; j < width; j++)
            row[j] *= scale * (weights ? from_bf16(read(*weights, j)) + centered : 1.);
    }
}
void rotate(Matrix &a, unsigned pitch) {
    for (size_t i = 0; i < a.size(); i += 128)
        for (unsigned j = 0; j < 64; j++) {
            double theta = (i / pitch) * std::pow(500000., -double(j) / 64), x = a[i + j], y = a[i + j + 64];
            a[i + j] = x * std::cos(theta) - y * std::sin(theta);
            a[i + j + 64] = x * std::sin(theta) + y * std::cos(theta);
        }
}
void signs(Matrix &x) {
    constexpr uint64_t masks[] = {0xa4edd986d2cf1984ull, 0xf68a3b3890a6c375ull};
    for (size_t i = 0; i < x.size(); i++)
        if (masks[i / 64 % 2] >> (i % 64) & 1)
            x[i] = -x[i];
}
void had(Matrix &x) {
    hadamard128(x);
    for (double &v : x)
        v /= std::sqrt(128.);
}
void compress(Matrix &x, KvFormat fmt) {
    if (fmt == KvFormat::BF16) {
        for (double &v : x)
            v = bf(v);
        return;
    }
    unsigned group = fmt == KvFormat::Q4_g64 ? 64 : 32;
    for (size_t i = 0; i < x.size(); i += group) {
        auto row = std::span(x).subspan(i, group);
        auto [l, h] = std::minmax_element(row.begin(), row.end());
        double lo = *l, hi = *h;
        if (fmt == KvFormat::Q8_0) {
            double s = float(_Float16(std::max(std::abs(lo), std::abs(hi)) / 127));
            for (auto &v : row)
                v = s ? std::clamp(std::nearbyint(v / s), -128., 127.) * s : 0;
        } else {
            double s = hi == lo ? 1 : (hi - lo) / 15;
            for (auto &v : row) {
                double q = std::nearbyint((v - lo) / s);
                v = group == 64 ? q * bf(s) + bf(lo) : (q + float(_Float16(lo / s))) * float(_Float16(s));
            }
        }
    }
}
Matrix attention(Matrix q, Matrix k, Matrix v, const Matrix &gate, bool local, KvFormat fmt) {
    norm(q, D, 1.e-5);
    norm(k, D, 1.e-5);
    for (double &e : q)
        e *= 3.87;
    if (local) {
        rotate(q, Q);
        rotate(k, K);
        fmt = KvFormat::BF16;
    }
    if (fmt == KvFormat::Q4_g64)
        for (auto p : {&q, &k, &v}) {
            signs(*p);
            had(*p);
        }
    compress(k, fmt);
    compress(v, fmt);
    Matrix y(q.size());
    for (size_t r = 0; r < q.size() / Q; r++)
        for (unsigned h = 0; h < 32; h++) {
            auto i = r * Q + h * D;
            auto start = local && r >= 2048 ? r - 2047 : 0;
            Matrix score;
            for (size_t t = start; t <= r; t++) {
                auto j = t * K + h / 16 * D;
                score.push_back(std::inner_product(q.begin() + i, q.begin() + i + D, k.begin() + j, 0.) /
                                std::sqrt(128.));
            }
            auto peak = *std::max_element(score.begin(), score.end());
            double sum = 0;
            for (double &s : score)
                sum += (s = std::exp(s - peak));
            for (size_t t = start; t <= r; t++)
                for (unsigned j = 0; j < D; j++)
                    y[i + j] += score[t - start] / sum * v[t * K + h / 16 * D + j];
        }
    if (fmt == KvFormat::Q4_g64) {
        had(y);
        signs(y);
    }
    for (size_t i = 0; i < y.size(); i++)
        y[i] = bf(y[i] / (1 + std::exp(-gate[i])));
    return y;
}
} // namespace
Matrix GlimmerReference::embed(std::span<const uint32_t> ids) const {
    Matrix x;
    auto name = std::string(text_root) + "embed_tokens";
    for (auto id : ids)
        for (unsigned j = 0; j < H; j++)
            x.push_back(m.qat.empty() ? from_bf16(read(m.text.at(name + ".weight"), size_t(id) * H + j))
                                      : qat_weight(m.qat.at(name), id, j));
    norm(x, H, 1.e-5, nullptr, false, fp32_seams);
    for (auto &v : x)
        v = bf(v);
    return x;
}
Matrix GlimmerReference::layer(unsigned i, Matrix residual) const {
    auto root = layer_root(i);
    auto pre = [&](unsigned j) {
        auto x = residual;
        norm(x, H, 1.e-5, &m.text.at(root + norm_names[j] + ".weight"), true, fp32_seams);
        for (auto &v : x)
            v = bf(v);
        return x;
    };
    auto post = [&](unsigned j, Matrix x) {
        norm(x, H, 1.e-8, &m.text.at(root + norm_names[j] + ".weight"), true, fp32_seams);
        for (size_t b = 0; b < x.size(); b++)
            residual[b] = bf(fp32_seams ? float(residual[b] + x[b]) : residual[b] + x[b]);
    };
    auto lin = [&](unsigned j, const Matrix &x) { return project(m, root + linear_names[j], x); };
    auto x = pre(0);
    post(1, lin(4, attention(lin(0, x), lin(1, x), lin(2, x), lin(3, x), i % 4 != 3, format)));
    x = pre(2);
    auto g = lin(5, x), u = lin(6, x);
    for (size_t j = 0; j < g.size(); j++)
        g[j] = fp32_seams ? bf(float(g[j]) * (1.f / (1.f + std::exp(-float(g[j])))) * float(u[j]))
                          : bf(g[j] * u[j] / (1 + std::exp(-g[j])));
    post(3, lin(7, g));
    return residual;
}
Matrix GlimmerReference::logits(std::span<const double> x, uint32_t vocab) const {
    Matrix last(x.end() - H, x.end());
    norm(last, H, 1.e-5, &m.text.at(std::string(text_root) + "norm.weight"));
    for (auto &v : last)
        v = bf(v);
    auto y = project(m, "lm_head", last);
    y.resize(vocab);
    for (auto &v : y)
        v = 20 * std::tanh(v * 0.19611613513818404 / 20);
    return y;
}
} // namespace ce::ref_cpu
