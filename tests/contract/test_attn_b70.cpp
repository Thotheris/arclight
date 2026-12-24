#include "contract/contract_gates.hpp"
#include "model/kv_cache.hpp"
#ifndef CE_ATTN_HOST_ONLY
#include "glimmer_attn.hpp"
#endif

#include <bit>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>

namespace {
using namespace ce;
using namespace ce::ze;
using namespace ce::contract;
using Floats = std::vector<float>;
constexpr uint32_t Q = 4096, K = 256, pitch = Q + 2 * K;

void ensure(bool ok, const std::string &message) {
    if (!ok)
        throw Violation(message);
}
#ifndef CE_ATTN_HOST_ONLY
void check(ze_result_t rc) {
    if (rc)
        throw ze_error("attention contract", rc);
}
template <class T> T take(Result<T> r) {
    if (!r)
        throw r.error();
    return std::move(*r);
}
struct Device {
    std::shared_ptr<ZeContext> ctx = take(ZeContext::create(take(ZeLoader::open())));
    const ZeLoader &api = ctx->api();
    auto record(auto fn) const {
        ze_command_list_desc_t d{ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, nullptr, ctx->device().compute_group,
                                 1u << 3};
        ze_command_list_handle_t raw{};
        check(api.zeCommandListCreate(ctx->handle(), ctx->device().handle, &d, &raw));
        std::unique_ptr<std::remove_pointer_t<decltype(raw)>, decltype(api.zeCommandListDestroy)> list(
            raw, api.zeCommandListDestroy);
        fn(raw);
        check(api.zeCommandListClose(raw));
        return list;
    }
    void execute(ze_command_list_handle_t list) const {
        check(api.zeCommandQueueExecuteCommandLists(ctx->queue(), 1, &list, nullptr));
        check(api.zeCommandQueueSynchronize(ctx->queue(), UINT64_MAX));
    }
    void run(auto fn) const { execute(record(fn).get()); }
    void copy(void *dst, const void *src, size_t bytes) const {
        run([&](auto l) {
            check(api.zeCommandListAppendMemoryCopy(l, dst, src, bytes, nullptr, 0, nullptr));
        });
    }
    template <class T> std::vector<T> read(const void *src, size_t n) const {
        std::vector<T> out(n);
        copy(out.data(), src, n * sizeof(T));
        return out;
    }
    ZeBuffer buffer(size_t n) const { return take(ZeBuffer::allocate(ctx, n * sizeof(float))); }
};

struct Batch {
    const Device &d;
    Floats host;
    ZeBuffer input, prepared, output;
    float *x;
    float *q;
    float *y;
    Batch(const Device &d, uint32_t n)
        : d(d), host(n * pitch), input(d.buffer(host.size())), prepared(d.buffer(n * Q + 32)),
          output(d.buffer(n * Q + 32)), x(static_cast<float *>(input.data())),
          q(static_cast<float *>(prepared.data()) + 16), y(static_cast<float *>(output.data()) + 16) {
        std::mt19937 rng(731);
        for (auto &f : host)
            f = (int(rng() % 2049) - 1024) / 1024.f;
        upload();
    }
    void upload() { d.copy(x, host.data(), host.size() * 4); }
    void prepare(ze_command_list_handle_t l, KvCache &cache, uint32_t layer, uint32_t pos, uint32_t n,
                 const WideTreePlan *tree = nullptr, uint32_t offset = 0, bool prefill = false) {
        auto src = x + offset * pitch;
        cache.prepare_qk_and_store(l, layer, pos, n, src, src + Q, src + Q + K, q + offset * Q, tree, pitch,
                                   prefill);
    }
    void block(KvCache &cache, uint32_t layer, uint32_t pos, uint32_t n, const WideTreePlan *tree = nullptr,
               uint32_t offset = 0, bool gate = false, bool prefill = false) {
        d.run([&](auto l) {
            prepare(l, cache, layer, pos, n, tree, offset, prefill);
            cache.attend(l, y + offset * Q, gate ? x + offset * pitch : nullptr, pitch);
        });
    }
    // Build prefix without computing unused attention outputs.
    void prefix(KvCache &cache, uint32_t layer, uint32_t start, uint32_t end) {
        d.run([&](auto l) {
            for (uint32_t t = start; t < end;) {
                auto n = std::min(end - t, layer % 4 == 3 ? 4096u : 32u);
                prepare(l, cache, layer, t, n, nullptr, t);
                t += n;
            }
        });
    }
};

#else
struct Batch {
    Floats host;
};
#endif
double bf16(double x) {
    auto u = std::bit_cast<uint32_t>(float(x));
    return std::bit_cast<float>((u + 0x7fffu + ((u >> 16) & 1)) & 0xffff0000u);
}
using Head = std::array<double, 128>;
Head normalize(const float *x, uint32_t pos, bool rope, double scale) {
    Head a;
    double sum = 0;
    for (unsigned i = 0; i < 128; ++i)
        sum += double(x[i]) * x[i];
    double m = scale / std::sqrt(sum / 128 + 1e-5);
    for (unsigned i = 0; i < 128; ++i)
        a[i] = x[i] * m;
    if (rope)
        for (unsigned i = 0; i < 64; ++i) {
            double angle = pos / std::pow(500000., i / 64.);
            double c = std::cos(angle), s = std::sin(angle), u = a[i], v = a[i + 64];
            a[i] = c * u - s * v;
            a[i + 64] = s * u + c * v;
        }
    return a;
}

// Independent materialized FP64 softmax. DPAS rounds Q and the numerator
// weights at their tile-local maxima. Its denominator remains unrounded.
Floats oracle(const Batch &b, bool sliding, uint32_t pos, uint32_t row = 0,
              const WideTreePlan *tree = nullptr, bool gate = false, double scale = 3.87,
              uint32_t window = 2048, bool force_rope = false, bool dpas = false) {
    auto logical = [&](uint32_t t) { return tree && t >= pos ? pos + tree->depth[t - pos] : t; };
    uint32_t last = pos + row, query_pos = logical(last);
    uint32_t first = sliding ? std::max(query_pos + 1, window) - window : 0;
    std::vector<uint32_t> tokens;
    for (uint32_t t = first; t <= last; ++t)
        if (!tree || t < pos || (tree->anc_mask[row] & (1u << (t - pos))))
            tokens.push_back(t);
    auto src = b.host.data() + last * pitch;
    Floats out(Q);
    std::vector<double> scores(tokens.size());
    for (uint32_t kv = 0; kv < 2; ++kv) {
        std::vector<Head> keys, values;
        keys.reserve(tokens.size());
        values.reserve(tokens.size());
        for (auto t : tokens) {
            auto p = b.host.data() + t * pitch + Q + kv * 128;
            auto key = normalize(p, logical(t), sliding || force_rope, 1.);
            auto &value = values.emplace_back();
            for (unsigned i = 0; i < 128; ++i) {
                key[i] = bf16(key[i]);
                value[i] = bf16(p[K + i]);
            }
            keys.push_back(key);
        }
        for (uint32_t h = kv * 16; h < (kv + 1) * 16; ++h) {
            auto q = normalize(src + h * 128, query_pos, sliding || force_rope, scale);
            if (dpas)
                for (auto &x : q)
                    x = bf16(x);
            for (size_t t = 0; t < tokens.size(); ++t)
                scores[t] = std::inner_product(q.begin(), q.end(), keys[t].begin(), 0.) / std::sqrt(128.);
            double peak = *std::max_element(scores.begin(), scores.end()), den = 0;
            Head acc{};
            double tile_peak = -INFINITY;
            for (size_t t = 0; t < tokens.size(); ++t) {
                double w = std::exp(scores[t] - peak);
                den += w;
                if (dpas) {
                    if (t == 0 || tokens[t] % 16 == 0)
                        for (size_t j = t; j < tokens.size() && tokens[j] / 16 == tokens[t] / 16; ++j)
                            tile_peak = std::max(tile_peak, scores[j]);
                    w = bf16(std::exp(scores[t] - tile_peak)) * std::exp(tile_peak - peak);
                }
                for (unsigned i = 0; i < 128; ++i)
                    acc[i] += w * values[t][i];
            }
            for (unsigned i = 0; i < 128; ++i) {
                auto j = h * 128 + i;
                out[j] = acc[i] / den / (gate ? 1. + std::exp(-double(src[j])) : 1.);
            }
        }
    }
    return out;
}

struct ErrorStats {
    double rel, max;
};
ErrorStats error(std::span<const float> a, std::span<const float> b) {
    ensure(a.size() == b.size(), "size mismatch");
    double diff = 0, norm = 0, peak = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        double e = double(a[i]) - b[i];
        ensure(std::isfinite(e), "unexpected nonfinite");
        diff += e * e;
        norm += double(b[i]) * b[i];
        peak = std::max(peak, std::abs(e));
    }
    return {std::sqrt(diff / std::max(1e-30, norm)), peak};
}
void compare(const Floats &a, const Floats &b, double rel, double peak) {
    auto e = error(a, b);
    ensure(e.rel <= rel && e.max <= peak,
           "error rel=" + std::to_string(e.rel) + " max=" + std::to_string(e.max));
}

#ifdef CE_ATTN_HOST_ONLY
} // namespace
int main() {
    Batch b{Floats(2 * pitch)};
    std::mt19937 rng(731);
    for (auto &v : b.host)
        v = (int(rng() % 2049) - 1024) / 1024.f;
    const auto expected = oracle(b, false, 1);
    compare(expected, oracle(b, false, 1), 0, 0);
    for (auto bad : {oracle(b, true, 1), oracle(b, false, 1, 0, nullptr, false, 1.),
                     oracle(b, false, 1, 0, nullptr, true)})
        expect_planted_control_fails("attention oracle", [&] { compare(bad, expected, 1e-4, 1e-4); });
}
#else
void edges(const Device &d, Batch &b, uint32_t layer, KvFormat format) {
    bool local = layer % 4 != 3;
    KvCache cache(d.ctx, format, 1, 32768);
    uint32_t prev = 0;
    for (uint32_t n : {1, 2047, 2048, 2049, 4097, 32768}) {
        cache.reserve(n);
        if (n > prev + 1)
            b.prefix(cache, layer, prev, n - 1);
        b.block(cache, layer, n - 1, 1, nullptr, n - 1);
        prev = n;
        auto actual = d.read<float>(b.y + (n - 1) * Q, Q);
        auto expected = oracle(b, local, n - 1);
        auto e = error(actual, expected);
        std::cout << (local ? "SWA" : kv_format_spec(format).name) << " T=" << n << " rel=" << e.rel
                  << " max=" << e.max << std::endl;
        if (format == KvFormat::BF16)
            compare(actual, expected, .001, .002);
        else if (format == KvFormat::Q8_0)
            compare(actual, expected, .03, .05);
        else if (format == KvFormat::FP8_E4M3)
            compare(actual, expected, .12, .15);
        else
            compare(actual, expected, .4, .5);
        if (!local && n == 2048 && format == KvFormat::BF16) {
            expect_planted_control_fails("global RoPE", [&] {
                compare(actual, oracle(b, false, n - 1, 0, nullptr, false, 3.87, 2048, true), .005, .012);
            });
            expect_planted_control_fails("missing Q scale", [&] {
                compare(actual, oracle(b, false, n - 1, 0, nullptr, false, 1), .005, .012);
            });
        }
    }
}

void prefill(const Device &d, Batch &b, uint32_t layer, KvFormat format) {
    KvCache cache(d.ctx, format, 8192);
    bool local = layer % 4 != 3;
    uint32_t n = format == KvFormat::BF16 ? 4097 : 128;
    b.block(cache, layer, 0, n, nullptr, 0, true);
    auto all = d.read<float>(b.y, n * Q);
    if (format == KvFormat::BF16) {
        for (unsigned end : {1u, 2047u, 2048u, 2049u, 4097u}) {
            auto ref = oracle(b, local, end - 1, 0, nullptr, true, 3.87, 2048, false, true);
            compare(Floats(all.begin() + (end - 1) * Q, all.begin() + end * Q), ref, .001, .002);
        }
    }
    cache.rollback(0);
    for (uint32_t t = 0; t < n;) {
        auto count = std::min(n - t, n > 128 ? 512u : 63u);
        b.block(cache, layer, t, count, nullptr, t, true, true);
        t += count;
    }
    auto chunk = d.read<float>(b.y, n * Q);
    ensure(!std::memcmp(chunk.data(), all.data(), all.size() * 4), "DPAS chunk parity");
    cache.rollback(0);
    // Batch submissions to avoid a host synchronization for every single token.
    for (uint32_t t = 0; t < n; t += 128)
        d.run([&](auto l) {
            for (uint32_t i = t; i < std::min(n, t + 128); ++i) {
                b.prepare(l, cache, layer, i, 1, nullptr, i);
                cache.attend(l, b.y + i * Q, b.x + i * pitch, pitch);
            }
        });
    auto serial = d.read<float>(b.y, n * Q);
    // Keep the FP32 path under the original serial tolerance for all KV
    // formats, including the short final block after wrap.
    cache.rollback(0);
    d.run([&](auto l) {
        for (uint32_t t = 0; t < n; t += 32) {
            b.prepare(l, cache, layer, t, std::min(n - t, 32u), nullptr, t);
            cache.attend(l, b.y + t * Q, b.x + t * pitch, pitch);
        }
    });
    compare(serial, d.read<float>(b.y, n * Q), 8e-6, 2e-5);
    auto e = error(serial, all);
    std::cout << "prefill " << (local ? "SWA" : kv_format_spec(format).name) << " M=" << n
              << " chunk_max=" << error(chunk, all).max << " serial_rel=" << e.rel
              << " serial_max=" << e.max << std::endl;
    // Serial decode uses FP32 Q, probabilities and decompressed KV. This
    // cross-precision comparison is separate from bitwise chunk parity.
    compare(serial, all, .01, .025);
    if (format == KvFormat::BF16) {
        KvCache large(d.ctx, format, 32768);
        b.prefix(large, layer, 0, 32768 - 33);
        b.block(large, layer, 32768 - 33, 33, nullptr, 32768 - 33, true);
        auto ref = oracle(b, local, 32767, 0, nullptr, true, 3.87, 2048, false, true);
        compare(d.read<float>(b.y + 32767 * Q, Q), ref, .001, .002);
    }
}

WideTreePlan tree_plan(uint32_t m) {
    WideTreePlan plan;
    plan.m = m;
    plan.parent[0] = -1;
    plan.anc_mask[0] = 1;
    for (uint32_t i = 1; i < m; ++i) {
        uint32_t parent = (i - 1) / 2;
        plan.parent[i] = parent;
        plan.depth[i] = plan.depth[parent] + 1;
        plan.anc_mask[i] = plan.anc_mask[parent] | (1u << i);
    }
    return plan;
}

void tree_test(const Device &d, Batch &b, KvFormat format, uint32_t m) {
    constexpr uint32_t pos = 2078;
    auto plan = tree_plan(m);
    std::vector<uint8_t> path;
    for (int i = m - 1; i >= 0; i = plan.parent[i])
        path.push_back(i);
    std::reverse(path.begin(), path.end());
    KvCache cache(d.ctx, format, 4096);
    std::array<std::vector<uint8_t>, 2> before, after;
    std::array<Floats, 2> verified;
    for (unsigned i = 0; i < 2; ++i) {
        uint32_t layer = i * 3;
        b.prefix(cache, layer, 0, pos);
        auto bytes = cache.slot_bytes(layer);
        size_t size = bytes * (i ? pos + m : KvCache::ring_slots);
        before[i] = d.read<uint8_t>(cache.data(layer), size);
        b.block(cache, layer, pos, m, &plan, pos);
        verified[i] = d.read<float>(b.y + pos * Q, Q * m);
        after[i] = d.read<uint8_t>(cache.data(layer), size);
        ensure(!std::memcmp(before[i].data() + (pos - 2048) * bytes, after[i].data() + (pos - 2048) * bytes,
                            2048 * bytes),
               "tree evicted committed prefix");
        if (format == KvFormat::BF16) {
            for (uint32_t r = 0; r < m; ++r) {
                auto actual = Floats(verified[i].begin() + Q * r, verified[i].begin() + Q * (r + 1));
                compare(actual, oracle(b, !i, pos, r, &plan), .004, .008);
            }
        }
    }
    cache.rollback(pos);
    for (unsigned i = 0; i < 2; ++i) {
        b.block(cache, i * 3, pos, m, &plan, pos);
        ensure(verified[i] == d.read<float>(b.y + pos * Q, Q * m), "rollback changed attention");
    }
    d.run([&](auto l) { cache.compact_accepted_path(l, pos, path, path.size()); });
    for (unsigned i = 0; i < 2; ++i) {
        uint32_t layer = i * 3, bytes = cache.slot_bytes(layer);
        ensure(cache.length(layer) == pos + path.size(), "wrong committed length");
        auto result = d.read<uint8_t>(cache.data(layer), after[i].size());
        auto slot = [&](uint32_t r) { return (i ? pos + r : (pos + r) % 2080) * bytes; };
        for (uint32_t r = 0; r < path.size(); ++r)
            std::memmove(after[i].data() + slot(r), after[i].data() + slot(path[r]), bytes);
        ensure(result == after[i], "compact slot or guard mismatch");
    }
    cache.rollback(pos);
    for (unsigned i = 0; i < 2; ++i) {
        for (uint32_t r = 0; r < path.size(); ++r) {
            b.block(cache, i * 3, pos + r, 1, nullptr, pos + path[r]);
            auto serial = d.read<float>(b.y + (pos + path[r]) * Q, Q);
            ensure(!std::memcmp(serial.data(), verified[i].data() + path[r] * Q, Q * 4), "tree != serial");
        }
    }
    std::cout << "tree W=" << m - 1 << " SWA+" << kv_format_spec(format).name
              << " rollback/compact/serial exact" << std::endl;
}

void causal_verify(const Device &d, Batch &b) {
    // Exercise all M including partial splits and physical ring wrap.
    constexpr uint32_t pos = 2078;
    for (uint32_t layer : {50, 51}) {
        KvCache cache(d.ctx, KvFormat::BF16, 2048, 2110);
        cache.reserve(pos + 32);
        ensure(cache.capacity() == 2110, "non-power-of-two max capacity");
        b.prefix(cache, layer, 0, pos);
        d.run([&](auto l) {
            for (uint32_t t = pos; t < pos + 32; ++t) {
                b.prepare(l, cache, layer, t, 1, nullptr, t);
                cache.attend(l, b.y + t * Q);
            }
        });
        auto serial = d.read<float>(b.y + pos * Q, 32 * Q);
        for (uint32_t m = 1; m <= 32; ++m) {
            cache.rollback(pos);
            b.block(cache, layer, pos, m, nullptr, pos);
            auto actual = d.read<float>(b.y + pos * Q, m * Q);
            ensure(!std::memcmp(actual.data(), serial.data(), m * Q * 4), "causal verify != serial");
        }
    }
}

void kv_only_parity(const Device &d) {
    Batch b(d, 128);
    KvCache full(d.ctx, KvFormat::BF16, 4096), only(d.ctx, KvFormat::BF16, 4096);
    for (uint32_t t = 0; t < 64;) {
        auto n = std::min(64u - t, 32u);
        d.run([&](auto l) { b.prepare(l, full, 3, t, n, nullptr, t); });
        d.run([&](auto l) {
            only.store_kv_only(l, 3, t, n, b.x + t * pitch + Q, b.x + t * pitch + Q + K, pitch);
            only.finish_kv_only();
        });
        t += n;
    }
    ensure(full.length(3) == 64 && only.length(3) == 64, "kv_store_only length mismatch");
    const auto bytes = 64 * full.slot_bytes(3);
    auto expected = d.read<uint8_t>(full.data(3), bytes);
    auto actual = d.read<uint8_t>(only.data(3), bytes);
    ensure(actual == expected, "kv_store_only KV mismatch");
    auto damaged = actual;
    damaged[0] ^= 1;
    expect_planted_control_fails("kv_store_only", [&] { ensure(damaged == expected, "damaged KV accepted"); });
}

void empty_split_sentinel(const Device &d, Batch &b) {
    // At end=2110 the decode grid uses 128 splits; parts past the span are
    // empty and must publish a zero-mass sentinel (merge skips p[129]==0).
    constexpr uint32_t pos = 2078;
    KvCache cache(d.ctx, KvFormat::BF16, 2048, 2110);
    cache.reserve(pos + 32);
    b.prefix(cache, 51, 0, pos);
    d.run([&](auto l) {
        for (uint32_t t = pos; t < pos + 32; ++t) {
            b.prepare(l, cache, 51, t, 1, nullptr, t);
            cache.attend(l, b.y + t * Q);
        }
    });
    auto serial = d.read<float>(b.y + pos * Q, 32 * Q);
    cache.rollback(pos);
    b.block(cache, 51, pos, 32, nullptr, pos);
    auto actual = d.read<float>(b.y + pos * Q, 32 * Q);
    ensure(actual == serial, "empty-split sentinel changed attention");
}

void planted_masks(const Device &d) {
    Batch b(d, 2049);
    std::fill(b.host.begin(), b.host.end(), 0);
    std::fill_n(b.host.begin() + pitch + Q + K, K, 2048.f);
    b.upload();
    KvCache cache(d.ctx, KvFormat::BF16);
    b.prefix(cache, 0, 0, 2048);
    b.block(cache, 0, 2048, 1, nullptr, 2048);
    auto actual = d.read<float>(b.y + 2048 * Q, Q);
    compare(actual, oracle(b, true, 2048), 0, 0);
    expect_planted_control_fails("2047 window", [&] {
        compare(actual, oracle(b, true, 2048, 0, nullptr, false, 3.87, 2047), 0, 0);
    });
    cache.rollback(0);
    b.block(cache, 0, 0, 2049);
    auto dpas = d.read<float>(b.y + 2048 * Q, Q);
    compare(dpas, actual, 0, 0);
    cache.rollback(0);
    auto tree = tree_plan(16);
    b.block(cache, 0, 0, 16, &tree);
    actual = d.read<float>(b.y + 2 * Q, Q);
    compare(actual, oracle(b, true, 0, 2, &tree), 0, 0);
    tree.anc_mask[2] |= 2;
    expect_planted_control_fails("wrong ancestor mask",
                                 [&] { compare(actual, oracle(b, true, 0, 2, &tree), 0, 0); });
}
void classes(const Device &d) {
    Batch b(d, 64);
    KvCache cache(d.ctx, KvFormat::BF16);
    for (uint32_t n : {1, 64}) {
        cache.rollback(0);
        std::fill(b.host.begin(), b.host.end(), 0);
        for (unsigned i = 0; i < class_inputs.size(); ++i) {
            b.host[Q + K + i] = class_inputs[i];
            b.host[(n - 1) * pitch + (i + 1) * 128] = class_inputs[i];
        }
        b.upload();
        b.block(cache, 3, 0, n);
        auto output = d.read<float>(b.y + (n - 1) * Q, Q);
        auto verify = [&] {
            for (unsigned i = 0; i < class_inputs.size(); ++i) {
                ensure(same_class(output[i], double(class_inputs[i]) / n), "nonfinite V class");
                double x = class_inputs[i];
                double q = x / std::sqrt(x * x / 128 + 1e-5);
                ensure(same_class(output[(i + 1) * 128 + 127], q * 0.), "nonfinite Q class");
            }
        };
        verify();
        output[0] = 0;
        expect_planted_control_fails("lost NaN", verify);
    }
}
void repeat(const Device &d) {
    KvCache cache(d.ctx, KvFormat::BF16);
    for (uint32_t n : {24, 64}) {
        Batch b(d, n);
        auto plan = tree_plan(24);
        std::array<uint8_t, 4> path{0, 2, 6, 14};
        std::vector<uint8_t> baseline;
        gate2_repeatability(std::span<const float>(b.host), Q * n, [&](auto input, auto output) {
            cache.rollback(0);
            const auto bytes = output.size_bytes() + 128;
            d.copy(b.output.data(), output.data() - 16, bytes);
            d.copy(b.prepared.data(), output.data() - 16, bytes);
            b.block(cache, 0, 0, n, n == 24 ? &plan : nullptr);
            if (n == 24)
                d.run([&](auto l) { cache.compact_accepted_path(l, 0, path, 4); });
            auto kv = d.read<uint8_t>(cache.data(0), 1024 * n);
            if (baseline.empty())
                baseline = kv;
            ensure(kv == baseline, "nonrepeatable KV");
            auto prep = d.read<uint8_t>(b.prepared.data(), bytes);
            for (unsigned j = 0; j < 64; ++j)
                ensure(prep[j] == 0xa5 && prep[bytes - 1 - j] == 0xa5, "prepared Q guard");
            d.copy(output.data() - 16, b.output.data(), bytes);
            d.copy(input.data(), b.x, input.size_bytes());
        });
    }
    expect_planted_control_fails("guard overwrite", [&] {
        gate2_repeatability(std::span<const float>(class_inputs), 1,
                            [](auto, auto out) { *(out.data() - 1) = 0; });
    });
}
void cancellation(const Device &d) {
    // 2^20 keys, uniform attention. One head loses the unit in a
    // reduced-precision inner loop, the other loses it across split merges.
    constexpr uint32_t n = 8192;
    Batch b(d, n);
    KvCache cache(d.ctx, KvFormat::BF16, 1u << 20);
    std::fill(b.host.begin(), b.host.end(), 0);
    constexpr float terms[] = {32768, 1, -32768, 0};
    for (uint32_t t = 0; t < n; ++t) {
        auto v = b.host.data() + t * pitch + Q + K;
        std::fill_n(v, 128, terms[t % 4]);
        std::fill_n(v + 128, 128, terms[(t / 64) % 4]);
    }
    b.upload();
    // Reuse the projections to cover all 1M slots without a 16 GiB Q matrix.
    d.run([&](auto l) {
        for (unsigned t = 0; t < (1u << 20); t += n)
            b.prepare(l, cache, 3, t, n);
        cache.rollback((1u << 20) - 1);
        b.prepare(l, cache, 3, (1u << 20) - 1, 1, nullptr, n - 1);
        cache.attend(l, b.y);
    });
    auto million = d.read<float>(b.y, Q);
    for (float v : million)
        ensure(v == .25f, "1M cancellation");
    cache.rollback((1u << 20) - 1);
    d.run([&](auto l) {
        b.prepare(l, cache, 3, (1u << 20) - 1, 1, nullptr, n - 1, true);
        cache.attend(l, b.y);
    });
    auto dpas = d.read<float>(b.y, Q);
    ensure(dpas == million, "DPAS 1M cancellation");
    cache.rollback(0);
    b.prefix(cache, 3, 0, n - 1);
    b.block(cache, 3, n - 1, 1, nullptr, n - 1);
    auto out = d.read<float>(b.y + (n - 1) * Q, Q);
    auto verify = [&] {
        for (auto v : out)
            ensure(v == .25f, "FP32 cancellation");
    };
    verify();
    out[0] = float((bf16(32768. + 1) - 32768.) / 4);
    expect_planted_control_fails("BF16 accumulation", verify);
    cache.rollback(0);
    b.block(cache, 3, 0, 256);
    out = d.read<float>(b.y + 255 * Q, Q);
    verify();
}

void check_bits_eq(const void *a, const void *b, size_t bytes, const char *what) {
    if (std::memcmp(a, b, bytes) != 0)
        throw Violation(std::string("bit-exact mismatch: ") + what);
}

// Raw kernel handle helper for comparing baseline vs cooperative dispatches.
struct RawMod {
    const ZeLoader &api;
    ze_module_handle_t mod{};
    explicit RawMod(const Device &d) : api(d.api) {
        const auto &b = xpu::glimmer_attn;
        ze_module_desc_t desc{ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr, ZE_MODULE_FORMAT_NATIVE, b.size,
                              b.data, nullptr, nullptr};
        check(api.zeModuleCreate(d.ctx->handle(), d.ctx->device().handle, &desc, &mod, nullptr));
    }
    ~RawMod() { api.zeModuleDestroy(mod); }
    struct K {
        const ZeLoader &api;
        ze_kernel_handle_t h{};
        K(const ZeLoader &api, ze_module_handle_t mod, const char *name, uint32_t width)
            : api(api) {
            ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
            check(api.zeKernelCreate(mod, &kd, &h));
            check(api.zeKernelSetGroupSize(h, width, 1, 1));
        }
        ~K() { api.zeKernelDestroy(h); }
        template <class... A> void launch(ze_command_list_handle_t l, uint32_t gx, uint32_t gy, const A &...a) {
            uint32_t i = 0;
            (check(api.zeKernelSetArgumentValue(h, i++, sizeof(a), &a)), ...);
            ze_group_count_t grid{gx, gy, 1};
            check(api.zeCommandListAppendLaunchKernel(l, h, &grid, nullptr, 0, nullptr));
        }
    };
    K make(const char *name, uint32_t width = 16) { return K(api, mod, name, width); }
};

// Gate 4 on G6 (gqa_attn_decode_splitkv_g64_coop, Q4_g64 global KV) and N2
// (gqa_attn_swa_fused_slm, BF16 SWA) forced directly by kernel entry point.
void coop_cancellation(const Device &d) {
    RawMod mod(d);
    auto g6 = mod.make("gqa_attn_decode_splitkv_g64_coop", 64);
    auto n2 = mod.make("gqa_attn_swa_fused_slm", 128);
    auto bf_bits = [](float v) -> uint16_t { return uint16_t(std::bit_cast<uint32_t>(v) >> 16); };

    // ---- G6: 2^20 keys in one global decode (Q4_g64 raw group offsets carry exact BF16 V) ----
    {
        constexpr uint32_t N = 1u << 20; // 2^20 keys
        constexpr size_t slot_bytes = 288; // 4 Q4_g64 blocks of 72 B: [K0,K1,V0,V1]
        constexpr uint32_t splits_y = 128; // gy -> span = 8192 keys per part, 128 parts
        ZeBuffer kv_store = take(ZeBuffer::allocate(d.ctx, size_t(N) * slot_bytes + 512));
        auto *kv_base_raw = static_cast<uint8_t *>(kv_store.data());
        const std::vector<uint8_t> guard_a5(256, 0xa5);
        d.copy(kv_base_raw, guard_a5.data(), 256);
        d.copy(kv_base_raw + 256 + size_t(N) * slot_bytes, guard_a5.data(), 256);
        uint8_t *kv_ptr = kv_base_raw + 256;
        ZeBuffer q_buf = d.buffer(4096);
        float *q_ptr = static_cast<float *>(q_buf.data());
        std::vector<float> qz(4096, 0.0f);
        d.copy(q_ptr, qz.data(), qz.size() * 4); // Q = 0 -> uniform softmax weights (beta = 1)
        ZeBuffer parts = d.buffer(size_t(32) * splits_y * 132);
        float *parts_ptr = static_cast<float *>(parts.data());
        std::vector<uint8_t> hkv(size_t(N) * slot_bytes, 0);

        auto fill_v = [&](const std::vector<float> &vals, uint32_t drop_token) {
            std::fill(hkv.begin(), hkv.end(), uint8_t(0));
            for (uint32_t t = 0; t < N; ++t) {
                const float v = t == drop_token ? 0.0f : vals[t];
                const uint16_t lo = bf_bits(v);
                const size_t base = size_t(t) * slot_bytes;
                for (size_t voff : {size_t(144), size_t(216)}) {
                    std::memcpy(hkv.data() + base + voff + 66, &lo, 2); // (s,lo) pair 0 lo
                    std::memcpy(hkv.data() + base + voff + 70, &lo, 2); // (s,lo) pair 1 lo
                }
            }
        };
        using Rows = std::array<uint8_t, kMaxTreeRows>;
        using Ancestors = std::array<uint32_t, kMaxTreeRows>;
        const Rows depth{}; // all 0 -> end = pos + 1
        const Ancestors anc{};
        const uint32_t pos_arg = N - 1; // end = N, staged rank = N-1
        auto run_g6 = [&] {
            d.run([&](auto l) {
                g6.launch(l, 2, splits_y, q_ptr, static_cast<const uint8_t *>(kv_ptr), parts_ptr, pos_arg,
                          0u, depth, anc, static_cast<const ze::StepState *>(nullptr));
            });
        };
        // Each part's FP32 acc sums exactly 8192 V terms (= 2048 quartets -> 2048.0f).
        auto verify_and_total = [&]() -> double {
            auto hp = d.read<float>(parts_ptr, size_t(32) * splits_y * 132);
            for (uint32_t h = 0; h < 32; ++h) {
                double head_sum = 0;
                for (uint32_t p = 0; p < splits_y; ++p) {
                    const float *rec = hp.data() + (size_t(h) * splits_y + p) * 132;
                    ensure(rec[129] == 8192.0f, "G6 Gate 4 part key count != 8192");
                    for (uint32_t j = 0; j < 128; ++j)
                        ensure(rec[j] == 2048.0f, "G6 Gate 4 part FP32 acc != 2048");
                    head_sum += double(rec[0]);
                }
                ensure(head_sum == 262144.0, "G6 Gate 4 head sum mismatch");
            }
            auto g0 = d.read<uint8_t>(kv_base_raw, 256);
            auto g1 = d.read<uint8_t>(kv_base_raw + 256 + size_t(N) * slot_bytes, 256);
            for (size_t i = 0; i < 256; ++i)
                ensure(g0[i] == 0xa5 && g1[i] == 0xa5, "G6 Gate 4 KV guard bytes");
            // Recompute head 0 sum from device values for non-tautological return.
            double ret = 0;
            for (uint32_t p = 0; p < splits_y; ++p)
                ret += double(hp[p * 132]);
            return ret;
        };

        gate4_accumulation([&](std::span<const float> in) -> double {
            ensure(in.size() == N, "G6 Gate 4 expected 2^20 input terms");
            std::vector<float> vals(in.begin(), in.end());
            fill_v(vals, UINT32_MAX);
            d.copy(kv_ptr, hkv.data(), hkv.size());
            run_g6();
            return verify_and_total();
        });

        // Real-kernel red controls: drop a single unit (token 1) among 2^20 terms.
        {
            auto cvals = cancellation_inputs();
            expect_planted_control_fails("G6 Gate 4 dropped unit on device", [&] {
                fill_v(cvals, 1);
                d.copy(kv_ptr, hkv.data(), hkv.size());
                run_g6();
                (void)verify_and_total();
            });
        }
        expect_planted_control_fails("G6 BF16 accumulator", [] {
            gate4_accumulation([](std::span<const float> in) {
                float s = 0;
                for (float v : in)
                    s = float(bf16(s + v));
                return double(s);
            });
        });
    }

    // ---- N2 at M = 32: 2^20 terms across 1024 SWA windows of 1024 keys each ----
    {
        constexpr uint32_t M = 32, W = 1024, WINDOWS = (1u << 20) / W; // 1024 windows
        constexpr uint32_t RING = 2080;
        constexpr uint32_t BATCH = 16;
        constexpr size_t ring_bytes = size_t(RING) * 1024;
        constexpr size_t out_floats_per_win = size_t(32) * 32 * 128; // 32 rows x 32 heads x 128
        ZeBuffer kv_store = take(ZeBuffer::allocate(d.ctx, BATCH * ring_bytes + 512));
        auto *kv_raw = static_cast<uint8_t *>(kv_store.data());
        const std::vector<uint8_t> guard_a5(256, 0xa5);
        d.copy(kv_raw, guard_a5.data(), 256);
        d.copy(kv_raw + 256 + BATCH * ring_bytes, guard_a5.data(), 256);
        uint8_t *kv_ptr = kv_raw + 256;
        ZeBuffer q_buf = d.buffer(size_t(M) * 32 * 128);
        float *q_ptr = static_cast<float *>(q_buf.data());
        std::vector<float> qz(size_t(M) * 32 * 128, 0.0f);
        d.copy(q_ptr, qz.data(), qz.size() * 4);
        ZeBuffer out_buf = d.buffer(BATCH * out_floats_per_win);
        float *out_ptr = static_cast<float *>(out_buf.data());
        std::vector<uint8_t> hkv(BATCH * ring_bytes, 0); // zeroed once; slots 0..1023 rewritten per batch
        std::vector<float> hout(BATCH * out_floats_per_win);

        using Rows = std::array<uint8_t, kMaxTreeRows>;
        using Ancestors = std::array<uint32_t, kMaxTreeRows>;
        Rows depth{};
        depth.fill(31); // end = pos(1024) + 31 + 1 = 1056 -> start = max(1056,2048)-2048 = 0
        Ancestors anc{}; // all zero + tree=1 -> all staged keys masked for every row
        const uint32_t pos_arg = W, splits_arg = 128, stride_arg = 4096, tree_arg = 1;

        auto run_batch = [&](const std::vector<float> &vals, uint32_t base_w, uint32_t corrupt_slot1) {
            for (uint32_t j = 0; j < BATCH; ++j) {
                for (uint32_t t = 0; t < W; ++t) {
                    float v = vals[(base_w + j) * W + t];
                    if (j == 0 && t == corrupt_slot1)
                        v = 0.0f; // drop unit at slot 1 (in[1] = 1)
                    const uint16_t lo = bf_bits(v);
                    uint16_t *vk0 = reinterpret_cast<uint16_t *>(
                        hkv.data() + (size_t(j) * RING + t) * 1024 + 512);
                    uint16_t *vk1 = reinterpret_cast<uint16_t *>(
                        hkv.data() + (size_t(j) * RING + t) * 1024 + 768);
                    for (uint32_t e = 0; e < 128; ++e) {
                        vk0[e] = lo;
                        vk1[e] = lo;
                    }
                }
            }
            d.copy(kv_ptr, hkv.data(), hkv.size());
            d.run([&](auto l) {
                for (uint32_t j = 0; j < BATCH; ++j) {
                    n2.launch(l, M * 8, 1, q_ptr,
                              static_cast<const uint8_t *>(kv_ptr + size_t(j) * ring_bytes),
                              out_ptr + size_t(j) * out_floats_per_win,
                              static_cast<const float *>(nullptr), stride_arg, pos_arg, splits_arg,
                              tree_arg, depth, anc, static_cast<const ze::StepState *>(nullptr));
                }
            });
            hout = d.read<float>(out_ptr, BATCH * out_floats_per_win);
        };

        auto check_batch_and_sum = [&](uint32_t base_w, const std::vector<float> &vals) -> double {
            double sum = 0;
            for (uint32_t j = 0; j < BATCH; ++j) {
                const float *ow = hout.data() + size_t(j) * out_floats_per_win;
                const float got0 = ow[0];
                for (size_t e = 0; e < out_floats_per_win; ++e)
                    ensure(ow[e] == got0, "N2 Gate 4 inconsistent lanes/rows/heads");
                double expected = 0;
                for (uint32_t t = 0; t < W; ++t)
                    expected += double(vals[(base_w + j) * W + t]);
                ensure(std::abs(double(got0) - expected / double(W)) <= 1e-6,
                       "N2 Gate 4 window mean mismatch");
                sum += double(got0) * double(W);
            }
            return sum;
        };

        gate4_accumulation([&](std::span<const float> in) -> double {
            std::vector<float> vals(in.begin(), in.end());
            double total = 0;
            for (uint32_t base_w = 0; base_w < WINDOWS; base_w += BATCH) {
                run_batch(vals, base_w, UINT32_MAX);
                total += check_batch_and_sum(base_w, vals);
            }
            return total;
        });

        // Real-kernel red control: drop unit 1 from window 0 across the 2^20-term sum.
        {
            auto cvals = cancellation_inputs();
            expect_planted_control_fails("N2 Gate 4 dropped unit on device", [&] {
                run_batch(cvals, 0, 1);
                (void)check_batch_and_sum(0, cvals); // throws Violation on window 0 mean
            });
        }
        expect_planted_control_fails("N2 BF16 accumulator", [] {
            gate4_accumulation([](std::span<const float> in) {
                float s = 0;
                for (float v : in)
                    s = float(bf16(s + v));
                return double(s);
            });
        });
        auto n2g0 = d.read<uint8_t>(kv_raw, 256);
        auto n2g1 = d.read<uint8_t>(kv_raw + 256 + BATCH * ring_bytes, 256);
        for (size_t i = 0; i < 256; ++i)
            ensure(n2g0[i] == 0xa5 && n2g1[i] == 0xa5, "N2 Gate 4 KV guard bytes");
    }
    std::cout << "G6 and N2 (M=32) Gate 4 2^20 cancellation + planted controls pass" << std::endl;
}

// N5 Gate 1/2: single-exp add is 0-ULP identical to the two-exp recurrence.
void n5_add_parity(const Device &d) {
    RawMod mod(d);
    auto k_add = mod.make("glimmer_test_state_add");
    const uint32_t n = 200000;
    std::vector<float> hin(size_t(n) * 20, 0.f);
    std::vector<float> edge = {0.f, -0.f, 1.f, -1.f, -INFINITY, INFINITY,
                               std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::denorm_min(),
                               -std::numeric_limits<float>::denorm_min(), 1e-30f, -1e-30f,
                               1e30f, -1e30f, 0.25f, -3.75f, 64.f, -64.f};
    std::mt19937 rng(20261);
    auto rf = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng);
    };
    uint32_t idx = 0;
    auto fill_case = [&](uint32_t i, float m, float score, float weight, auto vgen) {
        float *p = hin.data() + size_t(i) * 20;
        p[0] = m;
        p[1] = (weight == 1.0f ? 0.0f : rf(0.01f, 100.f));
        for (int j = 0; j < 8; ++j)
            p[2 + j] = rf(-2.f, 2.f);
        p[10] = score;
        p[11] = weight;
        for (int j = 0; j < 8; ++j)
            p[12 + j] = vgen(j);
    };
    for (float a : edge)
        for (float b : edge) {
            if (idx >= n) break;
            float w = (idx % 3 == 0) ? 1.0f : rf(0.05f, 20.f);
            int mode = int(idx % 5);
            fill_case(idx++, a, b, w, [&](int) -> float {
                return mode == 0 ? rf(-4.f, 4.f)
                       : mode == 1 ? edge[uint32_t(idx) % edge.size()]
                       : (mode == 2 ? 0.f : (mode == 3 ? -1.f : 1.f));
            });
        }
    while (idx < n) {
        float m = (idx % 7 == 0) ? -INFINITY : rf(-90.f, 90.f);
        float sc = (idx % 13 == 0) ? -INFINITY : rf(-90.f, 90.f);
        float w = (idx % 4 == 0) ? 1.0f : rf(1e-4f, 1e4f);
        fill_case(idx++, m, sc, w, [&](int) { return rf(-10.f, 10.f); });
    }
    // Seed states for a second pass through same device buffers (repeatability + non-aliasing guards).
    ZeBuffer zin = d.buffer(size_t(n) * 20 + 64), zout = d.buffer(size_t(n) * 20 + 64);
    float *pin = static_cast<float *>(zin.data()) + 16;
    float *pout = static_cast<float *>(zout.data()) + 16;
    {
        std::vector<float> guard_in(size_t(n) * 20 + 32, 0.f), guard_out(size_t(n) * 20 + 32, 777.f);
        for (int j = 0; j < 16; ++j) {
            guard_in[j] = 1111.25f + j;
            guard_in[16 + size_t(n) * 20 + j] = 2222.25f + j;
            guard_out[j] = 3333.25f + j;
            guard_out[16 + size_t(n) * 20 + j] = 4444.25f + j;
        }
        std::memcpy(guard_in.data() + 16, hin.data(), hin.size() * sizeof(float));
        d.copy(zin.data(), guard_in.data(), guard_in.size() * sizeof(float));
        d.copy(zout.data(), guard_out.data(), guard_out.size() * sizeof(float));
    }

    auto run_once = [&] {
        d.run([&](auto l) { k_add.launch(l, (n + 15) / 16, 1, pin, pout, n); });
    };
    run_once();
    auto base = d.read<float>(zout.data(), size_t(n) * 20 + 32);
    for (int j = 0; j < 16; ++j)
        ensure(base[j] == 3333.25f + j && base[16 + size_t(n) * 20 + j] == 4444.25f + j,
               "N5 output guard modified");
    auto check_parity = [](const std::vector<float> &out, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            const float *o = out.data() + 16 + size_t(i) * 20;
            if (std::memcmp(o, o + 10, 10 * sizeof(float)) != 0)
                throw Violation("N5 add diverged from two-exp recurrence at case " + std::to_string(i));
        }
    };
    check_parity(base, n);
    // Non-vacuous: ensure broad finite + non-finite coverage actually ran.
    {
        size_t nonfinite_m = 0, nonfinite_sc = 0;
        for (uint32_t i = 0; i < n; ++i) {
            if (!std::isfinite(hin[i * 20])) ++nonfinite_m;
            if (!std::isfinite(hin[i * 20 + 10])) ++nonfinite_sc;
        }
        ensure(nonfinite_m > 100 && nonfinite_sc > 100, "N5 nonfinite coverage missing");
    }
    // 5-run repeatability with varying output poison.
    for (int run = 0; run < 5; ++run) {
        std::vector<float> poison(size_t(n) * 20, float(run + 1) * 977.f);
        d.copy(pout, poison.data(), poison.size() * sizeof(float));
        run_once();
        auto got = d.read<float>(zout.data(), size_t(n) * 20 + 32);
        check_bits_eq(got.data(), base.data(), got.size() * sizeof(float), "N5 repeatability");
    }
    // Input never clobbered.
    auto in_back = d.read<float>(zin.data(), size_t(n) * 20 + 32);
    ensure(std::memcmp(in_back.data() + 16, hin.data(), hin.size() * sizeof(float)) == 0 && in_back[0] == 1111.25f, "N5 input clobber");
    expect_planted_control_fails("N5 ULP drift", [&] {
        auto bad = base;
        uint32_t j = 0;
        while (j < n && !(std::isfinite(bad[16 + size_t(j) * 20]) && std::isfinite(bad[17 + size_t(j) * 20])))
            ++j;
        if (j == n) throw Violation("no finite N5 case for planted control");
        bad[16 + size_t(j) * 20 + 2] += 1e-4f; // perturb acc[0] in n5 half only
        check_parity(bad, n);
    });
}

// G6 (Q4_g64 global) and N2 (SWA BF16 SLM) 0-ULP parity vs baseline split-KV + merge.
void coop_attn_bitexact(const Device &d, Batch &b) {
    using Rows = std::array<uint8_t, kMaxTreeRows>;
    using Ancestors = std::array<uint32_t, kMaxTreeRows>;
    RawMod mod(d);
    auto base_dec = mod.make("gqa_attn_decode_splitkv");
    auto base_mrg = mod.make("gqa_attn_split_merge");
    ZeBuffer parts_ref = d.buffer(size_t(kMaxTreeRows) * 32 * 128 * 132);
    ZeBuffer ref_out_buf = d.buffer(size_t(kMaxTreeRows) * Q + 32);
    float *ref_out = static_cast<float *>(ref_out_buf.data()) + 16;
    ZeBuffer st_buf = d.buffer(sizeof(ze::StepState) / 4 + 32);
    auto *dev_state = static_cast<ze::StepState *>(st_buf.data());

    auto run_baseline = [&](uint32_t rows, uint32_t splits, uint32_t pos, uint32_t bytes,
                            uint32_t sliding, uint32_t tree, Rows depth, Ancestors anc,
                            const ze::StepState *st_ptr, const float *q_ptr, const void *kv_ptr,
                            const float *gate, uint32_t stride, float *dst_out) {
        d.run([&](auto l) {
            base_dec.launch(l, rows * 8, splits, q_ptr, kv_ptr, static_cast<float *>(parts_ref.data()),
                            pos, bytes, sliding, tree, depth, anc, st_ptr);
            base_mrg.launch(l, rows * 32, 1, static_cast<const float *>(parts_ref.data()), dst_out,
                            gate, stride, bytes, splits);
        });
    };

    // ---- G6: global Q4_g64 attend + record_step across M=1..32, tree, long context ----
    {
        KvCache cache(d.ctx, KvFormat::Q4_g64, 2048, 32768);
        for (uint32_t pos : {512u, 4096u, 16384u}) {
            cache.rollback(0);
            cache.reserve(pos + 32);
            b.prefix(cache, 3, 0, pos);
            const uint32_t bytes = 72;
            // Causal and tree verify across all M=1..32.
            for (int mode = 0; mode < 2; ++mode) {
                for (uint32_t m = 1; m <= 32; ++m) {
                    WideTreePlan plan;
                    const WideTreePlan *tp = nullptr;
                    if (mode == 1) {
                        plan = tree_plan(m);
                        tp = &plan;
                    }
                    cache.rollback(pos);
                    b.block(cache, 3, pos, m, tp, pos, false, false);
                    auto actual = d.read<float>(b.y + pos * Q, size_t(m) * Q);
                    Rows depth{};
                    Ancestors anc{};
                    for (uint32_t r = 0; r < 32; ++r) {
                        depth[r] = uint8_t(tp ? tp->depth[r] : r);
                        anc[r] = tp ? tp->anc_mask[r] : 0u;
                    }
                    uint32_t s_end = pos + m;
                    uint32_t splits = std::min(128u, (s_end + 15) / 16);
                    run_baseline(m, splits, pos, bytes, 0, mode == 1 ? 1u : 0u, depth, anc, nullptr,
                                 b.q + size_t(pos) * Q, cache.data(3), nullptr, 4096, ref_out);
                    auto ref = d.read<float>(ref_out, size_t(m) * Q);
                    check_bits_eq(actual.data(), ref.data(), ref.size() * 4, "G6 Q4_g64 attend");
                }
            }
            // record_step with device StepState (causal and tree).
            for (uint32_t tree_mode : {0u, 1u}) {
                for (uint32_t m : {1u, 8u, 16u, 24u, 32u}) {
                    cache.rollback(pos);
                    ze::StepState st{};
                    st.pos = pos;
                    st.m = m;
                    st.tree_mode = tree_mode;
                    st.split_k = std::bit_ceil(std::clamp((pos + m + 15) / 16, 16u, 128u));
                    for (uint32_t i = 0; i < 32; ++i) {
                        st.token_ids[i] = int(i + 1);
                        st.depths[i] = uint8_t(tree_mode ? std::min(i, 15u) : i);
                        st.parent[i] = i ? int(i / 2) : -1;
                        st.anc_mask[i] = i ? (1u << i) : 1u;
                    }
                    // Use valid chain ancestor masks from depths consistent with a simple chain.
                    for (uint32_t i = 0; i < m; ++i) {
                        st.depths[i] = uint8_t(tree_mode ? i / 2 : i);
                        st.parent[i] = i ? int((i - 1) / 2) : -1;
                    }
                    // Compute ancestor mask from parent links for exact tree semantics.
                    for (uint32_t i = 0; i < m; ++i) {
                        uint32_t mask = 0;
                        for (int j = int(i); j >= 0; j = st.parent[j]) mask |= 1u << j;
                        st.anc_mask[i] = mask;
                    }
                    d.copy(dev_state, &st, sizeof(st));
                    float *step_dst = static_cast<float *>(ref_out_buf.data()) + 16;
                    // Run cache.record_step writing into a distinct buffer.
                    ZeBuffer tmp_out = d.buffer(size_t(m) * Q + 32);
                    float *y_step = static_cast<float *>(tmp_out.data()) + 16;
                    d.run([&](auto l) {
                        cache.record_step(l, 3, m, st.split_k, dev_state,
                                          b.x + pos * pitch, b.x + pos * pitch + Q,
                                          b.x + pos * pitch + Q + K,
                                          b.q, y_step,
                                          pitch);
                    });
                    auto got = d.read<float>(y_step, size_t(m) * Q);
                    Rows depth{};
                    Ancestors anc{};
                    run_baseline(m, st.split_k, 0, bytes, 0, 0, depth, anc, dev_state,
                                 b.q, cache.data(3), nullptr,
                                 4096, step_dst);
                    auto ref = d.read<float>(step_dst, size_t(m) * Q);
                    check_bits_eq(got.data(), ref.data(), got.size() * 4, "G6 record_step");
                }
            }
        }
        std::cout << "G6 Q4_g64 cooperative decode 0-ULP bit-exact across M=1..32 causal/tree/record_step"
                  << std::endl;
        // Planted control: 1-ULP perturbation must fail our checker.
        expect_planted_control_fails("G6 bit equality", [&] {
            float a[2] = {1.f, 2.f}, c[2] = {1.f, std::nextafter(2.f, 3.f)};
            check_bits_eq(a, c, sizeof(a), "planted 1-ULP diff");
        });
    }

    // ---- N2: SWA BF16 attend + record_step across wrap, pos 512..4097, M=1..32 ----
    for (KvFormat fmt : {KvFormat::BF16, KvFormat::Q4_g64}) {
        KvCache cache(d.ctx, fmt, 4096, 8192);
        for (uint32_t pos : {512u, 2048u, 2078u, 2100u, 4097u}) {
            cache.rollback(0);
            cache.reserve(pos + 32);
            b.prefix(cache, 0, 0, pos);
            const uint32_t bytes = 256;
            for (int mode = 0; mode < 2; ++mode) {
                for (uint32_t m : {1u, 7u, 8u, 9u, 15u, 16u, 17u, 24u, 31u, 32u}) {
                    WideTreePlan plan;
                    const WideTreePlan *tp = nullptr;
                    if (mode == 1) {
                        plan = tree_plan(m);
                        tp = &plan;
                    }
                    cache.rollback(pos);
                    b.block(cache, 0, pos, m, tp, pos, false, false);
                    auto actual = d.read<float>(b.y + pos * Q, size_t(m) * Q);
                    Rows depth{};
                    Ancestors anc{};
                    for (uint32_t r = 0; r < 32; ++r) {
                        depth[r] = uint8_t(tp ? tp->depth[r] : r);
                        anc[r] = tp ? tp->anc_mask[r] : 0u;
                    }
                    uint32_t s_end = pos + m;
                    uint32_t splits = std::min(128u, (std::min(s_end, 2048u) + 15) / 16);
                    run_baseline(m, splits, pos, bytes, 1, mode == 1 ? 1u : 0u, depth, anc, nullptr,
                                 b.q + size_t(pos) * Q, cache.data(0), nullptr, 4096, ref_out);
                    auto ref = d.read<float>(ref_out, size_t(m) * Q);
                    check_bits_eq(actual.data(), ref.data(), ref.size() * 4, "N2 SWA attend");
                }
            }
            // record_step for N2 (rows >= 8) and baseline fallback (rows < 8).
            for (uint32_t tree_mode : {0u, 1u}) {
                for (uint32_t m : {8u, 16u, 24u, 32u}) {
                    ze::StepState st{};
                    st.pos = pos;
                    st.m = m;
                    st.tree_mode = tree_mode;
                    st.split_k = std::bit_ceil(std::clamp((pos + m + 15) / 16, 16u, 128u));
                    for (uint32_t i = 0; i < m; ++i) {
                        st.depths[i] = uint8_t(tree_mode ? i / 2 : i);
                        st.parent[i] = i ? int((i - 1) / 2) : -1;
                    }
                    for (uint32_t i = 0; i < m; ++i) {
                        uint32_t mask = 0;
                        for (int j = int(i); j >= 0; j = st.parent[j]) mask |= 1u << j;
                        st.anc_mask[i] = mask;
                    }
                    d.copy(dev_state, &st, sizeof(st));
                    ZeBuffer tmp_out = d.buffer(size_t(m) * Q + 32);
                    float *y_step = static_cast<float *>(tmp_out.data()) + 16;
                    d.run([&](auto l) {
                        cache.record_step(l, 0, m, st.split_k, dev_state,
                                          b.x + pos * pitch, b.x + pos * pitch + Q,
                                          b.x + pos * pitch + Q + K,
                                          b.q, y_step,
                                          pitch);
                    });
                    auto got = d.read<float>(y_step, size_t(m) * Q);
                    Rows depth{};
                    Ancestors anc{};
                    run_baseline(m, st.split_k, 0, bytes, 1, 0, depth, anc, dev_state,
                                 b.q, cache.data(0), nullptr,
                                 4096, ref_out);
                    auto ref = d.read<float>(ref_out, size_t(m) * Q);
                    check_bits_eq(got.data(), ref.data(), got.size() * 4, "N2 record_step");
                }
            }
        }
        std::cout << "N2 SWA SLM fused 0-ULP bit-exact across wrap pos and M (global KV "
                  << kv_format_spec(fmt).name << ")" << std::endl;
    }
}

// Track 3B N6: production gqa_attn_prefill (WG=256, 16 cooperative rows) must be
// 100% bit-identical (memcmp == 0) to gqa_attn_prefill_ref on identical packed tiles.
void n6_prefill_bitexact(const Device &d, Batch &b) {
    RawMod mod(d);
    auto prep = mod.make("qk_norm_rope_kv_store", 16);
    auto pack = mod.make("pack_attn_kv", 16);
    auto ref_k = mod.make("gqa_attn_prefill_ref", 16);
    auto n6_k = mod.make("gqa_attn_prefill", 256);

    constexpr uint32_t max_pos = 16400, max_rows = 1024;
    auto alloc_bytes = [&](size_t bytes) { return take(ZeBuffer::allocate(d.ctx, bytes)); };
    ZeBuffer kv_mem = alloc_bytes(size_t(max_pos + max_rows + 64) * 1024);
    ZeBuffer block_mem = alloc_bytes(size_t(max_rows + 64) * 1024);
    ZeBuffer tiles_mem = alloc_bytes(size_t(max_pos + max_rows + 64) * 1024);
    ZeBuffer q_dummy = alloc_bytes(size_t(1024) * Q * 4);
    ZeBuffer out_ref_mem = alloc_bytes(size_t(max_rows) * Q * 4 + 512);
    ZeBuffer out_n6_mem = alloc_bytes(size_t(max_rows) * Q * 4 + 512);
    uint8_t *kv = static_cast<uint8_t *>(kv_mem.data());
    uint8_t *block = static_cast<uint8_t *>(block_mem.data());
    uint8_t *tiles = static_cast<uint8_t *>(tiles_mem.data());
    float *q_dummy_p = static_cast<float *>(q_dummy.data());
    uint8_t *out_ref_base = static_cast<uint8_t *>(out_ref_mem.data());
    uint8_t *out_n6_base = static_cast<uint8_t *>(out_n6_mem.data());
    float *out_ref = reinterpret_cast<float *>(out_ref_base + 256);
    float *out_n6 = reinterpret_cast<float *>(out_n6_base + 256);

    std::array<uint8_t, kMaxTreeRows> depth{};
    for (uint32_t i = 0; i < 32; ++i)
        depth[i] = uint8_t(i);

    auto run_pair = [&](uint32_t layer, uint32_t byt, uint32_t pos, uint32_t rows, bool use_gate) {
        const uint32_t sliding = layer % 4 != 3 ? 1u : 0u;
        const float *gate = use_gate ? (b.x + size_t(pos) * pitch) : nullptr;
        const uint32_t gate_stride = use_gate ? pitch : 4096;
        const uint32_t base_t = sliding ? (std::max(pos, 2048u) - 2048u) & ~15u : 0u;
        const uint32_t count = (pos + rows - base_t + 15u) & ~15u;

        d.run([&](auto l) {
            for (uint32_t t = 0; t < pos;) {
                uint32_t n = std::min(pos - t, sliding ? 32u : 1024u);
                prep.launch(l, 36, n, b.x + size_t(t) * pitch, b.x + size_t(t) * pitch + Q,
                            b.x + size_t(t) * pitch + Q + K, q_dummy_p, kv, t, pitch, byt, sliding, 0u,
                            depth, static_cast<const void *>(nullptr));
                t += n;
            }
        });
        d.run([&](auto l) {
            prep.launch(l, 36, rows, b.x + size_t(pos) * pitch, b.x + size_t(pos) * pitch + Q,
                        b.x + size_t(pos) * pitch + Q + K, b.q, sliding ? block : kv, pos, pitch, byt,
                        sliding, sliding, depth, static_cast<const void *>(nullptr));
            pack.launch(l, count, 2, kv, block, tiles, pos, rows, byt, sliding, base_t);
        });

        std::vector<uint8_t> init_out(256 + size_t(rows) * Q * 4 + 256, 0x3c);
        for (unsigned j = 0; j < 256; ++j) {
            init_out[j] = 0xa5;
            init_out[256 + size_t(rows) * Q * 4 + j] = 0xa5;
        }
        d.copy(out_ref_base, init_out.data(), init_out.size());
        d.copy(out_n6_base, init_out.data(), init_out.size());

        d.run([&](auto l) {
            ref_k.launch(l, rows, 2, b.q, tiles, out_ref, gate, gate_stride, pos, byt, sliding, base_t);
        });
        d.run([&](auto l) {
            n6_k.launch(l, 2, (rows + 15) / 16, b.q, tiles, out_n6, gate, gate_stride, pos, byt, sliding,
                        base_t, rows);
        });
        auto r_bytes = d.read<uint8_t>(out_ref_base, init_out.size());
        auto n_bytes = d.read<uint8_t>(out_n6_base, init_out.size());
        check_bits_eq(n_bytes.data(), r_bytes.data(), r_bytes.size(), "N6 prefill memcmp + guards");
    };

    struct Case {
        uint32_t layer, byt, pos, rows;
        bool gate;
    };
    std::vector<Case> cases;
    for (uint32_t r : {1u, 3u, 5u, 17u, 64u, 512u}) {
        cases.push_back({0, 256, 0, r, true});
        cases.push_back({0, 256, 0, r, false});
        cases.push_back({3, 256, 500, r, true});
        cases.push_back({3, 256, 4095, r, false});
    }
    for (uint32_t r : {2u, 4u, 7u, 15u, 16u, 31u, 32u, 33u, 63u, 65u, 127u, 511u, 513u, 1024u}) {
        cases.push_back({3, 256, 777, r, r % 2 == 0});
        cases.push_back({0, 256, 2078, r, r % 2 == 1});
    }
    for (uint32_t pos : {2047u, 2048u, 2049u, 4093u, 16380u})
        cases.push_back({0, 256, pos, 33, true});
    for (uint32_t r : {1u, 3u, 5u, 17u, 64u, 513u}) {
        cases.push_back({3, 72, 0, r, true});      // global Q4_g64 (bytes = 72)
        cases.push_back({3, 72, 4093, r, false});  // Q4_g64 with causal boundary
    }
    for (const auto &c : cases)
        run_pair(c.layer, c.byt, c.pos, c.rows, c.gate);
    std::cout << "N6 prefill memcmp bit-exact across " << cases.size()
              << " row/wrap/Q4_g64/gate cases" << std::endl;

    // Gate 1 masked non-finite V/K/Q parity: future chunk rows hold NaN/Inf (masked
    // for earlier rows), plus non-finite values at the SWA window lower boundary.
    {
        const uint32_t pos = 4096, rows = 65, first_t = pos - 2060, end_t = pos + rows;
        std::vector<float> saved(b.host.begin() + size_t(first_t) * pitch,
                                 b.host.begin() + size_t(end_t) * pitch);
        const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity(), 0.f, -0.f};
        for (uint32_t r = 0; r < rows; ++r) {
            float *row = b.host.data() + size_t(pos + r) * pitch;
            for (unsigned j = 0; j < 12; ++j) {
                row[Q + K + (j * 13 + r) % K] = specials[(r + j) % 5]; // V lanes (K=256 total K/V pitch)
                if (j < 4)
                    row[Q + (j * 17 + r) % K] = specials[(r + j + 2) % 5]; // K lanes
            }
            if (r >= 40 && r % 2 == 0)
                std::fill(row + Q + K, row + Q + 2 * K, specials[r % 3]);
            row[(r * 7) % 128] = specials[r % 5]; // non-finite Q lane
        }
        for (uint32_t t = first_t; t < pos - 2030; ++t)
            b.host[size_t(t) * pitch + Q + K + (t % K)] = specials[t % 3];
        for (uint32_t t = first_t; t < end_t; ++t)
            d.copy(b.x + size_t(t) * pitch, b.host.data() + size_t(t) * pitch, pitch * 4);

        run_pair(0, 256, pos, rows, true);
        run_pair(3, 256, pos - 6, rows, false);
        run_pair(3, 72, pos - 6, rows, true);

        uint32_t dst_idx = 0;
        for (uint32_t t = first_t; t < end_t; ++t) {
            std::memcpy(b.host.data() + size_t(t) * pitch, saved.data() + dst_idx, size_t(pitch) * 4);
            dst_idx += pitch;
            d.copy(b.x + size_t(t) * pitch, b.host.data() + size_t(t) * pitch, size_t(pitch) * 4);
        }
    }

    // Gate 2: 5-run repeatability with varying poison, plus planted 1-ULP control.
    {
        uint32_t pos = 3000, rows = 65, byt = 256, sliding = 1;
        d.run([&](auto l) {
            for (uint32_t t = 0; t < pos; t += 32)
                prep.launch(l, 36, 32, b.x + size_t(t) * pitch, b.x + size_t(t) * pitch + Q,
                            b.x + size_t(t) * pitch + Q + K, q_dummy_p, kv, t, pitch, byt, sliding, 0u,
                            depth, static_cast<const void *>(nullptr));
        });
        d.run([&](auto l) {
            prep.launch(l, 36, rows, b.x + size_t(pos) * pitch, b.x + size_t(pos) * pitch + Q,
                        b.x + size_t(pos) * pitch + Q + K, b.q, block, pos, pitch, byt, sliding, 1u,
                        depth, static_cast<const void *>(nullptr));
            pack.launch(l, (pos + rows + 15u) & ~15u, 2, kv, block, tiles, pos, rows, byt, sliding, 0u);
        });
        std::vector<uint8_t> golden;
        for (int run = 0; run < 5; ++run) {
            std::vector<uint8_t> poison(size_t(rows) * Q * 4 + 512, uint8_t(0x20 + run * 13));
            d.copy(out_n6_base, poison.data(), poison.size());
            d.run([&](auto l) {
                n6_k.launch(l, 2, (rows + 15) / 16, b.q, tiles, out_n6, nullptr, 4096, pos, byt, sliding,
                            0u, rows);
            });
            auto got = d.read<uint8_t>(out_n6, size_t(rows) * Q * 4);
            if (run == 0)
                golden = got;
            else
                check_bits_eq(got.data(), golden.data(), golden.size(), "N6 5-run repeatability");
        }
        auto bad = golden;
        float *fbad = reinterpret_cast<float *>(bad.data());
        size_t idx = 0;
        while (idx < size_t(rows) * Q && (!std::isfinite(fbad[idx]) || fbad[idx] == 0.f))
            ++idx;
        ensure(idx < size_t(rows) * Q, "N6 no finite value for planted control");
        fbad[idx] = std::nextafter(fbad[idx], std::numeric_limits<float>::infinity());
        expect_planted_control_fails("N6 1-ULP drift", [&] {
            check_bits_eq(bad.data(), golden.data(), golden.size(), "planted 1-ULP");
        });
    }
}

void measure(const Device &d, Batch &b, uint32_t layer, uint32_t n, uint32_t rows) {
    KvCache cache(d.ctx, KvFormat::BF16, n);
    if (n > rows) {
        // Repeat the 32K projection fixture for the 128K timing case.
        d.run([&](auto l) {
            for (uint32_t pos = 0; pos < n - rows;) {
                uint32_t m = std::min(n - rows - pos, layer % 4 == 3 ? 4096u : 32u);
                b.prepare(l, cache, layer, pos, m, nullptr, pos % 32768);
                pos += m;
            }
        });
    }
    auto list = d.record([&](auto l) {
        b.prepare(l, cache, layer, n - rows, rows, nullptr, (n - rows) % 32768);
        cache.attend(l, b.y);
    });
    using Clock = std::chrono::steady_clock;
    auto replay = [&] { d.execute(list.get()); };
    replay();
    GpuTelemetry sensors;
    std::jthread poll([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        sensors = read_gpu_telemetry();
    });
    auto start = Clock::now();
    do {
        replay();
    } while (Clock::now() - start < std::chrono::milliseconds(180));
    poll.join();
    std::vector<double> times;
    for (unsigned i = 0; i < 11; ++i) {
        auto t = Clock::now();
        replay();
        times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t).count());
    }
    std::sort(times.begin(), times.end());
    std::cout << "{\"layer\":" << layer << ",\"T\":" << n << ",\"M\":" << rows
              << ",\"median_us\":" << times[5] << ",\"median_tok_s\":" << rows * 1e6 / times[5]
              << ",\"pooled_tok_s\":" << rows * 11e6 / std::accumulate(times.begin(), times.end(), 0.)
              << ",\"gpu_mhz\":" << sensors.mhz.value() << ",\"power_w\":" << sensors.board_watts.value()
              << ",\"temp_c\":" << sensors.package_c.value() << ",\"token_sha256\":null}" << std::endl;
}
} // namespace

int main() try {
    auto binary = ce::xpu::glimmer_attn;
    gate5_hardware(binary);
    ensure(binary.slm_bytes <= 65536 && binary.grf_mode == 256, "prefill hardware budget");
    binary.spill_bytes = 1;
    expect_planted_control_fails("spill", [&] { gate5_hardware(binary); });
    Device d;
    if (auto v = d.ctx->sysman_vram()) {
        std::cout << "VRAM free " << v->free << "/" << v->total << std::endl;
        if (v->free < (15ull << 30))
            throw std::runtime_error("insufficient free memory for 1M BF16 contract");
    }
    classes(d);
    repeat(d);
    cancellation(d);
    coop_cancellation(d);
    planted_masks(d);
    std::cout << "classes, repeatability, cancellation, planted mask controls pass" << std::endl;
    Batch b(d, 32768);
    kv_only_parity(d);
    empty_split_sentinel(d, b);
    n5_add_parity(d);
    coop_attn_bitexact(d, b);
    n6_prefill_bitexact(d, b);
    causal_verify(d, b);
    edges(d, b, 0, KvFormat::BF16);
    prefill(d, b, 0, KvFormat::BF16);
    for (auto fmt :
         {KvFormat::BF16, KvFormat::Q8_0, KvFormat::FP8_E4M3, KvFormat::Q4_g64, KvFormat::Q4_gs32}) {
        edges(d, b, 3, fmt);
        prefill(d, b, 3, fmt);
        for (uint32_t m : {16, 24, 32})
            tree_test(d, b, fmt, m);
    }
    for (uint32_t layer : {0, 3}) {
        measure(d, b, layer, 4096, 1);
        measure(d, b, layer, 32768, 1);
        if (layer == 3)
            measure(d, b, layer, 131072, 1);
        measure(d, b, layer, 512, 512);
        measure(d, b, layer, 4096, 4096);
        measure(d, b, layer, 16384, 1024);
    }
    std::cout << "PASS attention" << std::endl;
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
