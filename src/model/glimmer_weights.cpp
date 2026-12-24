#include "model/glimmer_weights.hpp"
#include "model/commands.hpp"
#include "quant/ref_cpu.hpp"
#include <cstring>

namespace ce {
using namespace model;
using namespace ze;
GlimmerWeights::GlimmerWeights(std::shared_ptr<ZeContext> c, const Manifest &m, uint32_t count, uint32_t v)
    : ctx(std::move(c)), vocab(v), checkpoint_id(m.identity()) {
    if (!count || count > 52 || !v || v > 202048 || v % 64)
        throw std::invalid_argument("invalid runner dimensions");
    const bool is_exl = m.format == CheckpointFormat::EXL3;
    const bool is_qat = m.format == CheckpointFormat::FRAC_Q4_256;
    bool supported = is_qat || is_exl;
#if CE_ENABLE_TELEMETRY
    if (m.format == CheckpointFormat::BF16 && v == 202048) {
        streamed = &m;
        supported = true;
    }
#endif
    if (!supported)
        throw std::invalid_argument("expected a quantized Glimmer text checkpoint");

    if (auto r = m.sequential_reads(); !r)
        throw r.error();
    Commands cmd(*ctx);
    auto upload = [&](std::span<const uint8_t> src) {
        auto dst =
            static_cast<uint8_t *>(storage.emplace_back(take(ZeBuffer::allocate(ctx, src.size()))).data());
        constexpr size_t limit = 16u << 20;
        auto tmp = take(ZeBuffer::allocate(ctx, std::min(limit, src.size()), MemoryKind::HostPinned));
        for (size_t i = 0; i < src.size(); i += limit) {
            auto n = std::min(limit, src.size() - i);
            std::memcpy(tmp.data(), src.data() + i, n);
            cmd.copy(dst + i, tmp.data(), n);
            cmd.flush();
        }
        return dst;
    };
    const std::string root = text_root;
    if (is_qat) {
        auto &e = m.qat.at(root + "embed_tokens");
        if (e.k != 6656 || e.n != v)
            throw std::invalid_argument("embedding shape");
        e.packed.require("embedding", "U8", {v, 6656 / 2});
        e.scale.require("embedding scale", "F16", {v, 6656 / 256});
        e.offset.require("embedding offset", "F16", {v, 6656 / 256});
        for (auto t : {&e.packed, &e.scale, &e.offset})
            upload(t->bytes);
    } else if (is_exl) {
        auto &e = m.text.at(root + "embed_tokens.weight");
        e.require("embed", "BF16", {v, 6656});
        upload(e.bytes);
    }
    layers.resize(count);
    std::vector<float> norms;
    auto norm = [&](const std::string &key, bool centered) {
        auto &t = m.text.at(key + ".weight");
        t.require(key, "BF16", {6656});
        for (size_t j = 0; j < 6656; j++) {
            uint16_t w;
            std::memcpy(&w, t.bytes.data() + 2 * j, 2);
            norms.push_back(ref_cpu::from_bf16(w) + float(centered));
        }
    };
    norm(root + "norm", false);
    for (unsigned i = 0; i < count; i++)
        for (auto name : norm_names)
            norm(layer_root(i) + name, true);
    final_norm = reinterpret_cast<float *>(
        upload({reinterpret_cast<const uint8_t *>(norms.data()), norms.size() * 4}));
    if (auto r = m.evict_mmap(); !r)
        throw r.error();
    // The upload staging buffer is gone before a backend reserves its own.
    if (is_exl)
        exl = std::make_unique<Exl3LinearBackend>(ctx);
    if (is_qat)
        qat = std::make_unique<QatLinearBackend>(ctx);
    for (unsigned i = 0; i < count; i++) {
        auto &l = layers[i];
        for (unsigned j = 0; j < 4; j++)
            l.norm[j] = final_norm + (1 + i * 4 + j) * 6656;
        for (unsigned j = 0; j < 8;) {
            auto name = layer_root(i) + linear_names[j];
            constexpr unsigned widths[] = {4096, 256, 256, 4096, 6656, 19968, 19968, 6656};
            auto k = j == 4 ? 4096u : j == 7 ? 19968u : 6656u;
            if (exl) {
                auto &t = m.exl3.at(name);
                if (t.n != widths[j] || t.k != k)
                    throw std::invalid_argument(name);
            }
            if (qat) {
                unsigned size = j == 0 ? 4 : j == 5 ? 2 : 1;
                std::vector<std::string> names;
                for (unsigned a = 0; a < size; a++) {
                    names.push_back(layer_root(i) + linear_names[j + a]);
                    auto &t = m.qat.at(names.back());
                    if (t.n != widths[j + a] || t.k != k)
                        throw std::invalid_argument(names.back());
                }
                l.linear[j] = qat->load(m, names);
                j += size;
            } else {
                if (exl)
                    l.linear[j] = exl->load(m, name);
                ++j;
            }
        }
    }
    if (qat)
        head = qat->load(m, std::array<std::string, 1>{"lm_head"});
    if (exl)
        head = exl->load(m, "lm_head");
    if ((qat || exl) && (head.in_features != 6656 || head.out_features != (qat ? v : (v + 127) / 128 * 128)))
        throw std::invalid_argument("lm_head shape");
}
} // namespace ce
