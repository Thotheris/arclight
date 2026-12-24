#include "model/glimmer_runner.hpp"
#include "model/commands.hpp"
#include "model/glimmer_ops.hpp"
#include "model/prefix_transfer.hpp"
#include "model/session_pool.hpp"
#include "quant/ref_cpu.hpp"
#include "serve/prefix_policy.hpp"
#if CE_ENABLE_TELEMETRY
#include "telemetry/live_tap.hpp"
#endif
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <set>

namespace ce {
using namespace model;
using namespace ze;
namespace {
constexpr unsigned H = 6656, F = 19968, Q = 4096, K = 256, batch = 32, prefill_batch = 1024;
using BF = uint16_t;
} // namespace
struct GlimmerRunner::Impl {
    GlimmerWeights &w;
    const PredictionOutput output;
    GlimmerOps ops{w.ctx};
    KvFormat format;
    KvCache owned;
    KvCache *kv = &owned;
    SessionPool *pool = nullptr;
    uint64_t slot = 0;
    PrefixCache *prefix = nullptr;
    uint32_t block_tokens = 256;
    PrefixWrite policy{};
    bool decoupled_short = true;
    PrefillStats stats;
    ScratchPlanner s{{}, batch};
    Commands cmd{*w.ctx};
    ZeBuffer buffer(size_t n, MemoryKind kind = MemoryKind::Device) {
        return take(ZeBuffer::allocate(w.ctx, n, kind));
    }
    ZeBuffer arena = buffer(s.bytes), ids = buffer(prefill_batch * 4, MemoryKind::HostPinned);
    ZeBuffer upload = buffer(sizeof(StepState), MemoryKind::HostPinned),
             device_step = buffer(sizeof(StepState));
    ZeBuffer readback = buffer(batch * top_count * sizeof(TopToken), MemoryKind::HostPinned);
    StepState *host = static_cast<StepState *>(upload.data());
    StepState *state = static_cast<StepState *>(device_step.data());
    // Wide prefill borrows a separate arena. Recorded decode graphs retain
    // their original addresses even across a sibling's first wide chunk.
    std::optional<std::pair<ScratchPlanner, ZeBuffer>> alternate;
    std::optional<ZeBuffer> features;
    DFlash2Drafter::Taps feature_rows(unsigned offset = 0) const {
        DFlash2Drafter::Taps result;
        for (unsigned j = 0; j < result.size(); ++j)
            result[j] = static_cast<BF *>(features->data()) + (j * prefill_batch + offset) * H;
        return result;
    }
    bool graph_enabled = true, pending_tree = false, large_arena = false;
    GraphBackend backend = GraphBackend::Auto;
#if CE_ENABLE_TELEMETRY
    using GraphKey = std::tuple<KvCache *, bool, unsigned, unsigned, unsigned>;
    LiveTap *live = nullptr;
    uint32_t live_slot = 0, sequence = 0;
    bool verification() const { return guard.plan() == TelemetryPlan::Verification; }
#else
    using GraphKey = std::tuple<KvCache *, bool, unsigned, unsigned>;
#endif
    std::map<GraphKey, std::unique_ptr<ZeRecordedGraph>> graphs;
    uint64_t graph_gen = 0;
    std::function<void()> retire_rounds;
    std::function<void(KvCache *)> retire_kv;
    void invalidate_graphs() {
        graphs.clear();
        invalidate_rounds();
    }
    void invalidate_rounds() {
        ++graph_gen;
        if (retire_rounds)
            retire_rounds();
    }
    std::set<KvCache *> borrowed;
    void retire(KvCache *cache) {
        // Per-cache eviction only: other sessions' graphs stay resident.
        if (retire_kv)
            retire_kv(cache);
        std::erase_if(graphs, [cache](const auto &entry) { return std::get<0>(entry.first) == cache; });
    }
    // Leading complete 16-row groups ending at or before E - ring_slots are
    // overwritten before any upcoming observation, so they need no commit.
    static uint32_t draft_skip(uint32_t start, uint32_t len, uint32_t earliest) {
        constexpr uint32_t ring = DFlash2Drafter::ring_slots;
        if (earliest <= ring)
            return 0;
        const uint32_t dead_end = earliest - ring;
        if (dead_end <= start)
            return 0;
        const uint32_t cand = std::min(len, dead_end - start);
        return cand - cand % DFlash2Drafter::block;
    }
    ze_command_list_handle_t recording{};
    auto list() const { return recording ? recording : cmd.get(); }
    void reserve_kv(unsigned end, unsigned rows) {
        if (!kv)
            throw std::logic_error("rebind offloaded session");
        if (end > kv->capacity())
            retire(kv);
        if (pool) {
            if (auto result = pool->reserve_session(slot, end, rows); !result)
                throw result.error();
        } else
            kv->reserve(end, rows);
    }
    void reserve(unsigned m) {
        reserve_kv(pos + m, m);
        if ((m > batch) != large_arena) {
            if (!alternate) {
                ScratchPlanner larger({}, prefill_batch, batch);
                alternate.emplace(larger, buffer(larger.bytes));
            }
            std::swap(s, alternate->first);
            std::swap(arena, alternate->second);
            large_arena = m > batch;
        }
    }
    template <class T> T *at(ScratchRange r) {
        return reinterpret_cast<T *>(static_cast<uint8_t *>(arena.data()) + r.offset);
    }
    uint32_t pos = 0;
    explicit Impl(GlimmerWeights &weights, KvFormat fmt, PredictionOutput mode)
        : w(weights), output(mode), format(fmt), owned(w.ctx, fmt) {
        if (const char *env = std::getenv("CE_SHORT_S4"))
            decoupled_short = std::string_view(env) != "0";
        *host = {};
    }
#if CE_ENABLE_TELEMETRY
    TelemetryGuard guard;
    Fault fault{};
    std::vector<Capture> taps;
    std::optional<ZeBuffer> stage, device;
    // Run A may retain whole BF16 matrices between streaming passes.
    uint64_t budget = 0;
    std::map<std::string, ZeBuffer> cache;
    void stream(const std::string &key, const BF *x, float *y, unsigned rows) {
        const auto &a = w.streamed->text.at(key + ".weight");
        const uint32_t n = a.shape.at(0), k = a.shape.at(1);
        if (auto it = cache.find(key); it != cache.end()) {
            ops.bf16_linear(list(), rows, x, static_cast<BF *>(it->second.data()), y, k, n, n);
            return;
        }
        std::optional<ZeBuffer> retained;
        if (a.bytes.size() <= budget && key != "lm_head")
            retained = buffer(a.bytes.size());
        constexpr unsigned limit = 16u << 20;
        if (!device) {
            stage = buffer(limit, MemoryKind::HostPinned);
            device = buffer(limit);
        }
        for (uint32_t first = 0; first < n;) {
            auto count = std::min(n - first, limit / (2 * k));
            auto size = count * k * 2;
            auto src = a.bytes.subspan(first * k * 2, size);
            auto dst = std::span(static_cast<uint8_t *>(stage->data()), size);
            std::vector<std::future<void>> reads;
            constexpr size_t stripe = 2u << 20;
            for (size_t off = 0; off < size; off += stripe) {
                auto len = std::min<size_t>(stripe, size - off);
                reads.emplace_back(std::async(std::launch::async, [this, src, dst, off, len] {
                    w.streamed->read_into(src.subspan(off, len), dst.subspan(off, len));
                }));
            }
            for (auto &read : reads)
                read.get();
            auto target = retained ? static_cast<BF *>(retained->data()) + first * k
                                   : static_cast<BF *>(device->data());
            cmd.copy(target, stage->data(), size);
            ops.bf16_linear(list(), rows, x, target, y + first, k, n, count);
            cmd.flush();
            first += count;
        }
        if (retained) {
            budget -= retained->size();
            cache.emplace(key, std::move(*retained));
        }
    }
    template <class T> void tap(uint32_t i, TapPoint point, T *p, size_t n) {
        if (!verification())
            return;
        auto &v = taps.emplace_back(i, pos, point, std::vector<float>(n)).values;
        if constexpr (std::is_same_v<T, float>) {
            cmd.copy(v.data(), p, n * 4);
            cmd.flush();
        } else {
            std::vector<BF> tmp(n);
            cmd.copy(tmp.data(), p, n * 2);
            cmd.flush();
            std::transform(tmp.begin(), tmp.end(), v.begin(), ref_cpu::from_bf16);
        }
    }
    void scale(float *p, size_t n, float factor) {
        std::vector<float> tmp(n);
        cmd.copy(tmp.data(), p, n * 4);
        cmd.flush();
        for (auto &x : tmp)
            x *= factor;
        cmd.copy(p, tmp.data(), n * 4);
        cmd.flush();
    }
#endif
    RotatedAct qat_input(ScratchRange a, unsigned rows, unsigned width) {
        return QatLinearBackend::bind_input(at<void>(a), a.bytes, rows, width);
    }
    void project(unsigned layer, unsigned first, unsigned count, ScratchPlanner::Input input, unsigned m,
                 std::initializer_list<float *> outputs, bool head = false, bool all = false,
                 bool qat_prequantized = false) {
        auto x = at<BF>(input.bf16) + (head && !all ? (m - 1) * H : 0);
        auto a = input.activation;
        auto rows = head && !all ? 1 : m;
        CommandQueue queue{list()};
        RotatedAct act{};
        for (unsigned j = first; j < first + count; ++j) {
            auto y = outputs.begin()[j - first];
#if CE_ENABLE_TELEMETRY
            if (w.streamed) {
                stream(head ? "lm_head" : layer_root(layer) + linear_names[j], x, y, rows);
                continue;
            }
#endif
            const auto &t = head ? w.head : w.layers[layer].linear[j];
            if (w.qat) {
                act = qat_input(a, rows, t.in_features);
                if (!qat_prequantized)
                    w.qat->prepare_input(x, rows, t.rot, t.preferred_domain, act, queue);
                w.qat->gemm(act, t, y, queue);
                break;
            }
            if (!act.data || act.domain != t.preferred_domain)
                act = Exl3LinearBackend::bind_input(at<void>(a), a.bytes, rows, t.in_features,
                                                    t.preferred_domain);
            w.exl->prepare_shared(x, t, act, queue);
            w.exl->gemm(act, t, y, queue);
        }
    }
    void embed(std::span<const uint32_t> tokens) {
        auto m = uint32_t(tokens.size());
        auto id =
            recording ? static_cast<int32_t *>(device_step.data()) : static_cast<int32_t *>(ids.data());
        auto res = at<BF>(s.residual);
        if (!recording)
            std::copy(tokens.begin(), tokens.end(), id);
#if CE_ENABLE_TELEMETRY
        if (w.streamed) {
            auto &src = w.streamed->text.at(std::string(text_root) + "embed_tokens.weight");
            std::vector<BF> rows(m * H);
            for (unsigned r = 0; r < m; r++)
                std::memcpy(rows.data() + r * H, src.bytes.data() + tokens[r] * H * 2, 2 * H);
            cmd.copy(res, rows.data(), rows.size() * 2);
            cmd.flush();
            ops.rmsnorm_scaleless(list(), m, res, res, H);
            return;
        }
#endif
        gather(list(), m, id, res, true);
    }
    void gather(ze_command_list_handle_t l, unsigned m, const int32_t *id, BF *res, bool norm) {
        if (w.qat)
            ops.embed_gather_qat_g256(l, m, static_cast<uint8_t *>(w.storage[0].data()),
                                      static_cast<BF *>(w.storage[1].data()),
                                      static_cast<BF *>(w.storage[2].data()), id, res, norm, w.vocab);
        else
            ops.embed_gather_bf16(l, m, static_cast<BF *>(w.storage[0].data()), id, res, norm, w.vocab);
    }
    void post(unsigned i, unsigned m, bool ffn, bool prequant_qat) {
        const auto &weights = w.layers[i].norm;
        auto post_w = weights[ffn ? 3 : 1];
        auto pre = ffn ? (i + 1 == w.layers.size() ? w.final_norm : w.layers[i + 1].norm[0]) : weights[2];
        auto x = at<float>(s.projection);
        auto hidden = at<BF>(s.hidden.bf16);
#if CE_ENABLE_TELEMETRY
        if (verification()) {
            // RMS(a*x,eps) = RMS(x,eps/a^2). Exercise the production seam
            // with the wrong epsilon without changing its ABI.
            if (i == 0 && !ffn && fault == Fault::PostEps)
                scale(x, m * H, std::sqrt(1.e-3f));
            // Replay the same fused kernel with a zero residual to capture
            // the isolated BF16 post-norm contribution before residual add.
            auto tmp = at<BF>(s.p3.gate);
            std::vector<BF> zeros(m * H);
            cmd.copy(tmp, zeros.data(), m * H * 2);
            ops.post_norm_res_pre_norm(list(), m, x, tmp, post_w, pre, hidden);
            tap(i, ffn ? TapPoint::PostFfnNorm : TapPoint::PostAttnNorm, tmp, m * H);
        }
#endif
        if (prequant_qat)
            ops.post_norm_res_pre_norm_qat(list(), x, at<BF>(s.residual), post_w, pre,
                                           qat_input(s.hidden.activation, m, H));
        else
            ops.post_norm_res_pre_norm(list(), m, x, at<BF>(s.residual), post_w, pre, hidden);
    }
    template <bool Batched>
    void layer(unsigned i, unsigned m, const WideTreePlan *tree, bool prefill, bool prequant_final,
               std::span<const BatchSlot> slots, bool kv_only = false, bool decoupled = false) {
        auto l = list();
        auto q = at<float>(s.p1.q), k = at<float>(s.p1.k), v = at<float>(s.p1.v),
             gate = at<float>(s.p1.gate);
        const bool fused_qat = w.qat && m <= batch;
        if (kv_only) {
            // Terminal Layer 51 on a nonpredicting chunk: only KV is read
            // later. QAT K/V are the contiguous 512 columns after Q in the
            // stacked tensor; EXL3 projects K and V directly.
            const float *ksrc = nullptr, *vsrc = nullptr;
            uint32_t kv_stride = 0;
            if (w.qat) {
                const auto &t = w.layers[i].linear[0];
                const uint32_t groups = t.in_features / 256;
                const auto *desc = static_cast<const FracQ4G256Desc *>(t.codec_desc);
                FracQ4G256Desc slice_desc{256, true,
                                          static_cast<const uint16_t *>(desc->corr_bf16) + size_t(4096) * groups,
                                          static_cast<const uint16_t *>(desc->weight_scale_f16) +
                                              size_t(4096) * groups};
                QuantTensor slice = t;
                slice.out_features = 512;
                slice.stream_ptr =
                    static_cast<const uint8_t *>(t.stream_ptr) + size_t(4096 / 16) * groups * 2048;
                slice.codec_desc = &slice_desc;
                auto act = qat_input(s.hidden.activation, m, t.in_features);
                CommandQueue queue{l};
                if (!fused_qat)
                    w.qat->prepare_input(at<BF>(s.hidden.bf16), m, t.rot, t.preferred_domain, act, queue);
                w.qat->gemm(act, slice, q, queue);
                ksrc = q;
                vsrc = q + 256;
                kv_stride = 512;
            } else {
                project(i, 1, 2, s.hidden, m, {k, v});
                ksrc = k;
                vsrc = v;
            }
            kv->store_kv_only(l, i, pos, m, ksrc, vsrc, kv_stride);
            kv->finish_kv_only();
            return;
        }
        project(i, 0, 4, s.hidden, m, {q, k, v, gate}, false, false, fused_qat);
        auto attn = at<float>(s.p2.output);
        // The stacked source and the dense query must not alias across rows.
        auto prepared = at<float>(s.projection);
        constexpr unsigned pitch = Q * 2 + K * 2;
        if (w.qat) {
            k = q + Q;
            v = k + K;
            gate = v + K;
        }
        [[maybe_unused]] const bool decoupled_attn = decoupled && w.qat && m > batch && !tree;
        if constexpr (Batched) {
            size_t offset = 0;
            for (const auto &b : slots) {
                auto rows = uint32_t(b.tokens.size());
                auto *qb = q + offset * (w.qat ? pitch : Q);
                auto *kb = w.qat ? qb + Q : k + offset * K;
                auto *vb = w.qat ? kb + K : v + offset * K;
                b.kv->prepare_qk_and_store(l, i, b.kv->length(i), rows, qb, kb, vb,
                                            prepared + offset * Q, b.tree, w.qat ? pitch : 0);
                b.kv->attend(l, attn + offset * Q);
                offset += rows;
            }
        } else if (recording)
            kv->record_step(l, i, m, host->split_k, state, q, k, v, prepared, attn, w.qat ? pitch : 0);
        else if (decoupled_attn) {
            // S4: all m rows already projected in one wide-linear pass above.
            // Advance KV ring/global cursors in <=32-row causal serial slices.
            for (uint32_t off = 0; off < m; off += batch) {
                const uint32_t rows = std::min<uint32_t>(batch, m - off);
                kv->prepare_qk_and_store(l, i, pos + off, rows, q + off * pitch, k + off * pitch,
                                         v + off * pitch, prepared + off * Q, nullptr, pitch, false);
                kv->attend(l, attn + off * Q);
            }
        } else
            kv->prepare_qk_and_store(l, i, pos, m, q, k, v, prepared, tree, w.qat ? pitch : 0, prefill);
#if CE_ENABLE_TELEMETRY
        if (i == 1 && fault == Fault::QScale)
            scale(prepared, m * Q, 1.f / 3.87f);
        tap(i, TapPoint::QPostScaleRope, prepared, m * Q);
#endif
        if constexpr (!Batched) {
            if (!recording && !decoupled_attn) kv->attend(l, attn);
        }
        auto gated = at<BF>(s.p2.gated.bf16);
        bool fuse_gate = fused_qat;
        const bool wide_prequant_gate = w.qat && m > batch;
#if CE_ENABLE_TELEMETRY
        if (i == 2 && fault == Fault::Gate) {
            std::vector<float> tmp(m * Q);
            cmd.copy(tmp.data(), attn, m * Q * 4);
            cmd.flush();
            std::vector<BF> y(m * Q);
            std::transform(tmp.begin(), tmp.end(), y.begin(), ref_cpu::to_bf16);
            cmd.copy(gated, y.data(), m * Q * 2);
            cmd.flush();
            fuse_gate = false;
        } else {
            // Verification needs the BF16 tap even when QAT consumes the fused output.
            if ((fused_qat || wide_prequant_gate) && verification())
                ops.attn_gate_apply(l, m, attn, gate, nullptr, gated, pitch);
#endif
            if (!fused_qat && !wide_prequant_gate)
                ops.attn_gate_apply(l, m, attn, gate, nullptr, gated, w.qat ? pitch : Q);
#if CE_ENABLE_TELEMETRY
        }
        tap(i, TapPoint::AttnPostGate, gated, m * Q);
#endif
        if (fuse_gate)
            ops.attn_gate_qat_prequant(l, attn, gate, nullptr, qat_input(s.p2.gated.activation, m, Q), pitch);
        else if (wide_prequant_gate)
            ops.attn_gate_qat_prequant_prefill(l, attn, gate, qat_input(s.p2.gated.activation, m, Q),
                                              pitch);
        project(i, 4, 1, s.p2.gated, m, {prepared}, false, false, fuse_gate || wide_prequant_gate);
        post(i, m, false, fused_qat);
        auto g = at<float>(s.p3.gate), u = at<float>(s.p3.up);
        project(i, 5, 2, s.hidden, m, {g, u}, false, false, fused_qat);
        const bool wide_prequant_mlp = w.qat && m > batch;
        if (fused_qat)
            ops.swiglu_qat_prequant(l, g, g + F, qat_input(s.p4.swiglu.activation, m, F), 2 * F);
        else if (wide_prequant_mlp)
            ops.swiglu_qat_prequant_prefill(l, g, g + F, qat_input(s.p4.swiglu.activation, m, F), 2 * F);
        else
            ops.swiglu_bf16(l, m, g, u, at<BF>(s.p4.swiglu.bf16), F);
        project(i, 7, 1, s.p4.swiglu, m, {prepared}, false, false, fused_qat || wide_prequant_mlp);
        const bool prequant_next = fused_qat && (i + 1 < w.layers.size() || prequant_final);
        post(i, m, true, prequant_next);
#if CE_ENABLE_TELEMETRY
        tap(i, TapPoint::MlpResidual, at<BF>(s.residual), m * H);
        if (live_slot) {
            if (auto dest = live->destination(live_slot, i))
                copy(dest, at<BF>(s.residual), H * sizeof(BF));
        }
#endif
    }
    template <bool Spec, bool Batched = false>
    void forward(std::span<const uint32_t> tokens, unsigned head_rows, const WideTreePlan *tree,
                 bool prefill = false, std::span<const BatchSlot> slots = {}, bool copy_readback = true,
                 bool greedy_top1 = false, bool decoupled = false) {
        auto m = uint32_t(tokens.size());

        embed(tokens);
#if CE_ENABLE_TELEMETRY
        tap(kTapNonBlockId, TapPoint::EmbedNorm, at<BF>(s.residual), m * H);
#endif
        const bool fused_qat = w.qat && m <= batch;
        if (fused_qat)
            ops.rmsnorm_weighted_qat(list(), at<BF>(s.residual), w.layers[0].norm[0],
                                     qat_input(s.hidden.activation, m, H), NormSite::InputLayernorm);
        else
            ops.rmsnorm_weighted(list(), m, at<BF>(s.residual), w.layers[0].norm[0], at<BF>(s.hidden.bf16),
                                 NormSite::InputLayernorm);
        // Any nonpredicting chunk (head_rows == 0) stores only KV at the
        // terminal global layer; the predicting chunk stays ordinary.
        bool kv_only = head_rows == 0 && !recording && w.layers.size() == 52 && (w.qat || w.exl) &&
                       (!w.qat || (w.layers.back().linear[0].out_features == 8704 &&
                                   w.layers.back().linear[0].in_features == 6656));
#if CE_ENABLE_TELEMETRY
        kv_only &= !verification() && !live_slot && !w.streamed;
#endif
        unsigned tap_index = 0;
        for (unsigned i = 0; i < w.layers.size(); i++) {
            layer<Batched>(i, m, tree, prefill, head_rows == m, slots,
                           kv_only && i + 1 == w.layers.size(), decoupled);
            if constexpr (Spec) {
                constexpr auto layers = DFlash2Drafter::tap_layers;
                if (tap_index < layers.size() && i == layers[tap_index]) {
                    auto dest = static_cast<BF *>(features->data()) + tap_index++ * prefill_batch * H;
                    copy(dest, at<BF>(s.residual), m * H * sizeof(BF));
                }
            }
        }
        if (!head_rows)
            return;
        auto raw = at<float>(s.head.logits);
        project(0, 0, 1, s.hidden, m, {raw}, true, head_rows > 1, fused_qat && head_rows == m);
        auto top = at<TopToken>(s.head.top);
        if (greedy_top1 || output == PredictionOutput::Argmax)
            ops.logit_softcap_top1(list(), head_rows, raw, at<TopToken>(s.head.partial), top, w.vocab,
                                   pitch());
        else
            ops.logit_softcap_topk64_cert(list(), head_rows, raw, at<TopToken>(s.head.partial), top,
                                          w.vocab, pitch());
        if (!copy_readback)
            return;
        if (output == PredictionOutput::Top64)
            copy(readback.data(), top, head_rows * top_count * sizeof(TopToken));
        else
            for (unsigned r = 0; r < head_rows; ++r)
                copy(static_cast<TopToken *>(readback.data()) + r, top + r * top_count, sizeof(TopToken));
    }
    uint32_t pitch() const { return w.head.out_features ? w.head.out_features : w.vocab; }
    void copy(void *dst, const void *src, size_t bytes) {
        if (auto rc =
                w.ctx->api().zeCommandListAppendMemoryCopy(list(), dst, src, bytes, nullptr, 0, nullptr))
            throw ze_error("runner copy", rc);
    }
    template <bool Spec> void replay(std::span<const uint32_t> tokens, const WideTreePlan *tree) {
        unsigned m = tokens.size();
        // Empty partitions have zero mass and merge skips them. Rounding the
        // grid up does not change any nonempty partition's reduction order.
        auto splits = std::bit_ceil(std::clamp((pos + m + 15) / 16, 16u, 128u));
        *host = {};
        host->m = m;
        host->pos = pos;
        host->tree_mode = tree != nullptr && m > 1;
        host->split_k = splits;
        for (unsigned i = 0; i < m; ++i) {
            host->token_ids[i] = tokens[i];
            host->depths[i] = tree ? tree->depth[i] : i;
            host->parent[i] = tree ? tree->parent[i] : -1;
        }
#if CE_ENABLE_TELEMETRY
        auto &graph = graphs[{kv, Spec, m, splits, live_slot}];
#else
        auto &graph = graphs[{kv, Spec, m, splits}];
#endif
        if (!graph) {
            auto record = [&](GraphBackend kind) {
                auto next = std::make_unique<ZeRecordedGraph>(w.ctx, kind);
                recording = next->list();
                try {
                    copy(state, host, step_upload_bytes);
                    if (m > 1)
                        kv->expand_step(list(), state);
                    forward<Spec>(tokens, m, nullptr);
                    next->close();
                } catch (...) {
                    recording = nullptr;
                    throw;
                }
                recording = nullptr;
                return next;
            };
            // Some loaders advertise capture but reject individual commands
            // during instantiation. A failed recording has no KV side effects.
            // Never retry a submission that might already have executed.
            try {
                graph = record(backend);
            } catch (const Error &) {
                if (backend != GraphBackend::Auto)
                    throw;
                graph = record(GraphBackend::Regular);
            }
        }
        graph->replay();
        kv->publish_step(w.layers.size(), pos, m, tree);
    }
    template <bool Spec = false>
    std::vector<Prediction> run(std::span<const uint32_t> tokens, unsigned rows, bool full,
                                const WideTreePlan *tree = nullptr, bool prefill = false,
                                bool decoupled = false) {
        auto m = uint32_t(tokens.size());
        reserve(m);
        if (prefill || m > batch) kv->reserve_prefill_tiles();
        bool replayable = graph_enabled && !prefill && !decoupled && rows == m && m <= batch;
#if CE_ENABLE_TELEMETRY
        replayable &= !w.streamed && !verification();
        full |= verification();
#endif
        if (replayable)
            replay<Spec>(tokens, tree);
        else
            forward<Spec>(tokens, rows, tree, prefill, {}, true, false, decoupled);
        std::vector<Prediction> results(rows);
        if (rows && full) {
            auto raw = at<float>(s.head.logits);
            ops.logit_softcap_fp32(list(), rows, raw, raw, pitch());
            for (unsigned i = 0; i < rows; ++i) {
                results[i].logits.resize(w.vocab);
                cmd.copy(results[i].logits.data(), raw + i * pitch(), w.vocab * 4);
            }
        }
        if (!replayable || full)
            cmd.flush();
        auto count = output == PredictionOutput::Top64 ? top_count : 1u;
        for (unsigned i = 0; i < rows; ++i)
            std::copy_n(static_cast<TopToken *>(readback.data()) + i * count, count,
                        results[i].top.begin());
#if CE_ENABLE_TELEMETRY
        if (rows && verification())
            taps.push_back(
                {kTapNonBlockId, pos + m - 1, TapPoint::LogitsSoftcapped, results.back().logits});
#endif
        pending_tree = tree != nullptr;
        if (!pending_tree)
            pos += m;
        return results;
    }
    void validate(std::span<const uint32_t> tokens) const {
        if (pending_tree || tokens.empty() || tokens.size() > KvCache::context_limit - pos ||
            std::any_of(tokens.begin(), tokens.end(), [&](auto t) { return t >= w.vocab; }))
            throw std::invalid_argument("invalid token span or pending tree");
    }
    bool wide_prefill() const {
#if CE_ENABLE_TELEMETRY
        if (w.streamed || verification())
            return false;
#endif
        if (w.qat)
            return true;
        for (const auto &l : w.layers)
            for (const auto &t : l.linear)
                if (t.preferred_domain != ComputeDomain::A8_W8_XMX)
                    return false;
        return true;
    }
};

GlimmerRunner::GlimmerRunner(GlimmerWeights &w, KvFormat fmt, PredictionOutput output)
    : impl(std::make_unique<Impl>(w, fmt, output)) {}
GlimmerRunner::~GlimmerRunner() {
    for (auto *cache : impl->borrowed)
        cache->invalidate = {};
}
void GlimmerRunner::bind_session(SessionPool *pool, uint64_t id) {
    auto &p = *impl;
    if (p.pending_tree)
        throw std::logic_error("unfinished target tree");
    auto *next = pool ? take(pool->get_kv(id)) : &p.owned;
    if (!next->compatible(p.w.ctx.get(), p.format) || (next->invalidate && !p.borrowed.contains(next)))
        throw std::invalid_argument("incompatible or occupied session");
    for (unsigned i = 0; i < p.w.layers.size(); ++i)
        if (next->length(i) != next->length(0))
            throw std::invalid_argument("incomplete session");
    // Binding another session must not retire graphs keyed to other caches.
    p.pool = pool;
    p.slot = id;
    p.kv = next;
    p.pos = next->length(0);
#if CE_ENABLE_TELEMETRY
    next->force_global_rope = p.fault == Fault::GlobalRope;
#endif
    if (pool && p.borrowed.insert(next).second)
        next->invalidate = [&p, next](KvCache::Change change) {
            p.retire(next);
            if (change == KvCache::Change::Destroyed)
                p.borrowed.erase(next);
            if (p.kv != next) return;
            if (change == KvCache::Change::Destroyed)
                p.kv = nullptr;
            if (change == KvCache::Change::Imported)
                p.pos = p.kv->length(0);
            if (change != KvCache::Change::Buffers)
                p.pending_tree = false;
        };
}
void GlimmerRunner::set_prefix_cache(PrefixCache *cache, uint32_t block, PrefixWrite policy) {
    if (cache && (!block || impl->w.checkpoint_id.empty()))
        throw std::invalid_argument("prefix caching requires checkpoint identity and block size");
    impl->prefix = cache;
    impl->block_tokens = block;
    impl->policy = policy;
    impl->stats = {};
}
PrefillStats GlimmerRunner::last_prefill() const { return impl->stats; }
void GlimmerRunner::reset() {
    if (!impl->kv)
        throw std::logic_error("rebind offloaded session");
    impl->kv->rollback(0);
    impl->pos = 0;
    impl->pending_tree = false;
#if CE_ENABLE_TELEMETRY
    impl->taps.clear();
    ++impl->sequence;
#endif
}
Prediction GlimmerRunner::prefill(std::span<const uint32_t> tokens, bool full) {
    if (impl->prefix && !impl->pos)
        return cached_prefill(tokens, full, nullptr);
    return forward_tokens(tokens, impl->pos, full);
}
Prediction GlimmerRunner::decode_step(uint32_t token, bool full) {
#if CE_ENABLE_TELEMETRY
    if (impl->guard.plan() == TelemetryPlan::LiveSample) {
        struct Scope {
            uint32_t &slot;
            ~Scope() { slot = 0; }
        } clear{impl->live_slot};
        const auto pos = impl->pos;
        impl->live_slot = impl->live->reserve();
        auto pred = forward_tokens({&token, 1}, pos, full);
        impl->live->commit(impl->live_slot, impl->sequence, pos, token);
        return pred;
    }
#endif
    return forward_tokens({&token, 1}, impl->pos, full);
}
Prediction GlimmerRunner::forward_tokens(std::span<const uint32_t> tokens, uint32_t pos, bool full) {
    if (pos != impl->pos)
        throw std::invalid_argument("position mismatch");
    impl->validate(tokens);
    // S4: QAT prompts < 512 run one wide-linear pass with serial attention
    // slices when enabled; otherwise Phase 3 serial 32-row chunk math.
    const bool dpas = tokens.size() >= 512 && impl->wide_prefill();
    const unsigned chunk =
        dpas ? prefill_batch
             : (tokens.size() > batch && supports_decoupled_short_prefill()
                    ? uint32_t(std::min(tokens.size(), size_t(512)))
                    : batch);
    const bool s4 = !dpas && chunk > batch;
    while (tokens.size() > chunk) {
        impl->run(tokens.first(chunk), 0, false, nullptr, false, s4);
        tokens = tokens.subspan(chunk);
    }
    return std::move(impl->run(tokens, 1, full, nullptr, dpas, s4).front());
}
bool GlimmerRunner::supports_wide_prefill() const { return impl->wide_prefill(); }
void GlimmerRunner::set_decoupled_short_prefill(bool enabled) { impl->decoupled_short = enabled; }
bool GlimmerRunner::supports_decoupled_short_prefill() const {
    return impl->decoupled_short && impl->w.qat && impl->wide_prefill();
}
Prediction GlimmerRunner::prefill_chunk(std::span<const uint32_t> chunk, bool wide, bool predict,
                                        bool full, DFlash2Drafter *draft, uint32_t draft_earliest) {
    auto &p = *impl;
    const size_t max_rows = wide ? prefill_batch
                                 : (supports_decoupled_short_prefill() ? 512u : batch);
    if (!p.kv || chunk.size() > max_rows || (wide && !p.wide_prefill()) ||
        (draft && (!p.features || draft->length() != p.kv->length(0))))
        throw std::invalid_argument("invalid prefill chunk or draft cursor");
    p.pos = p.kv->length(0);
    p.validate(chunk);
    const uint32_t start = p.pos;
    const uint32_t len = uint32_t(chunk.size());
    const uint32_t earliest = draft_earliest == UINT32_MAX ? start + len : draft_earliest;
    const uint32_t skip = draft ? Impl::draft_skip(start, len, earliest) : 0;
    const bool dec = !wide && supports_decoupled_short_prefill();
    auto rows = (draft && skip < len)
                    ? p.run<true>(chunk, predict, full, nullptr, wide, dec)
                    : draft ? p.run<false>(chunk, predict, full, nullptr, wide, dec)
                            : p.run(chunk, predict, full, nullptr, wide, dec);
    if (draft) {
        if (skip)
            draft->skip_dead_commit(skip);
        if (skip < len)
            draft->commit_contiguous(p.feature_rows(skip), len - skip);
    }
    return predict ? std::move(rows.front()) : Prediction{};
}

DFlash2Drafter::Taps GlimmerRunner::tap_rows(uint32_t offset) const {
    if (!impl->features || offset >= prefill_batch)
        throw std::invalid_argument("invalid feature slice");
    return impl->feature_rows(offset);
}

std::vector<Prediction> GlimmerRunner::batch_forward(std::span<const BatchSlot> slots, bool capture) {
    auto &p = *impl;
    if (slots.empty() || p.pending_tree || (capture && !p.features))
        throw std::invalid_argument("invalid batch state");
    std::array<uint32_t, batch> flat;
    unsigned m = 0;
    for (const auto &b : slots) {
        if (!b.kv || !b.kv->compatible(p.w.ctx.get(), p.format) ||
            (b.kv->invalidate && !p.borrowed.contains(b.kv)) ||
            !b.kv->ready_for_batch(p.w.layers.size()) ||
            (b.pool && take(b.pool->get_kv(b.session_id)) != b.kv) ||
            b.tokens.empty() || b.tokens.size() > batch - m ||
            std::any_of(b.tokens.begin(), b.tokens.end(), [&](auto t) { return t >= p.w.vocab; }) ||
            (b.tree && (b.tree->m != b.tokens.size() || !b.tree->validate())))
            throw std::invalid_argument("invalid batch slot");
        for (const auto &other : slots) {
            if (&other == &b) break;
            if (other.kv == b.kv) throw std::invalid_argument("duplicate batch cache");
        }
        std::copy(b.tokens.begin(), b.tokens.end(), flat.begin() + m);
        m += b.tokens.size();
    }
    std::vector<Prediction> results(m);
    unsigned offset = 0;
    for (const auto &b : slots) {
        auto rows = uint32_t(b.tokens.size());
        auto end = b.kv->length(0) + rows;
        if (b.pool) {
            if (auto rc = b.pool->reserve_session(b.session_id, end, rows); !rc) throw rc.error();
        } else {
            if (b.kv == &p.owned && end > b.kv->capacity()) p.retire(b.kv);
            b.kv->reserve(end, rows);
        }
        if (b.full_logits)
            for (unsigned r = 0; r < rows; ++r) results[offset + r].logits.resize(p.w.vocab);
        offset += rows;
    }

    auto tokens = std::span(flat).first(m);
    if (capture)
        p.forward<true, true>(tokens, m, nullptr, false, slots);
    else
        p.forward<false, true>(tokens, m, nullptr, false, slots);
    offset = 0;
    for (const auto &b : slots) {
        if (b.full_logits) {
            auto *raw = p.at<float>(p.s.head.logits) + offset * p.pitch();
            p.ops.logit_softcap_fp32(p.list(), b.tokens.size(), raw, raw, p.pitch());
            for (unsigned r = 0; r < b.tokens.size(); ++r)
                p.cmd.copy(results[offset + r].logits.data(), raw + r * p.pitch(), p.w.vocab * 4);
        }
        offset += b.tokens.size();
    }
    p.cmd.flush();
    auto count = p.output == PredictionOutput::Top64 ? top_count : 1u;
    for (unsigned i = 0; i < m; ++i)
        std::copy_n(static_cast<TopToken *>(p.readback.data()) + i * count, count, results[i].top.begin());
    return results;
}

void GlimmerRunner::commit_slot_tree(KvCache &cache, uint32_t pos, std::span<const uint8_t> path) {
    if (!cache.compatible(impl->w.ctx.get(), impl->format))
        throw std::invalid_argument("incompatible batch cache");
    cache.compact_accepted_path(impl->cmd.get(), pos, path, path.size());
    impl->cmd.flush();
}

void GlimmerRunner::commit_slot_trees(std::span<const SlotCommit> commits) {
    bool pending = false;
    for (const auto &c : commits) {
        if (!c.kv || !c.kv->compatible(impl->w.ctx.get(), impl->format))
            throw std::invalid_argument("incompatible batch cache");
        if (c.is_tree) {
            c.kv->compact_accepted_path(impl->cmd.get(), c.pos, c.path, c.path.size());
            pending = true;
        } else
            c.kv->rollback(c.pos + c.path.size());
    }
    if (pending)
        impl->cmd.flush();
}

void GlimmerRunner::set_graph(bool enabled, GraphBackend backend) {
    if (impl->backend != backend)
        impl->invalidate_graphs();
    impl->backend = backend;
    impl->graph_enabled = enabled;
}
std::vector<Prediction> GlimmerRunner::verify_rows(std::span<const uint32_t> tokens, bool full) {
    impl->validate(tokens);
    if (tokens.size() > batch)
        throw std::invalid_argument("verify width");
    return impl->run(tokens, tokens.size(), full);
}
std::vector<Prediction> GlimmerRunner::verify_rows(const WideTreePlan &tree, bool full) {
    if (!tree.validate())
        throw std::invalid_argument("invalid verify tree");
    std::array<uint32_t, batch> ids{};
    std::copy_n(tree.tokens, tree.m, ids.begin());
    auto tokens = std::span(ids).first(tree.m);
    impl->validate(tokens);
    return impl->run(tokens, tree.m, full, &tree);
}
void GlimmerRunner::commit_path(std::span<const uint8_t> path) {
    if (!impl->pending_tree || !impl->kv)
        throw std::logic_error("no pending tree");
    impl->kv->compact_accepted_path(impl->cmd.get(), impl->pos, path, path.size());
    impl->cmd.flush();
    impl->pos += path.size();
    impl->pending_tree = false;
}
bool GlimmerRunner::graph_enabled() const { return impl->graph_enabled; }
PredictionOutput GlimmerRunner::output() const { return impl->output; }
GraphBackend GlimmerRunner::graph_backend() const { return impl->backend; }
uint64_t GlimmerRunner::graph_generation() const { return impl->graph_gen; }
void GlimmerRunner::on_graph_invalidation(std::function<void()> retire) {
    impl->retire_rounds = std::move(retire);
}
void GlimmerRunner::on_kv_retire(std::function<void(KvCache *)> retire) {
    impl->retire_kv = std::move(retire);
}
const KvCache *GlimmerRunner::bound_kv() const { return impl->kv; }
uint64_t GlimmerRunner::bound_kv_generation() const {
    return impl->kv ? impl->kv->buffer_generation() : 0;
}
#if CE_ENABLE_TELEMETRY
bool GlimmerRunner::is_telemetry_active() const {
    return impl->w.streamed || impl->guard.plan() != TelemetryPlan::Production;
}
#endif
void GlimmerRunner::reserve_for_spec(uint32_t pos, uint32_t m) {
    if (impl->pending_tree || pos != impl->pos || !m || m > batch || m > KvCache::context_limit - pos)
        throw std::invalid_argument("invalid speculative round");
    impl->reserve(m);
}
StepState *GlimmerRunner::device_step_state() { return impl->state; }
const TopToken *GlimmerRunner::device_head_top() const { return impl->at<TopToken>(impl->s.head.top); }
DFlash2Drafter::Taps GlimmerRunner::spec_feature_taps() const { return impl->feature_rows(); }
const uint64_t *GlimmerRunner::kv_layer_table() const { return impl->kv->device_layer_table(); }
uint32_t GlimmerRunner::kv_global_slot_words() const { return impl->kv->global_slot_words(); }

void GlimmerRunner::record_spec_verify(ze_command_list_handle_t list, uint32_t m, uint32_t splits,
                                       bool greedy_top1) {
    auto &p = *impl;
    struct Restore {
        Impl &p;
        ze_command_list_handle_t list;
        uint32_t splits;
        ~Restore() {
            p.recording = list;
            p.host->split_k = splits;
        }
    } restore{p, p.recording, p.host->split_k};
    p.recording = list;
    p.host->split_k = splits;
    // Recording uses the device StepState for IDs. Only the span length matters.
    std::array<uint32_t, batch> ids{};
    p.forward<true>(std::span(ids).first(m), m, nullptr, false, {}, false, greedy_top1);
}
void GlimmerRunner::publish_spec_round(uint32_t m, uint32_t keep) {
    impl->kv->publish_committed_tree_step(impl->w.layers.size(), impl->pos, m, keep);
    impl->pos += keep;
    impl->pending_tree = false;
}

DFlash2Drafter::Target GlimmerRunner::drafter_target() {
    auto &p = *impl;
    if (p.w.vocab != 202048 || p.w.layers.size() != 52 || (!p.w.qat && !p.w.exl))
        throw std::invalid_argument("DFlash requires a full quantized target");
    if (!p.features)
        p.features.emplace(p.buffer(DFlash2Drafter::tap_layers.size() * prefill_batch * H * sizeof(BF)));
    return {[&p](auto list, uint32_t rows, const int32_t *ids, BF *out) {
                p.gather(list, rows, ids, out, false);
            },
            [&p](auto list, uint32_t rows, const BF *x, float *out) {
                // Proposal and target lists execute synchronously. Rebind the
                // target activation scratch after any prefill arena growth.
                auto a = p.s.hidden.activation;
                auto &t = p.w.head;
                auto act = p.w.qat ? QatLinearBackend::bind_input(p.at<void>(a), a.bytes, rows, H)
                                   : Exl3LinearBackend::bind_input(p.at<void>(a), a.bytes, rows, H,
                                                                   t.preferred_domain);
                CommandQueue q{list};
                ILinearKernel &backend = p.w.qat ? static_cast<ILinearKernel &>(*p.w.qat)
                                                 : static_cast<ILinearKernel &>(*p.w.exl);
                backend.prepare_input(x, rows, t.rot, t.preferred_domain, act, q);
                backend.gemm(act, t, out, q);
            },
            p.pitch()};
}
Prediction GlimmerRunner::cached_prefill(std::span<const uint32_t> tokens, bool full, DFlash2Drafter *d) {
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    auto &p = *impl;
    p.validate(tokens);
    p.stats = {};
#if CE_ENABLE_TELEMETRY
    if (p.verification() || p.w.streamed)
        throw std::invalid_argument("prefix caching requires production quantized execution");
#endif
    // Keep DPAS rounding for even a one-row tail. Short prompts use a
    // separate namespace since their serial attention rounds differently.
    const bool wide = tokens.size() >= 512 && p.wide_prefill();
    const uint32_t chunk = wide ? prefill_batch : batch;
    const uint32_t n = uint32_t(tokens.size());
    PrefixFingerprint fp{p.w.checkpoint_id + (wide ? "/dpas" : "/serial"), p.w.head.format,
                         p.format, bool(d), d ? d->identity() : "", p.block_tokens};
    // Full-vocab logits and N-1 probes restore at most N-1. Bounded top-64
    // sampling may restore a full N-token endpoint with a stored prediction
    // and draw the first token on host with zero GPU forward passes.
    auto start = Clock::now();
    auto restore_hit = [&](const PrefixCache::LookupHit &hit) {
        p.retire(p.kv);
        p.reserve_kv(hit.matched_tokens, 0);
        restore_prefix(*hit.snapshot, *p.kv, d, p.w.layers.size());
        p.pos = hit.matched_tokens;
        p.stats = {p.pos, hit.from_spill, ms(start), 0};
    };
    const uint32_t probe = serve::prefix_probe_length(n, full);
    if (probe) {
        auto hit = take(p.prefix->lookup_longest(fp, tokens.first(probe)));
        if (hit && !full && hit->matched_tokens == n && hit->snapshot->has_prediction) {
            const auto pred_top = hit->snapshot->prediction_top;
            restore_hit(*hit);
            Prediction pred{};
            if (p.output == PredictionOutput::Argmax) {
                pred.top.fill(TopToken{});
                pred.top[0] = pred_top[0];
            } else {
                pred.top = pred_top;
            }
            return pred;
        }
        if (hit && serve::prefix_retry_previous(n, full, hit->matched_tokens,
                                                hit->snapshot->has_prediction))
            // Full-length hit without prediction: fall back to probing N-1.
            hit = n > 1 ? take(p.prefix->lookup_longest(fp, tokens.first(n - 1))) : std::nullopt;
        if (hit) restore_hit(*hit);
    }
    auto insert_at = [&](uint32_t end, const Prediction *pred) {
        auto snap = capture_prefix(fp, tokens.first(end), *p.kv, d);
        if (pred && p.output == PredictionOutput::Top64) {
            snap.has_prediction = true;
            snap.prediction_top = pred->top;
        }
        auto result = p.prefix->insert(std::move(snap));
        if (!result && result.error().code != ErrorCode::OutOfMemory)
            throw result.error();
    };
    const auto policy = p.policy == PrefixWrite::ReadOnly    ? serve::PrefixWritePolicy::ReadOnly
                        : p.policy == PrefixWrite::Boundary ? serve::PrefixWritePolicy::BoundaryOnly
                                                           : serve::PrefixWritePolicy::RepeatAndBoundary;
    // Dead-row skip bounds: plan.draft_earliest is the next checkpoint visible
    // to an observation (or later live decode positions).
    Prediction pred;
    while (p.pos < n) {
        const auto plan =
            serve::plan_prefix_chunk(p.pos, n, p.block_tokens, chunk, policy, full);
        const uint32_t pos = p.pos, end = plan.end, len = end - pos;
        auto part = tokens.subspan(pos, len);
        const bool final = end == n;
        const uint32_t skip = d ? Impl::draft_skip(pos, len, plan.draft_earliest) : 0;
        const auto t0 = Clock::now();
        auto result = (d && skip < len) ? p.run<true>(part, final, full, nullptr, wide)
                      : d               ? p.run<false>(part, final, full, nullptr, wide)
                                        : p.run(part, final, full, nullptr, wide);
        if (d) {
            if (skip)
                d->skip_dead_commit(skip);
            if (skip < len)
                d->commit_contiguous(p.feature_rows(skip), len - skip);
        }
        p.stats.suffix_prefill_ms += ms(t0);
        if (final)
            pred = std::move(result.front());
        // Full-logit probes hit N-1; keep that entry when full logits are
        // requested. Bounded sampling skips redundant N-1 and saves N.
        if (plan.save == serve::PrefixCheckpointSave::FullEndpoint)
            insert_at(end, &pred);
        else if (plan.save != serve::PrefixCheckpointSave::None)
            insert_at(end, nullptr);
    }
    return pred;
}

Prediction GlimmerRunner::spec_prefill(std::span<const uint32_t> tokens, bool full, DFlash2Drafter &d) {
    if (impl->prefix)
        return cached_prefill(tokens, full, &d);
    impl->validate(tokens);
    unsigned chunk = tokens.size() >= 512 && impl->wide_prefill() ? prefill_batch : batch;
    const uint32_t earliest = uint32_t(tokens.size());
    while (true) {
        auto block = tokens.first(std::min<size_t>(chunk, tokens.size()));
        tokens = tokens.subspan(block.size());
        const uint32_t start = impl->pos, len = uint32_t(block.size());
        const uint32_t skip = Impl::draft_skip(start, len, earliest);
        auto rows = skip < len ? impl->run<true>(block, tokens.empty(), full, nullptr, chunk > batch)
                               : impl->run<false>(block, tokens.empty(), full, nullptr, chunk > batch);
        if (skip)
            d.skip_dead_commit(skip);
        if (skip < len)
            d.commit_contiguous(impl->feature_rows(skip), len - skip);
        if (tokens.empty())
            return std::move(rows.front());
    }
}
std::vector<Prediction> GlimmerRunner::spec_verify(std::span<const uint32_t> ids, bool full,
                                                   const WideTreePlan *tree) {
    impl->validate(ids);
    if (!impl->features || ids.size() > batch || (tree && (ids.size() != tree->m || !tree->validate())))
        throw std::invalid_argument("invalid speculative batch");
    return impl->run<true>(ids, ids.size(), full, tree);
}
void GlimmerRunner::spec_commit(DFlash2Drafter &d, uint32_t rows, std::span<const uint8_t> path,
                                bool linear) {
    if (!impl->kv)
        throw std::logic_error("rebind offloaded session");
    if (linear) {
        auto end = d.length() + path.size();
        impl->kv->rollback(end);
        impl->pos = end;
    } else
        commit_path(path);
    d.commit(impl->feature_rows(), rows, path);
    if (impl->pos != d.length())
        throw std::logic_error("speculative cursor mismatch");
}
#if CE_ENABLE_TELEMETRY
void GlimmerRunner::set_stream_cache_budget(uint64_t bytes) {
    if (!impl->w.streamed || impl->pos || !impl->cache.empty())
        throw std::invalid_argument("expected fresh BF16 runner");
    impl->budget = bytes;
}
void GlimmerRunner::set_live_tap(LiveTap *tap) {
    if (tap) {
        if (impl->w.streamed || impl->w.layers.size() != 52 || impl->features)
            throw std::invalid_argument("live taps require a serial quantized target");
        tap->bind(impl->w.ctx);
    }
    if (tap != impl->live)
        impl->invalidate_graphs();
    impl->live = tap;
    set_plan(tap ? TelemetryPlan::LiveSample : TelemetryPlan::Production);
}
void GlimmerRunner::set_plan(TelemetryPlan plan, Fault fault) {
    if ((plan != TelemetryPlan::Production && plan != TelemetryPlan::Verification &&
         !(plan == TelemetryPlan::LiveSample && impl->live)) ||
        (plan != TelemetryPlan::Verification && fault != Fault::None))
        throw std::invalid_argument("incompatible verification plan");
    impl->guard.set_plan(plan);
    impl->fault = fault;
    if (impl->kv)
        impl->kv->force_global_rope = fault == Fault::GlobalRope;
}
const std::vector<Capture> &GlimmerRunner::captures() const {
    return impl->taps;
}
#endif
} // namespace ce
