#include "model/spec_runner.hpp"
#include "model/kv_cache.hpp"
#include "model/session_pool.hpp"
#include "model/commands.hpp"
#include "model/dflash_kernels.hpp"
#include "spec_round.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>

namespace ce {
using namespace ze;
struct FusedSpecRound::Round {
    model::draft::DFlashKernels gpu;
    ZeBuffer upload, state, result, readback;
    DeviceRoundState *host = static_cast<DeviceRoundState *>(upload.data());
    DeviceRoundState *rs = static_cast<DeviceRoundState *>(state.data());
    DeviceRoundResult *rr = static_cast<DeviceRoundResult *>(result.data());
    DeviceRoundResult *out = static_cast<DeviceRoundResult *>(readback.data());
    uint64_t generation = 0;
    // greedy_top1 selects the TOP=1 LM-head reduction graph. Drafter instance
    // and s1a mode are baked into recorded dispatch/buffers, so both key the graph.
    using GraphKey = std::tuple<const KvCache *, uint64_t, uint32_t, uint32_t, uint32_t, bool,
                               const DFlash2Drafter *, bool>;
    std::map<GraphKey, std::unique_ptr<ZeRecordedGraph>> graphs;

    explicit Round(const std::shared_ptr<ZeContext> &ctx)
        : gpu(*ctx, xpu::spec_round,
              {"dflash_tree_to_step_state", "dflash_verify_tree", "kv_compact_all"}),
          upload(model::take(ZeBuffer::allocate(ctx, sizeof(DeviceRoundState), MemoryKind::HostPinned))),
          state(model::take(ZeBuffer::allocate(ctx, sizeof(DeviceRoundState)))),
          result(model::take(ZeBuffer::allocate(ctx, sizeof(DeviceRoundResult)))),
          readback(
              model::take(ZeBuffer::allocate(ctx, sizeof(DeviceRoundResult), MemoryKind::HostPinned))) {
        gpu.indirect_device("kv_compact_all");
    }
};
SpecRunner::~SpecRunner() = default;
namespace {
bool eos(int32_t id) {
    return id == 200001 || id == 200008;
}
} // namespace
SpecRunner::SpecRunner(GlimmerWeights &weights, KvFormat kv, const std::filesystem::path &path,
                       bool graph, bool keep_draft_bf16, GraphBackend backend)
    : target(weights, kv),
      drafter(weights.ctx, path, keep_draft_bf16, weights.head.format), shared(target.drafter_target()),
      fused(weights.ctx, target) {
    target.set_graph(graph, backend);
}
void FusedSpecRound::clear() {
    if (round) round->graphs.clear();
}
void FusedSpecRound::evict_kv(const KvCache *kv) {
    if (!round)
        return;
    std::erase_if(round->graphs, [kv](const auto &entry) { return std::get<0>(entry.first) == kv; });
}
void FusedSpecRound::evict_draft_context(uint32_t ctx_id) {
    if (!round)
        return;
    std::erase_if(round->graphs,
                  [ctx_id](const auto &entry) { return std::get<2>(entry.first) == ctx_id; });
}
FusedSpecRound::~FusedSpecRound() {
    target.on_graph_invalidation({});
    target.on_kv_retire({});
}
FusedSpecRound::FusedSpecRound(std::shared_ptr<ZeContext> context, GlimmerRunner &runner)
    : ctx(std::move(context)), target(runner) {
    // Global invalidation (backend/live-tap change) clears every graph;
    // a single cache retiring evicts only graphs keyed to that cache.
    // run() rechecks the KV generation after reserve before every lookup.
    target.on_graph_invalidation([this] {
        if (round)
            round->graphs.clear();
    });
    target.on_kv_retire([this](KvCache *kv) { evict_kv(kv); });
}

void SpecRunner::bind_session(SessionPool *pool, uint64_t id) {
    if (phase == Phase::Verify || phase == Phase::Commit)
        throw std::logic_error("unfinished speculative round");
    target.bind_session(pool, id);
    bound_pool = pool;
    session_id = pool ? id : 0;
    phase = Phase::Idle;
}
SpecSession SpecRunner::suspend() {
    if (!session_id || phase != Phase::Draft)
        throw std::logic_error("missing committed session");
    SpecSession state{bound_pool,        session_id, drafter.export_context(),
                      std::move(suffix), options,    anchor};
    bind_session();
    return state;
}
void SpecRunner::resume(SessionPool &pool, SpecSession &&state) {
    if (state.pool != &pool || model::take(pool.get_kv(state.id))->length(0) != state.context.length)
        throw std::invalid_argument("session context mismatch");
    bind_session(&pool, state.id);
    drafter.import_context(state.context);
    suffix = std::move(state.suffix);
    options = state.options;
    anchor = state.anchor;
    phase = Phase::Draft;
}

int32_t SpecRunner::prefill(std::span<const uint32_t> ids, SpecOptions opt, Prediction *boundary) {
    if (opt.draft.width > 31 || opt.draft.width % 8 != 7 || !std::isfinite(opt.draft.tree_temp) ||
        opt.draft.tree_temp <= 0 || !std::isfinite(opt.draft.ze_beta) || opt.draft.ze_beta < 0 ||
        (opt.draft.scoring != TreeScoringMode::BestFirstTemp &&
         opt.draft.scoring != TreeScoringMode::ZeroEntropyGumbel))
        throw std::invalid_argument("invalid tree width or temperature");
    phase = Phase::Idle;
    target.reset();
    drafter.reset();
    suffix.clear();
    options = opt;
    options.draft.key = opt.sampling.key;
    auto pred = target.spec_prefill(ids, opt.needs_logits(), drafter);
    anchor = target_draw(pred, ids.size(), opt.sampling);
    if (boundary)
        *boundary = std::move(pred);
    if (options.suffix_copy) {
        suffix.append(std::vector<int32_t>(ids.begin(), ids.end()));
        suffix.append({&anchor, 1});
    }
    phase = eos(anchor) ? Phase::Idle : Phase::Draft;
    return anchor;
}
void SpecProposal::prepare(DFlash2Drafter &drafter, const DFlash2Drafter::Target &shared,
                           int32_t anchor, const SpecOptions &options, const SuffixCache &suffix,
                           uint32_t row_budget) {
    if (!row_budget || row_budget > kMaxTreeRows || options.draft.width >= row_budget)
        throw std::invalid_argument("invalid proposal budget");
    copy = options.suffix_copy ? suffix.lookup() : SuffixCache::Copy{};
    if (copy.bypass) {
        copy.count = std::min(copy.count, row_budget - 1);
        ids[0] = anchor;
        std::copy_n(copy.tokens.begin(), copy.count, ids.begin() + 1);
        count = copy.count + 1;
    } else {
        tree = drafter.propose(anchor, shared, options.draft);
        if (copy.count) {
            copy.count = std::min(copy.count, tree.m - 1);
            SuffixCache::merge(tree, copy.candidates());
        }
        count = tree.m;
        std::copy_n(tree.tokens, count, ids.begin());
    }
}

VerifiedPath SpecProposal::verify(std::span<const Prediction> rows, uint32_t pos,
                                  const TargetSampling &sampling) const {
    if (rows.size() != count) throw std::invalid_argument("wrong proposal row count");
    if (!copy.bypass) return verify_tree_exact(tree, rows, pos, sampling);
    // A 31-token suffix can exceed the tree depth limit. Verify causally.
    VerifiedPath accepted;
    for (unsigned i = 0; i < rows.size(); ++i) {
        int32_t id = target_draw(rows[i], pos + i + 1, sampling);
        accepted.path[i] = i;
        accepted.emitted[i] = id;
        accepted.keep++;
        accepted.eos = eos(id);
        if (accepted.eos || i == copy.count || id != copy.tokens[i]) break;
    }
    return accepted;
}

void SpecProposal::update_suffix(SuffixCache &suffix, std::span<const int32_t> emitted) const {
    if (copy.count) {
        unsigned matched = 0;
        while (matched < copy.count && matched + 1 < emitted.size() && emitted[matched] == copy.tokens[matched])
            ++matched;
        suffix.observe(copy.count, matched);
    }
    suffix.append(emitted);
}

bool SpecRunner::propose() {
    if (phase != Phase::Draft)
        throw std::logic_error("missing speculative anchor");
    proposal.prepare(drafter, shared, anchor, options, suffix);
    phase = Phase::Verify;
    return proposal.copy.bypass;
}
void SpecRunner::verify() {
    if (phase != Phase::Verify)
        throw std::logic_error("missing proposal");
    auto rows = target.spec_verify(proposal.tokens(), options.needs_logits(), proposal.plan());
    accepted = proposal.verify(rows, drafter.length(), options.sampling);
    phase = Phase::Commit;
}
VerifiedPath SpecRunner::commit(uint32_t remaining) {
    if (phase != Phase::Commit || !remaining)
        throw std::logic_error("invalid speculative commit");
    accepted.keep = std::min(remaining, accepted.keep);
    auto path = std::span(accepted.path).first(accepted.keep);
    target.spec_commit(drafter, proposal.count, path, proposal.copy.bypass);
    return finish(remaining);
}
VerifiedPath SpecRunner::finish(uint32_t remaining) {
    auto emitted = std::span(accepted.emitted).first(accepted.keep);
    if (options.suffix_copy) proposal.update_suffix(suffix, emitted);
    anchor = emitted.back();
    accepted.eos = eos(anchor);
    phase = accepted.eos || remaining == accepted.keep ? Phase::Idle : Phase::Draft;
    return accepted;
}
bool FusedSpecRound::supports(const SpecOptions &options) const {
    if (!target.graph_enabled() || options.needs_logits() || options.sampling.temperature_for_row)
        return false;
#if CE_ENABLE_TELEMETRY
    if (target.is_telemetry_active())
        return false;
#endif
    return true;
}

VerifiedPath SpecRunner::step(uint32_t remaining, bool *was_bypass) {
    if (phase != Phase::Draft || !remaining)
        throw std::logic_error("invalid speculative round");
    auto &copy = proposal.copy;
    copy = options.suffix_copy ? suffix.lookup() : SuffixCache::Copy{};
    if (was_bypass)
        *was_bypass = copy.bypass;
    if (copy.bypass || !can_run_fused_round()) {
        propose();
        verify();
        return commit(remaining);
    }
    accepted = fused.run(drafter, shared, anchor, options, copy, remaining);
    return finish(remaining);
}

VerifiedPath FusedSpecRound::run(DFlash2Drafter &drafter, const DFlash2Drafter::Target &shared,
                                 int32_t anchor, const SpecOptions &options, SuffixCache::Copy &copy,
                                 uint32_t remaining) {
    const bool greedy_request =
        options.sampling.temperature == 0 && !options.sampling.temperature_for_row;
    const auto out_mode = target.output();
    if (!remaining || !supports(options) ||
        (options.sampling.temperature > 0 && options.sampling.top_k > top_count) ||
        (out_mode != PredictionOutput::Top64 &&
         !(out_mode == PredictionOutput::Argmax && greedy_request)))
        throw std::invalid_argument("unsupported FusedSpecRound options or target output");
    const auto &draft = options.draft;
    const auto &sampling = options.sampling;
    const uint32_t w = draft.width, m = w + 1, pos = drafter.length();
    if (anchor < 0 || anchor >= 202048 || pos + DFlash2Drafter::block > KvCache::context_limit)
        throw std::invalid_argument("invalid draft proposal");
    target.reserve_for_spec(pos, m);
    if (!round)
        round = std::make_unique<Round>(ctx);
    auto &r = *round;
    if (r.generation != target.graph_generation()) {
        r.graphs.clear();
        r.generation = target.graph_generation();
    }
    auto splits = std::bit_ceil(std::clamp((pos + m + 15) / 16, 16u, 128u));
    copy.count = std::min({copy.count, 15u, w});
    auto &h = *r.host;
    h = {};
    h.draft_ids[0] = anchor;
    std::fill_n(h.draft_ids + 1, 15, DFlash2Drafter::mask_token);
    std::copy_n(copy.tokens.begin(), copy.count, h.copy_tokens);
    h.seed = sampling.key.seed;
    h.request_id = sampling.key.request_id;
    h.pos = pos;
    h.top_p = sampling.top_p;
    h.anchor = anchor;
    h.width = w;
    h.m = m;
    h.split_k = splits;
    h.scoring_mode = uint32_t(draft.scoring);
    h.tree_temp = draft.tree_temp;
    h.ze_beta = draft.ze_beta;
    h.temperature = sampling.temperature;
    h.top_k = sampling.top_k;
    h.remaining = remaining;
    h.copy_count = copy.count;

    const bool greedy_top1 = sampling.temperature == 0 && !sampling.temperature_for_row;
    const Round::GraphKey graph_key{target.bound_kv(), target.bound_kv_generation(),
                                    drafter.active_context(), w, splits, greedy_top1,
                                    &drafter, drafter.s1a_rescue()};
    auto &graph = r.graphs[graph_key];
    if (!graph) {
        const auto *table = target.kv_layer_table();
        auto record = [&](GraphBackend backend) {
            auto next = std::make_unique<ZeRecordedGraph>(ctx, backend);
            auto list = next->list();
            auto transfer = [&](void *dst, const void *src, size_t bytes) {
                model::draft::check(
                    ctx->api().zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr),
                    "speculative round copy");
            };
            auto *st = target.device_step_state();
            auto *plan = drafter.device_plan();
            transfer(r.rs, r.host, sizeof(h));
            drafter.record_propose(list, shared, r.rs);
            r.gpu.run(list, "dflash_tree_to_step_state", 1, plan, r.rs, st);
            target.record_spec_verify(list, m, splits, greedy_top1);
            r.gpu.run(list, "dflash_verify_tree", 1, st, plan, target.device_head_top(), r.rs, r.rr);
            r.gpu.run(list, "kv_compact_all", 52, table, r.rs, r.rr, target.kv_global_slot_words());
            drafter.record_commit(list, target.spec_feature_taps(), r.rs, r.rr);
            transfer(r.out, r.rr, sizeof(*r.out));
            next->close();
            return next;
        };
        try {
            graph = record(target.graph_backend());
        } catch (const Error &) {
            if (target.graph_backend() != GraphBackend::Auto)
                throw;
            graph = record(GraphBackend::Regular);
        }
    }
    // Never retry a submitted list. Only publish lengths after successful verification.
    graph->replay();
    const auto &result = *r.out;
    if (result.err == 1)
        throw std::invalid_argument("NaN target logit");
    if (result.err == 2)
        throw Error::make(ErrorCode::InvalidConfig, "WideTreePlan", "draft frontier collapsed");
    const auto keep = result.keep;
    if (result.err || !keep || keep > std::min({m, remaining, DFlash2Drafter::block}) ||
        bool(result.eos) != eos(result.emitted[keep - 1]))
        throw std::runtime_error("invalid device round result");
    target.publish_spec_round(m, keep);
    drafter.advance_length(keep);
    VerifiedPath accepted{};
    accepted.keep = keep;
    std::copy_n(result.emitted, keep, accepted.emitted.begin());
    std::copy_n(result.path, keep, accepted.path.begin());
    accepted.eos = result.eos;
    return accepted;
}
} // namespace ce
