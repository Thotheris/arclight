#include "serve/engine_adapter.hpp"
#include "model/commands.hpp"
#include "model/prefix_transfer.hpp"
#include "model/session_pool.hpp"
#include "model/spec_runner.hpp"
#include "serve/prefix_policy.hpp"
#include "serve/scheduler.hpp"
#include "serve/stop_buffer.hpp"
#include "text/tokenizer.hpp"
#if CE_ENABLE_TELEMETRY
#include "telemetry/live_tap.hpp"
#endif
#include <openssl/sha.h>

namespace ce::serve {
namespace {
using model::take;
using namespace std::filesystem;
Error unloaded() { return Error::make(ErrorCode::InvalidConfig, "checkpoint", "no model loaded"); }
KvFormat kv_format(std::string_view name) {
    if (name == "bf16") return KvFormat::BF16;
    if (name == "int8") return KvFormat::Q8_0;
    if (name == "q4_g64") return KvFormat::Q4_g64;
    if (name == "q4_gs32") return KvFormat::Q4_gs32;
    throw std::invalid_argument("unsupported KV format");
}
std::string digest(std::span<const int32_t> ids) {
    unsigned char hash[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(ids.data()), ids.size_bytes(), hash);
    std::string out;
    constexpr char hex[] = "0123456789abcdef";
    for (auto b : hash) {
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}
SpecOptions sampling(const ServeConfig &cfg, const ServeGenerateRequest &request) {
    SpecOptions opt;
    opt.draft.width = cfg.model.tree_width;
    opt.draft.tree_temp = cfg.tree_temp;
    if (cfg.ze) opt.draft.scoring = TreeScoringMode::ZeroEntropyGumbel;
    opt.draft.key = {request.seed, 0};
    opt.suffix_copy = cfg.suffix_copy;
    opt.sampling = {request.temperature, request.top_k, request.top_p, {request.seed, 0}};
    if (request.dyn_temp.enabled) {
        opt.sampling.temperature_for_row = [d = request.dyn_temp,
                                            k = request.top_k](const Prediction &row) -> float {
            if (!k || k > top_count) return dynamic_temperature(row.logits, d).effective_temp;
            std::array<float, top_count> values;
            for (unsigned i = 0; i < k; ++i)
                values[i] = row.top[i].value;
            return dynamic_temperature(std::span(values).first(k), d).effective_temp;
        };
    }
    return opt;
}
class GlimmerBatchBackend final : public ISchedulerBackend {
    struct Slot {
        const ServeGenerateRequest &req;
        KvCache &kv;
        PrefixFingerprint fp;
        SpecOptions opt;
        std::optional<PrefixCache::LookupHit> hit;
        uint32_t context = 0, cached = 0, completed = 0;
        int32_t anchor = 0;
        SuffixCache suffix;
        SpecProposal proposal;
        text::Tokenizer::Decoder decoder;
        StopBuffer stop;

        Slot(const ServeGenerateRequest &r, KvCache &cache, PrefixFingerprint identity,
             const ServeConfig &cfg, const text::Tokenizer &tok)
            : req(r), kv(cache), fp(std::move(identity)), opt(sampling(cfg, r)), decoder(tok),
              stop(r.stop_sequences) {}
    };
    const ServeConfig cfg;
    const text::Tokenizer &tokenizer;
    PrefixCache &cache;
    SessionPool &pool;
    ServeDecisionsSnapshot &stats;
    std::mutex &stats_mutex;
    GlimmerRunner runner;
    std::unique_ptr<DFlash2Drafter> drafter;
    DFlash2Drafter::Target shared;
    FusedSpecRound fused;
    std::map<uint64_t, Slot> slots;
    const bool wide_supported;
    const KvFormat format;
    const GlimmerWeights &weights;
#if CE_ENABLE_TELEMETRY
    bool live = false;
#endif

    bool wide(const ServeGenerateRequest &r) const {
        return wide_supported && r.prompt_tokens.size() >= 512;
    }
    PrefixFingerprint fingerprint(const ServeGenerateRequest &r) const {
        bool spec = drafter && r.use_speculative;
        return {weights.checkpoint_id + (wide(r) ? "/dpas" : "/serial"), weights.head.format,
                format, spec, spec ? drafter->identity() : "", 256};
    }
    bool caching() const {
#if CE_ENABLE_TELEMETRY
        if (live) return false;
#endif
        return cfg.prefix.ram_budget_bytes || !cfg.prefix.spill_dir.empty();
    }

  public:
    GlimmerBatchBackend(const ServeConfig &config, const text::Tokenizer &tok, PrefixCache &prefix,
                        GlimmerWeights &w, KvFormat kv, SessionPool &sessions,
                        ServeDecisionsSnapshot &snapshot, std::mutex &lock)
        : cfg(config), tokenizer(tok), cache(prefix), pool(sessions), stats(snapshot), stats_mutex(lock),
          runner(w, kv), fused(w.ctx, runner), wide_supported(runner.supports_wide_prefill()), format(kv), weights(w) {
#if CE_ENABLE_TELEMETRY
        if (!cfg.tap_socket.empty()) return;
#endif
        if (!cfg.model.drafter_path.empty()) {
            drafter = std::make_unique<DFlash2Drafter>(w.ctx, cfg.model.drafter_path, false, w.head.format);
            shared = runner.drafter_target();
        }
    }
#if CE_ENABLE_TELEMETRY
    void attach(LiveTap *tap) {
        runner.set_live_tap(tap);
        live = true;
    }
#endif
    bool has_drafter() const { return bool(drafter); }

    // HTTP workers only read immutable identity fields and the synchronized cache.
    std::optional<PrefixCache::LookupHit> lookup(const ServeGenerateRequest &req) const {
        auto prompt = std::span(req.prompt_tokens);
        const uint32_t n = uint32_t(prompt.size());
        if (!caching() || n < 2 || !req.max_tokens) return {};
        const bool needs = sampling(cfg, req).needs_logits();
        auto hit = take(cache.lookup_longest(
            fingerprint(req), prompt.first(prefix_probe_length(n, needs))));
        if (hit && prefix_retry_previous(n, needs, hit->matched_tokens,
                                         hit->snapshot->has_prediction)) {
            hit = take(cache.lookup_longest(fingerprint(req), prompt.first(n - 1)));
        }
        return hit;
    }

    Result<SlotHandle> acquire_slot(const ServeGenerateRequest &req,
                                    std::optional<PrefixCache::LookupHit> &hit) override {
        auto id = take(pool.create_session());
        try {
            auto &s = slots.try_emplace(id, req, *take(pool.get_kv(id)), fingerprint(req), cfg, tokenizer)
                          .first->second;
            if (s.fp.has_drafter) s.context = drafter->create_context();
            s.hit = std::move(hit);
            return SlotHandle{id};
        } catch (...) {
            release_slot({id});
            throw;
        }
    }
    void release_slot(SlotHandle h) noexcept override {
        auto it = slots.find(h.id);
        if (it != slots.end()) {
            if (it->second.context) {
                fused.evict_draft_context(it->second.context);
                drafter->destroy_context(it->second.context);
            }
            slots.erase(it);
        }
        (void)pool.destroy_session(h.id);
    }
    Result<bool> step_prefill_chunk(SlotHandle h, uint32_t limit, int32_t &first,
                                    uint32_t &cached) override {
        auto &s = slots.at(h.id);
        runner.bind_session(&pool, h.id);
        auto *draft = s.context ? drafter.get() : nullptr;
        if (draft) draft->bind_context(s.context);
        if (!s.kv.length(0)) runner.reset();
        bool restored_has_prediction = false;
        std::array<TopToken, top_count> restored_top{};
        if (s.hit) {
            s.cached = s.hit->matched_tokens;
            if (auto rc = pool.reserve_session(h.id, s.cached); !rc) return rc.error();
            restored_has_prediction = s.hit->snapshot->has_prediction;
            restored_top = s.hit->snapshot->prediction_top;
            model::restore_prefix(*s.hit->snapshot, s.kv, draft, weights.layers.size());
            s.hit.reset();
        }
        cached = s.cached;
        auto prompt = std::span(s.req.prompt_tokens);
        if (s.kv.length(0) == prompt.size()) {
            // Full-endpoint exact hit with stored prediction: zero GPU target
            // forward passes, identical anchor and suffix history as cold prefill.
            if (restored_has_prediction && !s.opt.needs_logits()) {
                Prediction pred;
                pred.top = restored_top;
                first = s.anchor = target_draw(pred, prompt.size(), s.opt.sampling);
                if (draft && s.opt.suffix_copy) {
                    s.suffix.append(std::vector<int32_t>(prompt.begin(), prompt.end()));
                    s.suffix.append({&first, 1});
                }
                cached = s.cached = prompt.size();
                return true;
            }
            return Error::make(ErrorCode::InvalidConfig, "prefix",
                               "full-length prefix hit without usable prediction");
        }
        const uint32_t pos = s.kv.length(0), n = uint32_t(prompt.size());
        const bool needs_logits = s.opt.needs_logits();
        const bool dpas = wide(s.req);
        const bool s4 = !dpas && runner.supports_decoupled_short_prefill();
        const uint32_t step = dpas ? limit : (s4 ? std::min(limit, 512u) : 32u);
        const auto plan = plan_prefix_chunk(pos, n, s.fp.block_tokens, step,
                                            caching() ? PrefixWritePolicy::RepeatAndBoundary
                                                      : PrefixWritePolicy::ReadOnly,
                                            needs_logits);
        const uint32_t end = plan.end;
        const bool final = end == n;
        auto pred = runner.prefill_chunk(prompt.subspan(pos, end - pos), dpas, final,
                                         needs_logits, draft, plan.draft_earliest);
        if (!final) {
            if (plan.save != PrefixCheckpointSave::None) {
                auto saved = cache.insert(model::capture_prefix(s.fp, prompt.first(end), s.kv, draft));
                if (!saved && saved.error().code != ErrorCode::OutOfMemory) return saved.error();
            }
            return false;
        }
        first = s.anchor = target_draw(pred, end, s.opt.sampling);
        if (draft && s.opt.suffix_copy) {
            s.suffix.append(std::vector<int32_t>(prompt.begin(), prompt.end()));
            s.suffix.append({&first, 1});
        }
        if (plan.save == PrefixCheckpointSave::FullEndpoint) {
            auto snap = model::capture_prefix(s.fp, prompt.first(end), s.kv, draft);
            snap.has_prediction = true;
            snap.prediction_top = pred.top;
            auto saved = cache.insert(std::move(snap));
            if (!saved && saved.error().code != ErrorCode::OutOfMemory) return saved.error();
        }
        return true;
    }

    // Retire a draft context on serial fallback. A later, narrower batch
    // must never pick up a ring that missed a committed token.
    BatchSlot prepare(SlotHandle h, uint32_t width, bool single) {
        auto &s = slots.at(h.id);
        auto room = cfg.max_slot_context - s.kv.length(0);
        if (!s.context || !width || room <= width ||
            s.kv.length(0) + DFlash2Drafter::block > KvCache::context_limit) {
            if (s.context) {
                fused.evict_draft_context(s.context);
                drafter->destroy_context(std::exchange(s.context, 0));
            }
            s.proposal.ids[0] = s.anchor;
            return {&pool, h.id, &s.kv, {s.proposal.ids.data(), 1}, nullptr, s.opt.needs_logits()};
        }
        drafter->bind_context(s.context);
        s.opt.draft.width = width;
        s.proposal.prepare(*drafter, shared, s.anchor, s.opt, s.suffix,
                           std::min(room, single ? kMaxTreeRows : width + 1));
        return {&pool, h.id, &s.kv, s.proposal.tokens(), s.proposal.plan(), s.opt.needs_logits()};
    }

    SlotStepOutcome accept(const BatchSlot &b, std::span<const Prediction> rows,
                           uint32_t remaining, uint32_t offset, bool single) {
        auto &s = slots.at(b.session_id);
        if (rows.size() == 1) {
            s.anchor = target_draw(rows.front(), s.kv.length(0), s.opt.sampling);
            return {{s.anchor}};
        }
        drafter->bind_context(s.context);
        auto pos = drafter->length();
        auto verified = s.proposal.verify(rows, pos, s.opt.sampling);
        auto keep = std::min(remaining, verified.keep);
        auto path = std::span(verified.path).first(keep);
        auto emitted = std::span(verified.emitted).first(keep);
        if (single) {
            runner.spec_commit(*drafter, rows.size(), path, !b.tree);
        } else {
            if (b.tree) runner.commit_slot_tree(s.kv, pos, path);
            else s.kv.rollback(pos + keep);
            drafter->commit(runner.tap_rows(offset), rows.size(), path);
        }
        if (s.kv.length(0) != drafter->length()) throw std::logic_error("draft cursor mismatch");
        if (s.opt.suffix_copy) s.proposal.update_suffix(s.suffix, emitted);
        s.anchor = emitted.back();
        return {{emitted.begin(), emitted.end()}};
    }

    SlotStepOutcome step_single(SlotHandle h, uint32_t remaining) override {
        runner.bind_session(&pool, h.id);
        auto &s = slots.at(h.id);
        const auto width = cfg.model.tree_width;
        const auto pos = s.kv.length(0);
        if (s.context && width && cfg.max_slot_context - pos > width &&
            pos + DFlash2Drafter::block <= KvCache::context_limit && fused.supports(s.opt)) {
            s.opt.draft.width = width;
            auto &copy = s.proposal.copy;
            copy = s.opt.suffix_copy ? s.suffix.lookup() : SuffixCache::Copy{};
            if (!copy.bypass) {
                drafter->bind_context(s.context);
                auto path = fused.run(*drafter, shared, s.anchor, s.opt, copy, remaining);
                auto emitted = std::span(path.emitted).first(path.keep);
                if (s.opt.suffix_copy) s.proposal.update_suffix(s.suffix, emitted);
                s.anchor = emitted.back();
                return {{emitted.begin(), emitted.end()}};
            }
        }
        auto b = prepare(h, width, true);
        if (b.tokens.size() == 1) {
            auto pred = runner.decode_step(b.tokens.front(), b.full_logits);
            return accept(b, {&pred, 1}, remaining, 0, true);
        }
        auto rows = runner.spec_verify(b.tokens, b.full_logits, b.tree);
        return accept(b, rows, remaining, 0, true);
    }
    std::vector<SlotStepOutcome> step_batch(std::span<const SlotHandle> handles,
                                            std::span<const uint32_t> remaining,
                                            std::span<const uint32_t> widths) override {
        std::vector<SlotStepOutcome> results(handles.size());
        struct Pending {
            BatchSlot slot;
            size_t result_index;
            uint32_t offset = 0, pos = 0;
            bool neural = false;
            VerifiedPath verified{};
            uint32_t keep = 0;
        };
        std::vector<Pending> pending;
        std::vector<DFlash2Drafter::BatchProposalReq> proposals;
        std::vector<size_t> proposal_pendings;
        bool capture = false;
        for (size_t i = 0; i < handles.size(); ++i) {
            auto &s = slots.at(handles[i].id);
            const uint32_t width = widths[i];
            const uint32_t room = cfg.max_slot_context - s.kv.length(0);
            uint32_t expected = 1;
            bool fallback = !s.context || !width || room <= width ||
                            s.kv.length(0) + DFlash2Drafter::block > KvCache::context_limit;
            const uint32_t row_budget = std::min(room, fallback ? 1u : width + 1);
            if (fallback) {
                if (s.context) {
                    fused.evict_draft_context(s.context);
                    drafter->destroy_context(std::exchange(s.context, 0));
                }
                s.proposal.copy = {};
                s.proposal.ids[0] = s.anchor;
                s.proposal.count = 1;
            } else {
                s.opt.draft.width = width;
                s.proposal.copy = s.opt.suffix_copy ? s.suffix.lookup() : SuffixCache::Copy{};
                if (s.proposal.copy.bypass) {
                    // Suffix bypass skips neural propose but still joins the
                    // batched forward, compaction rollback, and draft commit.
                    s.proposal.copy.count = std::min(s.proposal.copy.count, row_budget - 1);
                    s.proposal.ids[0] = s.anchor;
                    std::copy_n(s.proposal.copy.tokens.begin(), s.proposal.copy.count,
                                s.proposal.ids.begin() + 1);
                    s.proposal.count = s.proposal.copy.count + 1;
                    expected = s.proposal.count;
                } else {
                    expected = width + 1;
                }
            }
            uint32_t end = s.kv.length(0) + expected;
            if (end > s.kv.capacity()) {
                if (auto rc = pool.reserve_session(handles[i].id, end, expected); !rc) {
                    results[i] = {{}, false, true, rc.error()};
                    continue;
                }
            }
            Pending item{{&pool, handles[i].id, &s.kv, s.proposal.tokens(),
                          (!fallback && !s.proposal.copy.bypass) ? &s.proposal.tree : nullptr,
                          s.opt.needs_logits()},
                         i};
            if (!fallback && !s.proposal.copy.bypass) {
                item.neural = true;
                proposal_pendings.push_back(pending.size());
                proposals.push_back({s.context, s.anchor, s.opt.draft});
            }
            capture |= expected > 1;
            pending.push_back(item);
        }
        if (!proposals.empty()) {
            auto plans = drafter->propose_batch(proposals, shared);
            for (size_t j = 0; j < proposal_pendings.size(); ++j) {
                auto &item = pending[proposal_pendings[j]];
                auto &s = slots.at(item.slot.session_id);
                s.proposal.tree = plans[j];
                if (s.proposal.copy.count) {
                    s.proposal.copy.count = std::min(s.proposal.copy.count, s.proposal.tree.m - 1);
                    SuffixCache::merge(s.proposal.tree, s.proposal.copy.candidates());
                }
                s.proposal.count = s.proposal.tree.m;
                std::copy_n(s.proposal.tree.tokens, s.proposal.count, s.proposal.ids.begin());
                item.slot.tokens = s.proposal.tokens();
                item.slot.tree = &s.proposal.tree;
            }
        }
        if (pending.empty()) return results;
        std::vector<BatchSlot> batch;
        for (auto &item : pending) batch.push_back(item.slot);
        auto rows = runner.batch_forward(batch, capture);
        uint32_t offset = 0;
        for (auto &item : pending) {
            item.offset = offset;
            offset += uint32_t(item.slot.tokens.size());
        }
        // Verify every multi-row slot first; single-token fallbacks draw
        // exactly as the serial accept path does.
        for (auto &item : pending) {
            auto &s = slots.at(item.slot.session_id);
            auto slice = std::span(rows).subspan(item.offset, item.slot.tokens.size());
            if (slice.size() == 1) {
                results[item.result_index] =
                    accept(item.slot, slice, remaining[item.result_index], item.offset, false);
                continue;
            }
            drafter->bind_context(s.context);
            item.pos = drafter->length();
            item.verified = s.proposal.verify(slice, item.pos, s.opt.sampling);
            item.keep = std::min(remaining[item.result_index], item.verified.keep);
        }
        std::vector<GlimmerRunner::SlotCommit> commits;
        std::vector<DFlash2Drafter::BatchCommitReq> draft_commits;
        for (auto &item : pending) {
            if (item.slot.tokens.size() == 1) continue;
            auto &s = slots.at(item.slot.session_id);
            auto path = std::span(item.verified.path).first(item.keep);
            commits.push_back({&s.kv, item.pos, path, item.slot.tree != nullptr});
            draft_commits.push_back({s.context, runner.tap_rows(item.offset),
                                     uint32_t(item.slot.tokens.size()), path});
        }
        if (!commits.empty())
            runner.commit_slot_trees(commits);
        if (!draft_commits.empty())
            drafter->commit_batch(draft_commits);
        for (auto &item : pending) {
            if (item.slot.tokens.size() == 1) continue;
            auto &s = slots.at(item.slot.session_id);
            drafter->bind_context(s.context);
            if (s.kv.length(0) != drafter->length()) throw std::logic_error("draft cursor mismatch");
            auto emitted = std::span(item.verified.emitted).first(item.keep);
            if (s.opt.suffix_copy) s.proposal.update_suffix(s.suffix, emitted);
            s.anchor = emitted.back();
            results[item.result_index] = {{emitted.begin(), emitted.end()}};
        }
        return results;
    }

    bool format_and_emit(SlotHandle h, int32_t id, bool &eos, bool &stopped, std::string &piece,
                         std::string &) override {
        auto &s = slots.at(h.id);
        eos = id == 200001 || id == 200008;
        bool last = ++s.completed == s.req.max_tokens || eos;
        if (!eos) piece = s.decoder.push(id);
        if (last) piece += s.decoder.finish();
        piece = s.stop.push(std::move(piece), last);
        stopped = s.stop.stopped;
#if CE_ENABLE_TELEMETRY
        if (live && (last || stopped)) runner.decode_step(id);
#endif
        return !last && !stopped;
    }
    void finalize_metrics(ServeGenerateResult &result, uint32_t steps) override {
        auto counters = cache.stats();
        result.token_sha256 = digest(result.token_ids);
        std::lock_guard lock(stats_mutex);
        stats.prefix_ram_hits = counters.ram_hits;
        stats.prefix_spill_hits = counters.spill_hits;
        stats.prefix_misses = counters.misses;
        stats.last_token_sha256 = result.token_sha256;
        stats.last_completion_tokens = result.completion_tokens;
        stats.last_decode_steps = steps;
        stats.last_accept_tau = result.accept_tau;
        stats.last_ttft_ms = result.ttft_ms;
        stats.last_decode_tok_s = result.decode_tok_s;
        stats.mean_accept_tau += (result.accept_tau - stats.mean_accept_tau) / ++stats.requests_served;
    }
};
} // namespace

struct ServeEngine::Model {
    text::Tokenizer tokenizer;
    PrefixCache cache;
    KvFormat kv;
    GlimmerWeights weights;
    SessionPool pool;
#if CE_ENABLE_TELEMETRY
    std::unique_ptr<LiveTap> tap;
#endif
    GlimmerBatchBackend backend;
    std::unique_ptr<Scheduler> scheduler;

    Model(const ServeConfig &cfg, const Manifest &manifest, std::shared_ptr<ze::ZeLoader> loader,
          ServeDecisionsSnapshot &stats, std::mutex &lock)
        : tokenizer(take(text::Tokenizer::load(path(cfg.model.checkpoint_path) / "tokenizer.json"))),
          cache(cfg.prefix), kv(kv_format(cfg.model.kv_format)),
          weights(take(ze::ZeContext::create(std::move(loader))), manifest),
          pool(weights.ctx, {kv, cfg.max_concurrent, std::min(4096u, cfg.max_slot_context),
                             cfg.max_slot_context, 0}),
          backend(cfg, tokenizer, cache, weights, kv, pool, stats, lock) {
#if CE_ENABLE_TELEMETRY
        if (!cfg.tap_socket.empty()) {
            tap = std::make_unique<LiveTap>(*weights.ctx, cfg.tap_socket);
            backend.attach(tap.get());
        }
#endif
        SchedulerConfig scheduling{cfg.max_concurrent, cfg.prefill_chunk, 1, cfg.model.tree_width,
                                   backend.has_drafter()};
        scheduler = std::make_unique<Scheduler>(backend, scheduling);
    }
    ~Model() { scheduler->shutdown(); }
};

ServeEngine::ServeEngine(ServeConfig cfg) : config(std::move(cfg)) {}
ServeEngine::~ServeEngine() = default;
bool ServeEngine::is_loaded() const {
    std::shared_lock lock(lifecycle_mutex);
    return bool(model);
}
std::string ServeEngine::model_id() const {
    std::shared_lock lock(lifecycle_mutex);
    return model ? stats.model_id : "";
}
Result<void> ServeEngine::load(const ServeLoadRequest &req) try {
    std::unique_lock lock(lifecycle_mutex);
    if (model) {
        if (req.checkpoint_path.empty() && req.drafter_path.empty() && req.kv_format.empty() &&
            !req.tree_width)
            return {};
        throw std::invalid_argument("unload before changing model options");
    }
    auto next = config;
    auto &m = next.model;
    if (!req.checkpoint_path.empty()) m.checkpoint_path = req.checkpoint_path;
    if (!req.drafter_path.empty()) m.drafter_path = req.drafter_path;
    if (!req.kv_format.empty()) m.kv_format = req.kv_format;
    if (req.tree_width) m.tree_width = req.tree_width;
    if (m.checkpoint_path.empty() || m.tree_width > 31 || m.tree_width % 8 != 7)
        throw std::invalid_argument("expected checkpoint and tree width 7, 15, 23 or 31");
    auto manifest = take(Manifest::open(m.checkpoint_path));
    if (manifest.format != CheckpointFormat::EXL3 && manifest.format != CheckpointFormat::FRAC_Q4_256)
        throw std::invalid_argument("expected EXL3 or INT4 QAT checkpoint");
    auto loader = take(ze::ZeLoader::open());
    if (auto v = ze::idle_vram(*loader)) idle_bytes = v->total - v->free;
#if CE_ENABLE_TELEMETRY
    if (!next.tap_socket.empty()) next.max_concurrent = 1;
#endif
    auto loaded = std::make_unique<Model>(next, manifest, std::move(loader), stats, stats_mutex);
    {
        std::lock_guard guard(stats_mutex);
        stats = {};
        stats.loaded = true;
        stats.model_id = next.model_id();
        stats.quant_format = loaded->weights.qat ? "FRAC_Q4_256" : "EXL3";
        stats.kv_format = m.kv_format;
        if (loaded->backend.has_drafter()) {
            stats.drafter_id = path(m.drafter_path).filename();
            stats.tree_width = m.tree_width;
        }
    }
    config = std::move(next);
    model = std::move(loaded);
    return {};
} catch (const Error &e) {
    return e;
} catch (const std::exception &e) {
    return Error::make(ErrorCode::InvalidConfig, "load", e.what());
}

Result<void> ServeEngine::unload() {
    std::unique_lock lock(lifecycle_mutex);
    model.reset();
    {
        std::lock_guard guard(stats_mutex);
        stats = {};
    }
    return {};
}
ServeDecisionsSnapshot ServeEngine::decisions() const {
    std::shared_lock lock(lifecycle_mutex);
    ServeDecisionsSnapshot s;
    {
        std::lock_guard guard(stats_mutex);
        s = stats;
    }
    std::optional<ze::VramState> memory;
    if (model) {
        auto snapshot = model->scheduler->stats();
        s.active_requests = snapshot.active_requests;
        s.queued_requests = snapshot.queued_requests;
        s.aggregate_tok_s = snapshot.aggregate_tok_s;
        memory = model->weights.ctx->sysman_vram();
    } else if (auto loader = ze::ZeLoader::open()) {
        memory = ze::idle_vram(**loader);
    }
    if (memory) {
        s.vram_total_bytes = memory->total;
        s.device_vram_used_bytes = memory->total - memory->free;
        if (model && s.device_vram_used_bytes > idle_bytes)
            s.vram_used_bytes = s.device_vram_used_bytes - idle_bytes;
    }
    return s;
}
Result<std::vector<uint32_t>> ServeEngine::encode(std::string_view s) const {
    std::shared_lock lock(lifecycle_mutex);
    if (!model) return unloaded();
    auto &tok = model->tokenizer;
    auto ids = tok.encode(s, false);
    if (ids.empty() || ids.front() != tok.bos_id()) ids.insert(ids.begin(), tok.bos_id());
    return ids;
}
Result<std::string> ServeEngine::decode(std::span<const int32_t> ids) const {
    std::shared_lock lock(lifecycle_mutex);
    if (!model) return unloaded();
    return model->tokenizer.decode(std::vector<uint32_t>(ids.begin(), ids.end()));
}

Result<ServeGenerateResult>
ServeEngine::generate(const ServeGenerateRequest &req,
                      const std::function<bool(const ServeTokenEvent &)> &on_token) try {
    std::shared_lock lock(lifecycle_mutex);
    if (!model) return unloaded();
    if (req.prompt_tokens.empty() || req.prompt_tokens.size() + req.max_tokens > config.max_slot_context)
        throw std::invalid_argument("invalid prompt or context length");
    return model->scheduler->run(req, model->backend.lookup(req), on_token);
} catch (const Error &e) {
    return e;
} catch (const std::invalid_argument &e) {
    return Error::make(ErrorCode::InvalidArgument, "generate", e.what());
}
} // namespace ce::serve
