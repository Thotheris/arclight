#include "runner_fixture.hpp"
#include "draft_fixture.hpp"
#include "model/spec_runner.hpp"
#include "model/glimmer_runner.hpp"
#include "model/commands.hpp"
#include "model/session_pool.hpp"
#include <cstring>
#include <iostream>
#include <map>
#include <set>

namespace {
using namespace ce;
using namespace ce::ze;
using namespace ce::contract;
using namespace ce::model;
void check(bool ok, const char *what) {
    if (!ok)
        throw std::runtime_error(what);
}
void equal_prediction(const Prediction &a, const Prediction &b, bool full) {
    check(!std::memcmp(a.top.data(), b.top.data(), sizeof(a.top)), "graph top-64 mismatch");
    check(a.logits.size() == (full ? V : 0) && b.logits.size() == a.logits.size(), "wrong readback size");
    if (full) {
        check(!std::memcmp(a.logits.data(), b.logits.data(), V * 4), "graph logits mismatch");
        for (auto t : a.top)
            check(unsigned(t.token_id) < V && t.value == a.logits[t.token_id], "padded head stride");
    }
}
void same(const std::vector<Prediction> &a, const std::vector<Prediction> &b, unsigned m, bool full) {
    check(a.size() == m && b.size() == m, "missing verify row");
    for (unsigned i = 0; i < m; ++i)
        equal_prediction(a[i], b[i], full);
}
size_t launches = 0;
decltype(ZeLoader::zeKernelCreate) create_kernel_raw;
std::map<ze_kernel_handle_t, std::string> kernel_names;
std::vector<std::string> appended_names;
bool capture_appended = false;
std::vector<size_t> transfers;
decltype(ZeLoader::zeCommandListAppendMemoryCopy) copy_bytes;
decltype(ZeLoader::zeCommandListAppendLaunchKernel) append;
size_t submissions = 0, waits = 0;
decltype(ZeLoader::zeCommandQueueExecuteCommandLists) execute_lists;
decltype(ZeLoader::zeCommandQueueSynchronize) queue_wait;
decltype(ZeLoader::zeEventHostSynchronize) event_wait;
decltype(Extensions::zeCommandListAppendGraphExt) append_graph;

void round_parity(GlimmerWeights &w, const DraftFixture &draft, GraphBackend backend) {
    constexpr unsigned m = 24;
    SessionPool pool(w.ctx, {KvFormat::BF16, 1, 4096, 8192, kv_bytes_for_slot(KvFormat::BF16, 8192)});
    PrefixCache cache;
    auto id = take(pool.create_session());
    SpecRunner r(w, KvFormat::BF16, draft.root, true, false, backend);
    r.bind_session(&pool, id);
    auto set_norm = [&](float value) {
        std::vector<float> norm(H, value);
        Commands cmd(*w.ctx);
        cmd.copy(w.final_norm, norm.data(), norm.size() * sizeof(float));
        cmd.flush();
    };
    set_norm(.75f);
    SpecOptions options;
    std::vector<uint32_t> input(48, 0);
    auto run = [&](bool fresh, unsigned remaining) {
        auto before = launches;
        transfers.clear();
        waits = submissions = 0;
        bool bypass = false;
        auto out = r.step(remaining, &bypass);
        check(!bypass && waits == 1 && submissions == 1, "expected one speculative submission and wait");
        if (fresh) {
            std::vector<size_t> expected{sizeof(DeviceRoundState)};
            expected.insert(expected.end(), 5, m * H * sizeof(uint16_t));
            expected.push_back(sizeof(DeviceRoundResult));
            check(launches > before && transfers == expected, "speculative graph transfers");
        } else
            check(before == launches && transfers.empty(), "speculative graph recorded twice");
        return out;
    };
    auto split = [&](unsigned remaining) {
        r.propose();
        r.verify();
        return r.commit(remaining);
    };
    auto same_path = [&](VerifiedPath a, VerifiedPath b) {
        check(a.keep == b.keep && a.eos == b.eos &&
                  std::equal(a.path.begin(), a.path.begin() + a.keep, b.path.begin()) &&
                  std::equal(a.emitted.begin(), a.emitted.begin() + a.keep, b.emitted.begin()),
              "split / fused mismatch");
    };
    auto compare = [&](bool fresh) {
        r.prefill(input, options);
        auto first = split(32);
        auto second = split(1);
        r.prefill(input, options);
        same_path(first, run(fresh, 32));
        same_path(second, run(false, 1));
    };
    compare(true);
    options.sampling = {1.f, 64, .95, {42, 99}};
    options.draft.scoring = TreeScoringMode::ZeroEntropyGumbel;
    // T>0 selects the TOP=64 graph (distinct GraphKey from greedy TOP=1); its second round is warm.
    compare(true);

    set_norm(0.f);
    // The zero head always draws ID 0 at T=0. Two copies of an 8-ID
    // suffix spaced four positions apart supply four merge candidates.
    options.sampling.temperature = 0;
    options.suffix_copy = true;
    input = {1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3};
    compare(false);
    options.suffix_copy = false;
    set_norm(.75f);
    r.prefill(input, options);
    run(false, 32);
    check(bool(pool.reserve_session(id, 4097)) && take(pool.get_kv(id))->capacity() == 8192, "KV growth");
    run(true, 32);
    auto session = r.suspend();
    auto snap = take(pool.offload_session(id));
    check(bool(pool.reload_session(id, snap)), "reload speculative session");
    r.resume(pool, std::move(session));
    run(true, 32);

    r.set_prefix_cache(&cache, 8);
    r.prefill(input, options);
    auto gold = run(false, 32);
    r.prefill(input, options);
    check(r.last_prefill().matched_prefix_tokens == input.size(),
          "round full-endpoint prefix restore");
    same_path(gold, run(true, 32));
    r.set_prefix_cache(nullptr);

    input.resize(232, 1); // pos + m == 256, then split_k doubles on the next replay.
    r.prefill(input, options);
    run(false, 32);
    run(true, 32);
    if (backend == GraphBackend::Regular) {
        input.resize(2075, 1);
        compare(true);
    }
    options.sampling.temperature_for_row = [](const Prediction &) { return 0.f; };
    input = {1, 2};
    r.prefill(input, options);
    check(!r.can_run_fused_round() && r.step(1).keep == 1, "dynamic sampling fallback");
    options.sampling = {1, 65, .95, {42, 0}};
    r.prefill(input, options);
    check(!r.can_run_fused_round() && r.step(1).keep == 1, "unbounded sampling fallback");
    options.sampling = {};
    set_norm(0.f);
    options.suffix_copy = true;
    input.resize(64);
    for (unsigned i = 0; i < input.size(); ++i)
        input[i] = (i + 1) % 16;
    input.pop_back();
    r.prefill(input, options);
    bool bypass = false;
    check(r.step(1, &bypass).keep == 1 && bypass, "linear bypass fallback");
}

bool has_kernel(const std::vector<std::string> &v, const std::string &name) {
    return std::find(v.begin(), v.end(), name) != v.end();
}

template <class Fn> void expect_rejected_before_device(Fn &&fn, const char *label) {
    const size_t l0 = launches, s0 = submissions, w0 = waits;
    transfers.clear();
    bool threw = false;
    try {
        fn();
    } catch (const std::invalid_argument &) {
        threw = true;
    }
    check(threw, label);
    check(launches == l0 && submissions == s0 && waits == w0 && transfers.empty(),
          "rejection reached device submission");
}

struct RunTrace {
    size_t kernel_delta = 0;
    std::vector<std::string> recorded;
    VerifiedPath out{};
};
RunTrace traced_run(FusedSpecRound &fused, DFlash2Drafter &d, const DFlash2Drafter::Target &sh,
                    int32_t anchor, const SpecOptions &opt, uint32_t rem) {
    SuffixCache::Copy copy;
    appended_names.clear();
    const size_t l0 = launches;
    capture_appended = true;
    try {
        auto out = fused.run(d, sh, anchor, opt, copy, rem);
        capture_appended = false;
        return {launches - l0, appended_names, out};
    } catch (...) {
        capture_appended = false;
        throw;
    }
}

void spec_drafter_guards(const std::shared_ptr<ZeContext> &ctx, GlimmerWeights &w,
                         const DraftFixture &draft, GraphBackend backend) {
    // P2.1: duplicate context_id rejected before enqueue on both propose_batch
    // and commit_batch, leaving cursors and ring bytes untouched.
    {
        GlimmerRunner runner(w, KvFormat::BF16);
        runner.set_graph(false);
        auto shared = runner.drafter_target();
        for (bool dense : {false, true}) {
            DFlash2Drafter drafter(ctx, draft.root, dense, w.head.format);
            const uint32_t c0 = drafter.create_context(), c1 = drafter.create_context();
            check(c0 != c1, "context ids collide");
            drafter.bind_context(c0);
            std::vector<uint32_t> seed(20, 3);
            for (size_t i = 0; i < seed.size(); ++i) seed[i] = uint32_t(i % 64 + 1);
            runner.reset();
            runner.prefill_chunk(seed, false, true, false, &drafter);
            auto taps = runner.tap_rows(0);
            drafter.bind_context(c1);
            drafter.commit(taps, 7);
            drafter.bind_context(c0);
            drafter.commit(taps, 5);

            auto snap_ctx = [&](uint32_t id) {
                drafter.bind_context(id);
                return drafter.export_context();
            };
            auto eq_ctx = [](const DraftContextSnapshot &a, const DraftContextSnapshot &b) {
                return a.length == b.length && a.k_rings == b.k_rings && a.v_rings == b.v_rings;
            };
            DraftOptions dopt;
            dopt.width = 7;
            const int32_t anc0 = 17, anc1 = 29, anc2 = 41;
            std::vector<std::vector<DFlash2Drafter::BatchProposalReq>> p_batches = {
                {{c0, anc0, dopt}, {c0, anc1, dopt}},
                {{c0, anc0, dopt}, {c1, anc1, dopt}, {c0, anc2, dopt}},
            };
            for (const auto &pb : p_batches) {
                auto s0 = snap_ctx(c0), s1 = snap_ctx(c1);
                drafter.bind_context(c0);
                const uint32_t len0 = drafter.length(), len1 = drafter.context_length(c1);
                expect_rejected_before_device(
                    [&] { (void)drafter.propose_batch(pb, shared); },
                    "duplicate propose_batch context_id accepted");
                check(drafter.active_context() == c0 && drafter.length() == len0 &&
                          drafter.context_length(c1) == len1,
                      "propose_batch rejection changed cursors");
                auto a0 = snap_ctx(c0), a1 = snap_ctx(c1);
                check(eq_ctx(s0, a0) && eq_ctx(s1, a1), "propose_batch rejection changed rings");
                drafter.bind_context(c0);
            }

            using CVec = std::vector<DFlash2Drafter::BatchCommitReq>;
            const std::array<uint8_t, 3> path_a{0, 2, 4};
            const std::array<uint8_t, 1> path_b{1};
            const std::span<const uint8_t> empty_path;
            std::vector<CVec> c_batches = {
                CVec{DFlash2Drafter::BatchCommitReq{c0, taps, 6, empty_path}, DFlash2Drafter::BatchCommitReq{c0, taps, 5, path_a}},
                CVec{DFlash2Drafter::BatchCommitReq{c0, taps, 4, empty_path}, DFlash2Drafter::BatchCommitReq{c1, taps, 3, empty_path},
                     DFlash2Drafter::BatchCommitReq{c0, taps, 2, path_b}},
            };
            for (const auto &cb : c_batches) {
                auto s0 = snap_ctx(c0), s1 = snap_ctx(c1);
                drafter.bind_context(c1); // non-c0 active context must also survive untouched
                const uint32_t active_before = drafter.active_context();
                const uint32_t pos_before = drafter.length();
                expect_rejected_before_device(
                    [&] { drafter.commit_batch(cb); },
                    "duplicate commit_batch context_id accepted");
                check(drafter.active_context() == active_before && drafter.length() == pos_before &&
                          drafter.context_length(c0) == 25 && drafter.context_length(c1) == 7,
                      "commit_batch rejection changed cursors");
                auto a0 = snap_ctx(c0), a1 = snap_ctx(c1);
                check(eq_ctx(s0, a0) && eq_ctx(s1, a1), "commit_batch rejection changed rings");
            }
        }
    }

    // Shared FusedSpecRound environment on a 52-layer full-vocab synthetic target.
    SessionPool pool(w.ctx, {KvFormat::BF16, 4, 4096, 8192, 4 * kv_bytes_for_slot(KvFormat::BF16, 8192)});
    const uint64_t sid = take(pool.create_session());
    KvCache *kv = take(pool.get_kv(sid));
    std::vector<uint32_t> ids(48);
    std::iota(ids.begin(), ids.end(), 1u);

    // P2.6: invalid FusedSpecRound calls rejected before any device submission.
    {
        GlimmerRunner runner(w, KvFormat::BF16, PredictionOutput::Top64);
        runner.set_graph(true, backend);
        runner.bind_session(&pool, sid);
        DFlash2Drafter drafter(ctx, draft.root, false, w.head.format);
        auto shared = runner.drafter_target();
        auto pred = runner.prefill_chunk(ids, false, true, false, &drafter);
        const int32_t anchor0 = pred.top[0].token_id;
        FusedSpecRound fused(ctx, runner);

        SpecOptions greedy;
        greedy.draft.width = 7;
        greedy.draft.tree_temp = 1.4f;
        greedy.sampling.temperature = 0;
        greedy.sampling.top_k = 64;
        greedy.sampling.top_p = 0.95f;
        // Warm a valid greedy graph so replay-eligible cache entries exist.
        SuffixCache::Copy warm_copy;
        auto warm = fused.run(drafter, shared, anchor0, greedy, warm_copy, 1);
        check(warm.keep == 1, "warm FusedSpecRound greedy failed");
        SuffixCache::Copy copy;
        auto guard_run = [&](SpecOptions o, uint32_t rem, const char *label) {
            expect_rejected_before_device(
                [&] { (void)fused.run(drafter, shared, anchor0, o, copy, rem); }, label);
            check(kv->length(0) == drafter.length(), "rejected round advanced cursors");
        };
        guard_run(greedy, 0, "remaining=0 accepted by FusedSpecRound");
        auto o = greedy;
        o.sampling.temperature = 1.f;
        o.sampling.top_k = 65;
        guard_run(o, 4, "T>0 k=65 accepted by FusedSpecRound");
        o.sampling.top_k = 0;
        guard_run(o, 4, "T>0 k=0 accepted by FusedSpecRound");
        o = greedy;
        o.full_logits = true;
        guard_run(o, 4, "full_logits round accepted by FusedSpecRound");
        o = greedy;
        o.sampling.temperature = 1.f;
        o.sampling.top_k = 64;
        o.sampling.temperature_for_row = [](const Prediction &) { return 0.8f; };
        guard_run(o, 4, "dynamic temperature round accepted by FusedSpecRound");
        runner.set_graph(false);
        guard_run(greedy, 4, "graph-disabled FusedSpecRound accepted");
        runner.set_graph(true, backend);

        // Argmax target: T>0 k=2 must reject before submission; greedy T=0 is valid.
        GlimmerRunner arg_runner(w, KvFormat::BF16, PredictionOutput::Argmax);
        arg_runner.set_graph(true, backend);
        const uint64_t sid2 = take(pool.create_session());
        arg_runner.bind_session(&pool, sid2);
        DFlash2Drafter arg_drafter(ctx, draft.root, false, w.head.format);
        auto arg_shared = arg_runner.drafter_target();
        auto ap = arg_runner.prefill_chunk(ids, false, true, false, &arg_drafter);
        FusedSpecRound arg_fused(ctx, arg_runner);
        auto opt_sample2 = greedy;
        opt_sample2.sampling.temperature = 1.f;
        opt_sample2.sampling.top_k = 2;
        check(arg_fused.supports(opt_sample2), "k=2 sampling should pass supports() precheck");
        SuffixCache::Copy acopy;
        expect_rejected_before_device(
            [&] { (void)arg_fused.run(arg_drafter, arg_shared, ap.top[0].token_id, opt_sample2, acopy, 4); },
            "Argmax target with T>0 accepted by FusedSpecRound");
        auto aok = arg_fused.run(arg_drafter, arg_shared, ap.top[0].token_id, greedy, acopy, 1);
        check(aok.keep == 1, "greedy Argmax target round failed");
    }

    // P2.2: GraphKey separates s1a on/off and DFlash2Drafter instances.
    {
        GlimmerRunner runner(w, KvFormat::BF16, PredictionOutput::Top64);
        runner.set_graph(true, backend);
        const uint64_t sid3 = take(pool.create_session());
        KvCache *kv3 = take(pool.get_kv(sid3));
        runner.bind_session(&pool, sid3);
        DFlash2Drafter drafter(ctx, draft.root, false, w.head.format);
        auto shared = runner.drafter_target();
        auto pred = runner.prefill_chunk(ids, false, true, false, &drafter);
        int32_t anchor = pred.top[0].token_id;
        check(drafter.length() == kv3->length(0), "prefill draft/KV cursor mismatch");

        FusedSpecRound fused(ctx, runner);
        SpecOptions opt;
        opt.draft.width = 7;
        opt.draft.tree_temp = 1.4f;
        opt.sampling.temperature = 0;
        opt.sampling.top_k = 64;
        opt.sampling.top_p = 0.95f;

        drafter.set_s1a_rescue(false);
        auto a1 = traced_run(fused, drafter, shared, anchor, opt, 1);
        check(a1.kernel_delta > 0 && a1.out.keep == 1, "P2.2 s1a off first run must record");
        check(!has_kernel(a1.recorded, "dflash_d1_cond_s1_round"), "s1a off graph has s1 kernel");
        anchor = a1.out.emitted[0];
        auto a2 = traced_run(fused, drafter, shared, anchor, opt, 1);
        check(a2.kernel_delta == 0 && a2.out.keep == 1, "P2.2 s1a off warm run must replay");

        drafter.set_s1a_rescue(true);
        anchor = a2.out.emitted[0];
        auto b1 = traced_run(fused, drafter, shared, anchor, opt, 1);
        check(b1.kernel_delta > 0 && b1.out.keep == 1,
              "P2.2 toggling s1a on replayed stale off graph");
        check(has_kernel(b1.recorded, "dflash_d1_cond_s1_round") &&
                  has_kernel(b1.recorded, "dflash_d1_cond_merge"),
              "s1a on recorded graph missing s1 kernels");
        anchor = b1.out.emitted[0];
        auto b2 = traced_run(fused, drafter, shared, anchor, opt, 1);
        check(b2.kernel_delta == 0 && b2.out.keep == 1, "P2.2 s1a on warm run must replay");

        drafter.set_s1a_rescue(false);
        anchor = b2.out.emitted[0];
        auto a3 = traced_run(fused, drafter, shared, anchor, opt, 1);
        check(a3.kernel_delta == 0 && a3.out.keep == 1, "P2.2 s1a off/on/off did not reuse off graph");
        anchor = a3.out.emitted[0];

        // Same active_context() id and split bucket, different DFlash2Drafter instance.
        DFlash2Drafter drafter2(ctx, draft.root, false, w.head.format);
        drafter2.import_context(drafter.export_context());
        check(drafter2.active_context() == drafter.active_context() &&
                  drafter2.length() == drafter.length() && drafter2.length() == kv3->length(0),
              "drafter2 setup cursor/ctx mismatch");
        auto i1 = traced_run(fused, drafter, shared, anchor, opt, 1);
        check(i1.kernel_delta == 0, "P2.2 original drafter graph no longer warm");
        anchor = i1.out.emitted[0];
        drafter2.import_context(drafter.export_context());
        auto i2 = traced_run(fused, drafter2, shared, anchor, opt, 1);
        check(i2.kernel_delta > 0, "P2.2 switching DFlash2Drafter instance replayed stale graph");
        anchor = i2.out.emitted[0];
        auto i3 = traced_run(fused, drafter2, shared, anchor, opt, 1);
        check(i3.kernel_delta == 0, "P2.2 drafter2 warm graph should replay");
        runner.bind_session();
    }

#if CE_ENABLE_TELEMETRY
    // P2.4: packed-row debug attribution verified against tree depths and device scores.
    {
        GlimmerRunner runner(w, KvFormat::BF16);
        runner.set_graph(false);
        auto shared = runner.drafter_target();
        DFlash2Drafter drafter(ctx, draft.root, false, w.head.format);
        std::vector<uint32_t> toks(40, 5);
        runner.prefill_chunk(toks, false, true, false, &drafter);
        const int32_t anchor = 19;
        for (uint32_t width : {7u, 23u}) {
            DraftOptions dopt;
            dopt.width = width;
            dopt.tree_temp = 1.4f;
            dopt.key = {42, 0};
            auto tree = drafter.propose(anchor, shared, dopt);
            const auto snap = drafter.debug_last_proposal();
            const uint32_t pr = std::min(width, 15u);
            check(snap.proj_rows == pr && snap.proj_off == 1, "P2.4 snapshot proj geometry");
            check(snap.top.size() == pr * 16 && snap.partial.size() == pr * 198 * 16 &&
                      snap.hp.size() == pr * 256,
                  "P2.4 snapshot vector sizes");

            for (uint32_t n = 1; n < tree.m; ++n) {
                const uint32_t d = tree.depth[n];
                if (d < 1 || d > pr)
                    continue;
                const uint32_t row = d - snap.proj_off; // packed row = d - proj_off
                bool found = false;
                for (uint32_t i = 0; i < 16; ++i)
                    if (snap.top[row * 16 + i].token_id == tree.tokens[n])
                        found = true;
                check(found, "P2.4 tree token missing from remapped packed top row");
            }

            for (uint32_t d = 1; d <= pr; ++d) {
                const uint32_t row = d - snap.proj_off;
                for (uint32_t parent_col : {0u, 3u, 9u, 15u}) {
                    const int32_t pred_id =
                        d == 1 ? anchor
                               : snap.top[(row - 1) * 16 + parent_col].token_id;
                    auto cands = std::span(snap.top).subspan(size_t(row) * 16, 16);
                    std::array<float, 16> got{};
                    drafter.debug_score_candidates(pred_id, d, cands, got);
                    const size_t base = size_t(d - 1) * 256 + parent_col * 16;
                    for (uint32_t col = 0; col < 16; ++col) {
                        const float ref = snap.scores[base + col];
                        check(std::isfinite(got[col]) &&
                                  std::fabs(got[col] - ref) <= 0.002f + 0.002f * std::fabs(ref),
                              "P2.4 debug_score_candidates mismatched device bigram score");
                    }
                }
            }
        }
    }
#endif
}

void full_rounds(const std::shared_ptr<ZeContext> &ctx) {
    DraftFixture draft;
    Fixture f(CheckpointFormat::FRAC_Q4_256);
    // Full vocabulary, one shared transformer block and tied embedding weights.
    f.linear("lm_head", 202048, H);
    f.m.qat[std::string(text_root) + "embed_tokens"] = f.m.qat.at("lm_head");
    GlimmerWeights w(ctx, f.m, 1);
    w.checkpoint_id = "round fixture";
    auto layer = w.layers.front();
    w.layers.resize(52, layer);
    {
        SpecRunner direct(w, KvFormat::BF16, draft.root, false);
        const std::array<uint32_t, 2> ids{1, 2};
        direct.prefill(ids, {});
        check(!direct.can_run_fused_round() && direct.step(1).keep == 1, "graph-disabled fallback");
    }
    round_parity(w, draft, GraphBackend::Regular);
    spec_drafter_guards(ctx, w, draft, GraphBackend::Regular);
    if (ctx->device().advertises("ZE_extension_record_replay_graph")) {
        round_parity(w, draft, GraphBackend::Extension);
        spec_drafter_guards(ctx, w, draft, GraphBackend::Extension);
    }
}

void parity(GlimmerWeights &w, GraphBackend backend) {
    GlimmerRunner direct(w), replay(w);
    direct.set_graph(false);
    replay.set_graph(true, backend);
    std::vector<uint32_t> ids(2046);
    for (unsigned i = 0; i < ids.size(); ++i)
        ids[i] = (i * 17 + 5) % V;
    equal_prediction(direct.prefill(ids), replay.prefill(ids), false);
    for (unsigned m : {1, 16, 24, 32}) {
        for (unsigned pass = 0; pass < 3; ++pass) {
            bool full = pass == 1;
            for (unsigned j = 0; j < m; ++j)
                ids[j] = (j + pass * 11) % V;
            auto tokens = std::span(ids).first(m);
            auto gold = direct.verify_rows(tokens, full);
            auto before = launches;
            transfers.clear();
            auto got = replay.verify_rows(tokens, full);
            same(gold, got, m, full);
            if (!pass)
                check(transfers == std::vector<size_t>{step_upload_bytes, m * top_count * sizeof(TopToken)},
                      "unexpected recorded transfers");
            if (pass == 2)
                check(before == launches && transfers.empty(), "recorded again for same bucket");
        }
        if (m == 1)
            continue;
        WideTreePlan tree;
        tree.m = m;
        tree.parent[0] = -1;
        tree.anc_mask[0] = 1;
        for (unsigned i = 1; i < m; ++i) {
            auto p = (i - 1) / 2;
            tree.parent[i] = p;
            tree.depth[i] = tree.depth[p] + 1;
            tree.anc_mask[i] = tree.anc_mask[p] | (1u << i);
            tree.tokens[i] = i + 30;
        }
        same(direct.verify_rows(tree, true), replay.verify_rows(tree, true), m, true);
        std::array<uint8_t, 4> path{0, 2, 6, 14};
        direct.commit_path(path);
        replay.commit_path(path);
    }
    for (unsigned i = 0; i < 9; ++i)
        equal_prediction(direct.decode_step(i, true), replay.decode_step(i, true), true);
    // Cross the 4096-slot allocation boundary with a local and global
    // layer in the same list. The next replay must bind the grown buffers.
    equal_prediction(direct.prefill(ids), replay.prefill(ids), false);
    equal_prediction(direct.decode_step(17, true), replay.decode_step(17, true), true);
    replay.reset();
    direct.reset();
    equal_prediction(direct.decode_step(3), replay.decode_step(3), false);
    GlimmerRunner greedy(w, KvFormat::BF16, PredictionOutput::Argmax);
    greedy.set_graph(true, backend);
    direct.reset();
    for (unsigned m : {1, 16}) {
        auto input = std::span(ids).first(m);
        auto expected = direct.verify_rows(input);
        transfers.clear();
        auto actual = greedy.verify_rows(input);
        check(transfers.size() == m + 1 && transfers.front() == step_upload_bytes &&
                  std::all_of(transfers.begin() + 1, transfers.end(),
                              [](auto n) { return n == sizeof(TopToken); }),
              "greedy copy size");
        for (unsigned i = 0; i < m; ++i)
            check(!std::memcmp(&expected[i].top[0], &actual[i].top[0], sizeof(TopToken)),
                  "argmax mismatch");
    }
}
void pool_parity(GlimmerWeights &w) {
    constexpr auto fmt = KvFormat::Q4_g64;
    SessionPool pool(w.ctx, {fmt, 2, 2, 1024, 2 * kv_bytes_for_slot(fmt, 1024)});
    auto a = take(pool.create_session()), b = take(pool.create_session());
    GlimmerRunner r(w, fmt), direct(w, fmt);
    direct.set_graph(false);
    r.bind_session(&pool, a);
    auto compare = [&](uint32_t id) {
        auto gold = direct.decode_step(id, true);
        auto before = launches;
        equal_prediction(gold, r.decode_step(id, true), true);
        check(launches > before, "stale recorded session graph");
    };
    compare(1);
    auto *kv = take(pool.get_kv(a));
    auto snap = kv->export_snapshot();
    r.decode_step(0);
    kv->import_snapshot(snap);
    compare(2);
    compare(3);
    check(kv->capacity() == 4 && pool.stats().allocated_kv_bytes ==
              kv_bytes_for_slot(fmt, 4) + kv_bytes_for_slot(fmt, 2),
          "runner bypassed pool growth");
    check(bool(pool.reserve_session(a, 8)), "external reserve");
    compare(4);
    auto saved = take(pool.offload_session(a));
    try {
        r.decode_step(5);
        throw std::runtime_error("offloaded slot accepted a decode");
    } catch (const std::logic_error &) {
    }
    check(bool(pool.reload_session(a, saved)), "reload bound slot");
    r.bind_session(&pool, a);
    compare(5);

    // Restore a prefix into a smaller, unrelated slot. The import itself
    // must grow through pool admission and preserve full prediction bytes.
    PrefixCache cache;
    w.checkpoint_id = "graph fixture";
    r.set_prefix_cache(&cache, 16);
    std::vector<uint32_t> tokens(79, 12);
    direct.reset();
    auto gold = direct.prefill(tokens, true);
    r.reset();
    equal_prediction(gold, r.prefill(tokens, true), true);
    r.bind_session(&pool, b);
    equal_prediction(gold, r.prefill(tokens, true), true);
    check(r.last_prefill().matched_prefix_tokens == 78 && take(pool.get_kv(b))->capacity() == 128,
          "prefix import failed to grow bound slot");
    compare(6);
    r.bind_session(&pool, a);
    direct.reset();
    direct.prefill(tokens);
    compare(7);

    // Keep the first slot's replay addresses across wide scratch allocation,
    // growth, and destruction of a different slot.
    r.bind_session(&pool, b);
    r.reset();
    r.prefill_chunk(std::vector<uint32_t>(512, 7), true, false, false);
    check(bool(pool.destroy_session(b)), "destroy second slot");
    r.bind_session(&pool, a);
    auto expected = direct.decode_step(8);
    auto before = launches;
    equal_prediction(expected, r.decode_step(8), false);
    check(launches == before, "session switch discarded warm graph");
}
} // namespace
int main() try {
    auto loader = take(ZeLoader::open());
    auto ctx = take(ZeContext::create(loader));
    copy_bytes = loader->zeCommandListAppendMemoryCopy;
    loader->zeCommandListAppendMemoryCopy = [](auto list, auto dst, auto src, size_t n, auto... events) {
        transfers.push_back(n);
        return copy_bytes(list, dst, src, n, events...);
    };
    create_kernel_raw = loader->zeKernelCreate;
    loader->zeKernelCreate = [](ze_module_handle_t m, const ze_kernel_desc_t *d,
                                ze_kernel_handle_t *out) {
        auto rc = create_kernel_raw(m, d, out);
        if (!rc && out && *out && d && d->pKernelName)
            kernel_names[*out] = d->pKernelName;
        return rc;
    };
    append = loader->zeCommandListAppendLaunchKernel;
    loader->zeCommandListAppendLaunchKernel = [](ze_command_list_handle_t l, ze_kernel_handle_t k,
                                                 const ze_group_count_t *g, ze_event_handle_t e,
                                                 uint32_t n, ze_event_handle_t *w) {
        ++launches;
        if (capture_appended) {
            auto it = kernel_names.find(k);
            appended_names.push_back(it == kernel_names.end() ? "?" : it->second);
        }
        return append(l, k, g, e, n, w);
    };
    queue_wait = loader->zeCommandQueueSynchronize;
    event_wait = loader->zeEventHostSynchronize;
    execute_lists = loader->zeCommandQueueExecuteCommandLists;
    loader->zeCommandQueueSynchronize = [](auto... args) {
        ++waits;
        return queue_wait(args...);
    };
    loader->zeEventHostSynchronize = [](auto... args) {
        ++waits;
        return event_wait(args...);
    };
    loader->zeCommandQueueExecuteCommandLists = [](auto... args) {
        ++submissions;
        return execute_lists(args...);
    };
    auto &ext = const_cast<Extensions &>(ctx->device().functions);
    append_graph = ext.zeCommandListAppendGraphExt;
    if (append_graph)
        ext.zeCommandListAppendGraphExt = [](auto... args) {
            ++submissions;
            return append_graph(args...);
        };
    full_rounds(ctx);
    for (auto format : {CheckpointFormat::EXL3, CheckpointFormat::FRAC_Q4_256}) {
        Fixture f(format);
        GlimmerWeights w(ctx, f.m, 1, V);
        // Reuse the same weights across a complete local/local/local/global block.
        auto layer = w.layers.front();
        w.layers.resize(4, layer);
        pool_parity(w);
        parity(w, GraphBackend::Regular);
        if (ctx->device().advertises("ZE_extension_record_replay_graph"))
            parity(w, GraphBackend::Extension);
    }
    std::cout << "PASS graph replay, SWA wrap, top-64, full logits and tree commit\n";
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
