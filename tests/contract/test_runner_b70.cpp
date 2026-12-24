#include "contract/contract_gates.hpp"
#include "runner_fixture.hpp"
#include "serve/prefix_policy.hpp"
#include <iostream>

#ifdef CE_RUNNER_GPU
#include "bf16_ref.hpp"
#include <openssl/sha.h>
#include <iomanip>
#include <sstream>
#include "model/glimmer_runner.hpp"
#include "model/commands.hpp"
#include "model/glimmer_ops.hpp"
#include "model/session_pool.hpp"
#include "model/prefix_transfer.hpp"
#include "model/dflash2.hpp"
#include "draft_fixture.hpp"
#include <atomic>
#include <cmath>
#include <filesystem>
#include <unistd.h>
#endif
namespace fs = std::filesystem;
namespace {
using namespace ce;
using namespace ce::contract;
using namespace ce::ref_cpu;
void ensure(bool ok, const char *msg) {
    if (!ok)
        throw Violation(msg);
}

#ifdef CE_RUNNER_GPU
using namespace ce::model;
using namespace ce::ze;
void same_row(const Prediction &got, const Prediction &gold) {
    ensure(!std::memcmp(got.top.data(), gold.top.data(), sizeof(got.top)), "batch top-64 mismatch");
    ensure(got.logits.size() == V && gold.logits.size() == V &&
               !std::memcmp(got.logits.data(), gold.logits.data(), V * sizeof(float)),
           "batch FP32 logits mismatch");
}

auto token_sha256(std::span<const int32_t> ids) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> hash;
    SHA256(reinterpret_cast<const unsigned char *>(ids.data()), ids.size_bytes(), hash.data());
    return hash;
}

void test_batch_forward_parity(GlimmerWeights &w) {
    // Borrow the immutable synthetic weights across a complete local/global block.
    auto layer = w.layers.front();
    w.layers.resize(4, layer);
    constexpr auto fmt = KvFormat::Q4_g64;
    constexpr uint32_t cap = 4096;
    for (unsigned clients : {1, 2, 4}) {
        SessionPool pool(w.ctx, {fmt, clients, 32, cap, clients * kv_bytes_for_slot(fmt, cap)});
        GlimmerRunner runner(w, fmt);
        std::vector<std::unique_ptr<GlimmerRunner>> solo;
        std::vector<BatchSlot> batch;
        std::array<uint32_t, 4> anchors{};
        std::array<std::vector<int32_t>, 4> expected, actual;
        for (unsigned i = 0; i < clients; ++i) {
            auto id = take(pool.create_session());
            auto *kv = take(pool.get_kv(id));
            runner.bind_session(&pool, id);
            auto &cold = solo.emplace_back(std::make_unique<GlimmerRunner>(w, fmt));
            std::vector<uint32_t> prompt(i == 3 ? 2077 : 3 + i * 13);
            for (unsigned r = 0; r < prompt.size(); ++r) prompt[r] = (7 * r + 17 * i) % V;
            auto pred = runner.prefill(prompt, true);
            same_row(pred, cold->prefill(prompt, true));
            anchors[i] = pred.top[0].token_id;
            batch.push_back({&pool, id, kv, {&anchors[i], 1}, nullptr, true});
        }
        auto serial_step = [&] {
            auto rows = runner.batch_forward(batch);
            ensure(rows.size() == clients, "wrong serial batch size");
            for (unsigned i = 0; i < clients; ++i) {
                auto gold = solo[i]->decode_step(anchors[i], true);
                same_row(rows[i], gold);
                expected[i].push_back(gold.top[0].token_id);
                actual[i].push_back(rows[i].top[0].token_id);
                anchors[i] = actual[i].back();
            }
        };
        for (unsigned step = 0; step < 4; ++step) serial_step();

        std::array<WideTreePlan, 4> trees{};
        std::array<std::array<uint32_t, 16>, 4> ids{};
        std::array<uint32_t, 4> positions{};
        unsigned width = clients == 4 ? 8 : 16;
        for (unsigned i = 0; i < clients; ++i) {
            auto &t = trees[i];
            t.m = width;
            t.parent[0] = -1;
            t.anc_mask[0] = 1;
            t.tokens[0] = ids[i][0] = anchors[i];
            for (unsigned r = 1; r < width; ++r) {
                auto parent = (r - 1) / 2;
                t.parent[r] = parent;
                t.depth[r] = t.depth[parent] + 1;
                t.anc_mask[r] = t.anc_mask[parent] | (1u << r);
                t.tokens[r] = ids[i][r] = (i * 31 + r) % V;
            }
            batch[i].tokens = std::span(ids[i]).first(width);
            batch[i].tree = &t;
            positions[i] = batch[i].kv->length(0);
        }
        auto rows = runner.batch_forward(batch);
        ensure(rows.size() == clients * width, "wrong verify row count");
        for (unsigned i = 0; i < clients; ++i) {
            auto gold = solo[i]->verify_rows(trees[i], true);
            for (unsigned r = 0; r < width; ++r) same_row(rows[i * width + r], gold[r]);
            // Reject slot zero while compacting a non-contiguous ancestor chain
            // in all siblings. The last slot crosses the SWA ring boundary.
            const std::array<uint8_t, 3> path{0, 2, 5};
            auto keep = std::span(path).first(i || clients == 1 ? 3 : 0);
            runner.commit_slot_tree(*batch[i].kv, positions[i], keep);
            solo[i]->commit_path(keep);
            batch[i].tokens = {&anchors[i], 1};
            batch[i].tree = nullptr;
        }
        for (unsigned step = 0; step < 4; ++step) serial_step();
        for (unsigned i = 0; i < clients; ++i)
            ensure(token_sha256(expected[i]) == token_sha256(actual[i]), "batch token_sha256 mismatch");

        if (clients == 4) {
            // Interleave one-row top-only requests with full-logit trees.
            // The second tree starts at row ten, outside the first GEMV tile.
            for (unsigned i : {0, 2}) batch[i].full_logits = false;
            for (unsigned i : {1, 3}) {
                batch[i].tokens = std::span(ids[i]).first(width);
                batch[i].tree = &trees[i];
                positions[i] = batch[i].kv->length(0);
            }
            auto mixed = runner.batch_forward(batch);
            unsigned offset = 0;
            for (unsigned i = 0; i < clients; ++i) {
                if (!batch[i].tree) {
                    auto gold = solo[i]->decode_step(anchors[i]);
                    const auto &row = mixed.at(offset++);
                    ensure(row.logits.empty() && !std::memcmp(row.top.data(), gold.top.data(), sizeof(row.top)),
                           "mixed top-only slot mismatch");
                } else {
                    auto gold = solo[i]->verify_rows(trees[i], true);
                    for (const auto &row : gold) same_row(mixed.at(offset++), row);
                    runner.commit_slot_tree(*batch[i].kv, positions[i], {});
                    solo[i]->commit_path({});
                }
                batch[i].full_logits = true;
                batch[i].tokens = {&anchors[i], 1};
                batch[i].tree = nullptr;
            }
            ensure(mixed.size() == offset, "wrong mixed batch size");
            serial_step();
        }

        // A failure in a later slot must leave all earlier cursors untouched.
        if (clients > 1) {
            auto pos = batch.front().kv->length(0);
            auto last = anchors[clients - 1];
            anchors[clients - 1] = V;
            try {
                runner.batch_forward(batch);
                throw Violation("accepted invalid batch token");
            } catch (const std::invalid_argument &) {}
            anchors[clients - 1] = last;
            ensure(batch.front().kv->length(0) == pos, "partial batch recorded");
        }
    }

    GlimmerRunner cold(w, fmt), chunked(w, fmt);
    ensure(chunked.supports_wide_prefill(), "fixture lacks DPAS prefill");
    std::vector<uint32_t> prompt(1536);
    for (unsigned i = 0; i < prompt.size(); ++i) prompt[i] = (37 * i + 7) % V;
    auto gold = cold.prefill(prompt, true);
    for (unsigned i = 0; i < prompt.size(); i += 512) {
        auto end = i + 512 == prompt.size();
        auto row = chunked.prefill_chunk(std::span(prompt).subspan(i, 512), true, end, true);
        if (end) same_row(row, gold);
        else ensure(row.logits.empty(), "unexpected prefill readback");
    }
    same_row(chunked.decode_step(12, true), cold.decode_step(12, true));

    if (w.qat) {
    // S4 decoupled short prefill (33..512 rows, wide=false): serial-attention
    // slices advance every KV layer cursor cleanly, match serial 32-row
    // prefill, and enforce enabled/disabled chunk-size limits.
    GlimmerRunner serial_short(w, fmt), s4_short(w, fmt);
    serial_short.set_decoupled_short_prefill(false);
    s4_short.set_decoupled_short_prefill(true);
    ensure(s4_short.supports_decoupled_short_prefill() &&
               !serial_short.supports_decoupled_short_prefill(),
           "decoupled short prefill toggle");
    for (uint32_t n : {33u, 95u, 156u, 243u, 511u}) {
        std::vector<uint32_t> short_prompt(n);
        for (uint32_t r = 0; r < n; ++r) short_prompt[r] = (53 * r + 19) % V;
        serial_short.reset();
        s4_short.reset();
        Prediction p_serial, p_s4;
        for (uint32_t i = 0; i < n; i += 32) {
            const uint32_t rows = std::min(32u, n - i);
            p_serial = serial_short.prefill_chunk(
                std::span(short_prompt).subspan(i, rows), false, i + rows == n, true);
        }
        p_s4 = s4_short.prefill_chunk(short_prompt, false, true, true);
        ensure(p_s4.logits.size() == V && p_serial.logits.size() == V,
               "S4 prefill logits shape");
        for (size_t r = 0; r < p_serial.top.size(); ++r)
            ensure(p_s4.top[r].token_id == p_serial.top[r].token_id, "S4 top-64 ids match serial");
        // decode_step records only at pos == s.end on every KV layer.
        same_row(serial_short.decode_step(12, true), s4_short.decode_step(12, true));
        // Out-of-range decoupled chunks must be rejected before recording.
        bool threw = false;
        std::vector<uint32_t> too_big(513, 1u % V);
        try { s4_short.prefill_chunk(too_big, false, true, false); }
        catch (const std::invalid_argument &) { threw = true; }
        ensure(threw, "S4 rejected chunk > 512 rows");
        s4_short.reset();
        threw = false;
        try { serial_short.prefill_chunk(short_prompt, false, true, false); }
        catch (const std::invalid_argument &) { threw = true; }
        ensure(threw, "serial prefill_chunk rejected chunk > 32 rows");
    }
    }
    w.layers.resize(1);
}

void gates(std::shared_ptr<ZeContext> ctx) {
    GlimmerOps ops(ctx);
    Commands cmd(*ctx);
    auto run = [&](std::span<const uint16_t> x, std::span<float> out, bool guard = false) {
        auto n = x.size();
        auto a = take(ZeBuffer::allocate(ctx, n * 2, MemoryKind::Shared));
        auto w = take(ZeBuffer::allocate(ctx, n * 2, MemoryKind::Shared));
        auto y = take(ZeBuffer::allocate(ctx, 132, MemoryKind::Shared));
        std::memcpy(a.data(), x.data(), n * 2);
        std::fill_n(static_cast<uint16_t *>(w.data()), n, to_bf16(1));
        auto dst = static_cast<float *>(y.data()) + 16;
        if (guard)
            std::memcpy(dst - 16, out.data() - 16, 132);
        ops.bf16_linear(cmd.get(), 1, static_cast<uint16_t *>(a.data()), static_cast<uint16_t *>(w.data()),
                        dst, n, 1, 1);
        cmd.flush();
        if (guard) {
            std::memcpy(out.data() - 16, dst - 16, 132);
            ensure(!std::memcmp(a.data(), x.data(), n * 2), "modified input");
        } else
            out[0] = *dst;
    };
    auto dot = [&](const std::vector<uint16_t> &x) {
        float f;
        run(x, {&f, 1});
        return f;
    };
    auto identity = [](double x) { return x; };
    gate1_nonfinite([&](float x) { return dot({to_bf16(x)}); }, identity);
    expect_planted_control_fails("class", [&] { gate1_nonfinite([](float) { return 0; }, identity); });
    std::vector<uint16_t> x(257, to_bf16(1));
    gate2_repeatability(std::span<const uint16_t>(x), 1, [&](auto src, auto dst) { run(src, dst, true); });
    expect_planted_control_fails("guard", [&] {
        gate2_repeatability(std::span<const uint16_t>(x), 1, [](auto, auto dst) { dst.data()[-1] = 0; });
    });
    auto actual = [&](size_t n) { return std::array{dot(std::vector<uint16_t>(n, to_bf16(1)))}; };
    auto expected = [](size_t n) { return std::array{double(n)}; };
    gate3_edges({1, 16, 1, 19968}, actual, expected);
    expect_planted_control_fails("tail", [&] {
        gate3_edges({1, 16, 1, 19968}, [](size_t n) { return std::array{float(n / 16 * 16)}; }, expected);
    });
    // Exercise nontrivial row pitches and a final one-column stream tail.
    constexpr unsigned rows = 3, k = 257, n = 7;
    std::array<uint16_t, rows * k> activations;
    std::array<uint16_t, n * k> weights;
    Matrix host;
    for (size_t i = 0; i < activations.size(); ++i) {
        activations[i] = to_bf16((int(i % 31) - 15) * 0.125);
        host.push_back(from_bf16(activations[i]));
    }
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = to_bf16((int(i % 17) - 8) * 0.25);
    TensorView tensor{"BF16", {n, k}, {reinterpret_cast<const uint8_t *>(weights.data()), sizeof(weights)}};
    auto gold = bf16_matmul(tensor, host);
    auto a = take(ZeBuffer::allocate(ctx, sizeof(activations), MemoryKind::Shared));
    auto w = take(ZeBuffer::allocate(ctx, sizeof(weights), MemoryKind::Shared));
    auto out = take(ZeBuffer::allocate(ctx, rows * n * 4, MemoryKind::Shared));
    std::memcpy(a.data(), activations.data(), sizeof(activations));
    std::memcpy(w.data(), weights.data(), sizeof(weights));
    auto y = static_cast<float *>(out.data());
    for (unsigned first = 0; first < n; first += 3)
        ops.bf16_linear(cmd.get(), rows, static_cast<uint16_t *>(a.data()),
                        static_cast<uint16_t *>(w.data()) + first * k, y + first, k, n,
                        std::min(3u, n - first));
    cmd.flush();
    ensure(std::equal(gold.begin(), gold.end(), y), "BF16 multi-row pitch or tail");
    gate4_accumulation([&](auto values) {
        std::vector<uint16_t> v(values.size());
        for (size_t j = 0; j < v.size(); j++)
            v[j] = to_bf16(values[j / 64 * 64 + j % 16 * 4 + j % 64 / 16]);
        return dot(v);
    });
    expect_planted_control_fails("fp16", [&] {
        gate4_accumulation([](auto v) {
            _Float16 s = 0;
            for (float a : v)
                s = _Float16(s + a);
            return float(s);
        });
    });
    auto meta = xpu::bf16_ref;
    gate5_hardware(meta);
    meta.spill_bytes = 4;
    expect_planted_control_fails("spill", [&] { gate5_hardware(meta); });
}

struct RunnerTempDir {
    std::filesystem::path path;
    explicit RunnerTempDir(const char *tag) {
        static std::atomic<unsigned> counter{0};
        path = std::filesystem::temp_directory_path() /
               (std::string("ce-runner-") + tag + "-" + std::to_string(::getpid()) + "-" +
                std::to_string(counter.fetch_add(1)));
        std::filesystem::create_directories(path);
    }
    ~RunnerTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void set_production(GlimmerRunner &r) {
#if CE_ENABLE_TELEMETRY
    r.set_plan(TelemetryPlan::Production);
#else
    (void)r;
#endif
}

void check_full_match(const Prediction &got, const Prediction &gold, uint32_t vocab, const char *what) {
    ensure(std::memcmp(got.top.data(), gold.top.data(), sizeof(got.top)) == 0, what);
    ensure(got.logits.size() == vocab && gold.logits.size() == vocab, "full logits vector size");
    ensure(std::memcmp(got.logits.data(), gold.logits.data(), size_t(vocab) * sizeof(float)) == 0, what);
}

void check_kv_match(const KvCache &a, const KvCache &b, uint32_t seq_len) {
    auto sa = a.export_snapshot(), sb = b.export_snapshot();
    ensure(sa.seq_len == seq_len && sb.seq_len == seq_len && sa.lengths == sb.lengths,
           "KV snapshot lengths mismatch");
    for (size_t l = 0; l < 52; ++l)
        ensure(sa.layers[l] == sb.layers[l], "KV layer bytes mismatch");
}

void check_draft_match(const DraftContextSnapshot &a, const DraftContextSnapshot &b) {
    ensure(a.length == b.length && a.k_rings == b.k_rings && a.v_rings == b.v_rings,
           "draft context ring bytes mismatch");
}

// P1.6: 52-layer synthetic model (borrowed layer-0 weights) covering restored
// prefixes, non-final Layer-51 kv_only and S4 decoupled short prefill in both
// BF16 and Q4_g64 global KV, plus P1.2 cross-mode Argmax/Top64 cache safety.
void test_52layer_and_crossmode(const std::shared_ptr<ZeContext> &ctx) {
    {
        DraftFixture draft;
        uint32_t case_id = 0;
        for (KvFormat fmt : {KvFormat::BF16, KvFormat::Q4_g64}) {
            Fixture f(CheckpointFormat::FRAC_Q4_256);
            f.linear("lm_head", 202048, H);
            f.m.qat[std::string(text_root) + "embed_tokens"] = f.m.qat.at("lm_head");
            GlimmerWeights w(ctx, f.m, 1, 202048);
            w.checkpoint_id = "syn52-" + std::string(fmt == KvFormat::BF16 ? "bf16" : "q4");
            auto layer0 = w.layers.front();
            w.layers.resize(52, layer0); // borrow immutable layer-0 tensors across all 52 layers
            ensure(w.vocab == 202048 && w.qat != nullptr, "52-layer synthetic QAT weights");
            ensure(w.layers.back().linear[0].out_features == 8704 &&
                       w.layers.back().linear[0].in_features == 6656,
                   "52-layer kv_only stacked K/V shape");

            SessionPool pool(ctx, {fmt, 4, 4096, 8192, 8 * kv_bytes_for_slot(fmt, 4096)});
            std::array<uint64_t, 4> sids{};
            for (auto &s : sids) s = take(pool.create_session());
            RunnerTempDir tmp("p16-52");
            constexpr uint32_t NMAX = 2200;
            std::vector<uint32_t> tokens(NMAX);
            for (uint32_t i = 0; i < NMAX; ++i) tokens[i] = (i * 37 + 11) % 200000u;

            // A1: PrefixCache + set_prefix_cache + prefill (cached_prefill) RAM and CEPC spill tiers.
            for (auto pr : {std::pair<uint32_t, uint32_t>{194, 300}, {256, 511}, {511, 512},
                            {510, 512}, {511, 513}, {2064, 2112}, {2079, 2112}}) {
                const uint32_t from = pr.first, n = pr.second;
                for (bool spill : {false, true}) {
                    GlimmerRunner probe(w, fmt);
                    set_production(probe);
                    const bool wide = n >= 512 && probe.supports_wide_prefill();
                    const PrefixFingerprint fp{w.checkpoint_id + (wide ? "/dpas" : "/serial"),
                                               w.head.format, fmt, false, "", 256};
                    const fs::path spill_sub = tmp.path / ("c" + std::to_string(case_id++));
                    const PrefixCacheConfig ccfg{4ULL << 30, spill ? spill_sub : fs::path()};
                    const uint64_t prod_sid = sids[0];
                    PrefixSnapshot snap;
                    {
                        GlimmerRunner prod(w, fmt);
                        set_production(prod);
                        prod.bind_session(&pool, prod_sid);
                        prod.reset();
                        // Prefix KV must be produced under the target prompt's /wide vs /serial
                        // namespace (wide depends on full target length n, not from).
                        const uint32_t pchunk = wide ? 1024u : 32u;
                        for (uint32_t pos = 0; pos < from; pos += pchunk) {
                            const uint32_t len = std::min(pchunk, from - pos);
                            prod.prefill_chunk(std::span(tokens).subspan(pos, len), wide, false, false, nullptr);
                        }
                        KvCache *pkv = take(pool.get_kv(prod_sid));
                        ensure(pkv->length(0) == from, "producer KV length");
                        snap = model::capture_prefix(fp, std::span(tokens).first(from), *pkv, nullptr);
                        ensure(snap.seq_len == from, "captured snapshot seq_len");
                    }
                    for (bool full : {true, false}) {
                        PrefixCache cache(ccfg); // fresh cache per full mode: single candidate, exact tier
                        ensure(bool(cache.insert(snap)), "cache insert prefix");
                        if (spill) {
                            ensure(bool(cache.spill_all()), "spill_all prefix");
                            ensure(cache.stats().ram_entries == 0, "spill_all drained RAM");
                        }
                        PrefixCache empty_cache({1ULL << 30, {}}); // ReadOnly miss path for prod/ref via cached_prefill
                        const uint64_t ref_sid = sids[1];
                        const uint64_t rest_sid = sids[2];
                        GlimmerRunner ref(w, fmt), rest(w, fmt);
                        set_production(ref);
                        set_production(rest);
                        ref.set_prefix_cache(&empty_cache, 256, PrefixWrite::ReadOnly);
                        ref.bind_session(&pool, ref_sid);
                        rest.bind_session(&pool, rest_sid);
                        ref.reset();
                        rest.reset();
                        auto ref_pred = ref.prefill(std::span(tokens).first(n), full);
                        rest.set_prefix_cache(&cache, 256, PrefixWrite::ReadOnly);
                        auto rest_pred = rest.prefill(std::span(tokens).first(n), full);
                        (void)full;
                        ensure(rest.last_prefill().matched_prefix_tokens == from,
                               "cached_prefill restored expected prefix length");
                        ensure(rest.last_prefill().prefix_from_spill == spill,
                               "cached_prefill from_spill flag matches tier");
                        if (std::memcmp(rest_pred.top.data(), ref_pred.top.data(), sizeof(rest_pred.top)) != 0) {
                            int diff_elems = 0;
                            float max_d = 0;
                            for (size_t ti = 0; ti < 64; ++ti) {
                                float d = std::fabs(rest_pred.top[ti].value - ref_pred.top[ti].value);
                                if (rest_pred.top[ti].token_id != ref_pred.top[ti].token_id || d > 0) {
                                    ++diff_elems;
                                    max_d = std::max(max_d, d);
                                }
                            }
                            std::cerr << "A1 top mismatch from=" << from << " n=" << n << " full=" << full
                                      << " spill=" << spill << " diff_elems=" << diff_elems << " max_d=" << max_d
                                      << " got_id0=" << rest_pred.top[0].token_id << " ref_id0=" << ref_pred.top[0].token_id << "\n";
                            ensure(false, "restored top-64 != cold prefill top-64");
                        }
                        if (full)
                            ensure(rest_pred.logits.size() == w.vocab &&
                                       std::memcmp(rest_pred.logits.data(), ref_pred.logits.data(),
                                                   size_t(w.vocab) * sizeof(float)) == 0,
                                   "restored full FP32 logits != cold prefill");
                        KvCache *rkv = take(pool.get_kv(ref_sid)), *skv = take(pool.get_kv(rest_sid));
                        check_kv_match(*rkv, *skv, n);

                        const uint32_t next_tok = uint32_t(rest_pred.top[0].token_id) % w.vocab;
                        auto rn = ref.decode_step(next_tok, true);
                        auto sn = rest.decode_step(next_tok, true);
                        check_full_match(sn, rn, w.vocab, "next decode after restore mismatch");
                    }
                }
            }

            // A3: Manual restore_prefix + S4 decoupled prefill_chunk suffix + draft rings + next decode,
            // comparing two independent runners and two independent drafters side by side.
            DFlash2Drafter dref(w.ctx, draft.root, false, w.head.format);
            DFlash2Drafter drest(w.ctx, draft.root, false, w.head.format);
            for (auto pr : {std::pair<uint32_t, uint32_t>{194, 300}, {256, 511}, {511, 512},
                            {194, 500}, {500, 512}, {2032, 2112}, {2064, 2112}, {2079, 2112}}) {
                const uint32_t from = pr.first, n = pr.second;
                for (bool s4_on : {false, true}) {
                    const uint64_t rsid = sids[1], ssid = sids[2];
                    GlimmerRunner rr(w, fmt), sr(w, fmt);
                    set_production(rr);
                    set_production(sr);
                    rr.set_decoupled_short_prefill(false); // serial 32-row reference
                    sr.set_decoupled_short_prefill(s4_on);
                    rr.bind_session(&pool, rsid);
                    sr.bind_session(&pool, ssid);
                    (void)rr.drafter_target(); // allocates feature staging for draft prefill
                    (void)sr.drafter_target();
                    rr.reset();
                    sr.reset();
                    KvCache *rkv = take(pool.get_kv(rsid)), *skv = take(pool.get_kv(ssid));

                    dref.reset();
                    for (uint32_t pos = 0; pos < from; pos += 32) {
                        const uint32_t len = std::min(32u, from - pos);
                        rr.prefill_chunk(std::span(tokens).subspan(pos, len), false, false, false, &dref, n);
                    }
                    ensure(rkv->length(0) == from && dref.length() == from, "reference at from cursor");
                    const PrefixFingerprint fp{"syn52-manual", w.head.format, fmt, true, dref.identity(), 256};
                    const auto ps = model::capture_prefix(fp, std::span(tokens).first(from), *rkv, &dref);
                    model::restore_prefix(ps, *skv, &drest, 52);
                    ensure(drest.length() == from && skv->length(0) == from && drest.length() == skv->length(0),
                           "restored draft/KV cursors at from");

                    // Production HTTP checkpoint planner (256-token aligned boundaries):
                    // 194->300 plans 194->256 (62 nonpredicting rows, Layer-51 kv_only, boundary
                    // checkpoint save) then 256->300 (44 predicting rows). 256->511 is a single
                    // 255-row S4 chunk; 511/512 and SWA wrap (2032/2064/2079 around 2048/2080) also run.
                    Prediction rp{}, sp{};
                    std::vector<uint32_t> rr_lens, sr_lens;
                    for (uint32_t pos = from; pos < n;) {
                        const auto plan = serve::plan_prefix_chunk(pos, n, 256u, 32u, true, false);
                        const uint32_t len = plan.end - pos;
                        const bool final = plan.end == n;
                        rr_lens.push_back(len);
                        rp = rr.prefill_chunk(std::span(tokens).subspan(pos, len), false, final, final,
                                              &dref, plan.draft_earliest);
                        ensure(rkv->length(0) == plan.end && dref.length() == plan.end,
                               "A3 reference chunk cursors at plan.end");
                        pos = plan.end;
                    }
                    for (uint32_t pos = from; pos < n;) {
                        const auto plan =
                            serve::plan_prefix_chunk(pos, n, 256u, s4_on ? 512u : 32u, true, false);
                        const uint32_t len = plan.end - pos;
                        const bool final = plan.end == n;
                        sr_lens.push_back(len);
                        sp = sr.prefill_chunk(std::span(tokens).subspan(pos, len), false, final, final,
                                              &drest, plan.draft_earliest);
                        ensure(skv->length(0) == plan.end && drest.length() == plan.end,
                               "A3 S4 chunk cursors at plan.end");
                        pos = plan.end;
                    }
                    if (from == 194u && n == 300u) {
                        ensure(rr_lens == std::vector<uint32_t>({32u, 30u, 32u, 12u}),
                               "A3 reference 194->300 32-row chunk sequence");
                        if (s4_on)
                            ensure(sr_lens == std::vector<uint32_t>({62u, 44u}),
                                   "A3 S4 194->300 exact 62+44 checkpoint sequence");
                    }
                    if (s4_on && from == 256u && n == 511u)
                        ensure(sr_lens == std::vector<uint32_t>{255u},
                               "A3 S4 256->511 single 255-row chunk");
                    check_full_match(sp, rp, w.vocab, "A3 suffix full logits/top mismatch");
                    check_kv_match(*rkv, *skv, n);
                    check_draft_match(dref.export_context(), drest.export_context());

                    // Next decode step with draft commit.
                    const uint32_t tok = uint32_t(rp.top[0].token_id) % w.vocab;
                    auto rd = rr.prefill_chunk(std::span(&tok, 1), false, true, true, &dref, n + 1);
                    auto sd = sr.prefill_chunk(std::span(&tok, 1), false, true, true, &drest, n + 1);
                    check_full_match(sd, rd, w.vocab, "A3 next decode with draft logits/top mismatch");
                    check_kv_match(*rkv, *skv, n + 1);
                    check_draft_match(dref.export_context(), drest.export_context());
                    ensure(dref.length() == rkv->length(0) && drest.length() == skv->length(0) &&
                               dref.length() == drest.length(),
                           "A3 next decode cursors aligned");
                }
            }
        }
    }

    // Part B: P1.2 cross-mode Argmax vs Top64 publication and restore (RAM + CEPC).
    for (KvFormat fmt : {KvFormat::BF16, KvFormat::Q4_g64}) {
        Fixture f(CheckpointFormat::FRAC_Q4_256); // small V=192 fixture head
        GlimmerWeights w(ctx, f.m, 1, V);        // V = 192 from runner_fixture
        w.checkpoint_id = "xmode-" + std::string(fmt == KvFormat::BF16 ? "bf16" : "q4");
        const uint32_t n = 300; // < 512 -> wide=false -> "/serial" fingerprint suffix
        std::vector<uint32_t> tokens(n);
        for (uint32_t i = 0; i < n; ++i) tokens[i] = (i * 13 + 5) % V;
        const PrefixFingerprint fp{w.checkpoint_id + "/serial", w.head.format, fmt, false, "", 256};

        GlimmerRunner top_cold(w, fmt, PredictionOutput::Top64), arg_cold(w, fmt, PredictionOutput::Argmax);
        set_production(top_cold);
        set_production(arg_cold);
        auto p_top64 = top_cold.prefill(tokens, false);
        auto p_arg = arg_cold.prefill(tokens, false);
        ensure(p_arg.top[0].token_id == p_top64.top[0].token_id, "top1 vs top64 winner agree");
        for (size_t i = 1; i < 64; ++i)
            ensure(p_arg.top[i].value == 0.0f && p_arg.top[i].token_id == 0, "cold Argmax top tail zero");

        for (bool spill : {false, true}) {
            RunnerTempDir tmp("xmode");
            const auto dir = tmp.path / "cepc";
            PrefixCacheConfig cfg{1ULL << 30, spill ? dir : std::filesystem::path()};
            const uint32_t block = 256;

            // (1) Top64 writer -> Argmax reader.
            {
                PrefixCache cache(cfg);
                {
                    GlimmerRunner top_w(w, fmt, PredictionOutput::Top64);
                    set_production(top_w);
                    top_w.set_prefix_cache(&cache, block, PrefixWrite::RepeatAndBoundary);
                    auto pw = top_w.prefill(tokens, false);
                    ensure(std::memcmp(pw.top.data(), p_top64.top.data(), sizeof(pw.top)) == 0,
                           "Top64 writer cached prefill matches cold Top64");
                    auto hit = cache.lookup_longest(fp, tokens);
                    ensure(hit && *hit && (*hit)->snapshot->has_prediction, "Top64 writer has_prediction");
                    if (spill) ensure(bool(cache.spill_all()), "spill Top64 predictions");
                }
                if (spill) {
                    PrefixCache rcfg_cache({1ULL << 30, dir});
                    GlimmerRunner arg_r(w, fmt, PredictionOutput::Argmax);
                    set_production(arg_r);
                    arg_r.set_prefix_cache(&rcfg_cache, block, PrefixWrite::RepeatAndBoundary);
                    auto ar = arg_r.prefill(tokens, false);
                    ensure(arg_r.last_prefill().matched_prefix_tokens == n, "Argmax restored N from CEPC");
                    ensure(arg_r.last_prefill().prefix_from_spill, "Argmax hit came from spill");
                    ensure(ar.top[0].token_id == p_arg.top[0].token_id, "Argmax restored top[0] id");
                    for (size_t i = 1; i < 64; ++i)
                        ensure(ar.top[i].value == 0.0f && ar.top[i].token_id == 0, "Argmax restored zero tail");
                } else {
                    GlimmerRunner arg_r(w, fmt, PredictionOutput::Argmax);
                    set_production(arg_r);
                    arg_r.set_prefix_cache(&cache, block, PrefixWrite::RepeatAndBoundary);
                    auto ar = arg_r.prefill(tokens, false);
                    ensure(arg_r.last_prefill().matched_prefix_tokens == n, "Argmax restored N from RAM");
                    ensure(!arg_r.last_prefill().prefix_from_spill, "Argmax hit from RAM");
                    ensure(ar.top[0].token_id == p_arg.top[0].token_id, "Argmax RAM restored top[0] id");
                    for (size_t i = 1; i < 64; ++i)
                        ensure(ar.top[i].value == 0.0f && ar.top[i].token_id == 0, "Argmax RAM zero tail");
                }
            }

            // (2) Argmax writer -> Top64 reader.
            {
                PrefixCache cache2(cfg);
                {
                    GlimmerRunner arg_w(w, fmt, PredictionOutput::Argmax);
                    set_production(arg_w);
                    arg_w.set_prefix_cache(&cache2, block, PrefixWrite::RepeatAndBoundary);
                    auto aw = arg_w.prefill(tokens, false);
                    ensure(std::memcmp(aw.top.data(), p_arg.top.data(), sizeof(aw.top)) == 0,
                           "Argmax writer prefill matches cold");
                    auto hit = cache2.lookup_longest(fp, tokens);
                    ensure(hit && *hit && (*hit)->matched_tokens == n, "Argmax writer cached N snapshot");
                    ensure(!(*hit)->snapshot->has_prediction, "Argmax must not publish has_prediction");
                    if (spill) ensure(bool(cache2.spill_all()), "spill Argmax snapshots");
                }
                if (spill) {
                    PrefixCache rcfg2({1ULL << 30, dir});
                    GlimmerRunner top_r(w, fmt, PredictionOutput::Top64);
                    set_production(top_r);
                    top_r.set_prefix_cache(&rcfg2, block, PrefixWrite::RepeatAndBoundary);
                    auto tr = top_r.prefill(tokens, false);
                    ensure(std::memcmp(tr.top.data(), p_top64.top.data(), sizeof(tr.top)) == 0,
                           "CEPC Top64 reader after Argmax matches cold Top64");
                } else {
                    GlimmerRunner top_r(w, fmt, PredictionOutput::Top64);
                    set_production(top_r);
                    top_r.set_prefix_cache(&cache2, block, PrefixWrite::RepeatAndBoundary);
                    auto tr = top_r.prefill(tokens, false);
                    ensure(std::memcmp(tr.top.data(), p_top64.top.data(), sizeof(tr.top)) == 0,
                           "RAM Top64 reader after Argmax matches cold Top64");
                }
            }
        }
    }
}
#endif
} // namespace

int main() try {
#ifdef CE_RUNNER_GPU
    auto ctx = take(ZeContext::create(take(ZeLoader::open())));
    gates(ctx);
    test_52layer_and_crossmode(ctx);
#endif
    for (auto f : {CheckpointFormat::EXL3, CheckpointFormat::FRAC_Q4_256}) {
        Fixture fixture(f);
        std::array<uint32_t, 2> ids{7, 17};
        GlimmerReference ref{fixture.m, KvFormat::BF16};
        auto expected = ref.logits(ref.layer(0, ref.embed(ids)), V);
        ensure(expected.size() == V &&
                   std::all_of(expected.begin(), expected.end(),
                               [](double v) { return std::isfinite(v) && std::abs(v) <= 20; }),
               "invalid reference logits");
        auto winner = std::max_element(expected.begin(), expected.end()) - expected.begin();
        ensure(winner == (f == CheckpointFormat::EXL3 ? 88 : 99), "CPU winner changed");
        std::cout << fixture.m.format_name() << " CPU top="
                  << std::distance(expected.begin(), std::max_element(expected.begin(), expected.end()))
                  << std::endl;
#ifdef CE_RUNNER_GPU
        GlimmerWeights w(ctx, fixture.m, 1, V);
        test_batch_forward_parity(w);
        GlimmerRunner runner(w);
#if CE_ENABLE_TELEMETRY
        runner.set_plan(TelemetryPlan::Production);
#endif
        auto result = runner.prefill(ids, true);
        ensure(result.logits.size() == V, "padding");
        unsigned char hash[32];
        SHA256(reinterpret_cast<const unsigned char *>(result.logits.data()), V * 4, hash);
        std::ostringstream hex;
        for (auto b : hash)
            hex << std::hex << std::setfill('0') << std::setw(2) << unsigned(b);
        // BMG-G31 Production golden. Both build presets must reproduce all
        // 192 softcapped FP32 values, including the final partial H128 block.
        auto golden = f == CheckpointFormat::EXL3
                          ? "fed395260a06f6e08a4aee016a06e1296074ca9a3442756d697ca9e041dbce4d"
                          : "206b6869e0a0da902d8d9eaa19c7e3e90ddd6127318a9d151a57f0b2c9f2bfda";
        ensure(hex.str() == golden, "Production logit hash changed");
        std::cout << "Production SHA256 " << hex.str() << std::endl;
        double diff = 0, norm = 0;
        for (unsigned i = 0; i < V; i++) {
            double d = result.logits[i] - expected[i];
            diff += d * d;
            norm += expected[i] * expected[i];
        }
        std::cout << "rel_l2=" << std::sqrt(diff / norm) << " top=" << result.top[0].token_id << std::endl;
        ensure(norm > 0 && std::sqrt(diff / norm) < 2.e-6 && result.top.front().token_id == winner,
               "CPU/GPU mismatch");
        for (auto t : result.top)
            ensure(unsigned(t.token_id) < V && t.value == result.logits[t.token_id], "top64 padding");
        runner.reset();
        runner.decode_step(ids[0]);
        ensure(runner.decode_step(ids[1], true).logits == result.logits, "decode parity");
#if CE_ENABLE_TELEMETRY
        ensure(runner.captures().empty(), "production capture");
        runner.reset();
        runner.set_plan(TelemetryPlan::Verification);
        ensure(runner.prefill(ids).logits == result.logits && runner.captures().size() == 7,
               "diagnostic parity");
#endif
#endif
    }
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
