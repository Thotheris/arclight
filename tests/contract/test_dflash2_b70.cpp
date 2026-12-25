#include "dflash2_test_common.hpp"

namespace {
static_assert(offsetof(DeviceRoundState, copy_tokens) == 64 && offsetof(DeviceRoundState, seed) == 128 &&
              offsetof(DeviceRoundState, request_id) == 136 && offsetof(DeviceRoundState, pos) == 144 &&
              offsetof(DeviceRoundState, top_p) == 152 && offsetof(DeviceRoundState, anchor) == 160 &&
              offsetof(DeviceRoundState, width) == 164 && offsetof(DeviceRoundState, m) == 168 &&
              offsetof(DeviceRoundState, split_k) == 172 &&
              offsetof(DeviceRoundState, scoring_mode) == 176 &&
              offsetof(DeviceRoundState, tree_temp) == 180 &&
              offsetof(DeviceRoundState, ze_beta) == 184 &&
              offsetof(DeviceRoundState, temperature) == 188 &&
              offsetof(DeviceRoundState, top_k) == 192 && offsetof(DeviceRoundState, remaining) == 196 &&
              offsetof(DeviceRoundState, copy_count) == 200);
static_assert(offsetof(DeviceRoundResult, path) == 128 && offsetof(DeviceRoundResult, keep) == 160 &&
              offsetof(DeviceRoundResult, eos) == 164 && offsetof(DeviceRoundResult, err) == 168 &&
              offsetof(DeviceRoundResult, needs_compact) == 172);

// Find two adversarial draws using the same host library as target_sampling.
// Narrowing the cumulative sum or either logarithm must change the winner.
void precision_cases(auto test) {
    TargetSampling s{1, 64, .95, {0, 53}};
    Prediction row;
    double sum = 0, cum = 0;
    float small_sum = 0, small_cum = 0;
    for (int i = 0; i < 64; ++i) {
        float x = i < 60 ? -i * 1.e-6f : -.2364f;
        row.top[i] = {x, 4000 + i};
        sum += std::exp(double(x));
        small_sum += std::exp(x);
        if (i == 59) {
            cum = sum;
            small_cum = small_sum;
        }
    }
    s.top_p = (cum / sum + double(small_cum) / small_sum) / 2;
    ensure(std::abs(s.top_p - .95) < .001, "nucleus fixture");
    auto narrowed = s;
    narrowed.top_p = small_cum < s.top_p * small_sum ? cum / sum + 1.e-8 : cum / sum - 1.e-8;
    for (; s.key.seed < 10000; ++s.key.seed) {
        narrowed.key = s.key;
        if (target_draw(row, 101, s) != target_draw(row, 101, narrowed))
            break;
    }
    ensure(s.key.seed < 10000, "FP32 nucleus control insensitive");
    expect_planted_control_fails("FP32 nucleus", [&] {
        ensure(target_draw(row, 101, s) == target_draw(row, 101, narrowed), "nucleus boundary");
    });
    test(row, s);
    s.top_k = 2;
    s.top_p = 1;
    for (s.key.seed = 0; s.key.seed < 10000; ++s.key.seed) {
        double a = uniform01(s.key, 101, 4000), b = uniform01(s.key, 101, 4001);
        float delta = std::log(-std::log(b)) - std::log(-std::log(a));
        if (delta >= 0)
            continue;
        row.top[1].value = delta;
        int narrow =
            -std::log(-std::log(float(a))) >= delta - std::log(-std::log(float(b))) ? 4000 : 4001;
        if (target_draw(row, 101, s) != narrow) {
            expect_planted_control_fails(
                "FP32 Gumbel", [&] { ensure(target_draw(row, 101, s) == narrow, "Gumbel boundary"); });
            test(row, s);
            return;
        }
    }
    throw Violation("FP32 Gumbel control insensitive");
}

void nan_guard() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    WideTreePlan tree;
    tree.m = 1;
    tree.parent[0] = -1;
    tree.anc_mask[0] = 1;
    tree.tokens[0] = 0;
    TargetSampling greedy{0.f, 0, 1, {7, 11}};
    auto throws_msg = [](std::string_view message, auto &&fn) {
        try {
            fn();
        } catch (const std::invalid_argument &e) {
            ensure(std::string_view(e.what()) == message, "unexpected sampling error");
            return;
        }
        throw Violation("sampling error not raised");
    };
    Prediction row;
    for (int i = 0; i < 64; ++i)
        row.top[i] = {2.f - i * .01f, 100 + i};
    ensure(target_draw(row, 9, greedy) == 100, "finite greedy draw");
    Prediction sparse;
    sparse.top[0] = {-.5f, 42};
    ensure(target_draw(sparse, 9, greedy) == 42, "greedy ignores zero sentinel tail");
    // Trailing NaNs are valid prefix-cache top-tail sentinels; greedy uses top[0].
    sparse.top[63] = {nan, 0};
    ensure(target_draw(sparse, 9, greedy) == 42, "greedy ignores NaN sentinel tail");
    auto rejects = [&](const Prediction &p, TargetSampling s) {
        throws_msg("NaN target logit", [&] { (void)target_draw(p, 9, s); });
    };
    expect_planted_control_fails("greedy NaN guard", [&] { rejects(row, greedy); });
    Prediction bad_top;
    bad_top.top[0] = {nan, 7};
    rejects(bad_top, greedy);
    throws_msg("NaN target logit",
               [&] { (void)verify_tree_exact(tree, std::span(&bad_top, 1), 9, greedy); });
    // Non-empty full logits must fail closed anywhere in the greedy scan.
    std::array<float, 4> raw{1.f, -2.f, nan, 3.f};
    Prediction with_logits;
    with_logits.top[0] = {3.f, 3};
    with_logits.logits.assign(raw.begin(), raw.end());
    rejects(with_logits, greedy);
    throws_msg("NaN target logit", [&] { (void)verify_tree_exact(tree, raw, 4, 9, greedy); });
    with_logits.logits[2] = -2.f;
    ensure(target_draw(with_logits, 9, greedy) == 3, "finite full logits greedy draw");
    // Temperature > 0: bounded top-k checks only selected entries; unbounded
    // sampling requires full logits and rejects NaNs anywhere in them.
    TargetSampling topk{1.f, 8, .95, {7, 11}};
    Prediction selected;
    for (int i = 0; i < 64; ++i)
        selected.top[i] = {1.f - i * .01f, 200 + i};
    selected.top[8] = {nan, 999};
    (void)target_draw(selected, 9, topk);
    selected.top[0].value = nan;
    rejects(selected, topk);
    selected.top[0].value = 1.f;
    TargetSampling unbounded{1.f, 65, .95, {7, 11}};
    throws_msg("full logits required for unbounded sampling",
               [&] { (void)target_draw(selected, 9, unbounded); });
    Prediction unbounded_row = selected;
    unbounded_row.logits = {1.f, nan, -2.f};
    throws_msg("NaN target logit", [&] { (void)target_draw(unbounded_row, 9, unbounded); });
}
void verification() {
    WideTreePlan tree;
    tree.m = 4;
    tree.parent[0] = -1;
    tree.anc_mask[0] = 1;
    tree.tokens[1] = 2;
    tree.tokens[2] = 1;
    tree.tokens[3] = 0;
    tree.parent[1] = tree.parent[2] = 0;
    tree.parent[3] = 2;
    tree.depth[1] = tree.depth[2] = 1;
    tree.depth[3] = 2;
    tree.anc_mask[1] = 3;
    tree.anc_mask[2] = 5;
    tree.anc_mask[3] = 13;
    std::array<float, 12> logits{0, 3, 3, 1, 2, 3, 3, 2, 1, 0, 1, 2};
    auto exact = verify_tree_exact(tree, logits, 3, 19);
    ensure(exact.keep == 3 && exact.path[1] == 2 && exact.path[2] == 3 && exact.emitted[0] == 1 &&
               exact.emitted[1] == 0 && exact.emitted[2] == 2,
           "greedy tie and bonus");
    std::mt19937 rng(41);
    for (unsigned i = 0; i < 10000; ++i) {
        auto test = logits;
        for (auto &v : test)
            v = int(rng() % 11) - 5;
        auto path = verify_tree_exact(tree, test, 3, 19);
        unsigned row = 0;
        for (unsigned j = 0; j < path.keep; ++j) {
            auto first = test.begin() + row * 3;
            int serial = std::max_element(first, first + 3) - first;
            ensure(path.path[j] == row && path.emitted[j] == serial, "greedy serial mismatch");
            unsigned next = 1;
            while (next < tree.m && (tree.parent[next] != int(row) || tree.tokens[next] != serial))
                ++next;
            ensure((next == tree.m) == (j + 1 == path.keep), "greedy stop");
            row = next;
        }
    }
    for (int eos : {200001, 200008}) {
        std::vector<float> stop(tree.m * V);
        stop[eos] = 10;
        tree.tokens[1] = eos;
        auto r = verify_tree_exact(tree, stop, V, 0);
        ensure(r.eos && r.keep == 1 && r.emitted[0] == eos, "EOS accounting");
    }
    tree.tokens[1] = 2;
    TargetSampling limited{1.f, 2, .4, {11, 88}};
    ensure(verify_tree_exact(tree, logits, 3, 20, limited).emitted[0] == 1, "nucleus minimum");
    // Correlate draft selection with the very same target uniforms. Check
    // both the unconditional draw and all reached conditional draws.
    constexpr int runs = 100000;
    std::array<int, 3> observed{};
    tree.scoring_mode = TreeScoringMode::ZeroEntropyGumbel;
    logits[0] = -2;
    logits[1] = 1;
    logits[2] = 4;
    for (int seed = 0; seed < runs; ++seed) {
        TargetSampling s{.85f, 0, 1, {uint64_t(seed), 77}};
        if (uniform01(s.key, 101, 1) > uniform01(s.key, 101, 2)) {
            tree.tokens[1] = 1;
            tree.tokens[2] = 2;
        } else {
            tree.tokens[1] = 2;
            tree.tokens[2] = 1;
        }
        auto r = verify_tree_exact(tree, logits, 3, 100, s);
        ++observed[r.emitted[0]];
        for (unsigned i = 0; i < r.keep; ++i) {
            double best = -INFINITY;
            int arg = -1;
            for (int id = 0; id < 3; ++id) {
                float raw = logits[r.path[i] * 3 + id];
                double score =
                    double(20.f * std::tanh(raw * .19611613513818404f / 20.f)) / s.temperature -
                    std::log(-std::log(uniform01(s.key, 101 + i, id)));
                if (score > best) {
                    best = score;
                    arg = id;
                }
            }
            ensure(r.emitted[i] == arg, "serial Gumbel mismatch");
        }
    }
    double z = 0, chi = 0, tv = 0;
    std::array<double, 3> p;
    for (int i = 0; i < 3; ++i)
        z += (p[i] = std::exp(20. * std::tanh(logits[i] * .19611613513818404 / 20.) / .85));
    for (int i = 0; i < 3; ++i) {
        double e = runs * p[i] / z;
        chi += (observed[i] - e) * (observed[i] - e) / e;
        tv += .5 * std::abs(observed[i] - e) / runs;
    }
    ensure(chi < 18 && tv < .01, "target distribution");
    std::cout << "100000 samples chi2=" << chi << " TV=" << tv << '\n';
}
// Compare a ranked device-style readback against full vocabulary draws.
// Non-contiguous, permuted IDs catch accidental use of rank as the RNG key.
void ranked_sampling() {
    constexpr unsigned vocab = 137;
    WideTreePlan tree;
    tree.m = 1;
    tree.parent[0] = -1;
    tree.anc_mask[0] = 1;
    Prediction p;
    p.logits.resize(vocab);
    std::vector<TopToken> ranked;
    for (unsigned i = 0; i < vocab; ++i) {
        p.logits[i] = int((i * 73) % 37) / 16.f;
        ranked.push_back({p.logits[i], int(i)});
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](auto a, auto b) { return a.value > b.value; });
    std::copy_n(ranked.begin(), top_count, p.top.begin());
    for (float temp : {0.f, 1.f})
        for (unsigned k : {0u, 1u, 17u, 64u, 65u})
            for (double mass : {.01, .95, 1.})
                for (unsigned seed = 0; seed < 32; ++seed) {
                    TargetSampling opt{temp, k, mass, {seed, 0x100000002ull}, true};
                    auto pos = 0x100000000ull + 13 * seed;
                    auto ref = verify_tree_exact(tree, p.logits, vocab, pos, opt);
                    auto actual = verify_tree_exact(tree, std::span(&p, 1), pos, opt);
                    ensure(ref.emitted[0] == actual.emitted[0], "ranked RNG or nucleus mismatch");
                }
}
void suffix() {
    SuffixCache index(4);
    std::vector<int32_t> prompt(32768);
    std::iota(prompt.begin(), prompt.end(), 0);
    index.append(prompt);
    ensure(!index.lookup().count, "false suffix hit");
    for (unsigned len : {16, 24, 32}) {
        index.append(std::span(prompt).subspan(2000 + 100 * len, len));
        auto c = index.lookup();
        ensure(c.bypass && c.count == len - 1 && c.tokens[0] == int(2000 + 101 * len), "long copy");
    }
    auto start = Clock::now();
    unsigned sum = 0;
    for (int i = 0; i < 10000; ++i)
        sum += index.lookup().count;
    double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count() / 10000;
    ensure(sum == 310000 && ms < .2, "suffix latency");
    std::cout << "32K lookup ms=" << ms << '\n';
    index.observe(31, 2);
    ensure(!index.lookup().bypass && index.lookup().count == 2, "divergence feedback");
    index.append(std::array<int32_t, 1>{-1});
    ensure(!index.lookup().count, "edit mismatch");
    index.clear();
    std::vector<uint32_t> u32_prompt{11, 15, 18, 19, 1, 4, 2, 0, 11, 15, 18, 19};
    index.append(std::span<const uint32_t>(u32_prompt));
    auto cu = index.lookup();
    ensure(cu.count == 2 && !cu.bypass && cu.tokens[0] == 1 && cu.tokens[1] == 4, "u32 append parity");
    index.clear();
    index.append(std::array<int32_t, 12>{11, 15, 18, 19, 1, 4, 2, 0, 11, 15, 18, 19});
    auto c = index.lookup();
    ensure(c.count == 2 && !c.bypass && c.tokens[0] == 1 && c.tokens[1] == 4, "schema repetition");
    WideTreePlan p;
    p.m = 8;
    p.parent[0] = -1;
    p.anc_mask[0] = 1;
    for (int i = 1; i < 8; ++i) {
        p.tokens[i] = i;
        p.parent[i] = 0;
        p.depth[i] = 1;
        p.anc_mask[i] = 1 | (1u << i);
    }
    SuffixCache::merge(p, c.candidates());
    ensure(p.validate() && p.m == 8 && p.tokens[1] == 1 && p.parent[2] == 1 && p.tokens[2] == 4,
           "copy merge");
    SuffixCache::merge(p, c.candidates());
    ensure(p.validate() && p.tokens[3] == 2, "copy branch duplicated");
}

#ifdef CE_DFLASH_GPU
void gates(Device &d) {
    gate5_hardware(xpu::dflash2);
    for (int defect = 0; defect < 3; ++defect)
        expect_planted_control_fails("hardware", [&] {
            auto b = xpu::dflash2;
            if (!defect)
                b.spill_bytes = 1;
            else if (defect == 1)
                b.slm_bytes = 131073;
            else
                b.grf_mode = 64;
            gate5_hardware(b);
        });
    Buffer<float> x(d, 16);
    Buffer<BF> y(d, 16);
    std::copy(class_inputs.begin(), class_inputs.end(), x.ptr);
    x.save();
    repeat(
        [&] {
            d.run("dflash_cast", 1, x.ptr, y.ptr);
            x.verify();
        },
        y);
    for (unsigned i = 0; i < class_inputs.size(); ++i)
        match(ref_cpu::from_bf16(y[i]), x[i], 1.e-40);
    expect_planted_control_fails("class", [] { match(INFINITY, -INFINITY); });
    expect_planted_control_fails("guard", [&] {
        y.ptr[-1] = 0;
        y.verify();
    });
    y.ptr[-1] = 0xa5a5;
    expect_planted_control_fails("repeat", [&] {
        ++y[5];
        y.verify();
    });
    expect_planted_control_fails("clobber", [&] {
        x[5] = 1;
        x.verify();
    });
    expect_planted_control_fails("oracle", [] { match(2, 1); });
    for (unsigned g : {1, 2, 26, 130}) {
        unsigned n = 32 * g;
        Buffer<BF> src(d, n * 256), scale(d, n), corr(d, n);
        Buffer<uint8_t> packed(d, n * 128);
        for (unsigned i = 0; i < src.n; ++i)
            src[i] = ref_cpu::to_bf16(i / 256 == 0 ? 0 : int(i % 15) - 7);
        src.save();
        repeat(
            [&] {
                d.run("quantize_drafter_bf16_to_s4", n, src.ptr, packed.ptr, scale.ptr, corr.ptr, g);
                src.verify();
            },
            packed, scale, corr);
        for (unsigned i = 0; i < n; ++i) {
            auto lane = i / g % 16, tile = i / (16 * g) * g + i % g;
            match(ref_cpu::from_f16(scale[tile * 16 + lane]), i ? 1 : 0);
            ensure(!corr[tile * 16 + lane], "symmetric correction");
            for (unsigned j = 0; j < 256; ++j) {
                unsigned b = packed[((tile * 8 + j / 32) * 16 + lane) * 16 + j % 32 / 2];
                unsigned q = (b >> (4 * (j % 2))) & 15;
                match(int(q ^ 8) - 8, ref_cpu::from_bf16(src[i * 256 + j]));
            }
        }
    }
    for (unsigned g : {1, 2, 26, 130}) {
        constexpr unsigned n = 32;
        Buffer<BF> src(d, n * g * 256);
        Buffer<float> scale(d, n * g);
        Buffer<int8_t> packed(d, src.n);
        for (unsigned i = 0; i < src.n; ++i) {
            int v = i % 256 == 0 ? 127 : int(i % 255) - 127;
            src[i] = ref_cpu::to_bf16(i < 256 ? 0 : v * (1 << (i / 256 % 3)));
        }
        src.save();
        repeat(
            [&] {
                d.run("dflash_pack_s8", n * g, src.ptr, packed.ptr, scale.ptr, g);
                src.verify();
            },
            packed, scale);
        for (unsigned i = 0; i < n * g; ++i) {
            auto lane = i / g % 16, tile = i / (16 * g) * g + i % g;
            float s = scale[tile * 16 + lane];
            match(s, i ? 1 << (i % 3) : 0);
            for (unsigned j = 0; j < 256; ++j) {
                int q = packed[((tile * 8 + j / 32) * 16 + lane) * 32 + j % 32];
                match(q * s, ref_cpu::from_bf16(src[i * 256 + j]));
            }
        }
        for (unsigned rows : {1, 8, 9, 15, 16}) {
            Buffer<int8_t> a(d, ((rows + 7) / 8) * 8 * g * 256);
            Buffer<float> sa(d, rows * g), out(d, rows * n);
            auto activation = [](unsigned row, unsigned j) { return int((row * 5 + j) % 7) - 3; };
            for (unsigned row = 0; row < rows; ++row) {
                for (unsigned k = 0; k < g * 256; ++k)
                    a[((row / 8 * g * 128 + k / 2) * 8 + row % 8) * 2 + k % 2] = activation(row, k);
                for (unsigned i = 0; i < g; ++i)
                    sa[row * g + i] = (row + i) % 4 + 1;
            }
            a.save();
            sa.save();
            repeat(
                [&] {
                    d.run("dflash_linear_s8", n / dflash_group_size("dflash_linear_s8"), a.ptr,
                          packed.ptr, sa.ptr, scale.ptr, out.ptr, rows, g);
                    a.verify();
                    sa.verify();
                    scale.verify();
                    packed.verify();
                },
                out);
            for (unsigned i = 0; i < out.n; ++i) {
                double sum = 0;
                for (unsigned k = 0; k < g * 256; ++k)
                    sum += double(activation(i / n, k)) * sa[i / n * g + k / 256] *
                           ref_cpu::from_bf16(src[i % n * g * 256 + k]);
                match(out[i], sum);
            }
        }
    }
    {
        // Templated 4-tile entry covers rows past the legacy 16-row tile pair.
        constexpr unsigned gg = 2, nn = 32;
        Buffer<BF> wsrc(d, nn * gg * 256);
        Buffer<float> wscale(d, nn * gg);
        Buffer<int8_t> wpacked(d, wsrc.n);
        for (unsigned i = 0; i < wsrc.n; ++i)
            wsrc[i] = ref_cpu::to_bf16(i % 256 == 0 ? 127 : int(i % 255) - 127);
        wsrc.save();
        d.run("dflash_pack_s8", nn * gg, wsrc.ptr, wpacked.ptr, wscale.ptr, gg);
        wpacked.save();
        wscale.save();
        for (unsigned rows : {17u, 24u, 32u}) {
            Buffer<int8_t> a(d, ((rows + 7) / 8) * 8 * gg * 256);
            Buffer<float> sa(d, rows * gg), out(d, rows * nn);
            auto activation = [](unsigned row, unsigned j) { return int((row * 5 + j) % 7) - 3; };
            for (unsigned row = 0; row < rows; ++row) {
                for (unsigned k = 0; k < gg * 256; ++k)
                    a[((row / 8 * gg * 128 + k / 2) * 8 + row % 8) * 2 + k % 2] = activation(row, k);
                for (unsigned i = 0; i < gg; ++i)
                    sa[row * gg + i] = (row + i) % 4 + 1;
            }
            a.save();
            sa.save();
            repeat(
                [&] {
                    d.run("dflash_linear_s8_4", nn / dflash_group_size("dflash_linear_s8_4"), a.ptr,
                          wpacked.ptr, sa.ptr, wscale.ptr, out.ptr, rows, gg);
                    a.verify();
                    sa.verify();
                    wpacked.verify();
                    wscale.verify();
                },
                out);
            for (unsigned i = 0; i < out.n; ++i) {
                double sum = 0;
                for (unsigned k = 0; k < gg * 256; ++k)
                    sum += double(activation(i / nn, k)) * sa[i / nn * gg + k / 256] *
                           ref_cpu::from_bf16(wsrc[i % nn * gg * 256 + k]);
                match(out[i], sum);
            }
        }
    }
    {
        // _1/_2/_4 must be bitwise identical on shared rows (batched commit
        // runs larger M than serial commit for the same rows).
        constexpr unsigned gg = 26, nn = 32, rows = 12;
        Buffer<BF> wsrc(d, nn * gg * 256);
        Buffer<float> wscale(d, nn * gg);
        Buffer<int8_t> wpacked(d, wsrc.n);
        for (unsigned i = 0; i < wsrc.n; ++i)
            wsrc[i] = ref_cpu::to_bf16(i % 256 == 0 ? 127 : int(i % 255) - 127);
        d.run("dflash_pack_s8", nn * gg, wsrc.ptr, wpacked.ptr, wscale.ptr, gg);
        Buffer<int8_t> a(d, 2 * 8 * gg * 256);
        Buffer<float> sa(d, rows * gg);
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned k = 0; k < gg * 256; ++k)
                a[((row / 8 * gg * 128 + k / 2) * 8 + row % 8) * 2 + k % 2] =
                    int8_t(int((row * 5 + k) % 7) - 3);
            for (unsigned i = 0; i < gg; ++i)
                sa[row * gg + i] = (row + i) % 4 + 1;
        }
        Buffer<float> o2(d, rows * nn), o4(d, rows * nn), o1(d, 8 * nn);
        d.run("dflash_linear_s8_2", nn / 32, a.ptr, wpacked.ptr, sa.ptr, wscale.ptr, o2.ptr, rows, gg);
        d.run("dflash_linear_s8_4", nn / 32, a.ptr, wpacked.ptr, sa.ptr, wscale.ptr, o4.ptr, rows, gg);
        d.run("dflash_linear_s8_1", nn / 32, a.ptr, wpacked.ptr, sa.ptr, wscale.ptr, o1.ptr, 8u, gg);
        for (unsigned i = 0; i < o2.n; ++i)
            ensure(o2[i] == o4[i], "s8 _2/_4 bitwise");
        for (unsigned i = 0; i < o1.n; ++i)
            ensure(o1[i] == o2[i], "s8 _1/_2 bitwise");
    }
    {
        Buffer<BF> src(d, 16 * 256);
        Buffer<float> scale(d, 16);
        Buffer<int8_t> packed(d, src.n);
        std::fill_n(src.ptr, src.n, 0);
        for (unsigned i = 0; i < 3; ++i)
            src[i * 256 + 17] = ref_cpu::to_bf16(i == 0 ? NAN : i == 1 ? INFINITY : -INFINITY);
        src.save();
        repeat(
            [&] {
                d.run("dflash_pack_s8", 16, src.ptr, packed.ptr, scale.ptr, 1u);
                src.verify();
            },
            packed, scale);
        match(scale[0], NAN);
        match(scale[1], INFINITY);
        match(scale[2], INFINITY);
        for (unsigned i = 0; i < packed.n; ++i)
            match(packed[i], 0);
    }
    // One nonzero product per group. Exercise 2^20 group contributions
    // without changing the 16-row projection geometry.
    gate4_accumulation([&](std::span<const float> in) {
        constexpr unsigned groups = 128, n = 512;
        Buffer<int8_t> a(d, 16 * groups * 256), w(d, n * groups * 256);
        Buffer<float> sa(d, 16 * groups), sw(d, n * groups), out(d, 16 * n);
        std::fill_n(a.ptr, a.n, 1);
        std::fill_n(w.ptr, w.n, 0);
        std::fill_n(sa.ptr, sa.n, 1);
        for (unsigned i = 0; i < sw.n; ++i) {
            w[(i / 16 * 128 + i % 16) * 32] = 1;
            sw[i] = in[i / 16 % 4];
        }
        auto run = [&] {
            d.run("dflash_linear_s8", n / dflash_group_size("dflash_linear_s8"), a.ptr, w.ptr, sa.ptr,
                  sw.ptr, out.ptr, 16u, groups);
        };
        repeat(run, out);
        double sum = std::accumulate(out.ptr, out.ptr + out.n, 0.);
        sw[0] = NAN;
        sw[1] = INFINITY;
        sw[2] = -INFINITY;
        out.first.clear(); // New inputs start an independent five-run check.
        repeat(run, out);
        for (unsigned i = 0; i < 3; ++i)
            match(out[i], sw[i]);
        return sum;
    });
    Buffer<BF> taps(d, 5 * 32 * H), concat(d, 5 * 16 * H);
    Buffer<uint8_t> path(d, 16);
    for (unsigned i = 0; i < taps.n; ++i)
        taps[i] = uint16_t(i * 43);
    for (unsigned i = 0; i < 16; ++i)
        path[i] = 2 * i + 1;
    taps.save();
    path.save();
    repeat(
        [&] {
            auto p = taps.ptr;
            d.run("dflash_concat_taps_bf16", H, p, p + 32 * H, p + 64 * H, p + 96 * H, p + 128 * H,
                  path.ptr, concat.ptr);
            taps.verify();
            path.verify();
        },
        concat);
    for (unsigned i = 0; i < concat.n; ++i)
        ensure(concat[i] == taps[(i / H % 5 * 32 + path[i / H / 5]) * H + i % H], "tap order");
    Buffer<DeviceRoundResult> rr(d, 1);
    Buffer<DeviceRoundState> rs(d, 1);
    std::copy_n(path.ptr, 16, rr[0].path);
    for (unsigned keep : {0, 1, 7, 16}) {
        rr[0].keep = keep;
        rr.save();
        Buffer<BF> padded(d, concat.n);
        repeat([&] {
            auto p = taps.ptr;
            d.run("dflash_concat_taps_round", H, p, p + 32 * H, p + 64 * H, p + 96 * H, p + 128 * H,
                  rr.ptr, padded.ptr);
            rr.verify();
            taps.verify();
        }, padded);
        for (unsigned i = 0; i < padded.n; ++i)
            ensure(padded[i] == (i < keep * 5 * H ? concat[i] : 0), "masked tap gather");
    }
    Buffer<BF> src(d, 16 * H), base(d, 4 * H);
    Buffer<float> dyn(d, 16 * 1664);
    for (unsigned i = 0; i < src.n; ++i)
        src[i] = ref_cpu::to_bf16(int(i % 7) - 3);
    for (unsigned i = 0; i < base.n; ++i)
        base[i] = ref_cpu::to_bf16(int(i % 5) - 2);
    for (unsigned i = 0; i < dyn.n; ++i)
        dyn[i] = (int(i % 11) - 5) * .25f;
    src.save();
    base.save();
    dyn.save();
    for (unsigned phase : {0, 1})
        for (unsigned rows : {1, 15, 16}) {
            Buffer<BF> out(d, rows * H);
            repeat(
                [&] {
                    d.run("dflash_grouped_conv", rows * H / 16, src.ptr, dyn.ptr, base.ptr, out.ptr,
                          phase, 16u);
                    src.verify();
                    base.verify();
                    dyn.verify();
                },
                out);
            for (unsigned i = 0; i < out.n; ++i) {
                double sum = 0;
                for (unsigned tap = 0; tap <= std::min(i / H, 1u); ++tap) {
                    unsigned t = 2 * phase + tap;
                    sum += (double(ref_cpu::from_bf16(base[t * H + i % H])) +
                            dyn[i / H * 1664 + t * 416 + i % H / 16]) *
                           ref_cpu::from_bf16(src[i - tap * H]);
                }
                match(ref_cpu::from_bf16(out[i]), sum);
            }
        }
    {
        // Paired isolation: row 16 starts slot 1 and must not read row 15.
        Buffer<BF> src32(d, 32 * H);
        Buffer<float> dyn32(d, 32 * 1664);
        Buffer<BF> out32(d, 32 * H);
        for (unsigned i = 0; i < src32.n; ++i)
            src32[i] = ref_cpu::to_bf16(int((i / H) % 5) - 2 + int(i % 7) - 3);
        for (unsigned i = 0; i < dyn32.n; ++i)
            dyn32[i] = (int(i % 11) - 5) * .25f;
        src32.save();
        dyn32.save();
        for (unsigned phase : {0, 1}) {
            out32.first.clear();
            for (int rep = 0; rep < 2; ++rep) {
                d.run("dflash_grouped_conv", 32 * H / 16, src32.ptr, dyn32.ptr, base.ptr, out32.ptr,
                      phase, 16u);
                src32.verify();
                dyn32.verify();
                base.verify();
                out32.verify();
            }
            for (unsigned i = 0; i < out32.n; ++i) {
                double sum = 0;
                unsigned taps = (i / H) % 16 ? 1 : 0;
                for (unsigned tap = 0; tap <= taps; ++tap) {
                    unsigned t = 2 * phase + tap;
                    sum += (double(ref_cpu::from_bf16(base[t * H + i % H])) +
                            dyn32[i / H * 1664 + t * 416 + i % H / 16]) *
                           ref_cpu::from_bf16(src32[i - tap * H]);
                }
                match(ref_cpu::from_bf16(out32[i]), sum);
            }
        }
    }
    Buffer<BF> kv(d, 2080 * 2048), query(d, 16 * 4096), qn(d, 128);
    Buffer<float> q(d, 16 * 4096);
    std::fill_n(q.ptr, q.n, 1.f);
    std::fill_n(qn.ptr, 128, 0x3f80);
    q.save();
    qn.save();
    repeat(
        [&] {
            d.run("dflash_rope", 512, q.ptr, q.ptr, qn.ptr, query.ptr, 0u, 32u, 0u);
            q.verify();
            qn.verify();
        },
        query);
    repeat([&] {
        d.run("dflash_rope_round", 512, q.ptr, q.ptr, qn.ptr, query.ptr, rs.ptr,
              static_cast<const DeviceRoundResult *>(nullptr), 32u);
    }, query);
    for (unsigned i = 0; i < query.n; ++i) {
        double a = double(i / 4096) * std::pow(500000., -double(i % 64) / 64);
        match(ref_cpu::from_bf16(query[i]),
              (std::cos(a) + (i % 128 < 64 ? -1 : 1) * std::sin(a)) / std::sqrt(1.00001), .0041);
    }
    for (unsigned i = 0; i < kv.n; ++i)
        if (i % 2048 >= 1024)
            kv[i] = ref_cpu::to_bf16((i / 2048) % 3 + (i % 1024) / 128);
    kv.save();
    for (unsigned pos : {0, 1, 2047, 2079, 4170}) {
        Buffer<BF> out(d, 16 * 4096);
        repeat(
            [&] {
                d.run("dflash_attn_noncausal", 512, query.ptr, kv.ptr, out.ptr, pos);
                kv.verify();
                query.verify();
            },
            out);
        rs[0].pos = pos;
        rs.save();
        repeat([&] {
            d.run("dflash_attn_noncausal_round", 512, query.ptr, kv.ptr, out.ptr, rs.ptr);
            rs.verify();
        }, out);
        for (unsigned i = 0; i < 512; ++i) {
            unsigned first = std::max(2047u, pos + i / 32) - 2047;
            double sum = 0;
            for (unsigned t = first; t < pos + 16; ++t)
                sum += t % 2080 % 3 + i % 32 / 4;
            for (unsigned j = 0; j < 128; ++j)
                match(ref_cpu::from_bf16(out[i * 128 + j]), sum / (pos + 16 - first), .032);
        }
    }
    // Exercise non-uniform weights, V placement and half-split K rotation
    // across slot 2079 -> 0. Compare one output channel of every query.
    Buffer<float> keys(d, 16 * 1024), values(d, 16 * 1024);
    for (unsigned i = 0; i < keys.n; ++i) {
        keys[i] = (int(i % 13) - 6) * .125f;
        values[i] = (int(i % 11) - 5) * .25f;
    }
    keys.save();
    values.save();
    kv.first.clear();
    for (int pass = 0; pass < 5; ++pass) {
        std::fill_n(kv.ptr, kv.n, 0);
        d.run("dflash_rope", 16 * 8, keys.ptr, values.ptr, qn.ptr, kv.ptr, 2079u, 8u, 0u);
        kv.verify();
        keys.verify();
        values.verify();
    }
    for (unsigned i = 0; i < 16 * 8; ++i) {
        double sum = 0;
        unsigned slot = (2079 + i / 8) % 2080 * 2048 + i % 8 * 128;
        for (unsigned j = 0; j < 128; ++j)
            sum += std::pow(keys[i * 128 + j], 2.);
        for (unsigned j = 0; j < 128; ++j) {
            double a = double(2079 + i / 8) * std::pow(500000., -double(j % 64) / 64.);
            double z = keys[i * 128 + j] * std::cos(a) +
                       (j < 64 ? -1 : 1) * keys[i * 128 + (j ^ 64)] * std::sin(a);
            match(ref_cpu::from_bf16(kv[slot + j]), z / std::sqrt(sum / 128 + 1e-5), .012);
            match(ref_cpu::from_bf16(kv[slot + 1024 + j]), values[i * 128 + j]);
        }
    }
    rs[0].pos = 2079;
    for (unsigned keep : {0, 1, 7, 16}) {
        rr[0].keep = keep;
        Buffer<BF> ring(d, kv.n);
        for (int pass = 0; pass < 5; ++pass) {
            std::fill_n(ring.ptr, ring.n, 0xbeef);
            d.run("dflash_rope_round", 128, keys.ptr, values.ptr, qn.ptr, ring.ptr, rs.ptr, rr.ptr, 8u);
            ring.verify();
        }
        for (unsigned i = 0; i < ring.n; ++i)
            ensure(ring[i] == ((i / 2048 + 1) % 2080 < keep ? kv[i] : 0xbeef), "masked ring write");
    }
    Buffer<BF> weighted(d, 16 * 4096);
    repeat(
        [&] {
            d.run("dflash_attn_noncausal", 512, query.ptr, kv.ptr, weighted.ptr, 2079u);
            kv.verify();
            query.verify();
        },
        weighted);
    for (unsigned i = 0; i < 512; ++i) {
        double dot = 0, z = 2047 - i / 32;
        for (unsigned j = 0; j < 16; ++j) {
            unsigned slot = (2079 + j) % 2080 * 2048 + i % 32 / 4 * 128;
            double s = 0;
            for (unsigned c = 0; c < 128; ++c)
                s += double(ref_cpu::from_bf16(query[128 * i + c])) * ref_cpu::from_bf16(kv[slot + c]);
            double w = std::exp(s / std::sqrt(128.));
            dot += w * ref_cpu::from_bf16(kv[slot + 1024]);
            z += w;
        }
        match(ref_cpu::from_bf16(weighted[128 * i]), dot / z, .006);
    }
    {
        Buffer<BF> qexp(d, 16 * 4096);
        d.run("dflash_rope", 512, q.ptr, q.ptr, qn.ptr, qexp.ptr, 2079u, 32u, 0u);
        d.run("dflash_rope_pair", 512, q.ptr, q.ptr, qn.ptr, query.ptr, kv.ptr, kv.ptr, 2079u,
              2079u, 32u, 0u);
        for (unsigned i = 0; i < query.n; ++i)
            ensure(query[i] == qexp[i], "rope_pair Q oracle");
        auto kv_before = std::vector<BF>(kv.ptr, kv.ptr + kv.n);
        d.run("dflash_rope_pair", 128, keys.ptr, values.ptr, qn.ptr, query.ptr, kv.ptr, kv.ptr,
              2079u, 2079u, 8u, 0u);
        ensure(std::memcmp(kv.ptr, kv_before.data(), kv.n * sizeof(BF)) == 0, "rope_pair KV oracle");
        {
            // Pitch-6144 stacked KV: pair branch must match legacy impl.
            Buffer<float> qkv(d, 16 * 6144);
            for (unsigned i = 0; i < qkv.n; ++i)
                qkv[i] = (int(i % 13) - 6) * .125f;
            qkv.save();
            Buffer<BF> ringA(d, kv.n), ringB(d, kv.n);
            d.run("dflash_rope", 128, qkv.ptr + 4096, qkv.ptr + 5120, qn.ptr, ringA.ptr, 32u, 8u,
                  6144u);
            d.run("dflash_rope_pair", 128, qkv.ptr + 4096, qkv.ptr + 5120, qn.ptr, query.ptr,
                  ringB.ptr, ringB.ptr, 32u, 32u, 8u, 6144u);
            for (unsigned i = 0; i < ringA.n; ++i)
                ensure(ringA[i] == ringB[i], "rope_pair pitch6144 oracle");
            Buffer<BF> aout(d, 16 * 4096), bout(d, 16 * 4096);
            d.run("dflash_attn_noncausal", 512, query.ptr, ringA.ptr, aout.ptr, 32u);
            d.run("dflash_attn_noncausal_pair", 512, query.ptr, bout.ptr, ringA.ptr, ringA.ptr, 32u,
                  32u);
            for (unsigned i = 0; i < aout.n; ++i)
                ensure(aout[i] == bout[i], "attn_pair pos32 oracle");
        }
        Buffer<BF> aout(d, 16 * 4096), bout(d, 16 * 4096);
        d.run("dflash_attn_noncausal", 512, query.ptr, kv.ptr, aout.ptr, 2079u);
        d.run("dflash_attn_noncausal_pair", 512, query.ptr, bout.ptr, kv.ptr, kv.ptr, 2079u, 2079u);
        for (unsigned i = 0; i < aout.n; ++i)
            ensure(aout[i] == bout[i], "attn_pair oracle");
    }
    {
        // Stacked commit kernel: one [16,10240] projection -> five rings.
        struct Ptr5Mirror {
            uint64_t p[5];
        };
        Buffer<float> csrc(d, 16 * 10240);
        Buffer<BF> ckn(d, 5 * 128);
        std::vector<Buffer<BF>> crings;
        crings.reserve(5);
        for (int i = 0; i < 5; ++i) crings.emplace_back(d, 2080 * 2048);
        for (unsigned i = 0; i < csrc.n; ++i)
            csrc[i] = (int(i % 7) - 3) * .25f;
        for (unsigned i = 0; i < ckn.n; ++i)
            ckn[i] = 0x3f80;
        csrc.save();
        ckn.save();
        d.run("dflash_rope_commit_all5", 16 * 40, csrc.ptr, ckn.ptr, ckn.ptr + 128, ckn.ptr + 256,
              ckn.ptr + 384, ckn.ptr + 512, crings[0].ptr, crings[1].ptr, crings[2].ptr, crings[3].ptr,
              crings[4].ptr, 2079u);
        csrc.verify();
        ckn.verify();
        for (unsigned layer = 0; layer < 5; ++layer) {
            auto &ring = crings[layer];
            for (unsigned r = 0; r < 16; ++r) {
                unsigned p = 2079 + r, slot = p % 2080;
                for (unsigned head = 0; head < 8; ++head) {
                    double sum = 0;
                    const float *krow = csrc.ptr + r * 10240 + layer * 2048 + head * 128;
                    for (unsigned j = 0; j < 128; ++j)
                        sum += std::pow(krow[j], 2.);
                    for (unsigned j = 0; j < 128; ++j) {
                        double a = double(p) * std::pow(500000., -double(j % 64) / 64.);
                        double z = krow[j] * std::cos(a) +
                                   (j < 64 ? -1 : 1) * krow[j ^ 64] * std::sin(a);
                        match(ref_cpu::from_bf16(ring[slot * 2048 + head * 128 + j]),
                              z / std::sqrt(sum / 128 + 1e-5), .012);
                        match(ref_cpu::from_bf16(ring[slot * 2048 + head * 128 + 1024 + j]),
                              krow[1024 + j]);
                    }
                }
            }
            for (unsigned i = 0; i < ring.n; ++i) {
                unsigned slot = i / 2048;
                bool written = slot >= 2079 || slot < 15;
                if (!written)
                    ensure(ring[i] == 0, "commit_all5 stray write");
            }
        }
    }
    {
        // Batch scatter must match the single-owner commit kernel exactly.
        Buffer<float> bsrc(d, 12 * 10240);
        Buffer<BF> bkn(d, 5 * 128);
        std::vector<Buffer<BF>> bring;
        bring.reserve(10);
        for (int i = 0; i < 10; ++i) bring.emplace_back(d, 2080 * 2048);
        for (unsigned i = 0; i < bsrc.n; ++i)
            bsrc[i] = (int(i % 7) - 3) * .25f;
        for (unsigned i = 0; i < bkn.n; ++i)
            bkn[i] = 0x3f80;
        bsrc.save();
        bkn.save();
        uint8_t owners[12] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1};
        uint32_t poss[12] = {5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8};
        Buffer<uint8_t> rowners(d, 12);
        Buffer<uint32_t> rposs(d, 12);
        for (int i = 0; i < 12; ++i) {
            rowners[i] = owners[i];
            rposs[i] = poss[i];
        }
        d.run("dflash_rope_commit_batch", 12 * 40, bsrc.ptr, bkn.ptr, bkn.ptr + 128, bkn.ptr + 256,
              bkn.ptr + 384, bkn.ptr + 512, bring[0].ptr, bring[1].ptr, bring[2].ptr, bring[3].ptr,
              bring[4].ptr, bring[5].ptr, bring[6].ptr, bring[7].ptr, bring[8].ptr, bring[9].ptr,
              bring[0].ptr, bring[0].ptr, bring[0].ptr, bring[0].ptr, bring[0].ptr, bring[0].ptr,
              bring[0].ptr, bring[0].ptr, bring[0].ptr, bring[0].ptr, rowners.ptr, rposs.ptr);
        bsrc.verify();
        bkn.verify();
        // Reference: single-owner kernel per owner into its own ring half.
        Buffer<float> bsrc0(d, 8 * 10240);
        for (unsigned i = 0; i < bsrc0.n; ++i)
            bsrc0[i] = (int(i % 7) - 3) * .25f;
        std::vector<Buffer<BF>> ref0, ref1;
        ref0.reserve(5);
        ref1.reserve(5);
        for (int i = 0; i < 5; ++i) ref0.emplace_back(d, 2080 * 2048);
        for (int i = 0; i < 5; ++i) ref1.emplace_back(d, 2080 * 2048);
        d.run("dflash_rope_commit_all5", 8 * 40, bsrc0.ptr, bkn.ptr, bkn.ptr + 128, bkn.ptr + 256,
              bkn.ptr + 384, bkn.ptr + 512, ref0[0].ptr, ref0[1].ptr, ref0[2].ptr, ref0[3].ptr,
              ref0[4].ptr, 5u);
        Buffer<float> bsrc1(d, 4 * 10240);
        for (unsigned i = 0; i < bsrc1.n; ++i) {
            unsigned src_row = i / 10240 + 8 * 10240;
            bsrc1[i] = (int(src_row + i % 7) - 3) * .25f;
            // Pattern must match bsrc rows 8..11 exactly.
            unsigned k = i / 10240 * 10240 + (i % 10240);
            bsrc1[i] = bsrc[k + 8 * 10240];
        }
        d.run("dflash_rope_commit_all5", 4 * 40, bsrc1.ptr, bkn.ptr, bkn.ptr + 128, bkn.ptr + 256,
              bkn.ptr + 384, bkn.ptr + 512, ref1[0].ptr, ref1[1].ptr, ref1[2].ptr, ref1[3].ptr,
              ref1[4].ptr, 5u);
        for (int l = 0; l < 5; ++l)
            for (unsigned i = 0; i < bring[l].n; ++i)
                ensure(bring[l][i] == ref0[l][i], "commit_batch owner0 oracle");
        for (int l = 0; l < 5; ++l)
            for (unsigned i = 0; i < bring[5 + l].n; ++i)
                ensure(bring[5 + l][i] == ref1[l][i], "commit_batch owner1 oracle");
    }
    Buffer<Token> top(d, 17 * 16);
    Buffer<BF> pred(d, 16 * 256), succ(d, 16 * 256);
    Buffer<float> hp(d, 17 * 256), scores(d, 16 * 256);
    for (unsigned i = 0; i < 17 * 16; ++i)
        top[i] = {0, int(i % 16)};
    std::fill_n(pred.ptr, pred.n, 0x3f80);
    std::fill_n(succ.ptr, succ.n, 0x3f80);
    // 4096 dots of length 256. Put each cancellation quartet in a single
    // lane, so narrowing a partial sum loses the unit term.
    gate4_accumulation([&](std::span<const float> in) {
        for (unsigned i = 0; i < hp.n; ++i)
            hp[i] = in[i / 16 % 4];
        hp.save();
        pred.save();
        succ.save();
        top.save();
        repeat(
            [&] {
                d.run("dflash_bigram_score", 16 * 256, top.ptr, 16u, 0, hp.ptr, pred.ptr, succ.ptr,
                      scores.ptr, 16u, 256u);
                hp.verify();
                pred.verify();
                succ.verify();
                top.verify();
            },
            scores);
        repeat([&] {
            d.run("dflash_bigram_score_round", 16 * 256, top.ptr, 16u, rs.ptr, hp.ptr,
                  pred.ptr, succ.ptr, scores.ptr);
        }, scores);
        for (unsigned i = 0; i < scores.n; ++i)
            match(scores[i], 64);
        return std::accumulate(scores.ptr, scores.ptr + scores.n, 0.);
    });
    expect_planted_control_fails("narrow accumulation", [] {
        gate4_accumulation([](auto in) {
            float v = 0;
            for (float x : in)
                v = ref_cpu::from_bf16(ref_cpu::to_bf16(v + x));
            return v;
        });
    });
}

WideTreePlan reference(const Token *top, const float *scores, int anchor, DraftOptions opt,
                       uint64_t pos) {
    struct Node {
        int parent, id;
        unsigned col, dep;
        double path;
    };
    std::vector<Node> nodes{{-1, anchor, 0, 0, 0}}, frontier;
    for (unsigned i = 0; i < opt.width; ++i) {
        auto node = nodes.back();
        unsigned d = node.dep + 1;
        if (d <= 15) {
            std::array<double, 16> values;
            auto normalize = [&]() {
                double mx = *std::max_element(values.begin(), values.end());
                double z = 0;
                for (auto &v : values)
                    z += std::exp(v - mx);
                for (auto &v : values)
                    v = v - mx - std::log(z);
            };
            std::copy_n(scores + ((d - 1) * 16 + node.col) * 16, 16, values.begin());
            if (opt.scoring == TreeScoringMode::ZeroEntropyGumbel) {
                normalize();
                for (unsigned c = 0; c < 16; ++c)
                    values[c] = opt.ze_beta *
                                std::log(uniform01(opt.key, pos + d, top[d * 16 + c].token_id)) /
                                std::exp(values[c]);
            } else
                for (auto &v : values)
                    v /= opt.tree_temp;
            normalize();
            for (unsigned c = 0; c < 16; ++c)
                frontier.push_back({int(i), top[d * 16 + c].token_id, c, d, node.path + values[c]});
        }
        auto best = std::max_element(frontier.begin(), frontier.end(),
                                     [](Node a, Node b) { return a.path < b.path; });
        nodes.push_back(*best);
        frontier.erase(best);
    }
    WideTreePlan p;
    p.scoring_mode = opt.scoring;
    auto dfs = [&](auto &self, int n, int parent) -> void {
        int row = p.m++;
        p.tokens[row] = nodes[n].id;
        p.depth[row] = nodes[n].dep;
        p.parent[row] = parent;
        p.anc_mask[row] = (parent < 0 ? 0 : p.anc_mask[parent]) | (1u << row);
        for (unsigned i = 1; i < nodes.size(); ++i)
            if (nodes[i].parent == n)
                self(self, i, row);
    };
    dfs(dfs, 0, -1);
    ensure(bool(p.validate()), "CPU reference tree");
    return p;
}
void trees(Device &d) {
    Buffer<Token> top(d, 256);
    Buffer<float> scores(d, 15 * 256), hp(d, 16 * 256);
    Buffer<BF> pred(d, 257 * 256), succ(d, 257 * 256);
    constexpr int anchor = 256;
    std::mt19937 rng(57);
    auto sample = [&] { return (int(rng() % 65) - 32) * .03125; };
    for (unsigned i = 0; i < 256; ++i)
        top[i] = {float(sample()), int(i)};
    for (unsigned i = 0; i < hp.n; ++i)
        hp[i] = sample();
    for (unsigned i = 0; i < pred.n; ++i) {
        pred[i] = ref_cpu::to_bf16(sample());
        succ[i] = ref_cpu::to_bf16(sample());
    }
    repeat(
        [&] {
            d.run("dflash_bigram_score", 15 * 256, top.ptr, 16u, anchor, hp.ptr, pred.ptr, succ.ptr,
                  scores.ptr, 16u, 256u);
        },
        scores);
    for (unsigned i = 0; i < scores.n; ++i) {
        unsigned depth = i / 256 + 1, u = depth == 1 ? anchor : (depth - 1) * 16 + i / 16 % 16,
                 v = depth * 16 + i % 16;
        double ref = top[v].value;
        for (unsigned j = 0; j < 256; ++j)
            ref += double(hp[depth * 256 + j]) * ref_cpu::from_bf16(pred[u * 256 + j]) *
                   ref_cpu::from_bf16(succ[v * 256 + j]);
        match(scores[i], ref, 1e-5);
    }
    for (unsigned trial = 0; trial < 4; ++trial) {
        if (trial == 1)
            for (unsigned i = 0; i < scores.n; ++i)
                scores[i] = i % 16 == 0 ? 25.f : 0.f;
        if (trial == 2)
            std::fill_n(scores.ptr, scores.n, 0.f);
        if (trial == 3)
            for (unsigned i = 0; i < scores.n; ++i)
                scores[i] = sample() * 4;
        scores.save();
        top.save();
        for (unsigned w : {7, 15, 23, 31})
            for (unsigned mode : {0, 1}) {
                DraftOptions opt{
                    w, TreeScoringMode(mode), 1.4f, .25f, {0xfab123456ULL + trial, 0x400000007ULL}};
                uint64_t pos = 8189 + trial;
                auto expected = reference(top.ptr, scores.ptr, anchor, opt, pos);
                Buffer<int> plan(d, 128);
                repeat(
                    [&] {
                        std::fill_n(plan.ptr, 128, -100);
                        d.run("dflash_build_wide_tree", 1, top.ptr, 16u, scores.ptr, anchor, w, mode,
                              opt.tree_temp, opt.ze_beta, opt.key.seed, opt.key.request_id, pos,
                              plan.ptr, 16u);
                        scores.verify();
                        top.verify();
                        WideTreePlan p;
                        p.m = w + 1;
                        p.scoring_mode = opt.scoring;
                        for (unsigned i = 0; i < p.m; ++i) {
                            p.parent[i] = plan[i];
                            p.tokens[i] = plan[32 + i];
                            p.depth[i] = plan[64 + i];
                            p.anc_mask[i] = plan[96 + i];
                            ensure(p.parent[i] == expected.parent[i] &&
                                       p.tokens[i] == expected.tokens[i] &&
                                       p.depth[i] == expected.depth[i] &&
                                       p.anc_mask[i] == expected.anc_mask[i],
                                   "tree CPU/GPU disagreement");
                        }
                        ensure(bool(p.validate()), "generated tree");
                    },
                    plan);
                Buffer<DeviceRoundState> rs(d, 1);
                rs[0].anchor = anchor;
                rs[0].width = w;
                rs[0].scoring_mode = mode;
                rs[0].tree_temp = opt.tree_temp;
                rs[0].ze_beta = opt.ze_beta;
                rs[0].seed = opt.key.seed;
                rs[0].request_id = opt.key.request_id;
                rs[0].pos = pos;
                rs.save();
                repeat([&] {
                    std::fill_n(plan.ptr, 128, -100);
                    d.run("dflash_build_wide_tree_round", 1, top.ptr, 16u, scores.ptr, rs.ptr, plan.ptr);
                    rs.verify();
                }, plan);
            }
    }
}

void round_gates(Device &d) {
    gate5_hardware(xpu::spec_round);
    ensure(xpu::spec_round.grf_mode == 128 && xpu::spec_round.slm_bytes < 4096 &&
               xpu::dflash2.grf_mode == 256,
           "round hardware mode");
    for (int defect : {0, 1, 2})
        expect_planted_control_fails("round hardware", [&] {
            auto b = xpu::spec_round;
            if (!defect)
                b.spill_bytes = 1;
            if (defect == 1)
                b.slm_bytes = 131073;
            if (defect == 2)
                b.grf_mode = 64;
            gate5_hardware(b);
        });
    Buffer<DeviceRoundState> rs(d, 1);
    Buffer<DeviceRoundResult> rr(d, 1);
    Buffer<StepState> state(d, 1);
    Buffer<int> plan(d, 128);
    Buffer<Token> top(d, 32 * 64);
    auto &h = rs[0];
    auto &result = rr[0];
    auto &st = state[0];
    auto bridge = [&] { d.run("dflash_tree_to_step_state", 1, plan.ptr, rs.ptr, state.ptr); };
    auto verify = [&] { d.run("dflash_verify_tree", 1, state.ptr, plan.ptr, top.ptr, rs.ptr, rr.ptr); };
    h.pos = 2075;
    h.split_k = 128;
    for (unsigned m : {8, 16, 24, 32}) {
        h.m = m;
        h.width = m - 1;
        for (unsigned i = 0; i < m; ++i) {
            int p = i == 0 ? -1 : i <= 15 ? int(i - 1) : 0;
            plan[i] = p;
            plan[32 + i] = 100 + i;
            plan[64 + i] = p < 0 ? 0 : plan[64 + p] + 1;
            plan[96 + i] = (p < 0 ? 0 : plan[96 + p]) | (1u << i);
        }
        plan.save();
        for (unsigned n : {0, 1, 2, 8, 15})
            for (unsigned shared : {0u, n / 2, n}) {
                h.copy_count = n;
                for (unsigned j = 0; j < n; ++j)
                    h.copy_tokens[j] = (j < shared ? 101 : 901) + j;
                WideTreePlan gold;
                gold.m = m;
                for (unsigned j = 0; j < m; ++j) {
                    gold.parent[j] = plan[j];
                    gold.tokens[j] = plan[32 + j];
                    gold.depth[j] = plan[64 + j];
                    gold.anc_mask[j] = plan[96 + j];
                }
                SuffixCache::merge(gold, {h.copy_tokens, n});
                rs.save();
                state.first.clear();
                repeat(bridge, state);
                rs.verify();
                plan.verify();
                ensure(st.pos == h.pos && st.m == m && st.tree_mode == 1 && st.split_k == 128,
                       "step header");
                for (unsigned j = 0; j < m; ++j)
                    ensure(st.parent[j] == gold.parent[j] && st.token_ids[j] == gold.tokens[j] &&
                               st.depths[j] == gold.depth[j] && st.anc_mask[j] == gold.anc_mask[j],
                           "device suffix merge");
            }
    }
    plan[0] = -2;
    bridge();
    verify();
    ensure(result.err == 2 && !result.keep && !result.eos && !result.needs_compact, "collapsed frontier");
    for (unsigned i = 0; i < h.m; ++i)
        ensure(!st.token_ids[i] && !st.depths[i] && st.parent[i] == (i ? 0 : -1) &&
                   st.anc_mask[i] == (1u | (1u << i)),
               "unsafe failed step");
    plan[0] = -1;
    h.copy_count = 0;
    bridge();
    h.temperature = 1;
    h.top_k = 64;
    h.top_p = .95;
    h.remaining = 32;
    top[63].value = NAN;
    verify();
    auto check_nan = [](const DeviceRoundResult &r) {
        ensure(r.err == 1 && !r.keep && !r.eos && !r.needs_compact, "NaN must abort commit");
    };
    check_nan(result);
    expect_planted_control_fails("ignored NaN", [&] {
        auto broken = result;
        broken.err = 0;
        check_nan(broken);
    });
    auto compare = [&](const WideTreePlan &tree, std::span<const Prediction> rows,
                       TargetSampling sampling, bool repeat_check) {
        h.temperature = sampling.temperature;
        h.top_k = sampling.top_k;
        h.top_p = sampling.top_p;
        h.seed = sampling.key.seed;
        h.request_id = sampling.key.request_id;
        st.m = tree.m;
        for (unsigned i = 0; i < tree.m; ++i) {
            st.token_ids[i] = tree.tokens[i];
            st.parent[i] = tree.parent[i];
            std::copy_n(rows[i].top.data(), 64, top.ptr + i * 64);
        }
        auto gold = verify_tree_exact(tree, rows, h.pos, sampling);
        unsigned keep = std::min(gold.keep, h.remaining);
        if (repeat_check) {
            top.save();
            state.save();
            rs.save();
            rr.first.clear();
            repeat(verify, rr);
            state.verify();
            rs.verify();
            top.verify();
        } else
            verify();
        int last = gold.emitted[keep - 1];
        ensure(!result.err && result.keep == keep && result.eos == (last == 200001 || last == 200008) &&
                   result.needs_compact == (gold.path[keep - 1] != keep - 1) &&
                   std::equal(result.emitted, result.emitted + keep, gold.emitted.begin()) &&
                   std::equal(result.path, result.path + keep, gold.path.begin()),
               "device draw / path");
    };
    WideTreePlan tree;
    tree.m = 1;
    tree.parent[0] = -1;
    tree.anc_mask[0] = 1;
    h.pos = 100;
    precision_cases([&](const Prediction &row, TargetSampling s) { compare(tree, {&row, 1}, s, true); });
    for (float sign : {-1.f, 1.f})
        for (float temp : {0.f, 1.f}) {
            Prediction row;
            for (int j = 0; j < 64; ++j)
                row.top[j] = {sign * INFINITY, 63 - j};
            compare(tree, {&row, 1}, {temp, 64, .95}, true);
            compare(tree, {&row, 1}, {temp, 64, 1}, true);
        }
    std::mt19937_64 rng(335);
    std::array<Prediction, 32> rows;
    for (unsigned trial = 0; trial < 10080; ++trial) {
        TargetSampling s{std::array{0.f, .7f, 1.f}[trial % 3],
                         std::array{1u, 17u, 64u}[trial / 3 % 3],
                         std::array{.01, .5, .95, 1.}[trial / 9 % 4],
                         {rng(), rng()}};
        h.remaining = std::array{1u, 2u, 7u, 32u}[trial / 36 % 4];
        h.pos = rng() % 1000000;
        tree.m = 8 * (1 + rng() % 4);
        // Force some accepted non-contiguous paths by matching the keyed draw at a random parent.
        for (unsigned i = 0; i < tree.m; ++i) {
            float x = 10;
            for (unsigned j = 0; j < 64; ++j) {
                x -= float(rng() % 11) / 32;
                rows[i].top[j] = {x, int(111 + j * 2711 + i)};
            }
            if (i) {
                unsigned p = rng() % i;
                if (tree.depth[p] == 15)
                    p = 0;
                tree.parent[i] = p;
                tree.depth[i] = tree.depth[p] + 1;
                tree.anc_mask[i] = tree.anc_mask[p] | (1u << i);
                tree.tokens[i] =
                    rng() % 2 ? target_draw(rows[p], h.pos + tree.depth[i], s) : int(rng() % V);
            }
        }
        compare(tree, std::span(rows).first(tree.m), s, trial < 144);
    }
    tree.m = 16;
    h.remaining = 32;
    for (int stop : {0, 7, 15}) {
        for (unsigned i = 0; i < 16; ++i) {
            rows[i].top[0] = {1.f, int(i) == stop ? (stop ? 200008 : 200001) : int(i + 1)};
            tree.tokens[i] = i;
            tree.parent[i] = int(i) - 1;
            tree.depth[i] = i;
            tree.anc_mask[i] = (2u << i) - 1;
        }
        compare(tree, std::span(rows).first(16), {}, true);
    }
}
void compact_gates(Device &d) {
    Buffer<DeviceRoundState> rs(d, 1);
    Buffer<DeviceRoundResult> rr(d, 1);
    Buffer<uint64_t> table(d, 52);
    constexpr unsigned stride = 4202 * 256 + 128;
    Buffer<uint32_t> data(d, 52 * stride);
    for (unsigned i = 0; i < 52; ++i)
        table[i] = reinterpret_cast<uintptr_t>(data.ptr + i * stride + 64);
    table.save();
    for (auto format : {KvFormat::BF16, KvFormat::Q8_0, KvFormat::Q4_g64, KvFormat::Q4_gs32}) {
        uint32_t words = 4 * kv_format_spec(format).bytes_per_32_elems;
        for (unsigned pos : {0, 1, 2075, 2079, 4170})
            for (unsigned keep : {0, 1, 7, 16})
                for (bool contiguous : {false, true}) {
                    rs[0].pos = pos;
                    rr[0].keep = keep;
                    rr[0].needs_compact = !contiguous && keep > 1;
                    for (unsigned i = 0; i < keep; ++i)
                        rr[0].path[i] = contiguous ? i : 2 * i;
                    rs.save();
                    rr.save();
                    auto visit = [&](bool init) {
                        for (unsigned l = 0; l < 52; ++l) {
                            bool sliding = l % 4 != 3;
                            unsigned n = sliding ? 256 : words;
                            auto p = data.ptr + l * stride + 64;
                            for (unsigned i = 0; i < 32; ++i) {
                                unsigned slot = sliding ? (pos + i) % 2080 : pos + i;
                                unsigned from = !init && i < keep ? rr[0].path[i] : i;
                                for (unsigned j = 0; j < n; ++j) {
                                    auto &v = p[slot * n + j];
                                    auto gold = (l * 32 + from) * 256 + j + 1;
                                    if (init)
                                        v = gold;
                                    else
                                        ensure(v == gold, "parallel compaction / wrap");
                                }
                            }
                            for (unsigned j = 0; j < 64; ++j)
                                ensure(!p[-1 - int(j)] && !p[stride - 128 + j], "KV guard");
                        }
                    };
                    for (unsigned pass = 0; pass < (pos == 2075 ? 5u : 1u); ++pass) {
                        visit(true);
                        d.run("kv_compact_all", 52, table.ptr, rs.ptr, rr.ptr, words);
                        visit(false);
                        rs.verify();
                        rr.verify();
                        table.verify();
                    }
                    if (pos == 2075 && keep == 16 && !contiguous)
                        expect_planted_control_fails("missing SWA modulo", [&] {
                            data[64] = 0;
                            visit(false);
                        });
                }
    }
}

void head_test(Device &d) {
    for (unsigned pitch : {V, 202112u}) {
        Buffer<float> logits(d, 2 * pitch);
        Buffer<Token> tiles(d, 2 * 198 * 16), out(d, 2 * 16);
        std::fill_n(logits.ptr, logits.n, -INFINITY);
        for (unsigned i = 0; i < 24; ++i)
            logits[V - i - 1] = float(i);
        logits[0] = NAN;
        logits[1] = INFINITY;
        logits[2] = INFINITY;
        // A target-head transform collapses these two scores to a tie.
        logits[pitch + V - 1] = 1048576;
        logits[pitch + V - 2] = 1048575;
        logits.save();
        repeat(
            [&] {
                d.run("dflash_topk16", 396, logits.ptr, tiles.ptr, out.ptr, pitch, 0u);
                d.run("dflash_topk16", 2, logits.ptr, tiles.ptr, out.ptr, pitch, 1u);
                logits.verify();
            },
            tiles, out);
        expect_planted_control_fails("target transform on draft logits", [&] {
            match(out[16].value, 20 * std::tanh(logits[pitch + V - 1] * .19611613513818404 / 20));
        });
        for (unsigned i = 0; i < 16; ++i) {
            ensure(out[i].token_id == int(i < 2 ? 1 + i : V - 24 + i - 2), "top16 order");
            ensure(out[i + 16].token_id == int(i < 2 ? V - 1 - i : i - 2), "top16 ties");
            for (unsigned r = 0; r < 2; ++r) {
                auto token = out[i + r * 16];
                match(token.value, logits[r * pitch + token.token_id]);
            }
        }
    }
}

// Account only this process. Other test jobs can release many GiB during a load.
uint64_t process_vram() {
    uint64_t bytes = 0;
    for (auto &entry : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
        std::ifstream input(entry.path());
        std::string line;
        while (std::getline(input, line)) {
            if (!line.starts_with("drm-total-vram0:"))
                continue;
            std::istringstream fields(line.substr(line.find(':') + 1));
            std::string unit;
            uint64_t amount;
            if (fields >> amount >> unit)
                bytes += amount * (unit == "KiB" ? 1024ull : unit == "MiB" ? 1048576ull : 1ull);
        }
    }
    ensure(bytes > 0, "missing xe memory counters");
    return bytes;
}
void smoke(std::shared_ptr<ZeContext> ctx, const std::filesystem::path &root, std::string_view select) {
    auto free = [&]() {
        auto state = ctx->sysman_vram();
        ensure(state && state->free > 5ull << 30, "insufficient free VRAM for smoke");
        return state->free;
    };
    std::cout << "VRAM free before target " << free() << std::endl;
    auto target = take(Manifest::open(root / "Muse-Glimmer-1.5-30B-INT4"));
    GlimmerOps ops(ctx);
    model::Commands cmd(*ctx);
    QatLinearBackend qat(ctx);
    auto head = qat.load(target, std::array<std::string, 1>{"lm_head"});
    auto &embed = target.qat.at("model.language_model.embed_tokens");
    auto upload = [&](std::span<const uint8_t> src) {
        auto dst = take(ZeBuffer::allocate(ctx, src.size()));
        constexpr size_t chunk = 16u << 20;
        auto tmp = take(ZeBuffer::allocate(ctx, chunk, MemoryKind::HostPinned));
        for (size_t i = 0; i < src.size(); i += chunk) {
            auto n = std::min(chunk, src.size() - i);
            std::memcpy(tmp.data(), src.data() + i, n);
            cmd.copy(static_cast<uint8_t *>(dst.data()) + i, tmp.data(), n);
            cmd.flush();
        }
        return dst;
    };
    auto codes = upload(embed.packed.bytes), scale = upload(embed.scale.bytes),
         offset = upload(embed.offset.bytes);
    auto scratch = take(ZeBuffer::allocate(ctx, QatLinearBackend::scratch_bytes(32, H)));
    DFlash2Drafter::Target shared{
        [&](auto list, uint32_t rows, const int32_t *tokens, BF *out) {
            ops.embed_gather_qat_g256(list, rows, static_cast<uint8_t *>(codes.data()),
                                      static_cast<BF *>(scale.data()), static_cast<BF *>(offset.data()),
                                      tokens, out, false);
        },
        [&](auto list, uint32_t rows, const BF *x, float *y) {
            CommandQueue q{list};
            auto a = QatLinearBackend::bind_input(scratch.data(), scratch.size(), rows, H);
            qat.prepare_input(x, rows, head.rot, head.preferred_domain, a, q);
            qat.gemv(a, head, y, q);
        }};
    auto taps = take(ZeBuffer::allocate(ctx, 5 * 32 * H * 2, MemoryKind::Shared));
    DFlash2Drafter::Taps slices;
    auto *ptr = static_cast<BF *>(taps.data());
    for (unsigned i = 0; i < 5 * 32 * H; ++i)
        ptr[i] = ref_cpu::to_bf16(std::sin(i * .014));
    for (unsigned i = 0; i < 5; ++i)
        slices[i] = ptr + i * 32 * H;
    // The Level Zero allocator can cache freed buffers between checkpoints.
    // Report growth from the common target-only baseline. Pass a single
    // checkpoint name as argv[2] to measure it in a fresh process.
    auto before = process_vram();
    if (!select.empty())
        ensure(select == "DBlaze-P8" || select == "assistant-shark", "unknown checkpoint");
    for (auto name : {"DBlaze-P8", "assistant-shark"}) {
        if (!select.empty() && select != name)
            continue;
        std::cout << "Loading " << name << std::endl;

        DFlash2Drafter drafter(ctx, root / name);
        drafter.commit(slices, 32);
        drafter.commit(slices, 32, std::array<uint8_t, 3>{0, 4, 31});
        ensure(drafter.length() == 35, "draft cursor");
        auto draft = drafter.propose(100, shared);
        auto start = Clock::now();
        auto repeat = drafter.propose(100, shared);
        auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        auto ze = drafter.propose(100, shared, DraftOptions{31, TreeScoringMode::ZeroEntropyGumbel});
        ensure(ze.m == 32 && ze.validate(), "live ZE plan");
        ensure(draft.validate() && repeat.validate() && draft.m == 24 && drafter.length() == 35,
               "live plan");
        for (unsigned i = 0; i < 24; ++i)
            ensure(draft.tokens[i] == repeat.tokens[i] && draft.tokens[i] >= 0 &&
                       draft.tokens[i] < int(V),
                   "live token");

        {
            // Track 2: propose_batch must be bit-identical to per-slot
            // propose() at heterogeneous positions/widths/anchors.
            auto same_plan = [](const WideTreePlan &a, const WideTreePlan &b) {
                if (a.m != b.m || a.scoring_mode != b.scoring_mode || a.tree_temp != b.tree_temp ||
                    a.ze_beta != b.ze_beta)
                    return false;
                for (uint32_t i = 0; i < a.m; ++i)
                    if (a.parent[i] != b.parent[i] || a.tokens[i] != b.tokens[i] ||
                        a.depth[i] != b.depth[i] || a.anc_mask[i] != b.anc_mask[i])
                        return false;
                return true;
            };
            struct Case {
                std::vector<uint32_t> prefix_rows;
                std::vector<std::vector<uint8_t>> prefix_paths;
                std::vector<int32_t> anchors;
                std::vector<uint32_t> widths;
            };
            std::vector<Case> cases{
                {{32, 32}, {{}, {0, 4, 31}}, {100, 12345}, {15, 15}},
                {{16, 32, 1}, {{}, {}, {0}}, {777, 202047, 0}, {15, 7, 7}},
                {{32, 17, 17, 9}, {{}, {1, 9}, {}, {3}}, {42, 42, 90001, 5}, {7, 7, 7, 7}},
            };
            for (auto &c : cases) {
                std::vector<uint32_t> ctxs;
                for (size_t i = 0; i < c.anchors.size(); ++i) {
                    auto id = drafter.create_context();
                    ctxs.push_back(id);
                    drafter.bind_context(id);
                    if (c.prefix_paths[i].empty())
                        drafter.commit(slices, c.prefix_rows[i]);
                    else
                        drafter.commit(slices, c.prefix_rows[i], c.prefix_paths[i]);
                }
                std::vector<DFlash2Drafter::BatchProposalReq> reqs;
                std::vector<WideTreePlan> singles;
                for (size_t i = 0; i < ctxs.size(); ++i) {
                    DraftOptions opt{c.widths[i], TreeScoringMode::BestFirstTemp, 1.4f, .25f,
                                     {0xabcdefULL + i, 0x1234ULL + i}};
                    drafter.bind_context(ctxs[i]);
                    singles.push_back(drafter.propose(c.anchors[i], shared, opt));
                    reqs.push_back({ctxs[i], c.anchors[i], opt});
                }
                for (size_t prefix = 1; prefix < reqs.size(); ++prefix) {
                    auto part = drafter.propose_batch(
                        std::span(reqs).first(prefix), shared);
                    for (size_t i = 0; i < prefix; ++i) {
                        if (!same_plan(singles[i], part[i]))
                            std::cerr << "prefix batch mismatch prefix=" << prefix << " slot=" << i
                                      << "\n";
                        ensure(same_plan(singles[i], part[i]), "prefix batch bit-identical");
                    }
                }
                {
                    drafter.bind_context(ctxs[0]);
                    auto again = drafter.propose(c.anchors[0], shared,
                                                 DraftOptions{c.widths[0], TreeScoringMode::BestFirstTemp,
                                                              1.4f, .25f, {0xabcdefULL, 0x1234ULL}});
                    ensure(same_plan(singles[0], again), "single stable after batch");
                }
                auto batched = drafter.propose_batch(reqs, shared);
                auto batched2 = drafter.propose_batch(reqs, shared);
                for (size_t i = 0; i < batched.size(); ++i) {
                    if (!same_plan(batched[i], batched2[i]))
                        std::cerr << "batch nondeterministic slot=" << i << "\n";
                    ensure(same_plan(batched[i], batched2[i]), "batch deterministic");
                }
                ensure(batched.size() == singles.size(), "batch plan count");
                for (size_t i = 0; i < singles.size(); ++i) {
                    if (!same_plan(singles[i], batched[i])) {
                        std::cerr << "batch mismatch slot " << i << " m " << singles[i].m << "/"
                                  << batched[i].m;
                        for (uint32_t r = 0; r < std::min(singles[i].m, batched[i].m); ++r) {
                            if (singles[i].tokens[r] != batched[i].tokens[r] ||
                                singles[i].parent[r] != batched[i].parent[r] ||
                                singles[i].depth[r] != batched[i].depth[r]) {
                                std::cerr << " firstdiff row " << r << " tok " << singles[i].tokens[r]
                                          << "/" << batched[i].tokens[r] << " par " << singles[i].parent[r]
                                          << "/" << batched[i].parent[r] << " dep " << singles[i].depth[r]
                                          << "/" << batched[i].depth[r] << "\n";
                                break;
                            }
                        }
                    }
                    ensure(same_plan(singles[i], batched[i]), "batch plan bit-identical to serial");
                }
                for (auto id : ctxs) drafter.destroy_context(id);
            }
            // commit_batch ring bytes must equal sequential commit().
            auto shifted = [&](uint32_t row) {
                DFlash2Drafter::Taps t;
                for (size_t j = 0; j < t.size(); ++j) t[j] = slices[j] + size_t(row) * H;
                return t;
            };
            struct CommitCase {
                uint32_t rows, shift;
                std::vector<uint8_t> path;
            };
            std::vector<CommitCase> commits{{16, 0, {}}, {32, 0, {0, 4, 31}}, {8, 3, {2, 5}}, {1, 7, {}}};
            std::vector<uint32_t> batch_ctxs, serial_ctxs;
            for (size_t i = 0; i < commits.size(); ++i) {
                batch_ctxs.push_back(drafter.create_context());
                serial_ctxs.push_back(drafter.create_context());
                for (auto id : {batch_ctxs.back(), serial_ctxs.back()}) {
                    drafter.bind_context(id);
                    drafter.commit(slices, 5);
                }
            }
            {
                std::vector<DFlash2Drafter::BatchCommitReq> reqs;
                for (size_t i = 0; i < commits.size(); ++i)
                    reqs.push_back({batch_ctxs[i], shifted(commits[i].shift), commits[i].rows,
                                    commits[i].path});
                drafter.commit_batch(reqs);
            }
            for (size_t i = 0; i < commits.size(); ++i) {
                drafter.bind_context(serial_ctxs[i]);
                drafter.commit(shifted(commits[i].shift), commits[i].rows, commits[i].path);
            }
            for (size_t i = 0; i < commits.size(); ++i) {
                drafter.bind_context(batch_ctxs[i]);
                auto a = drafter.export_context();
                drafter.bind_context(serial_ctxs[i]);
                auto b = drafter.export_context();
                ensure(a.length == b.length, "batch commit length");
                for (size_t ring = 0; ring < 5; ++ring) {
                    if (a.k_rings[ring] != b.k_rings[ring] || a.v_rings[ring] != b.v_rings[ring]) {
                        auto firstdiff = [](const std::vector<uint8_t> &x, const std::vector<uint8_t> &y) {
                            size_t n = std::min(x.size(), y.size());
                            for (size_t k = 0; k < n; ++k)
                                if (x[k] != y[k]) return k;
                            return n;
                        };
                        std::cerr << "commit ring diff slot=" << i << " ring=" << ring
                                  << " kdiff=" << firstdiff(a.k_rings[ring], b.k_rings[ring])
                                  << " vdiff=" << firstdiff(a.v_rings[ring], b.v_rings[ring]) << "\n";
                    }
                    ensure(a.k_rings[ring] == b.k_rings[ring] && a.v_rings[ring] == b.v_rings[ring],
                           "batch commit ring bytes bit-identical");
                }
                drafter.destroy_context(batch_ctxs[i]);
                drafter.destroy_context(serial_ctxs[i]);
            }
        }
        std::vector<BF> h(16 * H);
        cmd.copy(h.data(), drafter.hidden(), h.size() * 2);
        cmd.flush();
        double norm = 0;
        for (auto x : h) {
            float f = ref_cpu::from_bf16(x);
            norm += f * f;
        }
        ensure(norm > 0 && std::isfinite(norm), "nonfinite or empty live hidden");
        std::cout << name << " ms=" << ms
                  << " VRAM_GiB=" << double(process_vram() - before) / (1ull << 30) << " norm2=" << norm
                  << " first=" << draft.tokens[1] << std::endl;
    }
}
#endif

} // namespace
int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv) try {
    nan_guard();
    precision_cases([](const Prediction &, TargetSampling) {});
    verification();
    ranked_sampling();
    suffix();
#ifdef CE_DFLASH_GPU
    auto ctx = take(ZeContext::create(take(ZeLoader::open())));
    Device d(ctx);
    gates(d);
    head_test(d);
    trees(d);
    Device round(ctx, xpu::spec_round);
    round_gates(round);
    compact_gates(round);
    std::cout
        << "PASS 5 gates, 32 tree cases x 5 runs, 10000 greedy and 100000 sampled traversals, suffix "
           "lookup and merge"
        << std::endl;
    if (argc > 1)
        smoke(ctx, argv[1], argc > 2 ? argv[2] : "");
#endif
    return 0;
} catch (const Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
