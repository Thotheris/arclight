#include "dflash2_test_common.hpp"

namespace {
#ifdef CE_DFLASH_GPU
// Track 3A-3: BF16 XMX DPAS draft attention accuracy, wrap, nonfinite hygiene, and gates.
void repeat_detail(const char *tag, auto run, Buffer<BF> &out) {
    std::vector<BF> gold;
    for (int i = 0; i < 5; ++i) {
        out.poison(i);
        run();
        if (i == 0) { gold.assign(out.ptr, out.ptr + out.n); }
        else {
            int bad = 0;
            for (size_t k = 0; k < out.n; ++k)
                if (out.ptr[k] != gold[k] && bad++ < 8)
                    fprintf(stderr, "%s repeat diff run=%d k=%zu got_bf=%x gold_bf=%x\n", tag, i, k, unsigned(out.ptr[k]), unsigned(gold[k]));
            if (bad)
                throw Violation(std::string(tag) + " nonrepeatable count>=" + std::to_string(bad));
        }
        for (unsigned j = 0; j < 256; ++j) {
            auto *b0 = reinterpret_cast<const uint8_t *>(out.ptr);
            if (b0[int(j) - 256] != 0xa5 || b0[out.n * sizeof(BF) + j] != 0xa5)
                throw Violation("guard bytes modified");
        }
    }
}
void draft_dpas_attn_test(Device &d) {
    Buffer<BF> q(d, 32 * 4096), ring0(d, 2080 * 2048), ring1(d, 2080 * 2048);
    Buffer<float> partial(d, size_t(32) * 16 * 32 * 130);
    Buffer<BF> out_s(d, 16 * 4096), ref_s(d, 16 * 4096);
    Buffer<BF> out_p(d, 32 * 4096), ref_p(d, 32 * 4096);
    Buffer<DeviceRoundState> rs(d, 1);

    std::mt19937 rng(7781);
    auto fill_bf = [&](Buffer<BF> &b, float scale) {
        for (size_t i = 0; i < b.n; ++i) {
            float u1 = float((rng() % 10000) + 1) / 10000.f;
            float u2 = float(rng() % 10000) / 10000.f;
            // Box-Muller normal sample for realistic score distribution.
            float g = std::sqrt(-2.f * std::log(u1)) * std::cos(6.283185307f * u2);
            b[i] = ref_cpu::to_bf16(g * scale);
        }
        b.save();
    };
    fill_bf(q, 0.5f);
    fill_bf(ring0, 0.5f);
    fill_bf(ring1, 0.6f);

    auto check_close = [](const BF *got, const BF *ref, size_t n, float rel_tol, float abs_tol,
                          const char *label) {
        double err2 = 0, nrm2 = 0;
        double max_abs = 0;
        for (size_t i = 0; i < n; ++i) {
            float a = ref_cpu::from_bf16(got[i]), b = ref_cpu::from_bf16(ref[i]);
            if (!std::isfinite(a))
                throw Violation(std::string(label) + " nonfinite output at " + std::to_string(i));
            double e = double(a) - b;
            err2 += e * e;
            nrm2 += b * b;
            max_abs = std::max(max_abs, std::abs(e));
            if (std::abs(e) > abs_tol + rel_tol * std::abs(b))
                throw Violation(std::string(label) + " element error " + std::to_string(e) +
                               " at " + std::to_string(i) + " got " + std::to_string(a) +
                               " ref " + std::to_string(b));
        }
        double rel = std::sqrt(err2 / std::max(1e-30, nrm2));
        if (rel > 0.006)
            throw Violation(std::string(label) + " rel L2 too large: " + std::to_string(rel) +
                           " max_abs=" + std::to_string(max_abs));
    };

    // Plain split-KV + merge across context lengths, including pos < 256 and multi-split >16.
    for (uint32_t pos : {0u, 1u, 15u, 16u, 63u, 255u, 256u, 512u, 2047u, 2048u, 2079u, 4170u}) {
        d.run("dflash_attn_noncausal", 512, q.ptr, ring0.ptr, ref_s.ptr, pos);
                for (uint32_t splits : {pos >= 256 ? 16u : 1u, 16u, 7u}) {
            repeat_detail(("single pos=" + std::to_string(pos) + " splits=" + std::to_string(splits)).c_str(),
                [&] {
                    d.run("dflash_attn_dpas_splitkv", 8 * splits, q.ptr, ring0.ptr, partial.ptr, pos,
                          splits);
                    d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, out_s.ptr, splits, 16u);
                    q.verify();
                    ring0.verify();
                }, out_s);
            for (int i = 0; i < 256; ++i) {
                auto *base = reinterpret_cast<const uint8_t *>(partial.ptr);
                ensure(base[i - 256] == 0xa5 &&
                           base[size_t(partial.n) * sizeof(float) + i] == 0xa5,
                       "DPAS partial guards");
            }
            check_close(out_s.ptr, ref_s.ptr, 16 * 4096, 0.004f, 0.004f, (std::string("dpas single pos=")+std::to_string(pos)+" splits="+std::to_string(splits)).c_str());
        }
        // Captured-round variant reads pos from rs on device; fixed splits=16 in production.
        rs[0].pos = pos;
        rs.save();
        d.run("dflash_attn_noncausal_round", 512, q.ptr, ring0.ptr, ref_s.ptr, rs.ptr);
        repeat_detail(("round pos=" + std::to_string(pos)).c_str(),
            [&] {
                d.run("dflash_attn_dpas_round", 8 * 16, q.ptr, ring0.ptr, partial.ptr, rs.ptr, 16u);
                d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, out_s.ptr, 16u, 16u);
                rs.verify();
            }, out_s);
        check_close(out_s.ptr, ref_s.ptr, 16 * 4096, 0.004f, 0.004f, "dpas round");
        Buffer<BF> plain16(d, 16 * 4096);
        d.run("dflash_attn_dpas_splitkv", 8 * 16, q.ptr, ring0.ptr, partial.ptr, pos, 16u);
        d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, plain16.ptr, 16u, 16u);
        ensure(std::memcmp(out_s.ptr, plain16.ptr, 16 * 4096 * sizeof(BF)) == 0,
               "round DPAS attention != plain splitkv at splits=16 bit-for-bit");
    }

    // Paired variant across heterogeneous positions and slot counts.
    for (auto pp : {std::pair<uint32_t, uint32_t>{32, 4170}, {2048, 2079}, {300, 5}, {4170, 32}}) {
        for (uint32_t slots : {1u, 2u}) {
            uint32_t splits = 16u; // fixed splits matches production DFlash2Drafter::forward
            d.run("dflash_attn_noncausal_pair", 1024, q.ptr, ref_p.ptr, ring0.ptr, ring1.ptr, pp.first,
                  pp.second);
            auto run_one = [&](auto &out_buf) {
                repeat_detail(("pair slots=" + std::to_string(slots)).c_str(),
                    [&] {
                        d.run("dflash_attn_dpas_pair", 8 * splits * slots, q.ptr, partial.ptr, ring0.ptr,
                              ring1.ptr, pp.first, pp.second, splits);
                        d.run("dflash_attn_dpas_merge", slots * 16 * 32, partial.ptr, out_buf.ptr, splits,
                              slots * 16);
                        ring0.verify();
                        ring1.verify();
                        q.verify();
                    }, out_buf);
                check_close(out_buf.ptr, ref_p.ptr, slots * 16 * 4096, 0.004f, 0.004f, "dpas pair");
                // Per-slot DPAS rows must be bit-identical to single-slot split-KV at splits=16.
                for (uint32_t s_i = 0; s_i < slots; ++s_i) {
                    uint32_t p_s = s_i ? pp.second : pp.first;
                    auto *kv_s = s_i ? ring1.ptr : ring0.ptr;
                    d.run("dflash_attn_dpas_splitkv", 8 * 16, q.ptr + s_i * 16 * 4096, kv_s, partial.ptr,
                          p_s, 16u);
                    d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, ref_s.ptr, 16u, 16u);
                    ensure(std::memcmp(out_buf.ptr + s_i * 16 * 4096, ref_s.ptr, 16 * 4096 * sizeof(BF)) == 0,
                           "pair slot DPAS attention != plain splitkv bit-for-bit");
                }
            };
            if (slots == 1)
                run_one(out_s);
            else
                run_one(out_p);
        }
    }

    // Uniform V -> output must equal V regardless of softmax weights (sharpness stress too).
    {
        Buffer<BF> uq(d, 16 * 4096), uk(d, 2080 * 2048), uref(d, 16 * 4096), uout(d, 16 * 4096);
        for (size_t i = 0; i < uq.n; ++i)
            uq[i] = ref_cpu::to_bf16(float(int((i * 37) % 200) - 100) * 0.05f); // large Q -> sharp peaks
        for (unsigned t = 0; t < 2080; ++t)
            for (unsigned h = 0; h < 8; ++h)
                for (unsigned j = 0; j < 128; ++j) {
                    uk[t * 2048 + h * 128 + j] = ref_cpu::to_bf16(float(int((t + h + j) % 13) - 6) * 0.5f);
                    uk[t * 2048 + 1024 + h * 128 + j] =
                        ref_cpu::to_bf16(float(int((h * 128 + j) % 17) - 8) * 0.25f);
                }
        for (unsigned r = 0; r < 16; ++r)
            for (unsigned h = 0; h < 32; ++h)
                for (unsigned j = 0; j < 128; ++j)
                    uref[r * 4096 + h * 128 + j] =
                        uk[1024 + (h / 4) * 128 + j]; // V pattern independent of t
        uout.save();
        d.run("dflash_attn_dpas_splitkv", 8 * 16, uq.ptr, uk.ptr, partial.ptr, 5000u, 16u);
        d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, uout.ptr, 16u, 16u);
        for (size_t i = 0; i < uout.n; ++i) {
            float a = ref_cpu::from_bf16(uout[i]), b = ref_cpu::from_bf16(uref[i]);
            if (!std::isfinite(a) || std::abs(a - b) > 0.004f)
                throw Violation("uniform-V DPAS invariant failed");
        }
        expect_planted_control_fails("DPAS output perturbation", [&] {
            auto bad = std::vector<BF>(uout.ptr, uout.ptr + uout.n);
            bad[17] = ref_cpu::to_bf16(ref_cpu::from_bf16(bad[17]) + 1.f);
            check_close(bad.data(), uref.ptr, uout.n, 0.001f, 0.001f, "planted DPAS corruption");
        });
    }
    std::cout << "DPAS BF16 draft attention noncausal/round/pair accuracy, wrap, guards and planted controls pass"
              << std::endl;
}

// Independent host FP64 oracle for noncausal block draft attention (never
// touches masked V for masked keys; active NaN score poisons all 128 dims).
struct DraftAttnOracle {
    using Row128 = std::array<double, 128>;
    std::vector<float> qf, r0f, r1f;
    DraftAttnOracle(const Buffer<BF> &q, const Buffer<BF> &r0, const Buffer<BF> &r1)
        : qf(q.n), r0f(r0.n), r1f(r1.n) {
        for (size_t i = 0; i < q.n; ++i) qf[i] = ref_cpu::from_bf16(q.ptr[i]);
        for (size_t i = 0; i < r0.n; ++i) {
            r0f[i] = ref_cpu::from_bf16(r0.ptr[i]);
            r1f[i] = ref_cpu::from_bf16(r1.ptr[i]);
        }
    }
    Row128 row(uint32_t slot, uint32_t pos_s, uint32_t r_local, uint32_t q_head) const {
        const auto &ring = slot ? r1f : r0f;
        const uint32_t right = pos_s + 16u, first_l = std::max(pos_s + r_local, 2047u) - 2047u;
        const size_t qbase = (size_t(slot) * 16 + r_local) * 4096 + size_t(q_head) * 128;
        const size_t kh_off = size_t(q_head / 4) * 128;
        Row128 out{};
        double scores[2064], w[2064];
        uint32_t pks[2064];
        uint32_t cnt = 0;
        for (uint32_t pk = first_l; pk < right; ++pk) {
            ensure(cnt < 2064, "oracle window overflow");
            const size_t krow = size_t(pk % 2080u) * 2048 + kh_off;
            double sd = 0;
            for (uint32_t d = 0; d < 128; ++d)
                sd += double(qf[qbase + d]) * double(ring[krow + d]);
            scores[cnt] = sd * double(0.08838834764831844f);
            pks[cnt++] = pk;
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            if (std::isnan(scores[i])) {
                out.fill(std::numeric_limits<double>::quiet_NaN());
                return out;
            }
        }
        double m = -std::numeric_limits<double>::infinity();
        for (uint32_t i = 0; i < cnt; ++i)
            m = std::max(m, scores[i]);
        double z = 0;
        for (uint32_t i = 0; i < cnt; ++i) {
            w[i] = std::exp(scores[i] - m);
            z += w[i];
        }
        out.fill(0.0);
        for (uint32_t i = 0; i < cnt; ++i) {
            const size_t vrow = size_t(pks[i] % 2080u) * 2048 + 1024 + kh_off;
            const double wi = w[i];
            for (uint32_t d = 0; d < 128; ++d)
                out[d] += wi * double(ring[vrow + d]);
        }
        for (uint32_t d = 0; d < 128; ++d) out[d] /= z;
        return out;
    }
    std::vector<Row128> table(uint32_t slots, uint32_t pos0, uint32_t pos1) const {
        std::vector<Row128> t(size_t(slots) * 16 * 32);
        for (uint32_t row_i = 0; row_i < slots * 16; ++row_i) {
            const uint32_t slot = row_i / 16, rl = row_i % 16, ps = slot ? pos1 : pos0;
            for (uint32_t qh = 0; qh < 32; ++qh)
                t[size_t(row_i) * 32 + qh] = row(slot, ps, rl, qh);
        }
        return t;
    }
};

void draft_dpas_extended_gates(Device &d) {
    Buffer<BF> q(d, 32 * 4096), ring0(d, 2080 * 2048), ring1(d, 2080 * 2048);
    Buffer<float> partial(d, size_t(1024) * 128 * 130); // slots*16*splits*32*130 <= capacity (splits<=128)
    Buffer<BF> out(d, 32 * 4096);
    Buffer<DeviceRoundState> rs(d, 1);
    constexpr uint32_t RING = 2080;
    const double nan_d = std::numeric_limits<double>::quiet_NaN();

    std::string cur_phase = "init";
    auto check_guards = [&] {
        const auto *ob = reinterpret_cast<const uint8_t *>(out.ptr);
        const auto *pb = reinterpret_cast<const uint8_t *>(partial.ptr);
        for (unsigned j = 0; j < 256; ++j) {
            ensure(ob[int(j) - 256] == 0xa5 && ob[out.n * sizeof(BF) + j] == 0xa5,
                   "extended DPAS out guards");
            ensure(pb[int(j) - 256] == 0xa5 && pb[partial.n * sizeof(float) + j] == 0xa5,
                   "extended DPAS partial guards");
        }
        auto vnamed = [&](const char *nm, auto &b) {
            try {
                b.verify();
            } catch (...) {
                const auto *st = static_cast<const uint8_t *>(b.buf.data());
                size_t off = 0;
                if (b.first.size() == b.buf.size())
                    while (off < b.first.size() && st[off] == b.first[off]) ++off;
                size_t ndiff = 0;
                if (b.first.size() == b.buf.size())
                    for (size_t k = 0; k < b.first.size(); ++k) if (st[k] != b.first[k]) ++ndiff;
                std::cerr << "verify failed phase=" << cur_phase << " buffer=" << nm
                          << " first_diff_off=" << off << " ndiff_bytes=" << ndiff
                          << " got=" << (off < b.buf.size() ? int(st[off]) : -1)
                          << " exp=" << (off < b.first.size() ? int(b.first[off]) : -1) << "\n";
                throw;
            }
        };
        vnamed("q", q);
        vnamed("ring0", ring0);
        vnamed("ring1", ring1);
        vnamed("rs", rs);
    };
    auto repeat5 = [&](auto &&run, size_t written_bf, const char *tag) {
        std::vector<BF> base(written_bf);
        for (int r = 0; r < 5; ++r) {
            for (size_t i = 0; i < written_bf; ++i) out[i] = BF(uint16_t(0x3000 + r * 257));
            run();
            if (r == 0)
                std::memcpy(base.data(), out.ptr, written_bf * sizeof(BF));
            else
                ensure(std::memcmp(base.data(), out.ptr, written_bf * sizeof(BF)) == 0, tag);
        }
        check_guards();
    };
    auto run_plain = [&](uint32_t pos, uint32_t splits) {
        d.run("dflash_attn_dpas_splitkv", 8 * splits, q.ptr, ring0.ptr, partial.ptr, pos, splits);
        d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, out.ptr, splits, 16u);
    };
    auto run_round = [&](uint32_t pos, uint32_t splits) {
        rs[0] = DeviceRoundState{};
        rs[0].pos = pos;
        rs.save();
        d.run("dflash_attn_dpas_round", 8 * splits, q.ptr, ring0.ptr, partial.ptr, rs.ptr, splits);
        d.run("dflash_attn_dpas_merge", 16 * 32, partial.ptr, out.ptr, splits, 16u);
    };
    auto run_pair = [&](uint32_t pos0, uint32_t pos1, uint32_t splits) {
        d.run("dflash_attn_dpas_pair", 8 * splits * 2, q.ptr, partial.ptr, ring0.ptr, ring1.ptr, pos0,
              pos1, splits);
        d.run("dflash_attn_dpas_merge", 32 * 32, partial.ptr, out.ptr, splits, 32u);
    };

    struct MatchAbsRel {
        bool operator()(float a, float b) const {
            return same_class(a, b) &&
                   (!std::isfinite(b) || std::fabs(double(a) - double(b)) <= 0.008 + 0.006 * std::fabs(b));
        }
    };
    auto compare_table = [&](const std::vector<DraftAttnOracle::Row128> &tab, size_t rows_out,
                             const char *label) {
        for (size_t idx = 0; idx < rows_out * 32; ++idx) {
            for (uint32_t c = 0; c < 128; ++c) {
                const float g = ref_cpu::from_bf16(out[idx * 128 + c]);
                const double ref = tab[idx][c];
                if (!same_class(g, ref)) {
                    throw Violation(std::string(label) + " class mismatch at out_row/head/c=" +
                                    std::to_string(idx) + "/" + std::to_string(c) + " got=" +
                                    std::to_string(g) + " ref=" + std::to_string(ref));
                }
                if (std::isfinite(ref) &&
                    !(std::fabs(double(g) - ref) <= 0.008 + 0.006 * std::fabs(ref))) {
                    throw Violation(std::string(label) + " finite diff at " + std::to_string(idx) +
                                    "/" + std::to_string(c) + " got=" + std::to_string(g) +
                                    " ref=" + std::to_string(ref));
                }
            }
        }
    };
    auto poison_out_class_at = [&](size_t element_index, const std::vector<DraftAttnOracle::Row128> &tab) {
        const size_t idx = element_index / 128, c = element_index % 128;
        const double ref = tab[idx][c];
        // Finite expected -> write NaN; non-finite expected -> write finite 0.25. Guaranteed class flip.
        const float bad = std::isfinite(ref) ? std::numeric_limits<float>::quiet_NaN() : 0.25f;
        out[idx * 128 + c] = ref_cpu::to_bf16(bad);
    };

    auto fill_random_bf = [&](Buffer<BF> &b, float scale, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, scale);
        for (size_t i = 0; i < b.n; ++i) b[i] = ref_cpu::to_bf16(nd(rng));
        b.save();
    };
    auto poison_unused_ring_v = [&](Buffer<BF> &ring, uint32_t pos_s) {
        // Ring slots outside the active window [first_min, right) (mod RING).
        std::vector<bool> in_window(RING, false);
        const uint32_t first_min = std::max(pos_s, 2047u) - 2047u, right = pos_s + 16u;
        for (uint32_t pk = first_min; pk < right; ++pk) in_window[pk % RING] = true;
        uint32_t marked = 0;
        for (uint32_t s = 0; s < RING && marked < 8; ++s) {
            if (in_window[s]) continue;
            const float vals[3] = {std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity(),
                                   -std::numeric_limits<float>::infinity()};
            for (uint32_t kh = 0; kh < 8; ++kh)
                for (uint32_t d0 = 0; d0 < 128; ++d0)
                    ring[s * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(vals[(marked + kh) % 3]);
            ++marked;
        }
        ring.save();
    };

    // ---- Gate 1: masked NaN / +-Inf in V at pos in {2047, 2048, 2079, 2080} ----
    uint32_t nonfinite_cases = 0;
    for (uint32_t pos : {2047u, 2048u, 2079u, 2080u}) {
        const uint32_t first_min = std::max(pos, 2047u) - 2047u;
        for (int mode = 0; mode < 3; ++mode) {
            cur_phase = "V-nonfinite pos=" + std::to_string(pos) + " mode=" + std::to_string(mode); // V NaN, +Inf, -Inf at key first_min (row 0 active, many rows masked)
            fill_random_bf(q, 0.5f, 9000 + pos + mode);
            fill_random_bf(ring0, 0.5f, 9100 + pos + mode);
            fill_random_bf(ring1, 0.6f, 9200 + pos + mode);
            const uint32_t pk_bad = first_min; // physical slot first_min (window < RING)
            const float nv = mode == 0 ? std::numeric_limits<float>::quiet_NaN()
                             : mode == 1 ? std::numeric_limits<float>::infinity()
                                         : -std::numeric_limits<float>::infinity();
            for (uint32_t kh = 0; kh < 8; ++kh)
                for (uint32_t d0 = 0; d0 < 128; ++d0)
                    ring0[pk_bad % RING * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(nv);
            ring0.save();
            poison_unused_ring_v(ring0, pos); // extra out-of-window ring V non-finites
            // Also plant masked non-finite in V at a middle-of-fringe key on a separate head subset? Keep clean.

            DraftAttnOracle oracle(q, ring0, ring1);
            auto tab = oracle.table(1, pos, pos);
            for (uint32_t splits : {1u, 7u, 16u, 64u}) { // includes many empty splits at 64
                repeat5([&] { run_plain(pos, splits); }, 16 * 4096, "Gate1 plain repeatability");
                compare_table(tab, 16, "Gate1 plain V-nonfinite");
            }
            for (uint32_t splits : {16u, 64u}) {
                repeat5([&] { run_round(pos, splits); }, 16 * 4096, "Gate1 round repeatability");
                compare_table(tab, 16, "Gate1 round V-nonfinite");
            }
            // Planted red controls on the comparator (guaranteed class flips).
            expect_planted_control_fails("Gate 1 DPAS V-nonfinite control A", [&] {
                run_plain(pos, 16);
                compare_table(tab, 16, "control"); // baseline passes first
                poison_out_class_at(0, tab);
                compare_table(tab, 16, "planted class flip A");
            });
            expect_planted_control_fails("Gate 1 DPAS V-nonfinite control B", [&] {
                run_plain(pos, 16);
                poison_out_class_at(15 * 4096 + 128, tab); // row 15, head 1 (different row/head)
                compare_table(tab, 16, "planted class flip B");
            });
            ++nonfinite_cases;
        }
    }

    // ---- Gate 1: live valid NaN score on leading tile followed by finite tiles ----
    for (uint32_t pos : {2047u, 2048u, 2079u, 2080u}) {
        const uint32_t first_min = std::max(pos, 2047u) - 2047u;
        // Leading-tile K NaN at first_min (row-dependent active mask) + interior K NaN variant.
        for (int variant = 0; variant < 3; ++variant) {
            cur_phase = "NaN-score pos=" + std::to_string(pos) + " variant=" + std::to_string(variant);
            fill_random_bf(q, 0.5f, 12000 + pos + variant);
            fill_random_bf(ring0, 0.5f, 12100 + pos + variant);
            fill_random_bf(ring1, 0.5f, 12200 + pos + variant);
            const uint32_t k1 = first_min;             // active only for row subset (leading tile)
            const uint32_t k2 = first_min + 32;        // interior tile, active for all rows
            const uint32_t target_k = variant == 0 ? k1 : variant == 1 ? k2 : (first_min + 16);
            for (uint32_t kh = 0; kh < 8; ++kh)
                for (uint32_t d0 = 0; d0 < 128; d0 += 3)
                    ring0[(target_k % RING) * 2048 + kh * 128 + d0] = BF(0x7fc1); // NaN payload
            ring0.save();
            poison_unused_ring_v(ring0, pos);
            DraftAttnOracle oracle(q, ring0, ring1);
            auto tab = oracle.table(1, pos, pos);
            // Non-vacuous class mix checks.
            size_t nan_rows = 0, finite_rows = 0;
            for (uint32_t r = 0; r < 16; ++r) {
                if (std::isnan(tab[r * 32][0])) ++nan_rows; else ++finite_rows;
            }
            if (variant == 0) {
                ensure(nan_rows > 0 && finite_rows > 0, "leading NaN score test must mix NaN and finite rows");
            } else if (variant == 1 || variant == 2) {
                ensure(nan_rows == 16, "interior NaN score test must poison all rows");
            }
            for (uint32_t splits : {1u, 3u, 16u, 96u}) {
                repeat5([&] { run_plain(pos, splits); }, 16 * 4096, "Gate1 NaN-score plain repeat");
                compare_table(tab, 16, "Gate1 NaN-score plain");
            }
            repeat5([&] { run_round(pos, 16); }, 16 * 4096, "Gate1 NaN-score round repeat");
            compare_table(tab, 16, "Gate1 NaN-score round");
            expect_planted_control_fails("Gate 1 NaN-score planted wrong class", [&] {
                run_plain(pos, 16);
                poison_out_class_at(0, tab);
                compare_table(tab, 16, "planted class flip NaN-score");
            });
            ++nonfinite_cases;
        }
    }

    // ---- Gate 1: P1.5 active -Inf fringe (Astra pos=2048, row 15, key 16) & interior all--Inf ----
    {
        auto run_e = [&](int entry, uint32_t pos0, uint32_t pos1, uint32_t sp) {
            if (entry == 0)
                run_plain(pos0, sp);
            else if (entry == 1)
                run_round(pos0, sp);
            else
                run_pair(pos0, pos1, sp);
        };
        // v_mode: 0 = all-128 NaN V, 1 = single channel d=0 NaN V (1 NaN expected),
        //         2 = all-128 finite V=1 (0 NaNs expected), 3 = all keys -Inf (128 NaNs expected).
        for (int scenario = 0; scenario < 2; ++scenario) {
            const uint32_t pos = 2048u;
            uint32_t k_lo = 16u, k_cnt = 1u; // scenario 0: exact Astra key 16 in fringe tile [1,17)
            uint32_t splits_list[6] = {1u, 2u, 3u, 7u, 16u, 64u};
            uint32_t n_sp = 6;
            if (scenario == 1) {
                const uint32_t first_min = std::max(pos, 2047u) - 2047u, right = pos + 16u;
                const uint32_t total_tiles = (right - first_min + 15u) / 16u;
                const uint32_t per_split = (total_tiles + 1u) / 2u;
                k_lo = first_min + per_split * 16u; // 1041 at pos=2048
                k_cnt = 16u;
                ensure(k_lo >= first_min + 16u && k_lo + k_cnt <= right, "P1.5 interior tile bounds");
                splits_list[0] = 2u; // part 1 begins exactly at k_lo
                n_sp = 1;
            }
            const int max_vmode = scenario == 0 ? 4 : 3;
            for (int v_mode = 0; v_mode < max_vmode; ++v_mode) {
                for (int entry = 0; entry < 3; ++entry) {
                    const char *ename = entry == 0 ? "splitkv" : entry == 1 ? "round" : "pair";
                    for (int slot = 0; slot < 2; ++slot) {
                        Buffer<BF> &rg = slot ? ring1 : ring0;
                        for (size_t i = 0; i < rg.n; ++i)
                            rg[i] = ((i % 2048u) >= 1024u) ? ref_cpu::to_bf16(1.0f) : BF(0);
                        if (v_mode == 3) {
                            // Every active key on KV head 0 has K[d=0]=-Inf, finite V=1 -> all 128 NaN.
                            for (uint32_t pk = 1u; pk < pos + 16u; ++pk)
                                rg[size_t(pk % RING) * 2048] =
                                    ref_cpu::to_bf16(-std::numeric_limits<float>::infinity());
                        } else {
                            for (uint32_t pk = k_lo; pk < k_lo + k_cnt; ++pk) {
                                const size_t base = size_t(pk % RING) * 2048;
                                rg[base] = ref_cpu::to_bf16(-std::numeric_limits<float>::infinity());
                                if (v_mode == 0) {
                                    for (uint32_t d = 0; d < 128; ++d)
                                        rg[base + 1024 + d] =
                                            ref_cpu::to_bf16(std::numeric_limits<float>::quiet_NaN());
                                } else if (v_mode == 1) {
                                    rg[base + 1024] =
                                        ref_cpu::to_bf16(std::numeric_limits<float>::quiet_NaN());
                                }
                            }
                        }
                        rg.save();
                    }
                    std::fill_n(q.ptr, q.n, BF(0));
                    for (uint32_t r = 0; r < 32; ++r)
                        for (uint32_t h = 0; h < 32; ++h)
                            q[r * 4096 + h * 128] = ref_cpu::to_bf16(1.0f);
                    q.save();

                    DraftAttnOracle oracle(q, ring0, ring1);
                    const uint32_t rows_out = entry == 2 ? 32u : 16u;
                    auto tab = oracle.table(entry == 2 ? 2u : 1u, pos, pos);
                    if (v_mode == 0 || v_mode == 3) {
                        ensure(std::isnan(tab[15 * 32][0]) && std::isnan(tab[15 * 32][1]),
                               "P1.5 oracle row 15 head 0 must be all NaN");
                    } else if (v_mode == 1) {
                        ensure(std::isnan(tab[15 * 32][0]) && tab[15 * 32][1] == 1.0,
                               "P1.5 oracle row 15 head 0 must have exactly 1 NaN channel");
                    } else {
                        ensure(tab[15 * 32][0] == 1.0 && tab[15 * 32][1] == 1.0,
                               "P1.5 oracle row 15 head 0 must be finite 1.0");
                    }
                    ensure(tab[15 * 32 + 4][0] == 1.0, "P1.5 oracle row 15 clean head must be 1.0");

                    for (uint32_t si = 0; si < n_sp; ++si) {
                        const uint32_t sp = splits_list[si];
                        cur_phase = std::string("P1.5 ") + ename + " scenario=" +
                                    std::to_string(scenario) + " vmode=" + std::to_string(v_mode) +
                                    " splits=" + std::to_string(sp);
                        repeat5([&] { run_e(entry, pos, pos, sp); }, size_t(rows_out) * 4096u,
                                "P1.5 active -Inf repeat5");
                        compare_table(tab, rows_out, "P1.5 active -Inf FP64 oracle");
                        ++nonfinite_cases;
                        if (si == 0) {
                            expect_planted_control_fails("P1.5 class flip control", [&] {
                                run_e(entry, pos, pos, sp);
                                const size_t idx = (v_mode == 1 || v_mode == 2)
                                                       ? size_t(15) * 4096 + 1
                                                       : size_t(15) * 4096;
                                out[idx] = std::isnan(tab[15 * 32][idx % 128])
                                               ? ref_cpu::to_bf16(1.0f)
                                               : ref_cpu::to_bf16(
                                                     std::numeric_limits<float>::quiet_NaN());
                                compare_table(tab, rows_out, "planted flip");
                            });
                        }
                    }
                }
            }
        }
    }

    // ---- Gate 1: signed zero classes and empty splits ----
    for (uint32_t pos : {0u, 5u, 15u, 16u, 2033u, 2048u}) {
        cur_phase = "+-0/empty pos=" + std::to_string(pos);
        fill_random_bf(q, 0.5f, 13000 + pos);
        fill_random_bf(ring0, 0.5f, 13100 + pos);
        for (size_t i = 0; i < q.n; i += 7) q[i] = BF((i % 2) ? 0x8000 : 0x0000); // +-0 bits
        for (size_t i = 0; i < ring0.n; i += 11) ring0[i] = BF((i % 3) ? 0x0000 : 0x8000);
        q.save();
        ring0.save();
        ring1.save();
        poison_unused_ring_v(ring0, pos);
        DraftAttnOracle oracle(q, ring0, ring1);
        auto tab = oracle.table(1, pos, pos);
        for (uint32_t splits : {1u, 16u, 128u}) { // splits=128 forces many empty partitions
            repeat5([&] { run_plain(pos, splits); }, 16 * 4096, "Gate1 +-0/empty plain");
            compare_table(tab, 16, "Gate1 +-0/empty plain");
        }
        repeat5([&] { run_round(pos, 64); }, 16 * 4096, "Gate1 +-0/empty round");
        compare_table(tab, 16, "Gate1 +-0/empty round");
        ++nonfinite_cases;
    }

    // ---- Gate 1: paired heterogeneous positions incl. (156, 2048), ring NaN/Inf & K NaN ----
    for (auto pp : {std::pair<uint32_t, uint32_t>{156, 2048}, {2048, 156}, {2079, 2080}, {5, 2080}, {2080, 32}}) {
        for (int mode = 0; mode < 4; ++mode) {
            cur_phase = "pair p0=" + std::to_string(pp.first) + " p1=" + std::to_string(pp.second) + " mode=" + std::to_string(mode);
            fill_random_bf(q, 0.5f, 14000 + pp.first + pp.second + mode);
            fill_random_bf(ring0, 0.5f, 14100 + pp.first + mode);
            fill_random_bf(ring1, 0.5f, 14200 + pp.second + mode);
            const uint32_t fm0 = std::max(pp.first, 2047u) - 2047u;
            const uint32_t fm1 = std::max(pp.second, 2047u) - 2047u;
            if (mode == 0 || mode == 1 || mode == 2) {
                const float nv = mode == 0 ? nan_d : (mode == 1 ? std::numeric_limits<float>::infinity()
                                                                  : -std::numeric_limits<float>::infinity());
                const uint32_t pka = (fm1 + 3u);
                for (uint32_t kh = 0; kh < 8; ++kh)
                    for (uint32_t d0 = 0; d0 < 128; ++d0)
                        ring1[(pka % RING) * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(nv);
            } else {
                // K NaN on slot 1 leading key and slot 0 interior key simultaneously.
                const uint32_t ka = fm1, kb = fm0 + 5u;
                for (uint32_t kh = 0; kh < 8; ++kh)
                    for (uint32_t d0 = 0; d0 < 128; d0 += 5) {
                        ring1[(ka % RING) * 2048 + kh * 128 + d0] = BF(0x7fc1);
                        ring0[(kb % RING) * 2048 + kh * 128 + d0] = BF(0x7fc1);
                    }
            }
            ring0.save();
            ring1.save();
            poison_unused_ring_v(ring0, pp.first);
            poison_unused_ring_v(ring1, pp.second);
            DraftAttnOracle oracle(q, ring0, ring1);
            auto tab = oracle.table(2, pp.first, pp.second);
            for (uint32_t splits : {1u, 7u, 16u, 128u}) {
                repeat5([&] { run_pair(pp.first, pp.second, splits); }, 32 * 4096, "Gate1 pair repeat");
                compare_table(tab, 32, "Gate1 pair heterogeneous");
            }
            expect_planted_control_fails("Gate 1 pair planted component corruption", [&] {
                run_pair(pp.first, pp.second, 16);
                poison_out_class_at(31 * 4096 + 7, tab);
                compare_table(tab, 32, "planted pair corruption");
            });
            ++nonfinite_cases;
        }
    }

    // ---- Gate 3: independent FP64 oracle across EdgeShapes + window boundary positions ----
    {
        fill_random_bf(q, 0.5f, 15001);
        fill_random_bf(ring0, 0.5f, 15002);
        fill_random_bf(ring1, 0.6f, 15003);
        auto kfn = [&](size_t sz) {
            const uint32_t p = uint32_t(sz);
            run_plain(p, 16);
            std::vector<float> v(16 * 4096);
            for (size_t i = 0; i < v.size(); ++i) v[i] = ref_cpu::from_bf16(out[i]);
            cur_phase = "Gate3 edges kfn sz=" + std::to_string(sz);
            check_guards();
            return v;
        };
        auto ofn = [&](size_t sz) {
            const uint32_t p = uint32_t(sz);
            DraftAttnOracle oracle(q, ring0, ring1);
            auto tab = oracle.table(1, p, p);
            std::vector<float> v(16 * 4096);
            for (size_t i = 0; i < v.size(); ++i) v[i] = float(tab[i / 128][i % 128]);
            return v;
        };
        gate3_edges(EdgeShapes{1, 64, 15, 2080}, kfn, ofn, MatchAbsRel{});
        expect_planted_control_fails("Gate 3 DPAS planted FP64 oracle mismatch", [&] {
            gate3_edges(EdgeShapes{1, 64, 15, 2080},
                        [&](size_t sz) {
                            auto v = kfn(sz);
                            v[17] += 0.5f;
                            return v;
                        },
                        ofn, MatchAbsRel{});
        });
        for (uint32_t pos : {0u, 15u, 16u, 17u, 2032u, 2033u, 2046u, 2047u, 2048u, 2063u, 2079u, 2080u, 2081u}) {
            DraftAttnOracle oracle(q, ring0, ring1);
            auto tab = oracle.table(1, pos, pos);
            for (uint32_t splits : {1u, 3u, 16u}) {
                repeat5([&] { run_plain(pos, splits); }, 16 * 4096, "Gate3 plain repeat");
                compare_table(tab, 16, "Gate3 plain FP64");
            }
            repeat5([&] { run_round(pos, 16); }, 16 * 4096, "Gate3 round repeat");
            compare_table(tab, 16, "Gate3 round FP64");
        }
        for (auto pp : {std::pair<uint32_t, uint32_t>{0, 2048}, {156, 2048}, {2047, 2046}, {2080, 17}, {2079, 2081}}) {
            DraftAttnOracle oracle(q, ring0, ring1);
            auto tab = oracle.table(2, pp.first, pp.second);
            for (uint32_t splits : {1u, 4u, 16u}) {
                repeat5([&] { run_pair(pp.first, pp.second, splits); }, 32 * 4096, "Gate3 pair repeat");
                compare_table(tab, 32, "Gate3 pair FP64");
            }
        }
    }

    // ---- Gate 4: FP32 accumulation inside splitkv (_round too) and across 2^20 terms in merge ----
    {
        // Uniform Q=0, K=0 scores -> unit weights; V carries exact BF16 cancellation quartets.
        std::fill_n(q.ptr, q.n, BF(0));
        std::fill_n(ring0.ptr, ring0.n, BF(0));
        std::fill_n(ring1.ptr, ring1.n, BF(0));
        const float terms[4] = {32768.0f, 1.0f, -32768.0f, 0.0f};
        for (uint32_t s = 0; s < RING; ++s)
            for (uint32_t kh = 0; kh < 8; ++kh)
                for (uint32_t d0 = 0; d0 < 128; ++d0)
                    ring0[s * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(terms[s % 4]);
        q.save();
        ring0.save();
        ring1.save();

        const uint32_t pos = 2048, splits = 16;
        auto verify_splitkv_parts = [&] {
            // partial record layout: rec = ((out_row*splits + part)*32 + qh)*130
            const uint32_t fm_min = std::max(pos, 2047u) - 2047u, right = pos + 16u;
            const uint32_t total_tiles = (right - fm_min + 15u) / 16u;
            const uint32_t per_split = (total_tiles + splits - 1u) / splits;
            for (uint32_t out_row = 0; out_row < 16; ++out_row) {
                const uint32_t first_l = std::max(pos + out_row, 2047u) - 2047u;
                for (uint32_t part = 0; part < splits; ++part) {
                    const uint32_t tb = fm_min + part * per_split * 16u;
                    const uint32_t te = std::min(right, tb + per_split * 16u);
                    int64_t expected_sum = 0, expected_cnt = 0;
                    for (uint32_t pk = std::max(tb, first_l); pk < te; ++pk) {
                        expected_sum += int64_t(terms[(pk % RING) % 4]);
                        expected_cnt += 1;
                    }
                    for (uint32_t qh = 0; qh < 32; ++qh) {
                        const size_t rec = ((size_t(out_row) * splits + part) * 32 + qh) * 130;
                        ensure(partial[rec + 129] == float(expected_cnt),
                               "splitkv Gate 4 part mass count mismatch");
                        if (expected_cnt > 0)
                            for (uint32_t c = 0; c < 128; ++c)
                                ensure(partial[rec + c] == float(expected_sum),
                                       "splitkv Gate 4 part FP32 acc sum mismatch");
                    }
                }
            }
        };
        run_plain(pos, splits);
        verify_splitkv_parts();
        cur_phase = "Gate4 plain parts";
        check_guards();
        repeat5([&] { run_plain(pos, splits); }, 16 * 4096, "Gate4 plain repeat");

        // _round entry point through same FP32 accumulation check.
        repeat5([&] { run_round(pos, splits); }, 16 * 4096, "Gate4 round repeat");
        verify_splitkv_parts();
        cur_phase = "Gate4 round parts";
        check_guards();

        // _pair entry point through the same FP32 accumulation check on both slots and rings.
        {
            for (uint32_t s = 0; s < RING; ++s)
                for (uint32_t kh = 0; kh < 8; ++kh)
                    for (uint32_t d0 = 0; d0 < 128; ++d0)
                        ring1[s * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(terms[s % 4]);
            ring1.save();
            auto verify_pair_parts = [&](uint32_t pos0, uint32_t pos1, uint32_t psplits) {
                for (uint32_t out_row = 0; out_row < 32; ++out_row) {
                    const uint32_t ps = out_row < 16 ? pos0 : pos1, rl = out_row % 16;
                    const uint32_t fm_min = std::max(ps, 2047u) - 2047u, right = ps + 16u;
                    const uint32_t total_tiles = (right - fm_min + 15u) / 16u;
                    const uint32_t per_split = (total_tiles + psplits - 1u) / psplits;
                    const uint32_t first_l = std::max(ps + rl, 2047u) - 2047u;
                    for (uint32_t part = 0; part < psplits; ++part) {
                        const uint32_t tb = fm_min + part * per_split * 16u;
                        const uint32_t te = std::min(right, tb + per_split * 16u);
                        int64_t expected_sum = 0, expected_cnt = 0;
                        for (uint32_t pk = std::max(tb, first_l); pk < te; ++pk) {
                            expected_sum += int64_t(terms[(pk % RING) % 4]);
                            expected_cnt += 1;
                        }
                        for (uint32_t qh = 0; qh < 32; ++qh) {
                            const size_t rec = ((size_t(out_row) * psplits + part) * 32 + qh) * 130;
                            ensure(partial[rec + 129] == float(expected_cnt),
                                   "pair Gate 4 part mass count mismatch");
                            if (expected_cnt > 0)
                                for (uint32_t c = 0; c < 128; ++c)
                                    ensure(partial[rec + c] == float(expected_sum),
                                           "pair Gate 4 part FP32 acc sum mismatch");
                        }
                    }
                }
            };
            for (auto pp : {std::pair<uint32_t, uint32_t>{2048u, 2048u}, {2048u, 2080u},
                            {2048u, 2032u}}) {
                run_pair(pp.first, pp.second, splits);
                verify_pair_parts(pp.first, pp.second, splits);
                cur_phase = "Gate4 pair parts";
                check_guards();
                repeat5([&] { run_pair(pp.first, pp.second, splits); }, 32 * 4096, "Gate4 pair repeat");
                verify_pair_parts(pp.first, pp.second, splits);
            }
            expect_planted_control_fails("pair Gate 4 dropped unit control", [&] {
                for (uint32_t kh = 0; kh < 8; ++kh)
                    for (uint32_t d0 = 0; d0 < 128; ++d0)
                        ring1[101 * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(0.0f);
                run_pair(pos, 2048, splits); // ring1 slot 101 (terms[1]=1) active for all slot-1 rows
                verify_pair_parts(pos, 2048, splits);
            });
            for (uint32_t s = 0; s < RING; ++s)
                for (uint32_t kh = 0; kh < 8; ++kh)
                    for (uint32_t d0 = 0; d0 < 128; ++d0)
                        ring1[s * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(terms[s % 4]);
            ring1.save();
        }

        // Kernel-level planted control on splitkv accumulation: drop unit V at an active slot.
        expect_planted_control_fails("splitkv Gate 4 dropped unit control", [&] {
            // Physical slot 101 had terms[101%4] = 1 and is active for all rows; set to 0 to drop one unit.
            for (uint32_t kh = 0; kh < 8; ++kh)
                for (uint32_t d0 = 0; d0 < 128; ++d0)
                    ring0[101 * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(0.0f);
            run_plain(pos, splits);
            verify_splitkv_parts();
        });
        // Restore clean ring for subsequent tests.
        for (uint32_t s = 0; s < RING; ++s)
            for (uint32_t kh = 0; kh < 8; ++kh)
                for (uint32_t d0 = 0; d0 < 128; ++d0)
                    ring0[s * 2048 + 1024 + kh * 128 + d0] = ref_cpu::to_bf16(terms[s % 4]);
        ring0.save();

        // 2^20 partial terms accumulated in FP32 inside dflash_attn_dpas_merge (splits = 32768).
        constexpr uint32_t MG = 32768;
        static_assert(uint64_t(32) * MG * 130 <= uint64_t(1) << 30, "merge Gate 4 size sanity");
        Buffer<float> mp(d, size_t(MG) * 32 * 130);
        gate4_accumulation([&](std::span<const float> in) -> double {
            ensure(in.size() == (1u << 20), "merge Gate 4 expects 2^20 input");
            for (uint32_t qh = 0; qh < 32; ++qh) {
                const uint32_t base_g = qh * MG; // MG = 32768 terms per q_head stream
                for (uint32_t p = 0; p < MG; ++p) {
                    float *r = mp.ptr + ((size_t(p) * 32 + qh) * 130);
                    const float v = in[base_g + p];
                    r[128] = 0.0f; // peak m = 0 for all partials
                    r[129] = 1.0f; // mass w = 1 so merge never skips
                    for (uint32_t c = 0; c < 128; ++c) r[c] = v;
                }
            }
            d.run("dflash_attn_dpas_merge", 32, mp.ptr, out.ptr, MG, 16u);
            double ret = 0;
            for (uint32_t idx = 0; idx < 32; ++idx) {
                for (uint32_t c = 0; c < 128; ++c)
                    ensure(ref_cpu::from_bf16(out[idx * 128 + c]) == 0.25f,
                           "merge Gate 4 2^20 partial FP32 sum/merge != 0.25");
                ret += double(ref_cpu::from_bf16(out[idx * 128])) * double(MG);
            }
            return ret;
        });
        // Real-kernel red controls on merge: skip one partial on one q_head or perturb one acc value.
        expect_planted_control_fails("merge Gate 4 skipped partial control", [&] {
            for (uint32_t p = 0; p < MG; ++p)
                for (uint32_t qh = 0; qh < 32; ++qh) {
                    float *r = mp.ptr + ((size_t(p) * 32 + qh) * 130);
                    const float v = terms[p % 4]; // in[qh*MG + p] = in[t] pattern = terms[(qh*MG + p)%4] = terms[p%4] since MG%4==0
                    r[128] = 0.0f;
                    r[129] = 1.0f;
                    for (uint32_t c = 0; c < 128; ++c) r[c] = v;
                }
            // Skip p=0 partial (v = terms[0] = 32768, large mass) on qh=0 only so BF16 mean must shift.
            mp.ptr[(size_t(0) * 32 + 0) * 130 + 129] = 0.0f;
            d.run("dflash_attn_dpas_merge", 32, mp.ptr, out.ptr, MG, 16u);
            for (uint32_t idx = 0; idx < 32; ++idx)
                for (uint32_t c = 0; c < 128; ++c)
                    ensure(ref_cpu::from_bf16(out[idx * 128 + c]) == 0.25f,
                           "merge skipped partial changed output");
        });
        expect_planted_control_fails("merge BF16 accumulator control", [] {
            gate4_accumulation([](std::span<const float> in) {
                float s = 0;
                for (float v : in) s = ref_cpu::from_bf16(ref_cpu::to_bf16(s + v));
                return double(s);
            });
        });
        {
            const auto *pb = reinterpret_cast<const uint8_t *>(mp.ptr);
            for (unsigned j = 0; j < 256; ++j)
                ensure(pb[int(j) - 256] == 0xa5 && pb[mp.n * sizeof(float) + j] == 0xa5,
                       "merge Gate 4 partial guards");
        }
        std::cout << "Draft DPAS extended Gate 1/2/3/4/5 + planted controls PASS ("
                  << nonfinite_cases << " nonfinite/+-0 configs)" << std::endl;
    }
}
#endif

} // namespace
int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv) try {
#ifdef CE_DFLASH_GPU
    auto ctx = take(ZeContext::create(take(ZeLoader::open())));
    Device d(ctx);
    draft_dpas_attn_test(d);
    draft_dpas_extended_gates(d);
#endif
    return 0;
} catch (const Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
