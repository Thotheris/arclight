#include "dflash2_test_common.hpp"

namespace {
#ifdef CE_DFLASH_GPU
// Track 3A-1: certified N1 draft top-16 (32-bit comparator) vs legacy dflash_topk16.
void topk16_cert_test(Device &d) {
    const uint32_t B2r = 32;
    for (uint32_t pitch : {V, 202112u}) {
        Buffer<float> logits(d, B2r * pitch);
        Buffer<Token> p_cert(d, B2r * 198 * 16), p_ref(d, B2r * 198 * 16);
        for (uint32_t r = 0; r < B2r; ++r) {
            for (uint32_t j = 0; j < pitch; ++j) {
                float x = float(int((j * 7919u + j / 17u + r * 131u) % 2003u) - 1001u) / 128.f;
                if (j < 202048u) {
                    uint32_t mode = r % 12;
                    if (mode == 1) x = 3.f;
                    if (mode == 2) x = (j % 97 == 0) ? NAN : x;
                    if (mode == 3) x = (j < 64) ? NAN : -INFINITY;
                    if (mode == 4) x = (j & 1) ? -0.0f : 0.0f;
                    if (mode == 5) x = (j % 3 == 0) ? INFINITY : (j % 3 == 1 ? -INFINITY : x);
                    if (mode == 6) {
                        static const float terms[] = {32768.f, 1.f, -32768.f, 0.f};
                        x = terms[(j + r) % 4];
                    }
                    // Forced exact-3-repair layout: 3 tiles with 5 equal peaks, top-4 rest lower.
                    if (r == 8) {
                        uint32_t t = j / 1024, it = j % 1024;
                        x = (t < 3 && it < 5) ? 10.f : (t < 3 ? -5.f : -6.f);
                    }
                    // Forced single-repair layout: tile 17 holds all top-16.
                    if (r == 9) {
                        uint32_t t = j / 1024, it = j % 1024;
                        x = (t == 17 && it < 16) ? (9.f - float(it) * 0.01f)
                                                 : (it < 4 ? -4.f : -8.f);
                    }
                    // Top values concentrated in last tile (202048 partial tile).
                    if (r == 10 && j >= V - 32) x = 8.f - float(j - (V - 32)) * 0.01f;
                    logits[r * pitch + j] = x;
                } else {
                    logits[r * pitch + j] = -777.f; // pitch padding must never be read
                }
            }
        }
        logits.save();
        for (uint32_t rows : {1u, 2u, 15u, 16u, 28u, 32u}) {
            Buffer<Token> o_cert(d, rows * 16), o_ref(d, rows * 16);
            repeat(
                [&] {
                    d.run("dflash_topk16", rows * 198, logits.ptr, p_ref.ptr, o_ref.ptr, pitch, 0u);
                    d.run("dflash_topk16", rows, logits.ptr, p_ref.ptr, o_ref.ptr, pitch, 1u);
                    logits.verify();
                },
                o_ref);
            repeat(
                [&] {
                    d.run("dflash_topk16_cert_s1", rows * 198, logits.ptr, p_cert.ptr, pitch);
                    d.run("dflash_topk16_cert_merge1", rows, p_cert.ptr, o_cert.ptr);
                    d.run("dflash_topk16_cert_repair", rows * 3, logits.ptr, p_cert.ptr, pitch);
                    d.run("dflash_topk16_cert_merge2", rows, p_cert.ptr, o_cert.ptr);
                    logits.verify();
                },
                o_cert);
            ensure(std::memcmp(o_cert.ptr, o_ref.ptr, size_t(rows) * 16 * sizeof(Token)) == 0,
                   "cert top16 != legacy top16 bit-for-bit");
            for (int i = 0; i < 256; ++i) {
                auto *base = reinterpret_cast<const uint8_t *>(p_cert.ptr);
                ensure(base[i - 256] == 0xa5 && base[size_t(p_cert.n) * sizeof(Token) + i] == 0xa5,
                       "cert partial guard bytes");
            }
        }
        // Inspect exact repair counts and analytic IDs on single-row forced cases.
        Buffer<Token> o_cert(d, 16);
        for (uint32_t which : {8u, 9u}) {
            // Place forced row's data in row 0.
            for (uint32_t j = 0; j < V; ++j)
                logits[j] = logits[which * pitch + j];
            logits.save();
            uint32_t rows = 1;
            d.run("dflash_topk16_cert_s1", rows * 198, logits.ptr, p_cert.ptr, pitch);
            d.run("dflash_topk16_cert_merge1", rows, p_cert.ptr, o_cert.ptr);
            d.run("dflash_topk16_cert_repair", rows * 3, logits.ptr, p_cert.ptr, pitch);
            d.run("dflash_topk16_cert_merge2", rows, p_cert.ptr, o_cert.ptr);
            const uint32_t *meta = reinterpret_cast<const uint32_t *>(p_cert.ptr + size_t(rows) * 198 * 5);
            uint32_t rc = meta[3];
            if (which == 8) {
                ensure(rc == 3 && meta[0] == 0 && meta[1] == 1 && meta[2] == 2,
                       "draft cert must repair exactly 3 tiles {0,1,2}");
                uint32_t exp_ids[16] = {0, 1, 2, 3, 4, 1024, 1025, 1026, 1027, 1028,
                                        2048, 2049, 2050, 2051, 2052, 5};
                for (uint32_t k = 0; k < 16; ++k)
                    if (uint32_t(o_cert[k].token_id) != exp_ids[k])
                        throw Violation("draft analytic top16 id mismatch at rank " + std::to_string(k));
            } else {
                ensure(rc == 1 && meta[0] == 17, "draft single tile 17 sole repair expected");
                for (uint32_t k = 0; k < 16; ++k)
                    if (uint32_t(o_cert[k].token_id) != 17 * 1024 + k)
                        throw Violation("draft single-tile top16 order mismatch");
            }
        }
        {
            Token a[16];
            std::memcpy(a, o_cert.ptr, sizeof(a));
            std::swap(a[0], a[1]);
            expect_planted_control_fails("draft cert rank corruption", [&] {
                for (uint32_t k = 0; k < 16; ++k)
                    if (a[k].token_id != o_cert[k].token_id)
                        throw Violation("planted top16 swap not detected");
            });
        }
    }
    std::cout << "certified draft top16 bit-exact vs dflash_topk16 incl. 3-tile max repair" << std::endl;
}

void stacked_s8_copy_round_rope_gates(Device &d) {
    gate5_hardware(xpu::dflash2);

    // ---- Stacked S8 linears at production stacked widths qkv(6144), commit_kv(10240), gate_up(39936) ----
    {
        constexpr uint32_t k_width = H, groups = k_width / 256; // 6656 -> 26 groups
        struct StackShape {
            const char *name;
            uint32_t n;
            std::vector<std::pair<uint32_t, uint32_t>> slices; // (n_off, n_sub) multiples of 16/32
            std::vector<uint32_t> boundaries;
        };
        std::vector<StackShape> shapes = {
            {"qkv", 6144, {{0, 4096}, {4096, 1024}, {5120, 1024}}, {0, 4080, 4096, 5104, 5120, 6128}},
            {"commit_kv", 10240,
             {{0, 2048}, {2048, 2048}, {4096, 2048}, {6144, 2048}, {8192, 2048}},
             {0, 1008, 1024, 2032, 2048, 5112, 5120, 10232}},
            {"gate_up", 39936, {{0, 19968}, {19968, 19968}}, {0, 19952, 19968, 39904, 39920}},
        };
        // 8 integer patterns of 256 codes each with exact group peak 127 at j==0 -> pack scale == 1.0.
        int pat[8][256];
        for (int v = 0; v < 8; ++v)
            for (int j = 0; j < 256; ++j)
                pat[v][j] = j == 0 ? 127 : int((j * 7 + v * 37) % 255) - 127;

        for (const auto &sh : shapes) {
            const uint32_t n = sh.n;
            std::vector<uint32_t> sample_cols;
            for (uint32_t b : sh.boundaries)
                for (uint32_t off = 0; off < 8; ++off)
                    if (b + off < n)
                        sample_cols.push_back(b + off);
            std::sort(sample_cols.begin(), sample_cols.end());
            sample_cols.erase(std::unique(sample_cols.begin(), sample_cols.end()), sample_cols.end());

            Buffer<BF> wsrc(d, size_t(n) * k_width);
            for (uint32_t col = 0; col < n; ++col)
                for (uint32_t g = 0; g < groups; ++g) {
                    const int *pv = pat[(col + g) & 7];
                    for (uint32_t j = 0; j < 256; ++j)
                        wsrc[size_t(col) * k_width + size_t(g) * 256 + j] = ref_cpu::to_bf16(double(pv[j]));
                }
            Buffer<int8_t> wpacked(d, size_t(n) * groups * 256);
            Buffer<float> wscale(d, size_t(n) * groups);
            d.run("dflash_pack_s8", n * groups, wsrc.ptr, wpacked.ptr, wscale.ptr, groups);
            for (uint32_t i = 0; i < wscale.n; ++i)
                ensure(wscale[i] == 1.0f, "lossless S8 pack expected scale == 1.0");
            wsrc.save();
            wpacked.save();
            wscale.save();

            // Packed code byte for (col, g, k_in) layout verified against real pack_s8 output.
            auto packed_byte_off = [&](uint32_t col, uint32_t g, uint32_t k_in) {
                const size_t tile = size_t(col / 16) * groups + g, i = k_in / 32;
                return (tile * 8 + i) * 512 + size_t(col % 16) * 32 + size_t(k_in % 32);
            };
            auto wcode = [&](uint32_t col, uint32_t k_global) {
                const uint32_t g = k_global / 256, j = k_global % 256;
                return pat[(col + g) & 7][j];
            };
            for (uint32_t t = 0; t < 2000; ++t) {
                const uint32_t col = (t * 97) % n, g = (t * 13) % groups, ki = (t * 29) % 256;
                ensure(int(wpacked[packed_byte_off(col, g, ki)]) == wcode(col, g * 256 + ki),
                       "packed S8 byte layout formula mismatch");
            }

            for (uint32_t rows : {1u, 8u, 9u, 16u, 17u, 24u, 32u}) {
                if (sh.name == std::string_view("gate_up") && rows == 9u) continue;
                const char *kname = rows <= 8 ? "dflash_linear_s8_1"
                                    : rows <= 16 ? "dflash_linear_s8_2" : "dflash_linear_s8_4";
                const uint32_t pad_rows = (rows + 7) / 8 * 8;
                Buffer<int8_t> a(d, size_t(pad_rows) * groups * 256);
                Buffer<float> sa(d, size_t(rows) * groups), out(d, size_t(rows) * n);
                auto act = [](uint32_t row, uint32_t kg) { return int((row * 5 + kg) % 7) - 3; };
                std::fill_n(a.ptr, a.n, int8_t(0));
                for (uint32_t row = 0; row < rows; ++row)
                    for (uint32_t kg = 0; kg < k_width; ++kg) {
                        const size_t bi = ((size_t(row / 8) * groups * 128 + kg / 2) * 8 + (row % 8)) * 2 +
                                          (kg % 2);
                        ensure(bi < a.n, "activation byte index in bounds");
                        a[bi] = int8_t(act(row, kg));
                    }
                for (uint32_t row = 0; row < rows; ++row)
                    for (uint32_t g = 0; g < groups; ++g)
                        sa[size_t(row) * groups + g] = float((row + g) % 3 + 1);
                a.save();
                sa.save();

                auto run_full = [&] {
                    d.run(kname, n / dflash_group_size(kname), a.ptr, wpacked.ptr, sa.ptr, wscale.ptr,
                          out.ptr, rows, groups);
                };
                std::vector<float> base(size_t(rows) * n);
                for (int r = 0; r < 5; ++r) {
                    std::fill_n(out.ptr, out.n, float(r + 1) * -17.0f);
                    run_full();
                    if (r == 0)
                        std::memcpy(base.data(), out.ptr, out.n * sizeof(float));
                    else
                        ensure(std::memcmp(base.data(), out.ptr, out.n * sizeof(float)) == 0,
                               "stacked S8 Gate 2 repeatability");
                    const auto *ob = reinterpret_cast<const uint8_t *>(out.ptr);
                    for (unsigned j = 0; j < 256; ++j)
                        ensure(ob[int(j) - 256] == 0xa5 && ob[out.n * sizeof(float) + j] == 0xa5,
                               "stacked S8 Gate 2 out guards");
                    a.verify();
                    sa.verify();
                    wpacked.verify();
                    wscale.verify();
                    wsrc.verify();
                }

                auto oracle_y = [&](uint32_t row, uint32_t col) {
                    double sum = 0;
                    for (uint32_t g = 0; g < groups; ++g) {
                        int32_t dot = 0;
                        for (uint32_t j = 0; j < 256; ++j) {
                            const uint32_t kg = g * 256 + j;
                            dot += int32_t(act(row, kg)) * int32_t(wcode(col, kg));
                        }
                        const float swv = wscale[((size_t(col / 16) * groups + g) * 16 + (col % 16))];
                        sum += double(dot) * double(sa[row * groups + g]) * double(swv);
                    }
                    return sum;
                };
                for (uint32_t row = 0; row < rows; ++row)
                    for (uint32_t col : sample_cols)
                        match(out[size_t(row) * n + col], oracle_y(row, col), 0.01);

                // Full-column slice equivalence: each constituent sub-slice run on its packed
                // sub-buffer must equal the corresponding columns of the stacked output bitwise.
                for (const auto &[n_off, n_sub] : sh.slices) {
                    ensure(n_off % 16 == 0 && n_sub % 32 == 0, "slice alignment");
                    Buffer<float> sub_out(d, size_t(rows) * n_sub);
                    int8_t *w_sub = wpacked.ptr + size_t(n_off) * groups * 256;
                    float *sw_sub = wscale.ptr + size_t(n_off) * groups;
                    d.run(kname, n_sub / dflash_group_size(kname), a.ptr, w_sub, sa.ptr, sw_sub,
                          sub_out.ptr, rows, groups);
                    for (uint32_t row = 0; row < rows; ++row)
                        ensure(std::memcmp(sub_out.ptr + size_t(row) * n_sub,
                                           out.ptr + size_t(row) * n + n_off,
                                           size_t(n_sub) * sizeof(float)) == 0,
                               "stacked S8 slice columns differ from stacked output");
                }
            }

            // Gate 1 non-finite class parity on non-finite activation and weight scales (_1, _2, _4).
            {
                struct G1Case { const char *kname; uint32_t rows; };
                const G1Case g1_cases[] = {{"dflash_linear_s8_1", 8u}, {"dflash_linear_s8_1", 5u},
                                           {"dflash_linear_s8_2", 9u}, {"dflash_linear_s8_4", 32u},
                                           {"dflash_linear_s8_4", 23u}};
                for (const auto &gc : g1_cases) {
                    const uint32_t rows = gc.rows, n_small = sh.n;
                    const char *kname = gc.kname;
                    const uint32_t pad_rows = (rows + 7u) / 8u * 8u;
                    Buffer<int8_t> a(d, size_t(pad_rows) * groups * 256);
                    Buffer<float> sa(d, size_t(rows) * groups), out(d, size_t(rows) * n_small);
                    auto act = [](uint32_t row, uint32_t kg) { return int((row * 5 + kg) % 7) - 3; };
                    std::fill_n(a.ptr, a.n, int8_t(0));
                    for (uint32_t row = 0; row < rows; ++row)
                        for (uint32_t kg = 0; kg < k_width; ++kg)
                            a[((size_t(row / 8) * groups * 128 + kg / 2) * 8 + (row % 8)) * 2 + (kg % 2)] =
                                int8_t(act(row, kg));
                    const std::vector<float> clean_sw(wscale.ptr, wscale.ptr + wscale.n);
                    a.save();
                    for (int kind = 0; kind < 3; ++kind) {
                        std::memcpy(wscale.ptr, clean_sw.data(), clean_sw.size() * sizeof(float));
                        for (uint32_t i = 0; i < sa.n; ++i) sa[i] = 1.0f;
                        wscale[0] = kind == 0 ? std::numeric_limits<float>::quiet_NaN()
                                     : kind == 1 ? std::numeric_limits<float>::infinity()
                                                 : -std::numeric_limits<float>::infinity();
                        sa[2 * groups + 3] = kind == 2 ? -std::numeric_limits<float>::infinity()
                                                       : std::numeric_limits<float>::infinity();
                        d.run(kname, n_small / dflash_group_size(kname), a.ptr, wpacked.ptr, sa.ptr,
                              wscale.ptr, out.ptr, rows, groups);
                        auto sim_col = [&](uint32_t row, uint32_t col) -> double {
                            double acc = 0.0;
                            for (uint32_t g = 0; g < groups; ++g) {
                                int32_t dot = 0;
                                for (uint32_t j = 0; j < 256; ++j)
                                    dot += int32_t(act(row, g * 256 + j)) * int32_t(wcode(col, g * 256 + j));
                                const double ws = double(wscale[((size_t(col / 16) * groups + g) * 16 + (col % 16))]);
                                const double asc = double(sa[size_t(std::min(row, rows - 1)) * groups + g]);
                                acc += double(dot) * (ws * asc);
                            }
                            return acc;
                        };
                        auto verify_s8_classes = [&](const std::vector<float> &vals) {
                            for (uint32_t row = 0; row < rows; ++row)
                                for (uint32_t col = 0; col < 8; ++col)
                                    ensure(same_class(double(vals[size_t(row) * n_small + col]), sim_col(row, col)),
                                           "stacked S8 Gate 1 class mismatch");
                        };
                        verify_s8_classes(std::vector<float>(out.ptr, out.ptr + out.n));
                        const auto *ob = reinterpret_cast<const uint8_t *>(out.ptr);
                        for (unsigned j = 0; j < 256; ++j)
                            ensure(ob[int(j) - 256] == 0xa5 && ob[out.n * sizeof(float) + j] == 0xa5,
                                   "stacked S8 Gate 1 out guards");
                        a.verify();
                        // Planted controls: corrupt output to a different non-finite class and must fail red.
                        expect_planted_control_fails("stacked S8 Gate 1 planted class flip 0", [&] {
                            auto bad = std::vector<float>(out.ptr, out.ptr + out.n);
                            const float exp0 = sim_col(0, 0);
                            bad[0] = std::isfinite(exp0) ? std::numeric_limits<float>::quiet_NaN() : 0.25f;
                            verify_s8_classes(bad);
                        });
                        expect_planted_control_fails("stacked S8 Gate 1 planted class flip 2", [&] {
                            auto bad = std::vector<float>(out.ptr, out.ptr + out.n);
                            const size_t idx = size_t(2) * n_small + 0; // row 2 (sa Inf planted) col 0
                            const float ex = sim_col(2, 0);
                            bad[idx] = std::isfinite(ex) ? std::numeric_limits<float>::infinity() : 0.5f;
                            verify_s8_classes(bad);
                        });
                    }
                    std::memcpy(wscale.ptr, clean_sw.data(), clean_sw.size() * sizeof(float));
                }
            }
        }

        // Gate 4: 2^20 FP32 group contributions accumulated inside _1, _2 and _4 (acc FP32 loop).
        {
            constexpr uint32_t GG = 32768, NN = 32; // NN*GG = 2^20 scales = all input terms
            Buffer<int8_t> w(d, size_t(NN) * GG * 256), a(d, size_t(32) * GG * 256);
            Buffer<float> sw(d, size_t(NN) * GG), sa(d, size_t(32) * GG), out(d, 32 * NN);
            std::memset(w.ptr, 0, w.n);
            std::memset(a.ptr, 1, a.n); // all activation code bytes = 1 -> all codes 1
            std::fill_n(sa.ptr, sa.n, 1.0f);
            auto w_off = [](uint32_t col, uint32_t g, uint32_t ki) {
                const size_t tile = size_t(col / 16) * GG + g, i = ki / 32;
                return (tile * 8 + i) * 512 + size_t(col % 16) * 32 + size_t(ki % 32);
            };
            struct G4Case { const char *kname; uint32_t rows; };
            const G4Case g4_cases[] = {{"dflash_linear_s8_1", 8u}, {"dflash_linear_s8_2", 16u},
                                       {"dflash_linear_s8_4", 32u}};
            for (const auto &gc : g4_cases) {
                const char *kname = gc.kname;
                const uint32_t rows = gc.rows;
                auto run_g4 = [&](std::span<const float> in) {
                    for (uint32_t col = 0; col < NN; ++col)
                        for (uint32_t g = 0; g < GG; ++g) {
                            w[w_off(col, g, 0)] = int8_t(1); // one weight byte 1 per group -> group dot = 1
                            const uint32_t sw_idx = ((col / 16 * GG + g) * 16 + (col % 16));
                            sw[sw_idx] = in[col * GG + g];
                        }
                    d.run(kname, NN / dflash_group_size(kname), a.ptr, w.ptr, sa.ptr, sw.ptr, out.ptr,
                          rows, GG);
                };
                auto verify_8192 = [&] {
                    for (uint32_t row = 0; row < rows; ++row)
                        for (uint32_t col = 0; col < NN; ++col)
                            ensure(out[row * NN + col] == 8192.0f, "stacked S8 Gate 4 column sum != 8192");
                };
                gate4_accumulation([&](std::span<const float> in) -> double {
                    run_g4(in);
                    verify_8192();
                    double ret = 0;
                    for (uint32_t col = 0; col < NN; ++col) ret += double(out[col]);
                    const auto *wb = reinterpret_cast<const uint8_t *>(w.ptr);
                    const auto *ob = reinterpret_cast<const uint8_t *>(out.ptr);
                    for (unsigned j = 0; j < 256; ++j)
                        ensure(wb[int(j) - 256] == 0xa5 && wb[w.n * sizeof(int8_t) + j] == 0xa5 &&
                                   ob[int(j) - 256] == 0xa5 && ob[out.n * sizeof(float) + j] == 0xa5,
                               "stacked S8 Gate 4 guards");
                    return ret;
                });
                expect_planted_control_fails("stacked S8 Gate 4 dropped group dot control", [&] {
                    auto in = cancellation_inputs();
                    run_g4(in);
                    w[w_off(0, 2, 0)] = int8_t(0); // dot at g=2 becomes 0 for col 0 only
                    d.run(kname, NN / dflash_group_size(kname), a.ptr, w.ptr, sa.ptr, sw.ptr, out.ptr,
                          rows, GG);
                    verify_8192();
                });
                w[w_off(0, 2, 0)] = int8_t(1); // restore planted weight byte for next width
            }
            expect_planted_control_fails("stacked S8 BF16 accumulator control", [] {
                gate4_accumulation([](std::span<const float> in) {
                    float s = 0;
                    for (float v : in) s = ref_cpu::from_bf16(ref_cpu::to_bf16(s + v));
                    return double(s);
                });
            });
        }
        std::cout << "Stacked S8 qkv/commit_kv/gate_up 5 gates + planted controls PASS" << std::endl;
    }

    // ---- dflash_copy_bf16: bitwise copy, non-aliasing, in-list ordering, gates & controls ----
    {
        // Gate 4 N/A: dflash_copy_bf16 is a pure non-accumulating bitwise copy (no arithmetic).
        const uint32_t counts[] = {16u, 32u, 208u, H, H + 32u, 3 * H};
        for (uint32_t count : counts) {
            Buffer<BF> src(d, count), dst(d, count), mid(d, count), dst2(d, count);
            for (uint32_t i = 0; i < count; ++i) {
                const uint16_t specials[] = {0x7fc1, 0x7fff, 0xffc1, 0x8000, 0x0000, 0x7f80, 0xff80, 0x3c00};
                src[i] = (i % 3 == 0) ? specials[(i / 3) % 8] : BF(uint16_t((i * 7919u) ^ 0x5a5au));
            }
            src.save();
            auto guard_ok = [](const Buffer<BF> &b) {
                const auto *p = reinterpret_cast<const uint8_t *>(b.ptr);
                for (unsigned j = 0; j < 256; ++j)
                    if (p[int(j) - 256] != 0xa5 || p[b.n * sizeof(BF) + j] != 0xa5) return false;
                return true;
            };
            std::vector<BF> base(count);
            for (int r = 0; r < 5; ++r) {
                std::memset(dst.ptr, 0x11 + r, count * sizeof(BF));
                ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, "dflash_copy_bf16"};
                ze_kernel_handle_t k{};
                Device::check(d.api.zeKernelCreate(d.mod, &kd, &k));
                Device::check(d.api.zeKernelSetGroupSize(k, 16, 1, 1));
                auto append_copy = [&](const BF *x, BF *y) {
                    Device::check(d.api.zeKernelSetArgumentValue(k, 0, sizeof(x), &x));
                    Device::check(d.api.zeKernelSetArgumentValue(k, 1, sizeof(y), &y));
                    ze_group_count_t grid{count / 16u, 1, 1};
                    Device::check(d.api.zeCommandListAppendLaunchKernel(d.cmd.get(), k, &grid, nullptr, 0, nullptr));
                };
                // Chain src -> mid -> dst2 -> dst in ONE command list without intermediate flush.
                append_copy(src.ptr, mid.ptr);
                append_copy(mid.ptr, dst2.ptr);
                append_copy(dst2.ptr, dst.ptr);
                d.cmd.flush();
                d.api.zeKernelDestroy(k);
                ensure(std::memcmp(dst.ptr, src.ptr, count * sizeof(BF)) == 0,
                       "dflash_copy_bf16 chained bitwise copy mismatch");
                if (r == 0)
                    std::memcpy(base.data(), dst.ptr, count * sizeof(BF));
                else
                    ensure(std::memcmp(base.data(), dst.ptr, count * sizeof(BF)) == 0,
                           "dflash_copy_bf16 repeatability");
                ensure(guard_ok(src) && guard_ok(dst) && guard_ok(mid) && guard_ok(dst2),
                       "dflash_copy_bf16 non-aliasing guard bytes");
                src.verify();
            }
            std::memset(dst.ptr, 0x77, count * sizeof(BF));
            d.run("dflash_copy_bf16", count / 16u, src.ptr, dst.ptr);
            ensure(std::memcmp(dst.ptr, src.ptr, count * sizeof(BF)) == 0, "dflash_copy_bf16 direct copy");
            ensure(guard_ok(dst) && guard_ok(src), "dflash_copy_bf16 direct guards");
            expect_planted_control_fails("copy_bf16 bitwise planted corruption", [&] {
                auto bad = std::vector<BF>(dst.ptr, dst.ptr + count);
                bad[count / 2] ^= 0x0001; // 1-ULP flip
                ensure(std::memcmp(bad.data(), src.ptr, count * sizeof(BF)) == 0, "corrupt copy escaped");
            });
        }
        std::cout << "dflash_copy_bf16 bitwise/order/non-aliasing gates + controls PASS" << std::endl;
    }

    // ---- dflash_rope_commit_all5_round: keep/pos from device round state, 5-layer commit ----
    {
        constexpr uint32_t RING = 2080;
        Buffer<float> src(d, 16 * 10240);
        Buffer<BF> kn(d, 5 * 128);
        std::vector<Buffer<BF>> rings, ref_rings;
        rings.reserve(5);
        ref_rings.reserve(5);
        for (int i = 0; i < 5; ++i) {
            rings.emplace_back(d, RING * 2048);
            ref_rings.emplace_back(d, RING * 2048);
        }
        Buffer<DeviceRoundState> rs(d, 1);
        Buffer<DeviceRoundResult> rr(d, 1);
        for (uint32_t i = 0; i < kn.n; ++i) kn[i] = ref_cpu::to_bf16(0.75f + float(i % 128) * 0.004f);

        auto sentinel_bf = [](uint32_t sl, uint32_t e) -> BF {
            return ref_cpu::to_bf16(100.0 + double(sl % 13) + double(e % 7) * 0.01);
        };
        auto fill_src = [&](bool nonfinite) {
            std::mt19937 rng(55123);
            std::normal_distribution<float> nd(0.0f, 1.5f);
            for (size_t i = 0; i < src.n; ++i) src[i] = nd(rng);
            if (nonfinite) {
                src[1024 + 3] = std::numeric_limits<float>::quiet_NaN();
                src[1024 + 40] = std::numeric_limits<float>::infinity();
                src[1024 + 80] = -std::numeric_limits<float>::infinity();
                src[2048 + 2 * 128 + 17] = std::numeric_limits<float>::quiet_NaN();
            }
        };
        auto check_ring_guards = [&] {
            for (const auto &r : rings) {
                const auto *p = reinterpret_cast<const uint8_t *>(r.ptr);
                for (unsigned j = 0; j < 256; ++j)
                    ensure(p[int(j) - 256] == 0xa5 && p[r.n * sizeof(BF) + j] == 0xa5, "ring guards");
            }
        };
        auto fill_sentinel_rings = [&] {
            for (uint32_t l = 0; l < 5; ++l)
                for (uint32_t sl = 0; sl < RING; ++sl)
                    for (uint32_t e = 0; e < 2048; ++e)
                        rings[l][sl * 2048 + e] = sentinel_bf(sl, e);
        };
        auto expected_row = [&](uint32_t pos, uint32_t r, uint32_t layer, uint32_t h, uint32_t slot,
                                std::array<std::vector<BF>, 5> &host_out, uint32_t keep) {
            if (r >= keep) return;
            const float *srow = src.ptr + size_t(r) * 10240 + layer * 2048 + h * 128;
            const BF *wrow = kn.ptr + layer * 128;
            double sum = 0;
            bool kn_nonfinite = false;
            for (uint32_t j = 0; j < 128; ++j) {
                const double x = double(srow[j]);
                sum += x * x;
                if (!std::isfinite(x)) kn_nonfinite = true;
            }
            const double inv = 1.0 / std::sqrt(sum / 128.0 + 1e-5);
            for (uint32_t j = 0; j < 64; ++j) {
                const double a = double(srow[j]) * inv * double(ref_cpu::from_bf16(wrow[j]));
                const double b = double(srow[j + 64]) * inv * double(ref_cpu::from_bf16(wrow[j + 64]));
                const double angle = double(pos + r) * std::pow(500000.0, -double(j) / 64.0);
                const double cs = std::cos(angle), sn = std::sin(angle);
                host_out[layer][size_t(slot) * 2048 + h * 128 + j] =
                    ref_cpu::to_bf16(kn_nonfinite ? std::numeric_limits<double>::quiet_NaN()
                                                  : a * cs - b * sn);
                host_out[layer][size_t(slot) * 2048 + h * 128 + j + 64] =
                    ref_cpu::to_bf16(kn_nonfinite ? std::numeric_limits<double>::quiet_NaN()
                                                  : a * sn + b * cs);
            }
            for (uint32_t j = 0; j < 128; ++j)
                host_out[layer][size_t(slot) * 2048 + 1024 + h * 128 + j] =
                    ref_cpu::to_bf16(double(srow[1024 + j]));
        };

        auto verify_model = [&](uint32_t pos, uint32_t keep, bool nonfinite) {
            std::array<std::vector<BF>, 5> model;
            for (uint32_t l = 0; l < 5; ++l) {
                model[l].assign(rings[l].n, BF(0));
                for (uint32_t sl = 0; sl < RING; ++sl)
                    for (uint32_t e = 0; e < 2048; ++e)
                        model[l][sl * 2048 + e] = sentinel_bf(sl, e);
            }
            for (uint32_t r = 0; r < 16; ++r)
                for (uint32_t l = 0; l < 5; ++l)
                    for (uint32_t h = 0; h < 8; ++h)
                        expected_row(pos, r, l, h, (pos + r) % RING, model, keep);

            size_t nan_v_seen = 0, nan_k_seen = 0;
            for (uint32_t l = 0; l < 5; ++l)
                for (size_t e = 0; e < rings[l].n; ++e) {
                    const BF got_bf = rings[l][e], exp_bf = model[l][e];
                    const float got = ref_cpu::from_bf16(got_bf), exp = ref_cpu::from_bf16(exp_bf);
                    ensure(same_class(got, exp), "rope_commit_all5_round class mismatch");
                    const uint32_t within = uint32_t(e % 2048), sl = uint32_t(e / 2048);
                    bool written = false;
                    for (uint32_t r = 0; r < keep; ++r)
                        if (((pos + r) % RING) == sl) written = true;
                    if (std::isnan(exp) && std::isnan(got)) {
                        if (within >= 1024) ++nan_v_seen; else ++nan_k_seen;
                    } else if (std::isfinite(exp)) {
                        if (!written || (within >= 1024 && !nonfinite))
                            ensure(got_bf == exp_bf, "rope_commit_all5_round V/sentinel not exact bitwise");
                        else
                            ensure(std::fabs(double(got) - double(exp)) <= 0.02 + 0.02 * std::fabs(exp),
                                   "rope_commit_all5_round finite oracle mismatch");
                    }
                }
            if (nonfinite)
                ensure(nan_v_seen > 0 && nan_k_seen > 0, "nonfinite K/V NaN coverage non-vacuous");
        };

        for (uint32_t pos : {0u, 2079u, 2080u, 4095u, 65536u}) {
            for (uint32_t keep : {1u, 4u, 7u, 16u}) {
                rs[0] = DeviceRoundState{};
                rs[0].pos = pos;
                rs.save();
                rr[0] = DeviceRoundResult{};
                rr[0].keep = keep;
                rr.save();
                std::vector<BF> gold[5];
                for (int run = 0; run < 5; ++run) {
                    fill_sentinel_rings();
                    fill_src(false);
                    src.save();
                    kn.save();
                    d.run("dflash_rope_commit_all5_round", 16 * 40, src.ptr, kn.ptr, kn.ptr + 128,
                          kn.ptr + 256, kn.ptr + 384, kn.ptr + 512, rings[0].ptr, rings[1].ptr,
                          rings[2].ptr, rings[3].ptr, rings[4].ptr, rs.ptr, rr.ptr);
                    for (uint32_t l = 0; l < 5; ++l) {
                        if (run == 0)
                            gold[l].assign(rings[l].ptr, rings[l].ptr + rings[l].n);
                        else
                            ensure(std::memcmp(gold[l].data(), rings[l].ptr, gold[l].size() * sizeof(BF)) == 0,
                                   "rope_commit_all5_round 5-run repeatability");
                    }
                    check_ring_guards();
                    src.verify();
                    kn.verify();
                }
                verify_model(pos, keep, false);
                // Gate 3 edge oracle on this keep/pos + planted stray-write control on untouched slot.
                expect_planted_control_fails("rope round stray-write red control", [&] {
                    bool in_active[RING] = {};
                    for (uint32_t r = 0; r < keep; ++r) in_active[(pos + r) % RING] = true;
                    uint32_t safe_slot = 0;
                    for (uint32_t sl = 0; sl < RING; ++sl)
                        if (!in_active[sl]) {
                            safe_slot = sl;
                            break;
                        }
                    rings[0][size_t(safe_slot) * 2048 + 3] ^= 0x0001;
                    verify_model(pos, keep, false);
                });
            }
        }

        // Non-finite class parity on _round + bitwise parity vs plain dflash_rope_commit_all5 at keep=16.
        for (uint32_t pos : {2079u, 2080u, 4095u}) {
            rs[0] = DeviceRoundState{};
            rs[0].pos = pos;
            rs.save();
            rr[0] = DeviceRoundResult{};
            rr[0].keep = 16;
            rr.save();
            fill_src(true);
            src.save();
            fill_sentinel_rings();
            for (uint32_t l = 0; l < 5; ++l)
                std::memcpy(ref_rings[l].ptr, rings[l].ptr, rings[l].n * sizeof(BF));
            d.run("dflash_rope_commit_all5_round", 16 * 40, src.ptr, kn.ptr, kn.ptr + 128,
                  kn.ptr + 256, kn.ptr + 384, kn.ptr + 512, rings[0].ptr, rings[1].ptr, rings[2].ptr,
                  rings[3].ptr, rings[4].ptr, rs.ptr, rr.ptr);
            d.run("dflash_rope_commit_all5", 16 * 40, src.ptr, kn.ptr, kn.ptr + 128, kn.ptr + 256,
                  kn.ptr + 384, kn.ptr + 512, ref_rings[0].ptr, ref_rings[1].ptr, ref_rings[2].ptr,
                  ref_rings[3].ptr, ref_rings[4].ptr, pos);
            for (uint32_t l = 0; l < 5; ++l)
                ensure(std::memcmp(rings[l].ptr, ref_rings[l].ptr, rings[l].n * sizeof(BF)) == 0,
                       "rope_commit_all5_round != all5 bitwise at keep=16");

            // Also non-finite vs independent scalar class model on all elements.
            verify_model(pos, 16, true);
            for (uint32_t r = 0; r < 16; ++r)
                for (uint32_t l = 0; l < 5; ++l) {
                    const uint32_t slot = (pos + r) % RING;
                    for (uint32_t h = 0; h < 8; ++h) {
                        const float *srow = src.ptr + size_t(r) * 10240 + l * 2048 + h * 128;
                        bool kn_bad = false;
                        for (uint32_t j = 0; j < 128; ++j)
                            if (!std::isfinite(srow[j])) kn_bad = true;
                        for (uint32_t j = 0; j < 128; ++j) {
                            const float kg = ref_cpu::from_bf16(rings[l][slot * 2048 + h * 128 + j]);
                            ensure(same_class(kg, kn_bad ? std::numeric_limits<double>::quiet_NaN() : 1.0),
                                   "rope round K non-finite class mismatch");
                        }
                    }
                }
            src.verify();
        }
        std::cout << "dflash_rope_commit_all5_round gates + non-finite + planted controls PASS" << std::endl;
    }
}

// Track 4A: 5-gate contract for depth-1 conditioned tile-candidate rescue.
struct D1JobHost {
    uint32_t logit_row[4], hp_row[4], top_row[4];
    int32_t anchor[4];
};
static_assert(sizeof(D1JobHost) == 64);

void d1_run(Device &d, const float *logits, const float *hp, const BF *pred, const BF *succ,
            D1JobHost job, uint32_t pitch, TopToken *part, TopToken *out, uint32_t slots_n) {
    d.run("dflash_d1_cond_s1", slots_n * 198, logits, hp, pred, succ, job, pitch, part);
    d.run("dflash_d1_cond_merge", slots_n, part, out, job);
}

struct D1Oracle {
    std::vector<std::array<TopToken, 16>> global_top;
    // [slot*198+tile][rank] = {cond Candidate, raw Candidate}
    std::vector<std::array<std::array<TopToken, 2>, 16>> tile_runs;
};

D1Oracle d1_oracle(std::span<const float> logits, std::span<const float> hp,
                   std::span<const BF> pred, std::span<const BF> succ, const D1JobHost &job,
                   uint32_t pitch, uint32_t slots_n) {
    D1Oracle res;
    res.global_top.resize(slots_n);
    res.tile_runs.resize(size_t(slots_n) * 198);
    auto ukey = [](float x) -> uint32_t {
        if (x == 0.0f) return 0x80000000u;
        uint32_t u = std::bit_cast<uint32_t>(x);
        return std::isnan(x) ? 1u : ((u >> 31) ? ~u : (u ^ 0x80000000u));
    };
    struct Item { float cond, raw; int id; };
    for (uint32_t s = 0; s < slots_n; ++s) {
        std::vector<Item> merged;
        merged.reserve(198 * 16);
        const int anchor = job.anchor[s];
        for (uint32_t tile = 0; tile < 198; ++tile) {
            std::vector<std::pair<float, int>> cand;
            cand.reserve(1024);
            const uint32_t lo = tile * 1024u;
            for (uint32_t id = lo; id < std::min(lo + 1024u, uint32_t(V)); ++id)
                cand.push_back({logits[size_t(job.logit_row[s]) * pitch + id], int(id)});
            std::sort(cand.begin(), cand.end(), [&](const auto &a, const auto &b) {
                uint32_t ka = ukey(a.first), kb = ukey(b.first);
                return ka != kb ? ka > kb : a.second < b.second;
            });
            std::array<std::array<TopToken, 2>, 16> run{};
            std::vector<Item> items(16);
            for (size_t k = 0; k < 16; ++k) {
                const int id = cand[k].second;
                const float raw = cand[k].first;
                double sum = 0.0;
                for (uint32_t j = 0; j < 256; ++j) {
                    const float w = ref_cpu::from_bf16(pred[size_t(anchor) * 256 + j]) *
                                    hp[size_t(job.hp_row[s]) * 256 + j];
                    sum += double(w) * double(ref_cpu::from_bf16(succ[size_t(id) * 256 + j]));
                }
                items[k] = {float(double(raw) + sum), raw, id};
            }
            std::sort(items.begin(), items.end(), [&](const Item &a, const Item &b) {
                uint32_t ka = ukey(a.cond), kb = ukey(b.cond);
                return ka != kb ? ka > kb : a.id < b.id;
            });
            for (size_t k = 0; k < 16; ++k) {
                run[k][0] = {items[k].cond, items[k].id};
                run[k][1] = {items[k].raw, items[k].id};
                merged.push_back(items[k]);
            }
            res.tile_runs[size_t(s) * 198 + tile] = run;
        }
        std::sort(merged.begin(), merged.end(), [&](const Item &a, const Item &b) {
            uint32_t ka = ukey(a.cond), kb = ukey(b.cond);
            return ka != kb ? ka > kb : a.id < b.id;
        });
        for (size_t k = 0; k < 16; ++k)
            res.global_top[s][k] = {merged[k].raw, merged[k].id};
    }
    return res;
}

void d1_rescue_test(Device &d) {
    // Gate 5 (module .ze_info 0 spill, SLM <= 128 KiB, GRF audit) + planted controls.
    gate5_hardware(xpu::dflash2);
    for (int defect = 0; defect < 3; ++defect)
        expect_planted_control_fails("d1 hardware", [&] {
            auto b = xpu::dflash2;
            if (!defect) b.spill_bytes = 1;
            else if (defect == 1) b.slm_bytes = 131073;
            else b.grf_mode = 64;
            gate5_hardware(b);
        });

    // Codebooks with exact-integer BF16 entries: with quarter-step hp and raw
    // logits, all dot partials are exact quarters -> FP32 == FP64 bit-for-bit.
    Buffer<BF> pred(d, size_t(V) * 256), succ(d, size_t(V) * 256);
    {
        uint32_t st = 0x1234567u;
        for (size_t i = 0; i < pred.n; ++i) {
            st = st * 1664525u + 1013904223u;
            pred[i] = ref_cpu::to_bf16(float(int((st >> 24) % 5) - 2));
        }
        for (size_t i = 0; i < succ.n; ++i) {
            st = st * 1664525u + 1013904223u;
            succ[i] = ref_cpu::to_bf16(float(int((st >> 16) % 5) - 2));
        }
        pred.save();
        succ.save();
    }

    // Gate 3 (edge shapes S=1..4, pitch V / 202112 padding poison, offset rows,
    // ties, +/-0, last partial tile, hp=0 identity) vs FP64 oracle.
    for (uint32_t pitch : {V, 202112u}) {
        Buffer<float> logits(d, size_t(8) * pitch), hp(d, 8 * 256);
        Buffer<TopToken> part(d, 4 * 198 * 32), out(d, 4 * 16);
        for (uint32_t mode = 0; mode < 5; ++mode) {
            uint32_t st = 77u + mode;
            for (uint32_t r = 0; r < 8; ++r) {
                for (uint32_t j = 0; j < pitch; ++j) {
                    float x = INFINITY; // padding must never be read
                    if (j < V) {
                        uint32_t t = j / 1024u, it = j % 1024u;
                        st = st * 1664525u + 1013904223u;
                        x = float(int(st % 129u) - 64) * 0.25f;
                        if (mode == 1) x = 3.f;
                        if (mode == 2 && t >= 196u) x = it < 40u ? float(50 + it) : -9.f;
                        if (mode == 4 && (j % 7u) == 0u) x = -0.0f;
                        if (mode == 4 && (j % 7u) == 3u) x = 0.0f;
                    }
                    logits[r * pitch + j] = x;
                }
                for (uint32_t j = 0; j < 256; ++j)
                    hp[r * 256 + j] = mode == 3 ? 0.f : (float(int((j * 7u + r * 13u) % 9u) - 4) * 0.25f);
            }
            logits.save();
            hp.save();
            for (uint32_t S : {1u, 2u, 3u, 4u}) {
                D1JobHost job{};
                for (uint32_t s = 0; s < S; ++s) {
                    job.logit_row[s] = s * 2u % 8u;
                    job.hp_row[s] = (s + 3u) % 8u;
                    job.top_row[s] = S - 1u - s;
                    job.anchor[s] = int32_t(100 + s * 977u);
                }
                // Non-target output rows guard + 5-run bit-identical repeatability
                // with poisoned partial scratch and input integrity checks.
                for (int r = 0; r < 5; ++r) {
                    part.poison(0);
                    std::fill_n(out.ptr, out.n, TopToken{12345.f, -999});
                    d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr,
                           out.ptr, S);
                    logits.verify();
                    hp.verify();
                    pred.verify();
                    succ.verify();
                    if (r == 0) { part.save(); out.save(); }
                    else { part.verify(); out.verify(); }
                    for (uint32_t row = 0; row < 4; ++row) {
                        bool targeted = false;
                        for (uint32_t s = 0; s < S; ++s)
                            if (job.top_row[s] == row) targeted = true;
                        if (!targeted)
                            for (uint32_t k = 0; k < 16; ++k)
                                ensure(out.ptr[row * 16 + k].value == 12345.f &&
                                           out.ptr[row * 16 + k].token_id == -999,
                                       "d1 merge wrote non-target top row");
                    }
                }
                auto oracle = d1_oracle({logits.ptr, size_t(8) * pitch}, {hp.ptr, hp.n},
                                       {pred.ptr, pred.n}, {succ.ptr, succ.n}, job, pitch, S);
                for (uint32_t s = 0; s < S; ++s) {
                    const TopToken *got_top = out.ptr + size_t(job.top_row[s]) * 16;
                    ensure(std::memcmp(got_top, oracle.global_top[s].data(), 16 * sizeof(TopToken)) == 0,
                           "d1 top-16 != FP64 conditioned oracle");
                    for (uint32_t tile = 0; tile < 198; ++tile) {
                        const TopToken *got_part = part.ptr + (size_t(s) * 198 + tile) * 32;
                        for (uint32_t k = 0; k < 16; ++k) {
                            ensure(std::memcmp(got_part + k,
                                               &oracle.tile_runs[size_t(s) * 198 + tile][k][0],
                                               sizeof(TopToken)) == 0,
                                   "d1 partial cond entry != oracle");
                            ensure(std::memcmp(got_part + 16 + k,
                                               &oracle.tile_runs[size_t(s) * 198 + tile][k][1],
                                               sizeof(TopToken)) == 0,
                                   "d1 partial raw entry != oracle");
                        }
                    }
                }
            }
        }
    }

    // Planted controls on exact oracle comparator (fixed well-conditioned fixture).
    {
        const uint32_t pitch = V;
        Buffer<float> logits(d, pitch), hp(d, 256);
        Buffer<TopToken> part(d, 198 * 32), out(d, 16);
        for (uint32_t j = 0; j < V; ++j)
            logits[j] = float(int((j * 131u + j / 1024u) % 251u) - 125) * 0.25f;
        for (uint32_t j = 0; j < 256; ++j) hp[j] = float(int(j % 13u) - 6) * 0.5f;
        logits.save();
        hp.save();
        D1JobHost job{};
        job.anchor[0] = 4242;
        d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr, out.ptr, 1);
        auto oracle = d1_oracle({logits.ptr, pitch}, {hp.ptr, hp.n}, {pred.ptr, pred.n},
                                {succ.ptr, succ.n}, job, pitch, 1);
        ensure(std::memcmp(out.ptr, oracle.global_top[0].data(), 16 * sizeof(TopToken)) == 0,
               "control fixture baseline oracle");
        expect_planted_control_fails("d1 rank swap", [&] {
            auto corrupt = oracle.global_top[0];
            std::swap(corrupt[0], corrupt[1]);
            ensure(std::memcmp(corrupt.data(), oracle.global_top[0].data(), 16 * sizeof(TopToken)) == 0,
                   "planted rank swap");
        });
        // Defective oracle scores with wrong predecessor (anchor + 1).
        job.anchor[0] = 4243;
        auto wrong_pred = d1_oracle({logits.ptr, pitch}, {hp.ptr, hp.n}, {pred.ptr, pred.n},
                                    {succ.ptr, succ.n}, job, pitch, 1);
        ensure(std::memcmp(out.ptr, wrong_pred.global_top[0].data(), 16 * sizeof(TopToken)) != 0,
               "fixture distinguishes predecessor");
        expect_planted_control_fails("d1 wrong predecessor oracle", [&] {
            ensure(std::memcmp(out.ptr, wrong_pred.global_top[0].data(), 16 * sizeof(TopToken)) == 0,
                   "planted wrong predecessor");
        });
    }

    // hp == 0 cross-check: S1-A must equal legacy dflash_topk16 bit-for-bit.
    {
        const uint32_t pitch = V;
        Buffer<float> logits(d, pitch), hp(d, 256);
        Buffer<TopToken> part(d, 198 * 32), o_d1(d, 16), tiles(d, 198 * 16), o_legacy(d, 16);
        for (uint32_t j = 0; j < V; ++j) logits[j] = float(int((j * 37u) % 29u) - 14) * 0.5f;
        for (uint32_t j = 0; j < 256; ++j) hp[j] = 0.f;
        logits.save();
        D1JobHost job{};
        d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr, o_d1.ptr, 1);
        d.run("dflash_topk16", 198, logits.ptr, tiles.ptr, o_legacy.ptr, pitch, 0u);
        d.run("dflash_topk16", 1, logits.ptr, tiles.ptr, o_legacy.ptr, pitch, 1u);
        ensure(std::memcmp(o_d1.ptr, o_legacy.ptr, 16 * sizeof(TopToken)) == 0,
               "hp=0 d1 must equal legacy unary top-16");
        logits.verify();
        // Guard-band planted control runs through gate2_repeatability below.
    }

    // _round variant reads rs->anchor dynamically and matches non-round oracle.
    {
        const uint32_t pitch = V;
        Buffer<float> logits(d, 2 * pitch), hp(d, 2 * 256);
        Buffer<TopToken> part(d, 198 * 32), o_round(d, 2 * 16), o_ref(d, 16);
        for (uint32_t j = 0; j < 2 * pitch; ++j)
            logits[j] = float(int((j * 17u + j / 1024u) % 97u) - 48) * 0.25f;
        for (uint32_t j = 0; j < 512; ++j) hp[j] = float(int(j % 7) - 3) * 0.25f;
        logits.save();
        hp.save();
        Buffer<DeviceRoundState> rs(d, 1);
        for (int32_t anchor : {int32_t(4321), int32_t(98765), int32_t(123)}) {
            rs[0].anchor = anchor;
            d.run("dflash_d1_cond_s1_round", 198, logits.ptr, hp.ptr, pred.ptr, succ.ptr, rs.ptr,
                  pitch, part.ptr);
            D1JobHost mj{};
            mj.top_row[0] = 1;
            d.run("dflash_d1_cond_merge", 1, part.ptr, o_round.ptr, mj);
            D1JobHost job{};
            job.logit_row[0] = 1;
            job.hp_row[0] = 1;
            job.anchor[0] = anchor;
            d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr, o_ref.ptr, 1);
            ensure(std::memcmp(o_round.ptr + 16, o_ref.ptr, 16 * sizeof(TopToken)) == 0,
                   "d1_round != non-round for rs->anchor");
        }
        logits.verify();
        hp.verify();
    }

    // Gate 1: non-finite class parity vs FP64 oracle (NaN/+Inf/-Inf raw and dots).
    {
        const uint32_t pitch = V;
        const int anchor = 321;
        std::vector<BF> pred_backup(256);
        for (uint32_t j = 0; j < 256; ++j) {
            pred_backup[j] = pred[size_t(anchor) * 256 + j];
            pred[anchor * 256 + j] = ref_cpu::to_bf16(1.f);
        }
        pred.save();
        Buffer<float> logits(d, pitch), hp(d, 256);
        Buffer<TopToken> part(d, 198 * 32), out(d, 16);
        for (uint32_t j = 0; j < 256; ++j) hp[j] = 0.5f;
        for (uint32_t id = 0; id < V; ++id) logits[id] = class_inputs[(id / 16u) % class_inputs.size()];
        logits.save();
        // Also back up succ rows for candidates so we can inject nonfinite succ blocks.
        // Candidate ids only come from the first 16 per tile winners; back up full first
        // 198*16*? Instead back up rows we touch: modify succ rows [0 .. 3168*?) -> backup
        // all 202048? Too big to copy repeatedly; modify only rows used by tile winners:
        // compute tile winners on host first.
        std::vector<uint32_t> winner_ids;
        {
            std::vector<uint32_t> ids(1024);
            for (uint32_t tile = 0; tile < 198; ++tile) {
                std::iota(ids.begin(), ids.end(), tile * 1024u);
                uint32_t keep = uint32_t(V - tile * 1024u);
                keep = keep < 1024u ? keep : 1024u;
                std::vector<uint32_t> valid(ids.begin(), ids.begin() + keep);
                std::sort(valid.begin(), valid.end(), [&](uint32_t a, uint32_t b) {
                    auto key = [](float x) -> uint32_t {
                        if (x == 0.f) return 0x80000000u;
                        uint32_t u = std::bit_cast<uint32_t>(x);
                        return std::isnan(x) ? 1u : ((u >> 31) ? ~u : (u ^ 0x80000000u));
                    };
                    uint32_t ka = key(logits[a]), kb = key(logits[b]);
                    return ka != kb ? ka > kb : a < b;
                });
                for (uint32_t k = 0; k < 16; ++k) winner_ids.push_back(valid[k]);
            }
        }
        std::vector<BF> succ_backup(winner_ids.size() * 256);
        for (size_t w = 0; w < winner_ids.size(); ++w) {
            uint32_t id = winner_ids[w];
            for (uint32_t j = 0; j < 256; ++j) {
                succ_backup[w * 256 + j] = succ[size_t(id) * 256 + j];
                succ[size_t(id) * 256 + j] =
                    ref_cpu::to_bf16(class_inputs[(id / 16u + (j % 2u)) % class_inputs.size()]);
            }
        }
        succ.save();
        D1JobHost job{};
        job.anchor[0] = anchor;
        d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr, out.ptr, 1);
        auto oracle = d1_oracle({logits.ptr, pitch}, {hp.ptr, hp.n}, {pred.ptr, pred.n},
                                {succ.ptr, succ.n}, job, pitch, 1);
        uint32_t nonfinite_seen = 0;
        for (uint32_t tile = 0; tile < 198; ++tile)
            for (uint32_t k = 0; k < 16; ++k) {
                float kv = part.ptr[tile * 32 + k].value;
                float ov = oracle.tile_runs[tile][k][0].value;
                ensure(same_class(kv, ov), "d1 Gate 1 partial cond class mismatch");
                if (!std::isfinite(ov)) ++nonfinite_seen;
                ensure(part.ptr[tile * 32 + k].token_id == oracle.tile_runs[tile][k][0].token_id,
                       "d1 Gate 1 partial cond ID order != FP64 oracle");
            }
        for (uint32_t k = 0; k < 16; ++k) {
            ensure(same_class(out.ptr[k].value, oracle.global_top[0][k].value),
                   "d1 Gate 1 top value class");
        }
        ensure(nonfinite_seen > 64, "Gate 1 exercised non-finite cond classes");
        // top stores raw unary logits bit-verbatim + oracle-ordered IDs.
        ensure(std::memcmp(out.ptr, oracle.global_top[0].data(), 16 * sizeof(TopToken)) == 0,
               "d1 Gate 1 top != FP64 oracle bit-for-bit");
        // Restore codebook rows.
        for (uint32_t j = 0; j < 256; ++j) pred[anchor * 256 + j] = pred_backup[j];
        for (size_t w = 0; w < winner_ids.size(); ++w)
            for (uint32_t j = 0; j < 256; ++j)
                succ[size_t(winner_ids[w]) * 256 + j] = succ_backup[w * 256 + j];
        pred.save();
        succ.save();
        expect_planted_control_fails("d1 Gate 1 class control", [] { match(INFINITY, -INFINITY); });
        expect_planted_control_fails("d1 Gate 1 NaN control", [] { match(NAN, 0.0); });
    }

    // Gate 2 formal repeatability + 64B guards (gate2_repeatability) + planted controls.
    {
        const uint32_t pitch = V;
        std::vector<float> input(1024);
        for (size_t j = 0; j < input.size(); ++j) input[j] = float(int(j % 61u) - 30) * 0.5f;
        Buffer<float> logits(d, pitch), hp(d, 256);
        for (uint32_t j = 0; j < 256; ++j) hp[j] = float(int(j % 5) - 2) * 0.25f;
        hp.save();
        Buffer<TopToken> part(d, 198 * 32);
        gate2_repeatability<TopToken, float>(
            input, 16, [&](std::span<const float> in, std::span<TopToken> dst) {
                std::memcpy(logits.ptr, in.data(), in.size_bytes());
                D1JobHost job{};
                job.anchor[0] = 77;
                d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr, dst.data(), 1);
            });
        expect_planted_control_fails("d1 Gate 2 guard", [&] {
            gate2_repeatability<TopToken, float>(input, 16, [&](auto, auto dst) {
                dst.data()[-1] = TopToken{0.f, 0};
            });
        });
        expect_planted_control_fails("d1 Gate 2 repeat", [&] {
            int n = 0;
            gate2_repeatability<TopToken, float>(input, 16, [&](auto, auto dst) {
                dst[0] = TopToken{float(n++), int32_t(n)};
            });
        });
    }

    // Gate 4: 2^20-term FP32 cancellation proof on the device kernel.
    gate4_accumulation([&](std::span<const float> in) -> double {
        const size_t count = in.size() / 256;
        ensure(count <= 2u * 198u * 16u, "Gate 4 capacity");
        const uint32_t pitch = V;
        Buffer<float> logits(d, size_t(2) * pitch), hp(d, 256);
        Buffer<TopToken> part(d, 2 * 198 * 32), out(d, 32);
        std::fill(logits.ptr, logits.ptr + logits.n, -10000.f);
        for (uint32_t t = 0; t < 198; ++t)
            for (uint32_t s = 0; s < 2; ++s)
                for (uint32_t k = 0; k < 16; ++k)
                    logits[size_t(s) * pitch + t * 1024u + s * 32u + k] = 1000.f;
        std::vector<uint32_t> assigned_ids(count);
        std::vector<std::array<uint32_t, 2>> locs(count);
        std::vector<BF> succ_backup(count * 256), pred_backup(256);
        size_t m = 0;
        for (uint32_t s = 0; s < 2 && m < count; ++s)
            for (uint32_t t = 0; t < 198 && m < count; ++t)
                for (uint32_t k = 0; k < 16 && m < count; ++k, ++m) {
                    const uint32_t id = t * 1024u + s * 32u + k;
                    assigned_ids[m] = id;
                    locs[m] = {s, t};
                    for (uint32_t j = 0; j < 256; ++j) {
                        succ_backup[m * 256 + j] = succ[size_t(id) * 256 + j];
                        succ[size_t(id) * 256 + j] = ref_cpu::to_bf16(in[m * 256 + j]);
                    }
                }
        for (uint32_t j = 0; j < 256; ++j) {
            pred_backup[j] = pred[100 * 256 + j];
            pred[100 * 256 + j] = ref_cpu::to_bf16(1.f);
            hp[j] = 1.f;
        }
        double sum = 0.0;
        try {
            D1JobHost job{};
            job.logit_row[0] = 0;
            job.logit_row[1] = 1;
            job.anchor[0] = 100;
            job.anchor[1] = 100;
            d1_run(d, logits.ptr, hp.ptr, pred.ptr, succ.ptr, job, pitch, part.ptr, out.ptr, 2);
            for (size_t idx = 0; idx < count; ++idx) {
                const uint32_t s = locs[idx][0], t = locs[idx][1], id = assigned_ids[idx];
                bool found = false;
                const TopToken *base = part.ptr + (size_t(s) * 198 + t) * 32;
                for (uint32_t r = 0; r < 16; ++r)
                    if (base[r].token_id == int(id)) {
                        sum += double(base[r].value);
                        found = true;
                        break;
                    }
                if (!found) throw Violation("Gate 4 candidate missing from partial");
            }
        } catch (...) {
            for (size_t idx = 0; idx < count; ++idx)
                for (uint32_t j = 0; j < 256; ++j)
                    succ[size_t(assigned_ids[idx]) * 256 + j] = succ_backup[idx * 256 + j];
            for (uint32_t j = 0; j < 256; ++j) pred[100 * 256 + j] = pred_backup[j];
            throw;
        }
        for (size_t idx = 0; idx < count; ++idx)
            for (uint32_t j = 0; j < 256; ++j)
                succ[size_t(assigned_ids[idx]) * 256 + j] = succ_backup[idx * 256 + j];
        for (uint32_t j = 0; j < 256; ++j) pred[100 * 256 + j] = pred_backup[j];
        // Each 256-value slice has 64 exact quartets; each row sums to 64.0 in FP32.
        // raw was 1000.0 -> cond = 1064.0 per candidate.
        return sum - double(count) * 1000.0;
    });
    expect_planted_control_fails("d1 fp16 accumulation", [] {
        gate4_accumulation([](std::span<const float> in) {
            _Float16 s = 0;
            for (float a : in) s = _Float16(s + a);
            return float(s);
        });
    });
    expect_planted_control_fails("d1 bf16 accumulation", [] {
        gate4_accumulation([](std::span<const float> in) {
            float s = 0;
            for (float a : in) s = ref_cpu::from_bf16(ref_cpu::to_bf16(s + a));
            return double(s);
        });
    });
    std::cout << "d1 conditioned rescue 5 gates PASS" << std::endl;
}
#endif

} // namespace
int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv) try {
#ifdef CE_DFLASH_GPU
    auto ctx = take(ZeContext::create(take(ZeLoader::open())));
    Device d(ctx);
    topk16_cert_test(d);
    d1_rescue_test(d);
    stacked_s8_copy_round_rope_gates(d);
#endif
    return 0;
} catch (const Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
