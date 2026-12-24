#include "model/session_pool.hpp"
#include "model/dflash2.hpp"

#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

#ifdef CE_SESSION_POOL_GPU
#include "model/commands.hpp"
#include "model/glimmer_ops.hpp"
#include "model/glimmer_weights.hpp"
#include "quant/ref_cpu.hpp"
#endif

namespace {
using namespace ce;
constexpr auto rotated = KvFormat::Q4_g64;
constexpr uint32_t million = 1u << 20;

void ensure(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

void budgets() {
    static_assert(KvCache::ring_slots == 2080);
    static_assert(kv_bytes_for_slot(rotated, million) == 4008935424ULL);
    static_assert(2 * kv_bytes_for_slot(rotated, million / 2) == 4092002304ULL);
    static_assert(4 * kv_bytes_for_slot(rotated, million / 4) == 4258136064ULL);
    for (auto [fmt, stride] : {std::pair{KvFormat::BF16, 1024u}, {KvFormat::Q8_0, 544u},
                               {rotated, 288u}, {KvFormat::Q4_gs32, 320u}}) {
        for (uint64_t cap : {1u, 300u, 2300u, million / 4, million / 2, million})
            ensure(kv_bytes_for_slot(fmt, cap) == 39ULL * 2080 * 1024 + 13 * cap * stride,
                   "incorrect physical slot size");
    }
}

#ifdef CE_SESSION_POOL_GPU
using namespace ce::ze;
using model::take;
using Context = std::shared_ptr<ZeContext>;
using Row = std::array<float, 4096>;

void check(Result<void> result) {
    if (!result)
        throw result.error();
}
void invalid(auto operation) {
    try {
        operation();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid snapshot accepted");
}
void oom(const auto &result) {
    ensure(!result && result.error().code == ErrorCode::OutOfMemory, "expected out of memory");
}

struct Inputs {
    model::Commands cmd;
    ZeBuffer buffer;
    float *q, *k, *v, *prepared, *out;
    StepState *state;
    Inputs(const Context &ctx, uint32_t rows)
        : cmd(*ctx), buffer(take(ZeBuffer::allocate(ctx, sizeof(StepState) + rows * 12800 * sizeof(float),
                                                  MemoryKind::Shared))),
          q(static_cast<float *>(buffer.data())), k(q + rows * 4096), v(k + rows * 256),
          prepared(v + rows * 256), out(prepared + rows * 4096),
          state(reinterpret_cast<StepState *>(out + rows * 4096)) {}

    void append(KvCache &cache, uint32_t layer, uint32_t pos, uint32_t rows) {
        cache.prepare_qk_and_store(cmd.get(), layer, pos, rows, q, k, v, prepared);
        cache.attend(cmd.get(), out);
    }
    Row read() {
        cmd.flush();
        Row row;
        std::copy_n(out, row.size(), row.begin());
        for (auto x : row)
            ensure(std::isfinite(x), "nonfinite attention");
        return row;
    }
};

void snapshots(const Context &ctx, KvFormat format, uint32_t n) {
    Inputs in(ctx, n);
    for (size_t j = 0; j < size_t(n) * 4096; ++j)
        in.q[j] = float(int((j * 17 + j / 29) % 241) - 120) / 91;
    for (size_t j = 0; j < size_t(n) * 256; ++j) {
        in.k[j] = float(int(j * 37 % 137) - 68) / 67;
        in.v[j] = float(int(j * 59 % 311) - 155) / 99;
    }
    KvCache cold(ctx, format, n + 2);
    cold.reserve(n, n);
    for (unsigned layer = 0; layer < 52; ++layer) {
        in.append(cold, layer, 0, n);
        in.cmd.flush();
    }
    auto snap = cold.export_snapshot();
    ensure(snap.seq_len == n && snap.global_format == format, "snapshot header");
    for (unsigned i = 0; i < 52; ++i) {
        const auto slots = i % 4 == 3 ? n : std::min(n, 2080u);
        ensure(snap.lengths[i] == n && snap.layers[i].size() == slots * cold.slot_bytes(i),
               "snapshot physical extent");
    }
    KvCache restored(ctx, format, 16, n + 2);
    restored.import_snapshot(snap);
    ensure(restored.capacity() == n + 2, "non-power-of-two growth clamp");
    snap.layers[51].push_back(0);
    invalid([&] { restored.import_snapshot(snap); });
    snap.layers[51].pop_back();
    --snap.lengths[0];
    invalid([&] { restored.import_snapshot(snap); });
    ++snap.lengths[0];
    snap.global_format = KvFormat::FP16;
    invalid([&] { restored.import_snapshot(snap); });
    auto again = restored.export_snapshot();
    ensure(again.layers == snap.layers && again.lengths == snap.lengths && again.oldest == snap.oldest,
           "KV bytes changed on import");
    for (auto pos : {n, n + 1}) {
        for (unsigned layer = 0; layer < 52; ++layer) {
            in.append(cold, layer, pos, 1);
            auto expected = in.read();
            in.append(restored, layer, pos, 1);
            auto actual = in.read();
            ensure(std::memcmp(actual.data(), expected.data(), sizeof(Row)) == 0, "resumed attention");
        }
    }
    if (n > KvCache::ring_slots) {
        // Rolling back two writes does not resurrect the overwritten slots.
        cold.rollback(n);
        restored.import_snapshot(cold.export_snapshot());
        for (auto *kv : {&cold, &restored}) {
            invalid([&] { kv->rollback(n - 31); });
            kv->rollback(n - 30);
        }
    }
    std::cout << kv_format_spec(format).name << " prefix=" << n << " layers=52 ndiff=0\n";
}

void admission(const Context &ctx) {
    SessionPool live(ctx);
    auto id = take(live.create_session());
    ensure(live.stats().budget_bytes > 0, "Sysman budget");
    check(live.destroy_session(id));
    const auto initial = kv_bytes_for_slot(rotated, 4096);
    SessionPool pool(ctx, {rotated, 3, 4096, million, 2 * initial});
    auto a = take(pool.create_session()), b = take(pool.create_session());
    oom(pool.create_session());
    oom(pool.reserve_session(a, 4097));
    invalid([&] { take(pool.get_kv(a))->reserve(4097); });
    ensure(pool.stats().allocated_kv_bytes == 2 * initial &&
               take(pool.get_kv(a))->capacity() == 4096 && take(pool.get_kv(b))->capacity() == 4096,
           "budget rejection changed allocations");
    auto snap = take(pool.offload_session(b));
    check(pool.reserve_session(a, 4097));
    oom(pool.reload_session(b, snap));
    ensure(!pool.get_kv(b) && pool.stats().offloaded_sessions == 1, "reload failure lost slot");
    check(pool.destroy_session(a));
    check(pool.reload_session(b, snap));
    check(pool.destroy_session(b));
    ensure(!pool.get_kv(b) && !pool.destroy_session(b), "stale handle");
}

uint64_t free_bytes(const Context &ctx) {
    auto state = ctx->sysman_vram();
    ensure(state.has_value(), "missing Sysman memory counters");
    return state->free;
}

// Plant through the actual QK normalization, H128 rotation and pack kernel.
// A signed impulse in dimension zero rotates to a constant in every group.
void plant(Inputs &in, KvCache &kv, uint32_t layer, uint32_t pos, float key, float value) {
    std::fill_n(in.q, 4096, 0.f);
    std::fill_n(in.k, 256, 0.f);
    std::fill_n(in.v, 256, 0.f);
    in.k[0] = in.k[128] = key;
    in.v[0] = in.v[128] = value;
    *in.state = {};
    in.state->pos = pos;
    in.state->m = 1;
    in.state->split_k = 128;
    kv.record_step(in.cmd.get(), layer, 1, 128, in.state, in.q, in.k, in.v, in.prepared, in.out, 0);
    in.cmd.flush();
}

Row query(Inputs &in, KvCache &kv, uint32_t pos, float sign, float tag) {
    std::fill_n(in.q, 4096, 0.f);
    std::fill_n(in.k, 256, 0.f);
    std::fill_n(in.v, 256, 0.f);
    for (unsigned h = 0; h < 32; ++h)
        in.q[128 * h] = sign;
    for (unsigned l = 0; l < 4; ++l) {
        in.append(kv, l, pos, 1);
        if (!l) {
            auto local = in.read();
            ensure(std::abs(local[0] - tag / 2048) < 1e-7f, "local ring position");
        }
    }
    auto row = in.read();
    for (unsigned j = 0; j < row.size(); ++j) {
        const float ref = j % 128 ? 0.f : sign * tag;
        ensure(std::abs(row[j] - ref) < .005f * tag, "incorrect needle or cross-session read");
    }
    return row;
}

void topology(const Context &ctx, uint32_t count) {
    const auto cap = million / count, pos = cap - 6;
    const auto bytes = count * kv_bytes_for_slot(rotated, cap);
    Inputs in(ctx, 1);
    SessionPool pool(ctx, {rotated, count, 4096, cap, bytes});
    std::vector<uint64_t> ids;
    const auto before = free_bytes(ctx);
    ensure(before > bytes + (1ULL << 30), "GPU contention");
    for (unsigned i = 0; i < count; ++i) {
        auto id = take(pool.create_session());
        ids.push_back(id);
        check(pool.reserve_session(id, cap));
        auto &kv = *take(pool.get_kv(id));
        ensure(kv.capacity() == cap, "capacity clamp");
        // Touch every allocation. The first four layers form the synthetic
        // zero prefix for one complete SWA/SWA/SWA/global group.
        const uint32_t zero = 0;
        for (unsigned layer = 0; layer < 52; ++layer) {
            size_t slots = layer % 4 == 3 ? cap : KvCache::ring_slots;
            auto rc = ctx->api().zeCommandListAppendMemoryFill(
                in.cmd.get(), const_cast<void *>(kv.data(layer)), &zero, sizeof(zero),
                slots * kv.slot_bytes(layer), nullptr, 0, nullptr);
            if (rc)
                throw ze_error("initialize long prefix", rc);
        }
        in.cmd.flush();
        kv.publish_step(4, 0, pos, nullptr);
        const float tag = i + 1;
        plant(in, kv, 3, 0, 0, 7);
        plant(in, kv, 3, cap / 2, 0, 8);
        plant(in, kv, 3, cap - 16, 0, 9);
        plant(in, kv, 3, 123, 1, tag);
        plant(in, kv, 3, cap - 576, -1, -tag);
        plant(in, kv, 0, cap - 16, 0, tag);
    }
    const auto resident = free_bytes(ctx);
    ensure(pool.stats().allocated_kv_bytes == bytes && pool.stats().active_sessions == count,
           "resident accounting");
    oom(pool.create_session());
    oom(pool.reserve_session(ids[0], cap + 1));
    std::vector<std::array<Row, 2>> reference(count);
    for (unsigned step = 0; step < 2; ++step)
        for (unsigned i = 0; i < count; ++i)
            reference[i][step] = query(in, *take(pool.get_kv(ids[i])), pos + step, step ? -1.f : 1.f, i + 1);
    for (auto id : ids)
        take(pool.get_kv(id))->rollback(pos);
    auto snap = take(pool.offload_session(ids[0]));
    ensure(pool.stats().allocated_kv_bytes == bytes - bytes / count && !pool.get_kv(ids[0]),
           "offload accounting");
    auto spare = take(pool.create_session(cap));
    oom(pool.reload_session(ids[0], snap));
    check(pool.destroy_session(spare));
    check(pool.reload_session(ids[0], snap));
    for (unsigned step = 0; pos + step < cap; ++step)
        for (unsigned i = 0; i < count; ++i) {
            auto row = query(in, *take(pool.get_kv(ids[i])), pos + step, step % 2 ? -1.f : 1.f, i + 1);
            if (step < 2)
                ensure(std::memcmp(row.data(), reference[i][step].data(), sizeof(Row)) == 0, "reload parity");
        }
    for (auto id : ids)
        check(pool.destroy_session(id));
    auto stats = pool.stats();
    ensure(!stats.active_sessions && !stats.offloaded_sessions && !stats.allocated_kv_bytes,
           "session leak");
    const auto after = free_bytes(ctx);
    std::cout << count << "x" << cap << " KV_bytes=" << bytes << " free_before=" << before
              << " free_resident=" << resident << " free_after=" << after
              << " Sysman_delta=" << int64_t(before) - int64_t(resident) << " ndiff=0\n";
}

void draft(const Context &ctx, const std::filesystem::path &path) {
    constexpr unsigned H = 6656, B = DFlash2Drafter::block;
    using BF = uint16_t;
    auto root = path.filename().empty() ? path.parent_path() : path;
    auto target = take(Manifest::open(root.parent_path() / "Muse-Glimmer-1.5-30B-INT4"));
    GlimmerWeights weights(ctx, target, 1);
    GlimmerOps ops(ctx);
    auto scratch = take(ZeBuffer::allocate(ctx, QatLinearBackend::scratch_bytes(B, H)));
    DFlash2Drafter::Target shared{
        [&](auto list, uint32_t rows, const int32_t *tokens, BF *out) {
            ops.embed_gather_qat_g256(list, rows, static_cast<uint8_t *>(weights.storage[0].data()),
                                      static_cast<BF *>(weights.storage[1].data()),
                                      static_cast<BF *>(weights.storage[2].data()), tokens, out, false);
        },
        [&](auto list, uint32_t rows, const BF *x, float *y) {
            CommandQueue q{list};
            auto &head = weights.head;
            auto a = QatLinearBackend::bind_input(scratch.data(), scratch.size(), rows, H);
            weights.qat->prepare_input(x, rows, head.rot, head.preferred_domain, a, q);
            weights.qat->gemm(a, head, y, q);
        }};
    DFlash2Drafter drafter(ctx, path);
    auto taps = take(ZeBuffer::allocate(ctx, 5 * 32 * H * sizeof(BF), MemoryKind::Shared));
    auto *ptr = static_cast<BF *>(taps.data());
    DFlash2Drafter::Taps slices;
    for (unsigned i = 0; i < slices.size(); ++i)
        slices[i] = ptr + i * 32 * H;
    for (unsigned n : {300u, 2300u}) {
        while (drafter.length() < n) {
            for (unsigned j = 0; j < 5 * 32 * H; ++j)
                ptr[j] = ref_cpu::to_bf16(std::sin(j * .014 + drafter.length()));
            drafter.commit(slices, std::min(32u, n - drafter.length()));
        }
        auto snap = drafter.export_context();
        ensure(snap.length == n && snap.k_rings[0].size() == std::min(n, 2080u) * 2048,
               "draft ring extent");
        auto cold = drafter.propose(100, shared);
        auto hidden = take(ZeBuffer::allocate(ctx, 2 * B * H * sizeof(BF), MemoryKind::HostPinned));
        model::Commands cmd(*ctx);
        auto *first = static_cast<BF *>(hidden.data());
        cmd.copy(first, drafter.hidden(), B * H * sizeof(BF));
        cmd.flush();
        // Overwrite the device rings so resetting only the cursor cannot pass.
        drafter.reset();
        std::memset(ptr, 0, taps.size());
        for (unsigned j = 0; j < std::min(n, 2080u); j += 32)
            drafter.commit(slices, 32);
        drafter.reset();
        snap.v_rings[4].push_back(0);
        invalid([&] { drafter.import_context(snap); });
        snap.v_rings[4].pop_back();
        drafter.import_context(snap);
        auto copy = drafter.export_context();
        ensure(copy.length == n && copy.k_rings == snap.k_rings && copy.v_rings == snap.v_rings,
               "draft context bytes");
        auto actual = drafter.propose(100, shared);
        cmd.copy(first + B * H, drafter.hidden(), B * H * sizeof(BF));
        cmd.flush();
        ensure(std::memcmp(first, first + B * H, B * H * sizeof(BF)) == 0, "draft hidden state");
        ensure(cold.m == actual.m && cold.scoring_mode == actual.scoring_mode &&
                   cold.tree_temp == actual.tree_temp && cold.ze_beta == actual.ze_beta,
               "draft tree metadata");
        for (unsigned i = 0; i < cold.m; ++i)
            ensure(cold.parent[i] == actual.parent[i] && cold.tokens[i] == actual.tokens[i] &&
                       cold.anc_mask[i] == actual.anc_mask[i] && cold.depth[i] == actual.depth[i],
                   "draft tree changed");
        std::cout << "DBlaze-P8 prefix=" << n << " hidden and tree ndiff=0\n";
    }
}
#endif
} // namespace

int main([[maybe_unused]] int argc, [[maybe_unused]] char **argv) try {
    budgets();
#ifndef CE_SESSION_POOL_GPU
    std::cout << "PASS host session budgets\n";
#else
    std::cout << std::unitbuf;
    auto ctx = take(ZeContext::create(take(ZeLoader::open())));
    // Use one fresh process per topology for comparable Sysman deltas.
    // The Level Zero allocator can retain freed allocations within a process.
    if (argc == 3 && std::string_view(argv[1]) == "--topology") {
        const auto count = std::stoul(argv[2]);
        ensure(count == 1 || count == 2 || count == 4, "expected 1, 2 or 4 sessions");
        topology(ctx, count);
        return 0;
    }
    for (unsigned count : {1u, 2u, 4u})
        topology(ctx, count);
    admission(ctx);
    for (auto format : {KvFormat::BF16, KvFormat::Q8_0, rotated, KvFormat::Q4_gs32})
        for (auto n : {300u, 2300u})
            snapshots(ctx, format, n);
    if (argc > 1)
        draft(ctx, argv[1]);
    std::cout << "PASS session pool\n";
#endif
    return 0;
} catch (const ce::Error &e) {
    std::cerr << e.format() << '\n';
    return 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
