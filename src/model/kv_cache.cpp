#include "model/kv_cache.hpp"
#include "glimmer_attn.hpp"
#include "model/commands.hpp"

#include <array>
#include <cstring>
#include <stdexcept>

namespace ce {
namespace {
using namespace ze;
constexpr MuseGlimmerConfig config{};
constexpr uint32_t tiles_per_row = config.num_attention_heads / 4; // HEAD_TILE in glimmer_attn.cl
using Rows = std::array<uint8_t, kMaxTreeRows>;
using Ancestors = std::array<uint32_t, kMaxTreeRows>;
template <class H> using Handle = std::unique_ptr<std::remove_pointer_t<H>, ze_result_t (*)(H)>;

void require(bool ok, const char *what) {
    if (!ok)
        throw std::invalid_argument(what);
}
void check(ze_result_t rc, const char *what) {
    if (rc)
        throw ze_error(what, rc);
}
ZeBuffer allocate(const std::shared_ptr<ZeContext> &ctx, size_t bytes) {
    auto b = ZeBuffer::allocate(ctx, bytes);
    if (!b)
        throw b.error();
    return std::move(*b);
}
Handle<ze_module_handle_t> load(const ZeContext &ctx) {
    const auto &b = xpu::glimmer_attn;
    ze_module_desc_t d{
        ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr, ZE_MODULE_FORMAT_NATIVE, b.size, b.data, nullptr, nullptr};
    ze_module_handle_t m{};
    check(ctx.api().zeModuleCreate(ctx.handle(), ctx.device().handle, &d, &m, nullptr), "glimmer_attn");
    return {m, ctx.api().zeModuleDestroy};
}
struct Kernel {
    const ZeLoader &api;
    Handle<ze_kernel_handle_t> handle;
    Kernel(const ZeLoader &api, ze_module_handle_t mod, const char *name, uint32_t width = 16)
        : api(api), handle(nullptr, api.zeKernelDestroy) {
        ze_kernel_desc_t d{ZE_STRUCTURE_TYPE_KERNEL_DESC, nullptr, 0, name};
        ze_kernel_handle_t k{};
        check(api.zeKernelCreate(mod, &d, &k), name);
        handle.reset(k);
        check(api.zeKernelSetGroupSize(k, width, 1, 1), "attention group size");
    }
    template <class... Args>
    void launch(ze_command_list_handle_t list, uint32_t x, uint32_t y, const Args &...args) {
        uint32_t i = 0;
        (check(api.zeKernelSetArgumentValue(handle.get(), i++, sizeof(args), &args), "attention argument"),
         ...);
        ze_group_count_t groups{x, y, 1};
        check(api.zeCommandListAppendLaunchKernel(list, handle.get(), &groups, nullptr, 0, nullptr),
              "attention launch");
    }
};
size_t snapshot_bytes(uint32_t layer, uint32_t length, KvFormat format) {
    if (config.layer_is_local(layer))
        return size_t(std::min(length, KvCache::ring_slots)) * 1024;
    return size_t(length) * 16 * kv_format_spec(format).bytes_per_32_elems;
}
KvSnapshotView view_of(const KvSnapshot &s) {
    KvSnapshotView v{s.global_format, s.seq_len, {}, s.lengths, s.oldest};
    for (size_t i = 0; i < v.layers.size(); ++i)
        v.layers[i] = s.layers[i];
    return v;
}

// Only the pinned buffer crosses the driver boundary, even for a 1 GiB layer.
// Packs disjoint layer slices into each 16 MiB staging window before flushing
// so 52-layer prefix captures/restores synchronize ~6-7x instead of 52+ times.
struct SnapshotTransfer {
    struct PendingDownload {
        uint8_t *dst;
        size_t stage_off;
        size_t count;
    };
    model::Commands commands;
    ZeBuffer &stage;
    size_t used = 0;
    std::vector<PendingDownload> pending;
    SnapshotTransfer(const std::shared_ptr<ZeContext> &ctx, ZeBuffer &pinned)
        : commands(*ctx), stage(pinned) {
        check(ctx->api().zeCommandQueueSynchronize(ctx->queue(), UINT64_MAX), "KV snapshot drain");
    }
    void flush_downloads() {
        if (pending.empty()) return;
        commands.flush();
        auto *staged = static_cast<const uint8_t *>(stage.data());
        for (const auto &item : pending)
            std::memcpy(item.dst, staged + item.stage_off, item.count);
        pending.clear();
        used = 0;
    }
    void flush_uploads() {
        if (!used) return;
        commands.flush();
        used = 0;
    }
    void download(std::span<uint8_t> host, const ZeBuffer &buffer) {
        if (host.empty()) return;
        auto *device = static_cast<const uint8_t *>(buffer.data());
        auto *staged = static_cast<uint8_t *>(stage.data());
        for (size_t offset = 0; offset < host.size();) {
            if (used == stage.size()) flush_downloads();
            const auto count = std::min<size_t>(stage.size() - used, host.size() - offset);
            commands.copy(staged + used, device + offset, count);
            pending.push_back({host.data() + offset, used, count});
            used += count;
            offset += count;
        }
    }
    void upload(ZeBuffer &buffer, std::span<const uint8_t> host) {
        if (host.empty()) return;
        auto *device = static_cast<uint8_t *>(buffer.data());
        auto *staged = static_cast<uint8_t *>(stage.data());
        for (size_t offset = 0; offset < host.size();) {
            if (used == stage.size()) flush_uploads();
            const auto count = std::min<size_t>(stage.size() - used, host.size() - offset);
            std::memcpy(staged + used, host.data() + offset, count);
            commands.copy(device + offset, staged + used, count);
            used += count;
            offset += count;
        }
    }
};
struct Layer {
    ZeBuffer buffer;
    uint32_t end = 0, oldest = 0;
    std::optional<WideTreePlan> tree{};
};
} // namespace

struct KvCache::Impl {
    std::shared_ptr<ZeContext> ctx;
    const ZeLoader &api = ctx->api();
    KvFormat format;
    uint32_t cap, max_cap, global_bytes;
    std::vector<Layer> layers;
    ZeBuffer layer_ptrs = allocate(ctx, config.num_hidden_layers * sizeof(uint64_t));
    bool table_dirty = true;
    void upload_table(model::Commands &commands) {
        std::array<uint64_t, config.num_hidden_layers> ptrs;
        for (size_t i = 0; i < layers.size(); ++i)
            ptrs[i] = reinterpret_cast<uintptr_t>(layers[i].buffer.data());
        commands.copy(layer_ptrs.data(), ptrs.data(), sizeof(ptrs));
        commands.flush();
        table_dirty = false;
    }
    Handle<ze_module_handle_t> module = load(*ctx);
    Kernel expand{api, module.get(), "expand_step"};
    Kernel pack{api, module.get(), "pack_attn_kv"};
    Kernel prep{api, module.get(), "qk_norm_rope_kv_store"};
    Kernel kv_only{api, module.get(), "kv_store_only"};
    Kernel decode{api, module.get(), "gqa_attn_decode_splitkv"};
    Kernel decode_g64{api, module.get(), "gqa_attn_decode_splitkv_g64_coop", 64};
    Kernel swa_slm{api, module.get(), "gqa_attn_swa_fused_slm", 128};
    Kernel merge{api, module.get(), "gqa_attn_split_merge"};
    Kernel prefill{api, module.get(), "gqa_attn_prefill", 256};
    Kernel compact{api, module.get(), "kv_compact"};
    // Split and staged prefill storage have disjoint lifetimes across layers.
    ZeBuffer scratch = allocate(ctx, decode_scratch_bytes);
    std::optional<ZeBuffer> tiles;
    // Lazy reusable pinned staging buffer for prefix capture/restore.
    mutable std::optional<ZeBuffer> snapshot_stage;
    ZeBuffer &transfer_stage() const {
        if (!snapshot_stage)
            snapshot_stage.emplace(model::take(ZeBuffer::allocate(ctx, 16u << 20, MemoryKind::HostPinned)));
        return *snapshot_stage;
    }
    uint64_t generation = 0;
    uint32_t layer = 0, pos = 0, rows = 0;
    Rows depth{};
    Ancestors masks{};
    float *query = nullptr;
    bool staged = false, prefilling = false;

    Impl(std::shared_ptr<ZeContext> c, uint32_t initial, uint32_t limit, KvFormat fmt)
        : ctx(std::move(c)), format(fmt), cap(initial), max_cap(limit),
          global_bytes(16 * kv_format_spec(fmt).bytes_per_32_elems) {
        for (uint32_t i = 0; i < config.num_hidden_layers; ++i) {
            const auto bytes = config.layer_is_local(i) ? ring_slots * 1024u : size_t(cap) * global_bytes;
            layers.push_back({allocate(ctx, bytes)});
        }
        model::Commands commands(*ctx);
        upload_table(commands);
    }
    void copy(ze_command_list_handle_t list, void *dst, const void *src, size_t bytes) {
        check(api.zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr), "KV copy");
    }
    void grow(uint32_t next) {
        // One replacement at a time to bound peak VRAM at the final doubling.
        // A partially successful allocation leaves all layers usable at cap.
        model::Commands commands(*ctx);
        for (uint32_t i = 3; i < layers.size(); i += 4) {
            auto &layer = layers[i];
            if (layer.buffer.size() >= size_t(next) * global_bytes)
                continue;
            auto dst = allocate(ctx, size_t(next) * global_bytes);
            if (layer.end) {
                commands.copy(dst.data(), layer.buffer.data(), size_t(layer.end) * global_bytes);
                commands.flush();
            }
            layer.buffer = std::move(dst);
            table_dirty = true;
        }
        upload_table(commands);
        cap = next;
        ++generation;
    }
};

KvCache::KvCache(std::shared_ptr<ZeContext> ctx, KvFormat format, uint32_t initial, uint32_t limit) {
    require(ctx && ctx->device().properties.deviceId == 0xe223, "KV requires BMG-G31");
    require(initial && initial <= limit && limit <= context_limit, "invalid KV capacity");
    require(format == KvFormat::BF16 || format == KvFormat::Q8_0 || format == KvFormat::FP8_E4M3 ||
                format == KvFormat::Q4_g64 || format == KvFormat::Q4_gs32,
            "unsupported global KV format");
    impl_ = std::make_unique<Impl>(std::move(ctx), initial, limit, format);
}
KvCache::~KvCache() {
    ++impl_->generation;
    if (invalidate)
        invalidate(Change::Destroyed);
}
uint64_t KvCache::buffer_generation() const {
    return impl_->generation;
}
bool KvCache::compatible(const ZeContext *ctx, KvFormat format) const {
    return impl_->ctx.get() == ctx && impl_->format == format;
}
bool KvCache::ready_for_batch(unsigned layers) const {
    const auto &p = *impl_;
    if (p.query || p.staged || layers > p.layers.size()) return false;
    for (unsigned i = 0; i < layers; ++i)
        if (p.layers[i].tree || p.layers[i].end != p.layers[0].end) return false;
    return true;
}
void KvCache::reserve_prefill_tiles() {
    // Allocate before recording a prefill list so an allocation failure
    // cannot leave commands referencing the rejected slot.
    auto &p = *impl_;
    const auto bytes = size_t((p.cap + 15) & ~15u) * 1024u;
    if (!p.tiles || p.tiles->size() < bytes) {
        p.tiles.emplace(allocate(p.ctx, bytes));
        ++p.generation;
    }
}
uint32_t KvCache::capacity() const {
    return impl_->cap;
}
uint32_t KvCache::length(uint32_t layer) const {
    return impl_->layers.at(layer).end;
}
const void *KvCache::data(uint32_t layer) const {
    return impl_->layers.at(layer).buffer.data();
}
uint32_t KvCache::slot_bytes(uint32_t layer) const {
    require(layer < config.num_hidden_layers, "invalid KV layer");
    return config.layer_is_local(layer) ? 1024 : impl_->global_bytes;
}

uint64_t KvCache::allocated_kv_bytes(uint32_t requested_cap) const {
    // A failed growth may have already replaced some global layer buffers.
    uint64_t bytes = 0;
    for (uint32_t i = 0; i < impl_->layers.size(); ++i) {
        const auto current = impl_->layers[i].buffer.size();
        const auto requested = uint64_t(requested_cap) * impl_->global_bytes;
        bytes += config.layer_is_local(i) ? current : std::max(current, requested);
    }
    return bytes;
}

uint64_t KvCache::extra_scratch_bytes(uint32_t rows) const {
    const auto requested = uint64_t(rows) * 1024;
    return requested > impl_->scratch.size() ? requested : 0;
}

void KvCache::reserve(uint32_t end, uint32_t rows) {
    reserve_admitted(end, rows, impl_->max_cap);
}

void KvCache::reserve_admitted(uint32_t end, uint32_t rows, uint32_t limit) {
    auto &p = *impl_;
    require(end <= limit && rows <= end && !p.staged, "invalid KV reservation");
    auto next = growth_capacity(p.cap, end, limit);
    if (invalidate && (next > p.cap || extra_scratch_bytes(rows)))
        invalidate(Change::Buffers);
    if (next > p.cap) {
        p.grow(next);
        p.max_cap = std::max(p.max_cap, next);
    }
    if (size_t(rows) * 1024u > p.scratch.size()) {
        p.scratch = allocate(p.ctx, size_t(rows) * 1024u);
        ++p.generation;
    }
}

void KvCache::validate_snapshot(const KvSnapshot &snap, KvFormat format, uint32_t limit) {
    validate_snapshot(view_of(snap), format, limit);
}

void KvCache::validate_snapshot(const KvSnapshotView &snap, KvFormat format, uint32_t limit) {
    require(snap.global_format == format && snap.seq_len <= limit && snap.seq_len <= context_limit,
            "invalid KV snapshot format or capacity");
    require(*std::max_element(snap.lengths.begin(), snap.lengths.end()) == snap.seq_len,
            "inconsistent KV sequence length");
    for (uint32_t i = 0; i < snap.layers.size(); ++i) {
        const auto n = snap.lengths[i];
        require((!n || n == snap.seq_len) && snap.layers[i].size() == snapshot_bytes(i, n, format),
                "invalid KV layer length or byte count");
        require(!snap.oldest[i] || (config.layer_is_local(i) && n >= config.sliding_window &&
                                    snap.oldest[i] <= n - config.sliding_window),
                "invalid KV retention boundary");
    }
}

KvSnapshot KvCache::export_snapshot() const {
    const auto &p = *impl_;
    require(!p.staged, "finish local prefill before snapshot");
    KvSnapshot snap;
    snap.global_format = p.format;
    for (uint32_t i = 0; i < p.layers.size(); ++i) {
        const auto &layer = p.layers[i];
        require(!layer.tree, "commit or roll back KV tree before snapshot");
        snap.lengths[i] = layer.end;
        snap.oldest[i] = layer.oldest;
        if (layer.end) {
            require(!snap.seq_len || snap.seq_len == layer.end, "incomplete KV block");
            snap.seq_len = layer.end;
        }
    }
    SnapshotTransfer transfer(p.ctx, p.transfer_stage());
    for (uint32_t i = 0; i < p.layers.size(); ++i) {
        snap.layers[i].resize(snapshot_bytes(i, snap.lengths[i], p.format));
        transfer.download(snap.layers[i], p.layers[i].buffer);
    }
    transfer.flush_downloads();
    return snap;
}

void KvCache::import_snapshot(const KvSnapshot &snap) { import_snapshot(view_of(snap)); }

void KvCache::import_snapshot(const KvSnapshotView &snap) {
    auto &p = *impl_;
    validate_snapshot(snap, p.format, p.max_cap);
    require(!p.staged, "finish local prefill before import");
    if (invalidate)
        invalidate(Change::Buffers);
    SnapshotTransfer transfer(p.ctx, p.transfer_stage());
    reserve(snap.seq_len);
    // Never expose stale cursors if a device transfer fails midway.
    rollback(0);
    for (uint32_t i = 0; i < p.layers.size(); ++i)
        transfer.upload(p.layers[i].buffer, snap.layers[i]);
    transfer.flush_uploads();
    for (uint32_t i = 0; i < p.layers.size(); ++i) {
        auto &layer = p.layers[i];
        layer.end = snap.lengths[i];
        if (config.layer_is_local(i))
            layer.oldest = std::max(snap.oldest[i], layer.end - std::min(layer.end, ring_slots));
    }
    if (invalidate)
        invalidate(Change::Imported);
}

void KvCache::prepare_qk_and_store(ze_command_list_handle_t list, uint32_t layer, uint32_t pos,
                                   uint32_t rows, const float *q, const float *k, const float *v,
                                   float *prepared, const WideTreePlan *tree, uint32_t stride,
                                   bool prefill) {
    auto &p = *impl_;
    auto &s = p.layers.at(layer);
    require(list && q && k && v && prepared && (!stride || stride >= 4096), "invalid attention buffers");
    require(!p.staged && !s.tree && pos == s.end && rows && rows <= p.cap - pos,
            "invalid or unreserved KV append");
    require(!tree || (tree->m == rows && tree->validate()), "invalid attention tree");
    require(!prefill || !tree, "prefill cannot use a tree");
    p.prefilling = prefill || rows > kMaxTreeRows;
    uint32_t sliding = config.layer_is_local(layer), staged = sliding && p.prefilling;
    require(!staged || size_t(rows) * 1024u <= p.scratch.size(), "reserve local prefill scratch");
    for (uint32_t r = 0; r < std::min(rows, kMaxTreeRows); ++r) {
        p.depth[r] = tree ? tree->depth[r] : r;
        p.masks[r] = tree ? tree->anc_mask[r] : 0;
    }
    auto rotate = sliding;
#if CE_ENABLE_TELEMETRY
    if (force_global_rope && layer == 3) {
        require(pos + rows <= ring_slots, "fault replay exceeds ring");
        rotate = 1;
    }
#endif
    p.prep.launch(list, 36, rows, q, k, v, prepared, staged ? p.scratch.data() : s.buffer.data(), pos,
                  stride, slot_bytes(layer) / 4, rotate, staged, p.depth,
                  static_cast<const StepState *>(nullptr));
    p.layer = layer;
    p.pos = pos;
    p.rows = rows;
    p.query = prepared;
    p.staged = staged;
    if (tree)
        s.tree = *tree;
    s.end = pos + rows;
    if (sliding && s.end > ring_slots)
        s.oldest = std::max(s.oldest, s.end - ring_slots);
}

void KvCache::store_kv_only(ze_command_list_handle_t list, uint32_t layer, uint32_t pos, uint32_t rows,
                            const float *k, const float *v, uint32_t stride) {
    auto &p = *impl_;
    auto &s = p.layers.at(layer);
    require(list && k && v && (!stride || stride >= 256) && !p.staged && !s.tree && p.query == nullptr &&
                pos == s.end && rows && rows <= p.cap - pos,
            "invalid KV-only append");
    const uint32_t sliding = config.layer_is_local(layer);
    p.kv_only.launch(list, 4, rows, k, v, s.buffer.data(), pos, stride, slot_bytes(layer) / 4, sliding);
    p.layer = layer;
    p.pos = pos;
    p.rows = rows;
    p.staged = false;
    s.end = pos + rows;
    if (sliding && s.end > ring_slots)
        s.oldest = std::max(s.oldest, s.end - ring_slots);
}

void KvCache::finish_kv_only() {
    auto &p = *impl_;
    require(!p.staged, "finish local prefill before KV-only completion");
    p.query = nullptr;
}

void KvCache::attend(ze_command_list_handle_t list, float *out, const float *gate, uint32_t stride) {
    auto &p = *impl_;
    require(list && p.query && out && (!gate || stride >= 4096),
            "invalid attention output or missing prepare");
    auto &s = p.layers[p.layer];
    uint32_t bytes = slot_bytes(p.layer) / 4, sliding = config.layer_is_local(p.layer);
    auto kv = static_cast<uint8_t *>(s.buffer.data());
    auto scratch = static_cast<uint8_t *>(p.scratch.data());
    if (!p.prefilling) {
        uint32_t splits = std::min(split_limit, ((sliding ? std::min(s.end, 2048u) : s.end) + 15) / 16);
        if (!sliding && bytes == 72u) {
            // G6: 4-SG cooperative SLM Q4_g64 decode across all 16 heads of a KV head.
            p.decode_g64.launch(list, p.rows * 2, splits, p.query, kv, scratch, p.pos,
                                uint32_t(s.tree.has_value()), p.depth, p.masks,
                                static_cast<const StepState *>(nullptr));
            p.merge.launch(list, p.rows * 32, 1, scratch, out, gate, stride, bytes, splits);
        } else if (sliding && bytes == 256u && !gate && p.rows > 24 && splits >= 128u) {
            // N2: fused 8-SG ordered SLM SWA attention wins at M>24 mature context (M=32, 128 splits).
            p.swa_slm.launch(list, p.rows * 8, 1, p.query, kv, out, gate, stride, p.pos, splits,
                             uint32_t(s.tree.has_value()), p.depth, p.masks,
                             static_cast<const StepState *>(nullptr));
        } else {
            p.decode.launch(list, p.rows * tiles_per_row, splits, p.query, kv, scratch, p.pos, bytes,
                            sliding, uint32_t(s.tree.has_value()), p.depth, p.masks,
                            static_cast<const StepState *>(nullptr));
            p.merge.launch(list, p.rows * 32, 1, scratch, out, gate, stride, bytes, splits);
        }
    } else {
        uint32_t base = sliding ? (std::max(p.pos, 2048u) - 2048) & ~15u : 0;
        uint32_t count = (s.end - base + 15) & ~15u;
        // Size for the whole reservation before recording the first local
        // layer. A later global layer in this list needs the full prefix and
        // must never replace a buffer referenced by earlier commands.
        reserve_prefill_tiles();
        p.pack.launch(list, count, 2, kv, scratch, p.tiles->data(), p.pos, p.rows, bytes, sliding, base);
        // N6: 16-row cooperative prefill FA2 (grid {2 KV groups, ceil(rows/16)}, WG 256).
        p.prefill.launch(list, 2, (p.rows + 15) / 16, p.query, p.tiles->data(), out, gate, stride, p.pos,
                         bytes, sliding, base, p.rows);
        if (p.staged) {
            uint32_t keep = std::min(ring_slots, p.rows), offset = (s.end - keep) % ring_slots;
            uint32_t first = std::min(keep, ring_slots - offset);
            scratch += size_t(p.rows - keep) * 1024;
            p.copy(list, kv + offset * 1024, scratch, first * 1024);
            if (first < keep)
                p.copy(list, kv, scratch + first * 1024, (keep - first) * 1024);
            p.staged = false;
        }
    }
    p.query = nullptr;
}

void KvCache::expand_step(ze_command_list_handle_t list, StepState *state) {
    impl_->expand.launch(list, 2, 1, state);
}
void KvCache::record_step(ze_command_list_handle_t list, uint32_t layer, uint32_t rows, uint32_t splits,
                          const StepState *state, const float *q, const float *k, const float *v,
                          float *prepared, float *output, uint32_t stride) {
    auto &p = *impl_;
    auto kv = p.layers.at(layer).buffer.data();
    auto bytes = slot_bytes(layer) / 4;
    uint32_t sliding = config.layer_is_local(layer);
    require(state && rows && rows <= kMaxTreeRows && splits && splits <= split_limit, "invalid step");
    p.prep.launch(list, 36, rows, q, k, v, prepared, kv, 0u, stride, bytes, sliding, 0u, Rows{}, state);
    if (sliding && bytes == 256u && rows > 24 && splits >= 128u) {
        p.swa_slm.launch(list, rows * 8, 1, prepared, kv, output,
                         static_cast<const float *>(nullptr), stride, 0u, splits, 0u, Rows{},
                         Ancestors{}, state);
    } else if (!sliding && bytes == 72u) {
        p.decode_g64.launch(list, rows * 2, splits, prepared, kv, p.scratch.data(), 0u, 0u, Rows{},
                            Ancestors{}, state);
        p.merge.launch(list, rows * 32, 1, p.scratch.data(), output,
                       static_cast<const float *>(nullptr), 4096u, bytes, splits);
    } else {
        p.decode.launch(list, rows * tiles_per_row, splits, prepared, kv, p.scratch.data(), 0u, bytes,
                        sliding, 0u, Rows{}, Ancestors{}, state);
        p.merge.launch(list, rows * 32, 1, p.scratch.data(), output,
                       static_cast<const float *>(nullptr), 4096u, bytes, splits);
    }
}
const uint64_t *KvCache::device_layer_table() const {
    // A failed growth can still have replaced a subset of the global buffers.
    if (impl_->table_dirty) {
        model::Commands commands(*impl_->ctx);
        impl_->upload_table(commands);
    }
    return static_cast<const uint64_t *>(impl_->layer_ptrs.data());
}
uint32_t KvCache::global_slot_words() const { return impl_->global_bytes / 4; }

void KvCache::publish_committed_tree_step(uint32_t layers, uint32_t pos, uint32_t m, uint32_t keep) {
    require(pos <= impl_->cap && m <= impl_->cap - pos && keep && keep <= m &&
                layers <= impl_->layers.size(), "unreserved KV round");
    for (uint32_t i = 0; i < layers; ++i) {
        const auto &s = impl_->layers[i];
        require(s.end == pos && !s.tree, "KV round position mismatch");
    }
    for (uint32_t i = 0; i < layers; ++i) {
        auto &s = impl_->layers[i];
        if (config.layer_is_local(i) && pos + m > ring_slots)
            s.oldest = std::max(s.oldest, pos + m - ring_slots);
        s.end = pos + keep;
    }
    impl_->query = nullptr;
}

void KvCache::publish_step(uint32_t layers, uint32_t pos, uint32_t rows, const WideTreePlan *tree) {
    require(pos <= impl_->cap && rows <= impl_->cap - pos && layers <= impl_->layers.size(),
            "unreserved KV replay");
    for (uint32_t i = 0; i < layers; ++i) {
        auto &s = impl_->layers.at(i);
        require(s.end == pos && !s.tree, "KV replay position mismatch");
        s.end += rows;
        if (config.layer_is_local(i) && s.end > ring_slots)
            s.oldest = std::max(s.oldest, s.end - ring_slots);
        if (tree)
            s.tree = *tree;
    }
}

void KvCache::compact_accepted_path(ze_command_list_handle_t list, uint32_t pos,
                                    std::span<const uint8_t> path, uint32_t keep) {
    auto &p = *impl_;
    require(list && !p.staged && keep <= path.size() && keep <= kMaxTreeRows && pos <= p.cap,
            "invalid KV path");
    Rows indices{};
    for (uint32_t r = 0; r < keep; ++r) {
        require(path[r] < kMaxTreeRows && (!r || path[r] > path[r - 1]), "unordered KV path");
        indices[r] = path[r];
    }
    for (const auto &s : p.layers)
        if (s.end) {
            require(s.tree && s.end - s.tree->m == pos, "KV layers disagree on tree position");
            for (uint32_t r = 0; r < keep; ++r)
                require(path[r] < s.tree->m && s.tree->parent[path[r]] == (r ? int(path[r - 1]) : -1),
                        "KV path is not an ancestor chain");
        }
    for (uint32_t i = 0; i < p.layers.size(); ++i) {
        auto &s = p.layers[i];
        if (!s.end)
            continue;
        if (keep && path[keep - 1] != keep - 1)
            p.compact.launch(list, 1, 1, s.buffer.data(), pos, uint32_t(config.layer_is_local(i)),
                             slot_bytes(i) / 4, indices, keep);
        s.end = pos + keep;
        s.tree.reset();
    }
    p.query = nullptr;
}

void KvCache::rollback(uint32_t n) {
    auto &p = *impl_;
    require(!p.staged, "finish local prefill before rollback");
    for (const auto &s : p.layers)
        if (s.end && n) {
            require(n <= s.end && (!s.tree || n <= s.end - s.tree->m), "invalid KV rollback");
            require(!s.oldest || n >= s.oldest + config.sliding_window,
                    "rollback exceeds retained SWA history");
        }
    for (auto &s : p.layers)
        if (s.end) {
            s.end = n;
            if (!n)
                s.oldest = 0;
            s.tree.reset();
        }
    p.query = nullptr;
}
} // namespace ce
