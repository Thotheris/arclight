#include "model/session_pool.hpp"

#include <stdexcept>

namespace ce {
namespace {
Error invalid(const char *message) {
    return Error::make(ErrorCode::InvalidArgument, "SessionPool", message);
}
Error exhausted(const char *message) {
    return Error::make(ErrorCode::OutOfMemory, "SessionPool", message);
}
// KvCache uses exceptions for driver and shape errors.
template <typename F> auto attempt(F operation) -> decltype(operation()) {
    try {
        return operation();
    } catch (const Error &e) {
        return e;
    } catch (const std::invalid_argument &e) {
        return invalid(e.what());
    } catch (const std::bad_alloc &) {
        return exhausted("host allocation failed");
    }
}
} // namespace

SessionPool::SessionPool(std::shared_ptr<ze::ZeContext> ctx, SessionPoolConfig cfg)
    : ctx_(std::move(ctx)), config_(cfg) {
    if (!ctx_ || !cfg.max_sessions || !cfg.initial_cap ||
        cfg.initial_cap > cfg.max_context_per_session ||
        cfg.max_context_per_session > KvCache::context_limit)
        throw std::invalid_argument("invalid session pool configuration");
}

PoolStats SessionPool::usage() const {
    PoolStats s;
    for (const auto &[id, slot] : slots_) {
        if (slot.cache) {
            ++s.active_sessions;
            s.allocated_kv_bytes += slot.cache->allocated_kv_bytes();
        } else {
            ++s.offloaded_sessions;
        }
    }
    s.budget_bytes = config_.vram_kv_budget_bytes;
    if (!s.budget_bytes) {
        if (auto state = ctx_->sysman_vram())
            s.budget_bytes = std::min(state->total, s.allocated_kv_bytes + state->free);
    }
    return s;
}

PoolStats SessionPool::stats() const {
    std::lock_guard lock(mutex_);
    return usage();
}

Result<void> SessionPool::admit(uint32_t cap, const KvCache *replacing, uint32_t rows) const {
    auto s = usage();
    if (!replacing && s.active_sessions >= config_.max_sessions)
        return exhausted("no free resident slots");
    const auto siblings = s.allocated_kv_bytes - (replacing ? replacing->allocated_kv_bytes() : 0);
    auto needed = replacing ? replacing->allocated_kv_bytes(cap)
                            : kv_bytes_for_slot(config_.global_format, cap);
    // The configured budget covers persistent KV. With live admission, also
    // check transient device space for either layer replacement or scratch.
    if (!config_.vram_kv_budget_bytes) {
        uint64_t extra = KvCache::decode_scratch_bytes;
        if (replacing) {
            extra = replacing->extra_scratch_bytes(rows);
            if (cap > replacing->capacity())
                extra = std::max(extra, uint64_t(replacing->capacity()) * replacing->slot_bytes(3));
        }
        needed += extra;
    }
    if (siblings > s.budget_bytes || needed > s.budget_bytes - siblings)
        return exhausted("insufficient KV budget or unavailable Sysman memory counters");
    return {};
}

Result<uint64_t> SessionPool::create_session(uint32_t initial, uint32_t limit) {
    std::lock_guard lock(mutex_);
    if (!limit)
        limit = config_.max_context_per_session;
    if (!initial)
        initial = std::min(config_.initial_cap, limit);
    if (initial > limit || limit > config_.max_context_per_session)
        return invalid("invalid session capacity");
    return attempt([&]() -> Result<uint64_t> {
        if (auto r = admit(initial); !r)
            return r.error();
        auto cache = std::make_unique<KvCache>(ctx_, config_.global_format, initial, initial);
        slots_.emplace(next_id_, Slot{initial, limit, std::move(cache)});
        return next_id_++;
    });
}

Result<void> SessionPool::destroy_session(uint64_t id) {
    std::lock_guard lock(mutex_);
    if (!slots_.erase(id))
        return invalid("unknown session");
    return {};
}

Result<KvCache *> SessionPool::get_kv(uint64_t id) {
    std::lock_guard lock(mutex_);
    auto it = slots_.find(id);
    if (it == slots_.end() || !it->second.cache)
        return invalid("session is not resident");
    return it->second.cache.get();
}

Result<void> SessionPool::reserve_session(uint64_t id, uint32_t end, uint32_t rows) {
    std::lock_guard lock(mutex_);
    auto it = slots_.find(id);
    if (it == slots_.end() || !it->second.cache || rows > end)
        return invalid("invalid session reservation");
    auto &slot = it->second;
    if (end > slot.limit)
        return exhausted("session context limit exceeded");
    return attempt([&]() -> Result<void> {
        const auto next = KvCache::growth_capacity(slot.cache->capacity(), end, slot.limit);
        if (next > slot.cache->capacity() || slot.cache->extra_scratch_bytes(rows)) {
            if (auto r = admit(next, slot.cache.get(), rows); !r)
                return r;
        }
        slot.cache->reserve_admitted(end, rows, next);
        return {};
    });
}

Result<KvSnapshot> SessionPool::offload_session(uint64_t id) {
    std::lock_guard lock(mutex_);
    auto it = slots_.find(id);
    if (it == slots_.end() || !it->second.cache)
        return invalid("session is not resident");
    return attempt([&]() -> Result<KvSnapshot> {
        auto snap = it->second.cache->export_snapshot();
        it->second.cache.reset();
        return snap;
    });
}

Result<void> SessionPool::reload_session(uint64_t id, const KvSnapshot &snap) {
    std::lock_guard lock(mutex_);
    auto it = slots_.find(id);
    if (it == slots_.end() || it->second.cache)
        return invalid("session is not offloaded");
    auto &slot = it->second;
    return attempt([&]() -> Result<void> {
        KvCache::validate_snapshot(snap, config_.global_format, slot.limit);
        const auto cap = KvCache::growth_capacity(slot.initial, snap.seq_len, slot.limit);
        if (auto r = admit(cap); !r)
            return r;
        auto cache = std::make_unique<KvCache>(ctx_, config_.global_format, cap, cap);
        cache->import_snapshot(snap);
        slot.cache = std::move(cache);
        return {};
    });
}
} // namespace ce
