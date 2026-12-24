#pragma once

#include "model/kv_cache.hpp"

#include <map>
#include <mutex>

namespace ce {

// Physical KV payload. Each local layer also needs the speculative margin,
// even for a short prefix. Command scratch and DPAS tiles are separate.
[[nodiscard]] constexpr uint64_t kv_bytes_for_slot(KvFormat format, uint32_t cap) {
    constexpr auto cfg = MuseGlimmerConfig::glimmer_1_5_30b();
    constexpr auto local = cfg.num_local_layers() * cfg.kv_elements_per_layer_token() *
                           KvCache::ring_slots * sizeof(uint16_t);
    return local + cfg.global_kv_bytes(cap, format);
}

struct SessionPoolConfig {
    KvFormat global_format = KvFormat::Q4_g64;
    uint32_t max_sessions = 4;
    uint32_t initial_cap = 4096;
    uint32_t max_context_per_session = 262144;
    uint64_t vram_kv_budget_bytes = 0;
};

struct SessionHandle {
    uint64_t id = 0;
};

struct PoolStats {
    uint32_t active_sessions = 0, offloaded_sessions = 0;
    uint64_t allocated_kv_bytes = 0, budget_bytes = 0;
};

// One scheduler owns each borrowed cache. Drain its commands and retire
// recorded graphs before growth, offload or destruction. The pool serializes
// membership and admission, callers serialize use of a given session.
class SessionPool {
  public:
    explicit SessionPool(std::shared_ptr<ze::ZeContext>, SessionPoolConfig = {});
    Result<uint64_t> create_session(uint32_t initial_cap = 0, uint32_t max_cap = 0);
    Result<void> destroy_session(uint64_t id);
    // Borrowed until offload/destroy. Only reserve_session can raise capacity.
    Result<KvCache *> get_kv(uint64_t id);
    Result<void> reserve_session(uint64_t id, uint32_t end_pos, uint32_t prefill_rows = 0);
    // Offload releases a resident slot. The caller owns the only host copy.
    Result<KvSnapshot> offload_session(uint64_t id);
    Result<void> reload_session(uint64_t id, const KvSnapshot &);
    [[nodiscard]] PoolStats stats() const;

  private:
    struct Slot {
        uint32_t initial, limit;
        std::unique_ptr<KvCache> cache;
    };
    PoolStats usage() const;
    Result<void> admit(uint32_t cap, const KvCache *replacing = nullptr, uint32_t rows = 0) const;

    std::shared_ptr<ze::ZeContext> ctx_;
    SessionPoolConfig config_;
    mutable std::mutex mutex_;
    std::map<uint64_t, Slot> slots_;
    uint64_t next_id_ = 1;
};
} // namespace ce
