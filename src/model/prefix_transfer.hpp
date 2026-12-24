#pragma once

#include "model/dflash2.hpp"
#include "model/kv_cache.hpp"
#include "model/prefix_cache.hpp"

namespace ce::model {
PrefixSnapshot capture_prefix(const PrefixFingerprint &, std::span<const uint32_t>, const KvCache &,
                              const DFlash2Drafter *);
void restore_prefix(PrefixSnapshot &&, KvCache &, DFlash2Drafter *, unsigned layers);
void restore_prefix(const PrefixSnapshot &, KvCache &, DFlash2Drafter *, unsigned layers);
} // namespace ce::model
