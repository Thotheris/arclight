#include "core/budget.hpp"
#include "ce/model_config.hpp"

#include <algorithm>
#include <limits>

namespace ce {
namespace {
constexpr auto model = MuseGlimmerConfig::glimmer_1_5_30b();
constexpr uint64_t global_per_token = model.global_kv_bytes_per_token(KvFormat::Q4_g64);
// Each slot owns complete SWA rings, including P8's five 8-head BF16 K/V rings.
constexpr uint64_t rings = model.local_swa_kv_bytes(model.sliding_window, KvFormat::BF16) +
                           5ULL * 8 * model.head_dim * 2 * 2 * model.sliding_window;

bool add(uint64_t& total, uint64_t bytes) {
    if (bytes > std::numeric_limits<uint64_t>::max() - total) return false;
    total += bytes;
    return true;
}
} // namespace

std::array<WeightBudget, 4> glimmer_weight_budgets() {
    constexpr auto norms = model.total_norm_params();
    constexpr auto quantized = model.total_lm_params() - norms;
    static_assert(quantized % 256 == 0);
    // 128 packed bytes + FP16 scale + BF16 correction per group. BF16 norms.
    constexpr auto qat = (quantized / 256) * 132 + 2 * norms;
    // Architecture §6 upper estimates include EXL3 metadata and embed/head policy.
    return {{{"FRAC_Q4_256", qat},
             {"EXL3 4.0", (152 * GiB + 9) / 10},
             {"EXL3 5.0", (186 * GiB + 9) / 10},
             {"EXL3 6.0", 43 * GiB / 2}}};
}

Result<Admission> BudgetPlanner::admit(uint64_t weights, uint64_t slots, uint64_t context) const {
    if (!weights || !slots || !context || context > model.max_position_embeddings)
        return Error::make(ErrorCode::InvalidArgument, "admission", "invalid weights, slots or context");

    uint64_t host = limits_.ram_guard;
    uint64_t fixed = limits_.vram_guard;
    if (!add(host, limits_.host_staging) || !add(fixed, weights) || !add(fixed, limits_.drafter) ||
        !add(fixed, limits_.scratch))
        return Error::make(ErrorCode::InvalidArgument, "budget", "byte count overflow");
    if (host > limits_.available_ram)
        return Error::make(ErrorCode::OutOfMemory, "RAM", "insufficient staging and OS reserve");

    // Canonical context is bounded above. Test division before multiplying by
    // the untrusted slot count, so even UINT64_MAX cannot wrap into admission.
    constexpr uint64_t max_ctx = model.max_position_embeddings;
    static_assert(global_per_token <= (UINT64_MAX - rings) / max_ctx);
    const uint64_t per_slot = rings + context * global_per_token;
    const uint64_t available = limits_.free_vram > fixed ? limits_.free_vram - fixed : 0;
    const uint64_t max_slots = available / per_slot;
    if (slots > max_slots)
        return Error::make(ErrorCode::OutOfMemory, "VRAM", "requested concurrency and context do not fit");
    return Admission{fixed + slots * per_slot, host, per_slot, max_slots,
                     std::min(max_ctx, (available / slots - rings) / global_per_token)};
}
} // namespace ce
