#pragma once

#include "ce/status.hpp"

#include <array>
#include <cstdint>

namespace ce {

inline constexpr uint64_t MiB = 1ULL << 20;
inline constexpr uint64_t GiB = 1ULL << 30;

struct WeightBudget {
    std::string_view name;
    uint64_t bytes;
};

// Replace these planning estimates with actual per-tensor byte totals at load time.
[[nodiscard]] std::array<WeightBudget, 4> glimmer_weight_budgets();

struct BudgetLimits {
    uint64_t free_vram = 0;
    uint64_t available_ram = 0;
    uint64_t vram_guard = 1536 * MiB;
    uint64_t ram_guard = 4 * GiB;
    uint64_t host_staging = 16 * MiB;
    uint64_t drafter = 1792 * MiB;
    uint64_t scratch = 256 * MiB;

    static constexpr uint64_t desktop_guard = 10 * GiB;
};

struct Admission {
    uint64_t reserved_vram; // Includes safety margin.
    uint64_t reserved_ram;
    uint64_t kv_per_slot;
    uint64_t max_slots;   // At requested context.
    uint64_t max_context; // Per slot at requested concurrency.
};

class BudgetPlanner {
public:
    explicit BudgetPlanner(BudgetLimits limits) : limits_(limits) {}
    [[nodiscard]] Result<Admission> admit(uint64_t weights, uint64_t slots, uint64_t context) const;

private:
    BudgetLimits limits_;
};

} // namespace ce
