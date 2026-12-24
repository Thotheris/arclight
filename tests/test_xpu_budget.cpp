#include "core/budget.hpp"
#include "xpu/ze_memory.hpp"

#include <cstdlib>
#include <iostream>

namespace {
using namespace ce;
using namespace ce::ze;

static_assert(sizeof(ze_device_properties_t) == 368);
static_assert(offsetof(ze_device_properties_t, timerResolution) == 80);
static_assert(offsetof(ze_device_properties_t, name) == 112);
static_assert(offsetof(ze_device_memory_properties_t, totalSize) == 32);
static_assert(offsetof(ze_device_compute_properties_t, maxSharedLocalMemory) == 44);
static_assert(offsetof(ze_command_queue_group_properties_t, numQueues) == 32);
static_assert(offsetof(zes_mem_state_t, free) == 24);
static_assert(ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC == 0x1000b);
static_assert(ZES_STRUCTURE_TYPE_MEM_STATE == 0x1e);

#define CHECK(condition)                                                                                       \
    do {                                                                                                       \
        if (!(condition)) {                                                                                    \
            std::cerr << __FILE__ << ":" << __LINE__ << " failed: " #condition "\n";                           \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (false)

void test_admission() {
    const auto profiles = glimmer_weight_budgets();
    constexpr uint64_t expected[] = {14364686336, 16320875725, 19971597927, 23085449216};
    constexpr uint64_t full = 1048576;
    BudgetLimits limits{31 * GiB + 256 * MiB, 16 * GiB};
    for (size_t i = 0; i < profiles.size(); ++i) {
        CHECK(profiles[i].bytes == expected[i]);
        for (uint64_t slots : {1, 2, 4}) {
            const uint64_t ctx = full / slots;
            const uint64_t kv = 118 * MiB + 3744 * ctx;
            const uint64_t fixed = expected[i] + 3584 * MiB;
            auto plan = BudgetPlanner(limits).admit(expected[i], slots, ctx);
            CHECK(plan);
            CHECK(plan->kv_per_slot == kv);
            CHECK(plan->reserved_vram == fixed + slots * kv);
            CHECK(plan->reserved_ram == 4 * GiB + 16 * MiB);
            CHECK(plan->max_slots == (limits.free_vram - fixed) / kv);
            CHECK(plan->max_context >= ctx && plan->max_context <= full);
            BudgetLimits tight{plan->reserved_vram, plan->reserved_ram};
            auto exact = BudgetPlanner(tight).admit(expected[i], slots, ctx);
            CHECK(exact && exact->max_slots == slots && exact->max_context == ctx);
            --tight.free_vram;
            auto oom = BudgetPlanner(tight).admit(expected[i], slots, ctx);
            CHECK(!oom && oom.error().code == ErrorCode::OutOfMemory);
        }
    }
    limits.ram_guard = BudgetLimits::desktop_guard;
    limits.available_ram = 10 * GiB + 16 * MiB - 1;
    CHECK(!BudgetPlanner(limits).admit(expected[0], 1, full));
    ++limits.available_ram;
    CHECK(BudgetPlanner(limits).admit(expected[0], 1, full));
}

void test_refusals() {
    BudgetLimits limits{UINT64_MAX, UINT64_MAX};
    BudgetPlanner planner(limits);
    CHECK(!planner.admit(UINT64_MAX, 1, 1));
    CHECK(!planner.admit(GiB, UINT64_MAX, 1));
    CHECK(!planner.admit(GiB, 1, UINT64_MAX));
    CHECK(!planner.admit(GiB, 0, 1));
    CHECK(!planner.admit(GiB, 1, 0));
    CHECK(!planner.admit(0, 1, 1));
    limits.host_staging = UINT64_MAX;
    CHECK(!BudgetPlanner(limits).admit(GiB, 1, 1));
    limits.host_staging = 0;
    limits.scratch = UINT64_MAX;
    CHECK(!BudgetPlanner(limits).admit(GiB, 1, 1));
    CHECK(!BudgetPlanner({GiB, 16 * GiB}).admit(GiB, 1, 1));

    SlabAllocator pool(nullptr);
    CHECK(!pool.allocate(UINT64_MAX));
    CHECK(!pool.allocate(1, 3));
    CHECK(!pool.allocate(0));
    CHECK(!pool.allocate(1, 1ULL << 63));
    CHECK(pool.slab_count() == 0);
}

void test_loader() {
    CHECK(setenv("CE_ZE_LOADER_PATH", "/dev/null/missing-level-zero.so", 1) == 0);
    auto missing = ZeLoader::open();
    CHECK(!missing && missing.error().code == ErrorCode::IoError);
    // An existing DSO with no Level Zero symbols must fail before zeInit.
    CHECK(setenv("CE_ZE_LOADER_PATH", "libc.so.6", 1) == 0);
    auto incomplete = ZeLoader::open();
    CHECK(!incomplete && incomplete.error().field == "zeInit");
}
} // namespace

int main() {
    test_admission();
    test_refusals();
    test_loader();
}
