#include "ce/model_config.hpp"
#include "ce/quant_backend.hpp"
#include "ce/telemetry.hpp"

#include "core/budget.hpp"
#include "core/manifest.hpp"
#include "xpu/ze_memory.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <map>

namespace {

constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

void print_kv_row(const ce::MuseGlimmerConfig& cfg, uint64_t ctx_tokens, const char* label) {
    const uint64_t bf16 = cfg.kv_cache_bytes(ctx_tokens, ce::KvFormat::BF16);
    const uint64_t fp8 = cfg.kv_cache_bytes(ctx_tokens, ce::KvFormat::FP8_E4M3);
    const uint64_t q4_hybrid = cfg.kv_cache_bytes(ctx_tokens, ce::KvFormat::BF16, ce::KvFormat::Q4_gs32);
    const uint64_t q4_g64_rot = cfg.rotated_q4_g64_kv_bytes(ctx_tokens);

    std::cout << "  " << std::left << std::setw(6) << label
              << std::right
              << std::setw(12) << std::fixed << std::setprecision(2) << (bf16 / kMiB) << " MiB"
              << std::setw(12) << (fp8 / kMiB) << " MiB"
              << std::setw(12) << (q4_hybrid / kMiB) << " MiB"
              << std::setw(12) << (q4_g64_rot / kMiB) << " MiB"
              << "  (" << std::setprecision(2) << (q4_g64_rot / kGiB) << " GiB)\n";
}

uint64_t available_ram() {
    std::ifstream info("/proc/meminfo");
    std::string key;
    while (info >> key) {
        if (key == "MemAvailable:") {
            std::string units;
            uint64_t value;
            if (info >> value >> units && units == "kB" && value <= UINT64_MAX / 1024) return value * 1024;
            break;
        }
        info.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0;
}

void print_extensions(const ce::ze::ZeDevice& d) {
    std::cout << "Driver extensions (" << d.extensions.size() << ")\n";
    for (const auto& ext : d.extensions)
        std::cout << "  " << std::string_view(ext.name, strnlen(ext.name, sizeof(ext.name)))
                  << " " << (ext.version >> 16) << "." << (ext.version & 0xffff) << "\n";

    const auto& f = d.functions;
    auto feature = [&](std::string_view name, bool resolved) {
        std::cout << "  " << name << "  "
                  << (!d.advertises(name) ? "not advertised" : resolved ? "available" : "missing entry points")
                  << "\n";
    };
    std::cout << "Extension availability\n";
    feature("ZE_extension_record_replay_graph",
            f.zeGraphCreateExt && f.zeCommandListBeginGraphCaptureExt && f.zeCommandListEndGraphCaptureExt &&
            f.zeGraphInstantiateExt && f.zeCommandListAppendGraphExt && f.zeGraphDestroyExt &&
            f.zeExecutableGraphDestroyExt);
    feature("ZE_experimental_mutable_command_list",
            f.zeCommandListGetNextCommandIdExp && f.zeCommandListUpdateMutableCommandsExp);
    feature("ZE_experimental_immediate_command_list_append", f.zeCommandListImmediateAppendCommandListsExp);
    feature("ZE_extension_cache_reservation", f.zeDeviceReserveCacheExt && f.zeDeviceSetCacheAdviceExt);
    feature("ZEX_counter_based_event", f.zexCounterBasedEventCreate2 && f.zexEventGetDeviceAddress);
    // These two are pNext descriptors and need no additional exports.
    feature("ZE_experimental_event_pool_counter_based", true);
    feature("ZE_extension_memory_compression_hints", true);
}

void print_plan(uint64_t free_vram) {
    ce::BudgetLimits limits{free_vram, available_ram()};
    if (std::getenv("DISPLAY") || std::getenv("WAYLAND_DISPLAY"))
        limits.ram_guard = ce::BudgetLimits::desktop_guard;
    ce::BudgetPlanner planner(limits);
    std::cout << "Muse Glimmer + DBlaze-P8, rotated Q4_g64 (EXL3 weight estimates)\n"
              << "  VRAM budget " << free_vram / kGiB << " GiB, guard " << limits.vram_guard / kGiB
              << " GiB, available RAM " << limits.available_ram / kGiB << " GiB, OS guard "
              << limits.ram_guard / kGiB << " GiB\n";
    for (auto profile : ce::glimmer_weight_budgets()) {
        std::cout << "  " << profile.name << " (" << profile.bytes / kGiB << " GiB)\n";
        for (uint64_t slots : {1, 2, 4}) {
            const auto context = (1ULL << 20) / slots;
            std::cout << "    " << slots << " x " << context << "  ";
            auto plan = planner.admit(profile.bytes, slots, context);
            if (plan)
                std::cout << "admit " << plan->reserved_vram / kGiB << " GiB including guard, max slots "
                          << plan->max_slots << ", max context/slot " << plan->max_context;
            else
                std::cout << "refuse " << plan.error().format();
            std::cout << "\n";
        }
    }
}

int inspect_checkpoint(const char* path) {
    auto manifest = ce::Manifest::open(path);
    if (!manifest) {
        std::cerr << manifest.error().format() << "\n";
        return 1;
    }
    const auto& m = *manifest;
    std::cout << "Checkpoint " << path << "\nFormat " << m.format_name()
              << "\nText LM " << m.text.size() << " tensors, " << m.text_bytes << " bytes"
              << "\nVision (excluded) " << m.vision_count << " tensors, " << m.vision_bytes << " bytes"
              << "\nEstimated active weight read/token " << m.active_bytes << " bytes ("
              << m.active_bytes / 1e9 << " GB)\nText matrix histogram\n";
    std::map<std::pair<double, std::string_view>, size_t> counts;
    if (!m.qat.empty()) counts[{4.125, "FRAC_Q4_256"}] = m.qat.size();
    for (const auto& [name, layer] : m.exl3)
        ++counts[{layer.bpw(), ce::exl3_codebook_name(layer.codebook)}];
    for (const auto& [name, t] : m.text)
        if (t.shape.size() == 2 && (t.dtype == "BF16" || (t.dtype == "F16" && name.ends_with(".weight"))))
            ++counts[{16, t.dtype}];
    for (const auto& [kind, count] : counts)
        std::cout << "  " << kind.first << " bpw " << kind.second << "  " << count << "\n";
    return 0;
}

int inspect_live(bool probe) {
    using namespace ce::ze;
    auto loader = ZeLoader::open();
    if (!loader) {
        std::cout << "\nLevel Zero unavailable: " << loader.error().format() << "\n";
        return loader.error().code == ce::ErrorCode::IoError ? 0 : 1;
    }
    auto ctx = ZeContext::create(*loader);
    if (!ctx) {
        std::cerr << ctx.error().format() << "\n";
        return 1;
    }
    const auto& d = (*ctx)->device();
    const auto& p = d.properties;
    std::cout << "\nLevel Zero " << (d.version >> 16) << "." << (d.version & 0xffff) << "  "
              << std::string_view(p.name, strnlen(p.name, sizeof(p.name))) << " (" << std::hex
              << p.vendorId << ":" << p.deviceId << std::dec << ")\n"
              << "  " << d.xe_cores() << " Xe cores, " << d.eus() << " EUs, " << d.compute.maxSharedLocalMemory / 1024
              << " KiB SLM, " << d.l2_bytes / kMiB << " MiB L2, timer " << p.timerResolution << " ns\n"
              << "  VRAM " << d.vram_bytes / kGiB << " GiB, max allocation " << p.maxMemAllocSize / kGiB << " GiB\n"
              << "  maxBusWidth " << d.reported_bus_width
              << " bits (unreliable on BMG-G31, 64 reported vs 256 physical, excluded from bandwidth)\n";
    for (size_t i = 0; i < d.groups.size(); ++i) {
        const auto& group = d.groups[i];
        std::cout << "  cqg[" << i << "] " << group.numQueues << " queues, flags 0x" << std::hex
                  << group.flags << std::dec;
        if (i == d.compute_group) std::cout << " compute+copy immediate and regular";
        if (i == d.copy_group) std::cout << " dedicated BCS copy";
        std::cout << "\n";
    }
    print_extensions(d);
    auto sensors = read_gpu_telemetry(p.deviceId);
    auto reading = [](std::string_view name, std::optional<double> value, std::string_view unit) {
        std::cout << "  " << name << " ";
        if (value) std::cout << *value << " " << unit;
        else std::cout << "unavailable";
        std::cout << "\n";
    };
    std::cout << "Linux GPU sensors\n";
    reading("GPU", sensors.mhz, "MHz");
    reading("Board", sensors.board_watts, "W");
    reading("Package", sensors.package_c, "°C");
    reading("VRAM", sensors.vram_c, "°C");

    const auto vram = (*ctx)->sysman_vram();
    if (!vram) {
        std::cout << "Sysman unavailable (legacy drivers may require ZES_ENABLE_SYSMAN=1). "
                     "Free VRAM unknown, skipping heap probe and refusing admission.\n";
        return 0;
    }
    std::cout << "Sysman free VRAM " << vram->free / kGiB << " of " << vram->total / kGiB << " GiB\n";
    uint64_t free = std::min(vram->free, d.vram_bytes);
    if (probe) {
        // Leave headroom throughout probing. If allocation fails early, use
        // only the proven capacity as the new upper bound for admission.
        const auto guard = ce::BudgetLimits{}.vram_guard;
        const auto ceiling = free > guard ? free - guard : 0;
        auto cap = probe_real_vram_cap(*ctx, ceiling);
        if (!cap) {
            std::cerr << cap.error().format() << "\n";
            return 1;
        }
        std::cout << "Real-heap probe held " << *cap / kGiB << " GiB (safe limit "
                  << ceiling / kGiB << " GiB), released all buffers\n";
        if (*cap < ceiling) free = *cap;
    }
    print_plan(free);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string_view(argv[1]) == "--checkpoint") return inspect_checkpoint(argv[2]);
    bool live = false, probe = false;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--live") live = true;
        else if (arg == "--probe-heap") probe = true;
        else {
            std::cerr << "Usage: arclight-inspect [--live [--probe-heap] | --checkpoint <dir>]\n";
            return 2;
        }
    }
    const ce::MuseGlimmerConfig cfg = ce::MuseGlimmerConfig::glimmer_1_5_30b();
    const ce::Result<void> status = cfg.validate_glimmer_1_5_30b();
    if (!status) {
        std::cerr << "Config validation failed: " << status.error().format() << "\n";
        return 1;
    }

    std::cout << "arclight-inspect (Phase 0.1 — backend-free contracts)\n";
    std::cout << "Build mode: " << (ce::kTelemetryCompiledIn ? "diagnostic" : "release")
              << " (CE_ENABLE_TELEMETRY=" << (ce::kTelemetryCompiledIn ? 1 : 0) << ")\n";
    std::cout << "Default live tap blocks: [";
    for (size_t i = 0; i < ce::kDefaultLiveBlocks.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << ce::kDefaultLiveBlocks[i];
    }
    std::cout << "]\n\n";

    std::cout << "Muse Glimmer 1.5 30B Geometry (text-only LM):\n";
    std::cout << "  layers:           " << cfg.num_hidden_layers
              << " (" << cfg.num_local_layers() << " local SWA-" << cfg.sliding_window
              << " RoPE theta=" << std::fixed << std::setprecision(1) << cfg.rope_theta
              << ", " << cfg.num_global_layers() << " global NoPE)\n";
    std::cout << "  hidden_size:      " << cfg.hidden_size << "\n";
    std::cout << "  intermediate:     " << cfg.intermediate_size << "\n";
    std::cout << "  heads (Q/KV/dim): " << cfg.num_attention_heads << " / "
              << cfg.num_key_value_heads << " / " << cfg.head_dim
              << " (GQA " << cfg.gqa_ratio() << ":1, q_dim=" << cfg.q_dim()
              << ", kv_dim=" << cfg.kv_dim() << ")\n";
    std::cout << "  vocab_size:       " << cfg.vocab_size
              << " (untied embed_tokens & lm_head)\n";
    std::cout << "  max_pos_emb:      " << cfg.max_position_embeddings << "\n";
    std::cout << "  norms:            rms_eps=" << std::scientific << std::setprecision(0)
              << cfg.rms_norm_eps << ", post_eps=" << cfg.post_norm_eps
              << " (3 variants: scaleless, 1+w, final w)\n";
    std::cout << "  qk_scale_factor:  " << std::fixed << std::setprecision(2) << cfg.qk_scale_factor
              << " (Q only; combined SDPA scale=" << std::setprecision(8)
              << cfg.combined_q_sdpa_scale() << ")\n";
    std::cout << "  logit_softcap:    " << std::setprecision(1) << cfg.final_logit_softcapping
              << " * tanh((logits * " << std::setprecision(17) << cfg.output_multiplier
              << ") / " << std::setprecision(1) << cfg.final_logit_softcapping << ")\n\n";

    std::cout << "Parameter Census (text-only LM):\n";
    std::cout << "  embed_tokens:         " << cfg.embed_params() << "\n";
    std::cout << "  lm_head:              " << cfg.lm_head_params() << "\n";
    std::cout << "  52x attn linear:      " << (static_cast<uint64_t>(cfg.num_hidden_layers) * cfg.per_layer_attn_params()) << "\n";
    std::cout << "  52x mlp linear:       " << (static_cast<uint64_t>(cfg.num_hidden_layers) * cfg.per_layer_mlp_params()) << "\n";
    std::cout << "  209x RMSNorm weights: " << cfg.total_norm_params() << "\n";
    std::cout << "  active linear/tok:    " << cfg.active_linear_params_per_token() << "\n";
    std::cout << "  total LM params:      " << cfg.total_lm_params() << "\n\n";

    std::cout << "KV Cache Memory Table (batch=1):\n";
    std::cout << "  " << std::left << std::setw(6) << "Ctx"
              << std::right
              << std::setw(16) << "BF16 (unif)"
              << std::setw(16) << "FP8 (unif)"
              << std::setw(16) << "Q4_gs32 hyb"
              << std::setw(16) << "Q4_g64 rot"
              << "\n";
    print_kv_row(cfg, 4096,    "4K");
    print_kv_row(cfg, 32768,   "32K");
    print_kv_row(cfg, 131072,  "128K");
    print_kv_row(cfg, 1048576, "1M");

    return live ? inspect_live(probe) : 0;
}
