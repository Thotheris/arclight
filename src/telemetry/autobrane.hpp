#pragma once

#include "ce/status.hpp"
#include "ce/telemetry.hpp"
#include <filesystem>
#if CE_ENABLE_TELEMETRY == 1
#include <vector>
#endif

namespace ce {
#if CE_ENABLE_TELEMETRY == 1
struct AutobraneLayerBank {
    uint32_t layer = 0;
    uint32_t count = 0;
    uint32_t dim = 0;
    std::vector<float> vectors; // [concept, feature], including widened BF16 and FP32 pooled rows
};

struct AutobraneBank {
    std::string reference_model_id;
    std::vector<std::string> concept_labels;
    std::vector<AutobraneLayerBank> layers;
};

struct LayerDriftMetrics {
    uint32_t layer = 0;
    double delta_ij_mean_abs = 0;
    double delta_ij_rms = 0;
    double mnn_at_k = 0;
    double linear_cka = 0;
    double ref_effective_rank = 0;
    double cand_effective_rank = 0;
    double mean_cosine_sim = 0;
    double min_cosine_sim = 0;
    uint64_t non_finite_count = 0; // Both inputs. Invalid layers have NaN metrics (JSON null).
};

struct AutobraneReport {
    uint32_t mnn_k = 0;
    std::vector<LayerDriftMetrics> layers;
};

Result<void> save_autobrane_bank(const std::filesystem::path &path, const AutobraneBank &bank);
Result<AutobraneBank> load_autobrane_bank(const std::filesystem::path &path);
Result<AutobraneReport> compare_against_frozen_bank(const AutobraneBank &ref_bf16,
                                                    const AutobraneBank &candidate, uint32_t mnn_k = 25);
std::string autobrane_report_to_json(const AutobraneReport &report);
#else
struct AutobraneLayerBank {};
struct AutobraneBank {};
struct LayerDriftMetrics {};
struct AutobraneReport {};
inline Result<void> save_autobrane_bank(const std::filesystem::path &, const AutobraneBank &) { return {}; }
inline Result<AutobraneBank> load_autobrane_bank(const std::filesystem::path &) { return AutobraneBank{}; }
inline Result<AutobraneReport> compare_against_frozen_bank(const AutobraneBank &, const AutobraneBank &,
                                                           uint32_t = 25) {
    return AutobraneReport{};
}
inline std::string autobrane_report_to_json(const AutobraneReport &) { return {}; }
#endif
} // namespace ce
