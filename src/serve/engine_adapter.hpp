#pragma once
#include "model/prefix_cache.hpp"
#include "serve/http_server.hpp"
#include <filesystem>
#include <mutex>
#include <shared_mutex>

namespace ce::serve {
struct ServeConfig {
    ServeLoadRequest model{"", "", "bf16", 23};
    std::string served_model_name;
    PrefixCacheConfig prefix;
    float tree_temp = 1.4f;
    uint32_t max_concurrent = 4, max_slot_context = 262144, prefill_chunk = 512;
    bool ze = false, suffix_copy = false;
#if CE_ENABLE_TELEMETRY
    std::string tap_socket;
#endif

    std::string model_id() const {
        if (!served_model_name.empty()) return served_model_name;
        auto dir = std::filesystem::path(model.checkpoint_path).lexically_normal();
        if (!dir.has_filename()) dir = dir.parent_path();
        return dir.filename().string();
    }
};

class ServeEngine final : public IServeEngine {
  public:
    explicit ServeEngine(ServeConfig);
    ~ServeEngine() override;
    bool is_loaded() const override;
    std::string model_id() const override;
    Result<void> load(const ServeLoadRequest &) override;
    Result<void> unload() override;
    Result<std::vector<uint32_t>> encode(std::string_view) const override;
    Result<std::string> decode(std::span<const int32_t>) const override;
    Result<ServeGenerateResult> generate(const ServeGenerateRequest &,
                                         const std::function<bool(const ServeTokenEvent &)> &) override;
    ServeDecisionsSnapshot decisions() const override;

  private:
    struct Model;
    mutable std::shared_mutex lifecycle_mutex;
    mutable std::mutex stats_mutex;
    ServeConfig config;
    ServeDecisionsSnapshot stats;
    std::unique_ptr<Model> model;
    uint64_t idle_bytes = 0;
};
} // namespace ce::serve
