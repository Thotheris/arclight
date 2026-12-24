#pragma once

#include "xpu/ze_loader.hpp"

#include <optional>
#include <vector>

namespace ce::ze {

struct ZeDevice {
    ze_driver_handle_t driver{};
    ze_device_handle_t handle{};
    ze_api_version_t version{};
    ze_device_properties_t properties{};
    ze_device_compute_properties_t compute{};
    uint64_t vram_bytes{};
    uint64_t l2_bytes{};
    uint32_t reported_bus_width{}; // BMG-G31 reports 64 instead of 256. Never derive bandwidth.
    uint32_t compute_group{};
    std::optional<uint32_t> copy_group;
    std::vector<ze_command_queue_group_properties_t> groups;
    std::vector<ze_driver_extension_properties_t> extensions;
    Extensions functions{};

    [[nodiscard]] uint64_t xe_cores() const;
    [[nodiscard]] uint64_t eus() const;
    [[nodiscard]] bool advertises(std::string_view name) const;
};

struct VramState {
    uint64_t free{};
    uint64_t total{};
};

// Root device handles are borrowed from the driver. Buffers retain the context,
// which owns queues and the loader until the last allocation is released.
class ZeContext {
public:
    static Result<std::shared_ptr<ZeContext>> create(std::shared_ptr<ZeLoader> loader);
    ~ZeContext();
    ZeContext(const ZeContext&) = delete;
    ZeContext& operator=(const ZeContext&) = delete;

    [[nodiscard]] const ZeLoader& api() const { return *loader_; }
    [[nodiscard]] const ZeDevice& device() const { return device_; }
    [[nodiscard]] ze_context_handle_t handle() const { return context_; }
    [[nodiscard]] ze_command_list_handle_t immediate() const { return immediate_; }
    [[nodiscard]] ze_command_queue_handle_t queue() const { return queue_; }
    [[nodiscard]] ze_command_queue_handle_t copy_queue() const { return copy_; }
    [[nodiscard]] std::optional<VramState> sysman_vram() const;

private:
    explicit ZeContext(std::shared_ptr<ZeLoader> loader) : loader_(std::move(loader)) {}
    std::shared_ptr<ZeLoader> loader_;
    ZeDevice device_;
    ze_context_handle_t context_{};
    ze_command_list_handle_t immediate_{};
    ze_command_queue_handle_t queue_{};
    ze_command_queue_handle_t copy_{};
};

// Device-wide memory query without creating a context or queues.
[[nodiscard]] std::optional<VramState> idle_vram(const ZeLoader&);

struct GpuTelemetry {
    std::optional<double> mhz, board_watts, package_c, vram_c;
};

[[nodiscard]] GpuTelemetry read_gpu_telemetry(uint32_t device_id = 0xe223);
[[nodiscard]] Error ze_error(std::string_view operation, ze_result_t code);

} // namespace ce::ze
