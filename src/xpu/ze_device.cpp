#include "xpu/ze_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <thread>

namespace ce::ze {

Error ze_error(std::string_view operation, ze_result_t code) {
    std::ostringstream message;
    message << "Level Zero result 0x" << std::hex << code;
    const bool oom = code == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY || code == ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY;
    return Error::make(oom ? ErrorCode::OutOfMemory : ErrorCode::DeviceError, operation, message.str());
}

namespace {
template <class T, class Function, class... Args>
Result<std::vector<T>> enumerate(std::string_view name, T initial, Function query, Args... args) {
    uint32_t count = 0;
    if (auto rc = query(args..., &count, nullptr)) return ze_error(name, rc);
    std::vector<T> values(count, initial);
    if (count) {
        if (auto rc = query(args..., &count, values.data())) return ze_error(name, rc);
        if (count > values.size()) return Error::make(ErrorCode::DeviceError, name, "enumeration changed");
        values.resize(count);
    }
    return values;
}

template <class T> T tagged(ze_structure_type_t type) {
    T value{};
    value.stype = type;
    return value;
}

Result<ZeDevice> discover(const ZeLoader& api) {
    if (auto rc = api.zeInit(ZE_INIT_FLAG_GPU_ONLY)) return ze_error("zeInit", rc);
    auto drivers = enumerate("zeDriverGet", ze_driver_handle_t{}, api.zeDriverGet);
    if (!drivers) return drivers.error();

    ZeDevice d;
    int best = -1;
    for (auto driver : *drivers) {
        auto devices = enumerate("zeDeviceGet", ze_device_handle_t{}, api.zeDeviceGet, driver);
        if (!devices) return devices.error();
        for (auto device : *devices) {
            // The original properties tag gives nanoseconds per tick. The 1.2 tag gives Hz.
            auto p = tagged<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES);
            if (auto rc = api.zeDeviceGetProperties(device, &p)) return ze_error("zeDeviceGetProperties", rc);
            if (p.type != ZE_DEVICE_TYPE_GPU || p.vendorId != 0x8086) continue;
            int score = 2 * (p.deviceId == 0xe223) + !(p.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED);
            if (score <= best) continue;
            best = score;
            d.driver = driver;
            d.handle = device;
            d.properties = p;
        }
    }
    if (!d.handle) return Error::make(ErrorCode::DeviceError, "zeDeviceGet", "no Intel GPU");
    if (auto rc = api.zeDriverGetApiVersion(d.driver, &d.version)) return ze_error("zeDriverGetApiVersion", rc);
    auto extensions = enumerate("zeDriverGetExtensionProperties", ze_driver_extension_properties_t{},
                                api.zeDriverGetExtensionProperties, d.driver);
    if (!extensions) return extensions.error();
    d.extensions = std::move(*extensions);
    d.functions = api.resolve(d.driver);

    d.compute.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
    if (auto rc = api.zeDeviceGetComputeProperties(d.handle, &d.compute))
        return ze_error("zeDeviceGetComputeProperties", rc);
    auto memory = enumerate("zeDeviceGetMemoryProperties",
                            tagged<ze_device_memory_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES),
                            api.zeDeviceGetMemoryProperties, d.handle);
    if (!memory) return memory.error();
    // Allocations use ordinal zero. Never combine disjoint heaps for admission.
    if (memory->empty() || !memory->front().totalSize)
        return Error::make(ErrorCode::DeviceError, "VRAM", "empty memory heap");
    d.vram_bytes = memory->front().totalSize;
    d.reported_bus_width = memory->front().maxBusWidth;
    auto caches = enumerate("zeDeviceGetCacheProperties",
                            tagged<ze_device_cache_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES),
                            api.zeDeviceGetCacheProperties, d.handle);
    if (!caches) return caches.error();
    for (const auto& cache : *caches)
        d.l2_bytes = std::max(d.l2_bytes, cache.cacheSize);

    auto groups =
        enumerate("zeDeviceGetCommandQueueGroupProperties",
                  tagged<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES),
                  api.zeDeviceGetCommandQueueGroupProperties, d.handle);
    if (!groups) return groups.error();
    d.groups = std::move(*groups);
    constexpr auto compute = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE;
    constexpr auto copy = ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
    std::optional<uint32_t> compute_group;
    for (uint32_t i = 0; i < d.groups.size(); ++i) {
        const auto& group = d.groups[i];
        if (!group.numQueues) continue;
        auto flags = group.flags & (compute | copy);
        if (!compute_group && flags == (compute | copy)) compute_group = i;
        if (!d.copy_group && flags == copy) d.copy_group = i;
    }
    if (!compute_group) return Error::make(ErrorCode::DeviceError, "queues", "missing compute+copy group");
    d.compute_group = *compute_group;
    return d;
}
} // namespace

bool ZeDevice::advertises(std::string_view name) const {
    return std::any_of(extensions.begin(), extensions.end(), [&](const auto& ext) {
        return name == std::string_view(ext.name, strnlen(ext.name, sizeof(ext.name)));
    });
}

uint64_t ZeDevice::xe_cores() const { return uint64_t(properties.numSlices) * properties.numSubslicesPerSlice; }

uint64_t ZeDevice::eus() const { return xe_cores() * properties.numEUsPerSubslice; }

Result<std::shared_ptr<ZeContext>> ZeContext::create(std::shared_ptr<ZeLoader> loader) {
    if (!loader) return Error::make(ErrorCode::InvalidArgument, "loader", "null loader");
    auto device = discover(*loader);
    if (!device) return device.error();
    auto ctx = std::shared_ptr<ZeContext>(new ZeContext(loader));
    ctx->device_ = std::move(*device);
    const auto& d = ctx->device_;
    const ze_context_desc_t desc{ZE_STRUCTURE_TYPE_CONTEXT_DESC, nullptr, 0};
    if (auto rc = loader->zeContextCreate(d.driver, &desc, &ctx->context_))
        return ze_error("zeContextCreate", rc);
    if (!ctx->context_) return Error::make(ErrorCode::DeviceError, "zeContextCreate", "null context");
    ze_command_queue_desc_t queue{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                                  nullptr,
                                  d.compute_group,
                                  0,
                                  0,
                                  ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                  ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
    if (auto rc = loader->zeCommandQueueCreate(ctx->context_, d.handle, &queue, &ctx->queue_))
        return ze_error("zeCommandQueueCreate", rc);
    if (auto rc = loader->zeCommandListCreateImmediate(ctx->context_, d.handle, &queue, &ctx->immediate_))
        return ze_error("zeCommandListCreateImmediate", rc);
    if (d.copy_group) {
        queue.ordinal = *d.copy_group;
        if (auto rc = loader->zeCommandQueueCreate(ctx->context_, d.handle, &queue, &ctx->copy_))
            return ze_error("zeCommandQueueCreate (copy)", rc);
    }
    if (!ctx->queue_ || !ctx->immediate_ || (d.copy_group && !ctx->copy_))
        return Error::make(ErrorCode::DeviceError, "queues", "unexpected null Level Zero handle");
    return ctx;
}

ZeContext::~ZeContext() {
    if (copy_) loader_->zeCommandQueueDestroy(copy_);
    if (immediate_) loader_->zeCommandListDestroy(immediate_);
    if (queue_) loader_->zeCommandQueueDestroy(queue_);
    if (context_) loader_->zeContextDestroy(context_);
}

static std::optional<VramState> module_memory(const ZeLoader& a, zes_device_handle_t target) {
    if (!a.zesDeviceEnumMemoryModules || !a.zesMemoryGetState) return {};
    if (!target) return {};
    auto modules =
        enumerate("zesDeviceEnumMemoryModules", zes_mem_handle_t{}, a.zesDeviceEnumMemoryModules, target);
    if (!modules || modules->empty()) return {};
    VramState total;
    for (auto module : *modules) {
        zes_mem_state_t state{};
        state.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
        if (a.zesMemoryGetState(module, &state) || state.free > state.size ||
            state.size > UINT64_MAX - total.total)
            return {};
        total.total += state.size;
        total.free += state.free;
    }
    return total;
}

std::optional<VramState> ZeContext::sysman_vram() const {
    const auto& a = api();
    zes_device_handle_t target{};
    const char* legacy = std::getenv("ZES_ENABLE_SYSMAN");
    if (legacy && std::string_view(legacy) == "1") {
        // Legacy integrated initialization via zeInit uses the core device handle.
        target = device_.handle;
    } else {
        if (!a.zesInit || !a.zesDriverGet || !a.zesDeviceGet || a.zesInit(0)) return {};
        auto drivers = enumerate("zesDriverGet", zes_driver_handle_t{}, a.zesDriverGet);
        if (!drivers) return {};
        zes_uuid_t uuid{};
        std::copy_n(device_.properties.uuid.id, sizeof(uuid.id), uuid.id);
        for (auto driver : *drivers) {
            ze_bool_t subdevice{};
            uint32_t index{};
            zes_device_handle_t match{};
            if (a.zesDriverGetDeviceByUuidExp &&
                !a.zesDriverGetDeviceByUuidExp(driver, uuid, &match, &subdevice, &index) && !subdevice &&
                match) {
                target = match;
                break;
            }
            auto devices = enumerate("zesDeviceGet", zes_device_handle_t{}, a.zesDeviceGet, driver);
            if (devices && std::find(devices->begin(), devices->end(), device_.handle) != devices->end())
                target = device_.handle;
        }
    }
    return module_memory(a, target);
}

std::optional<VramState> idle_vram(const ZeLoader& a) {
    // On the single-card host, standalone Sysman can identify the device
    // without zeInit, which would transiently allocate a compute pool.
    if (!a.zesInit || !a.zesDriverGet || !a.zesDeviceGet || a.zesInit(0)) return {};
    auto drivers = enumerate("zesDriverGet", zes_driver_handle_t{}, a.zesDriverGet);
    if (!drivers || drivers->size() != 1) return {};
    auto devices = enumerate("zesDeviceGet", zes_device_handle_t{}, a.zesDeviceGet, drivers->front());
    if (!devices || devices->size() != 1) return {};
    return module_memory(a, devices->front());
}

namespace {
namespace fs = std::filesystem;

std::optional<double> sensor(const fs::path& path, double divisor = 1) {
    double value;
    if (std::ifstream(path) >> value) return value / divisor;
    return {};
}

void read_hwmon(const fs::path& dir, GpuTelemetry& result) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (!name.ends_with("_label")) continue;
        std::string label;
        if (!(std::ifstream(it->path()) >> label)) continue;
        auto base = (dir / name.substr(0, name.size() - 6)).string();
        if (name.starts_with("temp")) {
            if (label == "pkg") result.package_c = sensor(base + "_input", 1000);
            if (label == "vram") result.vram_c = sensor(base + "_input", 1000);
        } else if (name.starts_with("power") && label == "card") {
            if (auto watts = sensor(base + "_average", 1e6)) result.board_watts = watts;
        } else if (name.starts_with("energy") && label == "card" && !result.board_watts) {
            // xe exposes card energy in microjoules and only a power *cap*.
            const auto start = std::chrono::steady_clock::now();
            auto first = sensor(base + "_input", 1e6);
            if (!first) continue;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            auto last = sensor(base + "_input", 1e6);
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            if (last && *last >= *first && elapsed.count() > 0)
                result.board_watts = (*last - *first) / elapsed.count();
        }
    }
}
} // namespace

GpuTelemetry read_gpu_telemetry(uint32_t device_id) {
    GpuTelemetry result;
    std::error_code ec;
    for (fs::directory_iterator it("/sys/class/drm", ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (!name.starts_with("card") || name.find('-') != std::string::npos) continue;
        const auto path = it->path() / "device";
        unsigned vendor{}, id{};
        if (!(std::ifstream(path / "vendor") >> std::hex >> vendor) || vendor != 0x8086 ||
            !(std::ifstream(path / "device") >> std::hex >> id) || id != device_id)
            continue;
        result.mhz = sensor(path / "tile0/gt0/freq0/act_freq");
        if (!result.mhz) result.mhz = sensor(path / "tile0/gt0/freq0/cur_freq");
        for (fs::directory_iterator hw(path / "hwmon", ec); !ec && hw != end; hw.increment(ec))
            read_hwmon(hw->path(), result);
        break;
    }
    return result;
}
} // namespace ce::ze
