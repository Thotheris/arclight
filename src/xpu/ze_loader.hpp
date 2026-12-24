#pragma once

#include "ce/status.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace ce::ze {
// Linux LP64 subset of Level Zero 1.18 plus optional extensions. Checked
// against Intel's ze_api.h / zes_api.h (1.19.12, loader 1.34.0) and zex_event.h.
// Opaque handles stay distinct even in builds without the SDK.

using ze_command_list_handle_t = struct _ze_command_list_handle_t*;
using ze_command_queue_handle_t = struct _ze_command_queue_handle_t*;
using ze_context_handle_t = struct _ze_context_handle_t*;
using ze_device_handle_t = struct _ze_device_handle_t*;
using ze_driver_handle_t = struct _ze_driver_handle_t*;
using ze_event_handle_t = struct _ze_event_handle_t*;
using ze_event_pool_handle_t = struct _ze_event_pool_handle_t*;
using ze_executable_graph_handle_t = struct _ze_executable_graph_handle_t*;
using ze_fence_handle_t = struct _ze_fence_handle_t*;
using ze_graph_handle_t = struct _ze_graph_handle_t*;
using ze_kernel_handle_t = struct _ze_kernel_handle_t*;
using ze_module_build_log_handle_t = struct _ze_module_build_log_handle_t*;
using ze_module_handle_t = struct _ze_module_handle_t*;
using zes_device_handle_t = ze_device_handle_t;
using zes_driver_handle_t = ze_driver_handle_t;
using zes_mem_handle_t = struct _zes_mem_handle_t*;

using ze_command_list_flags_t = uint32_t;
using ze_command_queue_flags_t = uint32_t;
using ze_command_queue_group_property_flags_t = uint32_t;
using ze_context_flags_t = uint32_t;
using ze_device_cache_property_flags_t = uint32_t;
using ze_device_mem_alloc_flags_t = uint32_t;
using ze_device_memory_property_flags_t = uint32_t;
using ze_device_property_flags_t = uint32_t;
using ze_event_counter_based_flags_t = uint32_t;
using ze_event_pool_counter_based_exp_flags_t = uint32_t;
using ze_event_pool_flags_t = uint32_t;
using ze_event_scope_flags_t = uint32_t;
using ze_host_mem_alloc_flags_t = uint32_t;
using ze_init_flags_t = uint32_t;
using ze_kernel_flags_t = uint32_t;
using ze_kernel_indirect_access_flags_t = uint32_t;
inline constexpr uint32_t ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE = 1u << 1;
using ze_memory_compression_hints_ext_flags_t = uint32_t;
using ze_mutable_command_exp_flags_t = uint32_t;
using ze_mutable_command_list_exp_flags_t = uint32_t;
using zes_init_flags_t = uint32_t;
using zex_counter_based_event_exp_flags_t = uint32_t;
using ze_bool_t = uint8_t;
using ze_structure_type_ext_t = uint32_t;

enum ze_result_t : uint32_t {
    ZE_RESULT_SUCCESS = 0,
    ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY = 0x70000002,
    ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY = 0x70000003,
};

enum ze_structure_type_t : uint32_t {
    ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES = 1,
    ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES = 0x3,
    ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES = 0x4,
    ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES = 0x7,
    ZE_STRUCTURE_TYPE_DEVICE_CACHE_PROPERTIES = 0x9,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES = 0x6,
    ZE_STRUCTURE_TYPE_CONTEXT_DESC = 0xd,
    ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC = 0xe,
    ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC = 0xf,
    ZE_STRUCTURE_TYPE_EVENT_POOL_DESC = 0x10,
    ZE_STRUCTURE_TYPE_EVENT_DESC = 0x11,
    ZE_STRUCTURE_TYPE_MODULE_DESC = 0x1b,
    ZE_STRUCTURE_TYPE_KERNEL_DESC = 0x1d,
    ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC = 0x15,
    ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC = 0x16,
    ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES = 0x17,
    ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC = 0x1000b,
    ZE_STRUCTURE_TYPE_COUNTER_BASED_EVENT_POOL_EXP_DESC = 0x00020014,
    ZE_STRUCTURE_TYPE_EVENT_COUNTER_BASED_DESC = 0x0002003A,
    ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_LIST_EXP_DESC = 0x00020016,
    ZE_STRUCTURE_TYPE_MUTABLE_COMMAND_ID_EXP_DESC = 0x00020017,
    ZE_STRUCTURE_TYPE_MUTABLE_COMMANDS_EXP_DESC = 0x00020018,
};

enum zes_structure_type_t : uint32_t {
    ZES_STRUCTURE_TYPE_MEM_STATE = 0x1e,
};

enum ze_device_type_t : uint32_t {
    ZE_DEVICE_TYPE_GPU = 1,
};

enum ze_module_format_t : uint32_t {
    ZE_MODULE_FORMAT_NATIVE = 1,
    ZE_MODULE_FORMAT_IL_SPIRV = 0,
};

enum ze_command_queue_mode_t : uint32_t {
    ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS = 2,
};

enum ze_command_queue_priority_t : uint32_t {
    ZE_COMMAND_QUEUE_PRIORITY_NORMAL = 0,
};

enum ze_cache_ext_region_t : uint32_t {
    ZE_CACHE_EXT_REGION_DEFAULT = 0,
    ZE_CACHE_EXT_REGION_RESERVED = 1,
    ZE_CACHE_EXT_REGION_NON_RESERVED = 2,
};

enum ze_memory_type_t : uint32_t {
    ZE_MEMORY_TYPE_HOST = 1,
    ZE_MEMORY_TYPE_DEVICE = 2,
    ZE_MEMORY_TYPE_SHARED = 3,
};

enum zes_mem_health_t : uint32_t {
    ZES_MEM_HEALTH_UNKNOWN = 0,
};

enum ze_api_version_t : uint32_t { ZE_API_VERSION_1_18 = (1u << 16) | 18u };
inline constexpr uint32_t ZE_INIT_FLAG_GPU_ONLY = 1u << 0;
inline constexpr uint32_t ZE_DEVICE_PROPERTY_FLAG_INTEGRATED = 1u << 0;
inline constexpr uint32_t ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE = 1u << 0;
inline constexpr uint32_t ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY = 1u << 1;
inline constexpr uint32_t ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED = 1u << 1;
inline constexpr uint32_t ZE_EVENT_POOL_COUNTER_BASED_EXP_FLAG_IMMEDIATE = 1u << 0;
inline constexpr uint32_t ZE_EVENT_POOL_COUNTER_BASED_EXP_FLAG_NON_IMMEDIATE = 1u << 1;
inline constexpr uint32_t kZexCounterBasedEventDesc = 0x0003001C;
struct ze_driver_extension_properties_t {
    char name[256];
    uint32_t version;
};

struct ze_device_uuid_t {
    uint8_t id[16];
};

struct ze_driver_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    uint8_t uuid[16];
    uint32_t driverVersion;
};

struct ze_device_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_device_type_t type;
    uint32_t vendorId;
    uint32_t deviceId;
    ze_device_property_flags_t flags;
    uint32_t subdeviceId;
    uint32_t coreClockRate;
    uint64_t maxMemAllocSize;
    uint32_t maxHardwareContexts;
    uint32_t maxCommandQueuePriority;
    uint32_t numThreadsPerEU;
    uint32_t physicalEUSimdWidth;
    uint32_t numEUsPerSubslice;
    uint32_t numSubslicesPerSlice;
    uint32_t numSlices;
    uint64_t timerResolution;
    uint32_t timestampValidBits;
    uint32_t kernelTimestampValidBits;
    ze_device_uuid_t uuid;
    char name[256];
};

struct ze_device_compute_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    uint32_t maxTotalGroupSize;
    uint32_t maxGroupSizeX;
    uint32_t maxGroupSizeY;
    uint32_t maxGroupSizeZ;
    uint32_t maxGroupCountX;
    uint32_t maxGroupCountY;
    uint32_t maxGroupCountZ;
    uint32_t maxSharedLocalMemory;
    uint32_t numSubGroupSizes;
    uint32_t subGroupSizes[8];
};

struct ze_device_memory_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_device_memory_property_flags_t flags;
    uint32_t maxClockRate;
    uint32_t maxBusWidth;
    uint64_t totalSize;
    char name[256];
};

struct ze_device_cache_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_device_cache_property_flags_t flags;
    size_t cacheSize;
};

struct ze_command_queue_group_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_command_queue_group_property_flags_t flags;
    size_t maxMemoryFillPatternSize;
    uint32_t numQueues;
};

struct ze_context_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_context_flags_t flags;
};

struct ze_command_queue_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t ordinal;
    uint32_t index;
    ze_command_queue_flags_t flags;
    ze_command_queue_mode_t mode;
    ze_command_queue_priority_t priority;
};

struct ze_command_list_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t commandQueueGroupOrdinal;
    ze_command_list_flags_t flags;
};

struct ze_event_pool_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_event_pool_flags_t flags;
    uint32_t count;
};

struct ze_event_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t index;
    ze_event_scope_flags_t signal;
    ze_event_scope_flags_t wait;
};

struct ze_kernel_timestamp_data_t {
    uint64_t kernelStart;
    uint64_t kernelEnd;
};

struct ze_kernel_timestamp_result_t {
    ze_kernel_timestamp_data_t global;
    ze_kernel_timestamp_data_t context;
};

struct ze_group_count_t {
    uint32_t groupCountX;
    uint32_t groupCountY;
    uint32_t groupCountZ;
};

struct ze_module_constants_t {
    uint32_t numConstants;
    const uint32_t* pConstantIds;
    const void** pConstantValues;
};

struct ze_module_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_module_format_t format;
    size_t inputSize;
    const uint8_t* pInputModule;
    const char* pBuildFlags;
    const ze_module_constants_t* pConstants;
};

struct ze_kernel_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_kernel_flags_t flags;
    const char* pKernelName;
};

struct ze_device_mem_alloc_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_device_mem_alloc_flags_t flags;
    uint32_t ordinal;
};

struct ze_host_mem_alloc_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_host_mem_alloc_flags_t flags;
};

struct ze_memory_allocation_properties_t {
    ze_structure_type_t stype;
    void* pNext;
    ze_memory_type_t type;
    uint64_t id;
    uint64_t pageSize;
};

struct ze_memory_compression_hints_ext_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_memory_compression_hints_ext_flags_t flags;
};

struct ze_event_pool_counter_based_exp_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_event_pool_counter_based_exp_flags_t flags;
};

struct ze_event_counter_based_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_event_counter_based_flags_t flags;
    ze_event_scope_flags_t signal;
    ze_event_scope_flags_t wait;
};

struct zex_counter_based_event_desc_t {
    ze_structure_type_ext_t stype;
    const void* pNext;
    zex_counter_based_event_exp_flags_t flags;
    ze_event_scope_flags_t signalScope;
    ze_event_scope_flags_t waitScope;
};

struct ze_mutable_command_list_exp_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_mutable_command_list_exp_flags_t flags;
};

struct ze_mutable_command_id_exp_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    ze_mutable_command_exp_flags_t flags;
};

struct ze_mutable_commands_exp_desc_t {
    ze_structure_type_t stype;
    const void* pNext;
    uint32_t flags;
};

struct zes_uuid_t {
    uint8_t id[16];
};

struct zes_mem_state_t {
    zes_structure_type_t stype;
    const void* pNext;
    zes_mem_health_t health;
    uint64_t free;
    uint64_t size;
};
static_assert(sizeof(void*) == 8);
static_assert(sizeof(ze_device_properties_t) == 368);
static_assert(sizeof(ze_device_compute_properties_t) == 88);
static_assert(sizeof(ze_device_memory_properties_t) == 296);
static_assert(sizeof(ze_command_queue_group_properties_t) == 40);
static_assert(sizeof(ze_command_queue_desc_t) == 40);
static_assert(sizeof(ze_memory_compression_hints_ext_desc_t) == 24);
static_assert(sizeof(zes_mem_state_t) == 40);

struct Extensions {
    ze_result_t (*zeGraphCreateExt)(ze_context_handle_t, const void*, ze_graph_handle_t*) = nullptr;
    ze_result_t (*zeCommandListBeginCaptureIntoGraphExt)(ze_command_list_handle_t, ze_graph_handle_t,
                                                       const void*) = nullptr;
    ze_result_t (*zeCommandListBeginGraphCaptureExt)(ze_command_list_handle_t, const void*) = nullptr;
    ze_result_t (*zeCommandListEndGraphCaptureExt)(ze_command_list_handle_t, const void*,
                                                   ze_graph_handle_t*) = nullptr;
    ze_result_t (*zeGraphInstantiateExt)(ze_graph_handle_t, const void*,
                                         ze_executable_graph_handle_t*) = nullptr;
    ze_result_t (*zeCommandListAppendGraphExt)(ze_command_list_handle_t, ze_executable_graph_handle_t,
                                               const void*, ze_event_handle_t, uint32_t,
                                               ze_event_handle_t*) = nullptr;
    ze_result_t (*zeGraphDestroyExt)(ze_graph_handle_t) = nullptr;
    ze_result_t (*zeExecutableGraphDestroyExt)(ze_executable_graph_handle_t) = nullptr;
    ze_result_t (*zeCommandListGetNextCommandIdExp)(ze_command_list_handle_t,
                                                    const ze_mutable_command_id_exp_desc_t*,
                                                    uint64_t*) = nullptr;
    ze_result_t (*zeCommandListUpdateMutableCommandsExp)(ze_command_list_handle_t,
                                                         const ze_mutable_commands_exp_desc_t*) = nullptr;
    ze_result_t (*zeCommandListImmediateAppendCommandListsExp)(ze_command_list_handle_t, uint32_t,
                                                               ze_command_list_handle_t*, ze_event_handle_t,
                                                               uint32_t, ze_event_handle_t*) = nullptr;
    ze_result_t (*zeEventCounterBasedCreate)(ze_context_handle_t, ze_device_handle_t,
                                             const ze_event_counter_based_desc_t*,
                                             ze_event_handle_t*) = nullptr;
    ze_result_t (*zeEventCounterBasedGetDeviceAddress)(ze_event_handle_t, uint64_t*, uint64_t*) = nullptr;
    ze_result_t (*zexCounterBasedEventCreate2)(ze_context_handle_t, ze_device_handle_t,
                                               const zex_counter_based_event_desc_t*,
                                               ze_event_handle_t*) = nullptr;
    ze_result_t (*zexEventGetDeviceAddress)(ze_event_handle_t, uint64_t*, uint64_t*) = nullptr;
    ze_result_t (*zeDeviceReserveCacheExt)(ze_device_handle_t, size_t, size_t) = nullptr;
    ze_result_t (*zeDeviceSetCacheAdviceExt)(ze_device_handle_t, void*, size_t,
                                             ze_cache_ext_region_t) = nullptr;
};

class ZeLoader {
public:
    static Result<std::shared_ptr<ZeLoader>> open();
    ~ZeLoader();
    ZeLoader(const ZeLoader&) = delete;
    ZeLoader& operator=(const ZeLoader&) = delete;
    [[nodiscard]] Extensions resolve(ze_driver_handle_t driver) const;

    // Required core entry points. zeModuleCreate returns the build log via
    // phBuildLog. Level Zero has no separate zeModuleGetBuildLog function.
    ze_result_t (*zeInit)(ze_init_flags_t) = nullptr;
    ze_result_t (*zeDriverGet)(uint32_t*, ze_driver_handle_t*) = nullptr;
    ze_result_t (*zeDriverGetProperties)(ze_driver_handle_t, ze_driver_properties_t*) = nullptr;
    ze_result_t (*zeDriverGetApiVersion)(ze_driver_handle_t, ze_api_version_t*) = nullptr;
    ze_result_t (*zeDriverGetExtensionProperties)(ze_driver_handle_t, uint32_t*,
                                                  ze_driver_extension_properties_t*) = nullptr;
    ze_result_t (*zeDriverGetExtensionFunctionAddress)(ze_driver_handle_t, const char*, void**) = nullptr;
    ze_result_t (*zeDeviceGet)(ze_driver_handle_t, uint32_t*, ze_device_handle_t*) = nullptr;
    ze_result_t (*zeDeviceGetProperties)(ze_device_handle_t, ze_device_properties_t*) = nullptr;
    ze_result_t (*zeDeviceGetComputeProperties)(ze_device_handle_t, ze_device_compute_properties_t*) = nullptr;
    ze_result_t (*zeDeviceGetMemoryProperties)(ze_device_handle_t, uint32_t*,
                                               ze_device_memory_properties_t*) = nullptr;
    ze_result_t (*zeDeviceGetCacheProperties)(ze_device_handle_t, uint32_t*,
                                              ze_device_cache_properties_t*) = nullptr;
    ze_result_t (*zeDeviceGetCommandQueueGroupProperties)(ze_device_handle_t, uint32_t*,
                                                          ze_command_queue_group_properties_t*) = nullptr;
    ze_result_t (*zeContextCreate)(ze_driver_handle_t, const ze_context_desc_t*,
                                   ze_context_handle_t*) = nullptr;
    ze_result_t (*zeContextDestroy)(ze_context_handle_t) = nullptr;
    ze_result_t (*zeCommandQueueCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_queue_desc_t*,
                                        ze_command_queue_handle_t*) = nullptr;
    ze_result_t (*zeCommandQueueDestroy)(ze_command_queue_handle_t) = nullptr;
    ze_result_t (*zeCommandQueueExecuteCommandLists)(ze_command_queue_handle_t, uint32_t,
                                                     ze_command_list_handle_t*, ze_fence_handle_t) = nullptr;
    ze_result_t (*zeCommandQueueSynchronize)(ze_command_queue_handle_t, uint64_t) = nullptr;
    ze_result_t (*zeCommandListCreate)(ze_context_handle_t, ze_device_handle_t, const ze_command_list_desc_t*,
                                       ze_command_list_handle_t*) = nullptr;
    ze_result_t (*zeCommandListCreateImmediate)(ze_context_handle_t, ze_device_handle_t,
                                                const ze_command_queue_desc_t*,
                                                ze_command_list_handle_t*) = nullptr;
    ze_result_t (*zeCommandListDestroy)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*zeCommandListClose)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*zeCommandListReset)(ze_command_list_handle_t) = nullptr;
    ze_result_t (*zeCommandListAppendLaunchKernel)(ze_command_list_handle_t, ze_kernel_handle_t,
                                                   const ze_group_count_t*, ze_event_handle_t, uint32_t,
                                                   ze_event_handle_t*) = nullptr;
    ze_result_t (*zeCommandListAppendMemoryCopy)(ze_command_list_handle_t, void*, const void*, size_t,
                                                 ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
    ze_result_t (*zeCommandListAppendBarrier)(ze_command_list_handle_t, ze_event_handle_t, uint32_t,
                                              ze_event_handle_t*) = nullptr;
    ze_result_t (*zeCommandListAppendMemoryFill)(ze_command_list_handle_t, void*, const void*, size_t, size_t,
                                                 ze_event_handle_t, uint32_t, ze_event_handle_t*) = nullptr;
    ze_result_t (*zeEventPoolCreate)(ze_context_handle_t, const ze_event_pool_desc_t*, uint32_t,
                                     ze_device_handle_t*, ze_event_pool_handle_t*) = nullptr;
    ze_result_t (*zeEventPoolDestroy)(ze_event_pool_handle_t) = nullptr;
    ze_result_t (*zeEventCreate)(ze_event_pool_handle_t, const ze_event_desc_t*, ze_event_handle_t*) = nullptr;
    ze_result_t (*zeEventDestroy)(ze_event_handle_t) = nullptr;
    ze_result_t (*zeEventHostSynchronize)(ze_event_handle_t, uint64_t) = nullptr;
    ze_result_t (*zeEventHostReset)(ze_event_handle_t) = nullptr;
    ze_result_t (*zeEventQueryKernelTimestamp)(ze_event_handle_t, ze_kernel_timestamp_result_t*) = nullptr;
    ze_result_t (*zeModuleCreate)(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t*,
                                  ze_module_handle_t*, ze_module_build_log_handle_t*) = nullptr;
    ze_result_t (*zeModuleDestroy)(ze_module_handle_t) = nullptr;
    ze_result_t (*zeModuleBuildLogGetString)(ze_module_build_log_handle_t, size_t*, char*) = nullptr;
    ze_result_t (*zeModuleBuildLogDestroy)(ze_module_build_log_handle_t) = nullptr;
    ze_result_t (*zeKernelCreate)(ze_module_handle_t, const ze_kernel_desc_t*, ze_kernel_handle_t*) = nullptr;
    ze_result_t (*zeKernelDestroy)(ze_kernel_handle_t) = nullptr;
    ze_result_t (*zeKernelSetArgumentValue)(ze_kernel_handle_t, uint32_t, size_t, const void*) = nullptr;
    ze_result_t (*zeKernelSetGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t) = nullptr;
    ze_result_t (*zeKernelSuggestGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t, uint32_t*,
                                            uint32_t*, uint32_t*) = nullptr;
    ze_result_t (*zeKernelSetIndirectAccess)(ze_kernel_handle_t, ze_kernel_indirect_access_flags_t) = nullptr;
    ze_result_t (*zeMemAllocDevice)(ze_context_handle_t, const ze_device_mem_alloc_desc_t*, size_t, size_t,
                                    ze_device_handle_t, void**) = nullptr;
    ze_result_t (*zeMemAllocHost)(ze_context_handle_t, const ze_host_mem_alloc_desc_t*, size_t, size_t,
                                  void**) = nullptr;
    ze_result_t (*zeMemAllocShared)(ze_context_handle_t, const ze_device_mem_alloc_desc_t*,
                                    const ze_host_mem_alloc_desc_t*, size_t, size_t, ze_device_handle_t,
                                    void**) = nullptr;
    ze_result_t (*zeMemFree)(ze_context_handle_t, void*) = nullptr;
    ze_result_t (*zeMemGetAllocProperties)(ze_context_handle_t, const void*, ze_memory_allocation_properties_t*,
                                           ze_device_handle_t*) = nullptr;
    // Optional Sysman entry points.
    ze_result_t (*zesInit)(zes_init_flags_t) = nullptr;
    ze_result_t (*zesDriverGet)(uint32_t*, zes_driver_handle_t*) = nullptr;
    ze_result_t (*zesDeviceGet)(zes_driver_handle_t, uint32_t*, zes_device_handle_t*) = nullptr;
    ze_result_t (*zesDeviceEnumMemoryModules)(zes_device_handle_t, uint32_t*, zes_mem_handle_t*) = nullptr;
    ze_result_t (*zesMemoryGetState)(zes_mem_handle_t, zes_mem_state_t*) = nullptr;
    ze_result_t (*zesDriverGetDeviceByUuidExp)(zes_driver_handle_t, zes_uuid_t, zes_device_handle_t*,
                                               ze_bool_t*, uint32_t*) = nullptr;

private:
    explicit ZeLoader(void* library) : library_(library) {}
    void* library_;
};

} // namespace ce::ze
