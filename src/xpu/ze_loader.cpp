#include "xpu/ze_loader.hpp"

#include <cstdlib>
#include <dlfcn.h>

namespace ce::ze {
ZeLoader::~ZeLoader() { dlclose(library_); }

Result<std::shared_ptr<ZeLoader>> ZeLoader::open() {
    const char* path = std::getenv("CE_ZE_LOADER_PATH");
    if (!path || !*path) path = "libze_loader.so.1";
    void* library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!library) return Error::make(ErrorCode::IoError, path, dlerror());
    auto loader = std::shared_ptr<ZeLoader>(new ZeLoader(library));
#define CE_LOAD(name) loader->name = reinterpret_cast<decltype(loader->name)>(dlsym(library, #name))
#define CE_REQUIRE(name)                                                                                       \
    do {                                                                                                       \
        CE_LOAD(name);                                                                                         \
        if (!loader->name)                                                                                     \
            return Error::make(ErrorCode::DeviceError, #name, "missing required Level Zero symbol");           \
    } while (false)
    CE_REQUIRE(zeInit);
    CE_REQUIRE(zeDriverGet);
    CE_REQUIRE(zeDriverGetProperties);
    CE_REQUIRE(zeDriverGetApiVersion);
    CE_REQUIRE(zeDriverGetExtensionProperties);
    CE_REQUIRE(zeDriverGetExtensionFunctionAddress);
    CE_REQUIRE(zeDeviceGet);
    CE_REQUIRE(zeDeviceGetProperties);
    CE_REQUIRE(zeDeviceGetComputeProperties);
    CE_REQUIRE(zeDeviceGetMemoryProperties);
    CE_REQUIRE(zeDeviceGetCacheProperties);
    CE_REQUIRE(zeDeviceGetCommandQueueGroupProperties);
    CE_REQUIRE(zeContextCreate);
    CE_REQUIRE(zeContextDestroy);
    CE_REQUIRE(zeCommandQueueCreate);
    CE_REQUIRE(zeCommandQueueDestroy);
    CE_REQUIRE(zeCommandQueueExecuteCommandLists);
    CE_REQUIRE(zeCommandQueueSynchronize);
    CE_REQUIRE(zeCommandListCreate);
    CE_REQUIRE(zeCommandListCreateImmediate);
    CE_REQUIRE(zeCommandListDestroy);
    CE_REQUIRE(zeCommandListClose);
    CE_REQUIRE(zeCommandListReset);
    CE_REQUIRE(zeCommandListAppendLaunchKernel);
    CE_REQUIRE(zeCommandListAppendMemoryCopy);
    CE_REQUIRE(zeCommandListAppendBarrier);
    CE_REQUIRE(zeCommandListAppendMemoryFill);
    CE_REQUIRE(zeEventPoolCreate);
    CE_REQUIRE(zeEventPoolDestroy);
    CE_REQUIRE(zeEventCreate);
    CE_REQUIRE(zeEventDestroy);
    CE_REQUIRE(zeEventHostSynchronize);
    CE_REQUIRE(zeEventHostReset);
    CE_REQUIRE(zeEventQueryKernelTimestamp);
    CE_REQUIRE(zeModuleCreate);
    CE_REQUIRE(zeModuleDestroy);
    CE_REQUIRE(zeModuleBuildLogGetString);
    CE_REQUIRE(zeModuleBuildLogDestroy);
    CE_REQUIRE(zeKernelCreate);
    CE_REQUIRE(zeKernelDestroy);
    CE_REQUIRE(zeKernelSetArgumentValue);
    CE_REQUIRE(zeKernelSetGroupSize);
    CE_REQUIRE(zeKernelSuggestGroupSize);
    CE_REQUIRE(zeKernelSetIndirectAccess);
    CE_REQUIRE(zeMemAllocDevice);
    CE_REQUIRE(zeMemAllocHost);
    CE_REQUIRE(zeMemAllocShared);
    CE_REQUIRE(zeMemFree);
    CE_REQUIRE(zeMemGetAllocProperties);
    CE_LOAD(zesInit);
    CE_LOAD(zesDriverGet);
    CE_LOAD(zesDeviceGet);
    CE_LOAD(zesDeviceEnumMemoryModules);
    CE_LOAD(zesMemoryGetState);
    CE_LOAD(zesDriverGetDeviceByUuidExp);
#undef CE_REQUIRE
#undef CE_LOAD
    return loader;
}

Extensions ZeLoader::resolve(ze_driver_handle_t driver) const {
    Extensions ext;
    // The loader also exports standard extension trampolines. Callers must
    // check the selected driver's advertised extension before using them.
    auto lookup = [&](const char* name) {
        void* address = nullptr;
        if (zeDriverGetExtensionFunctionAddress(driver, name, &address) == ZE_RESULT_SUCCESS && address)
            return address;
        return dlsym(library_, name);
    };
#define CE_RESOLVE(name) ext.name = reinterpret_cast<decltype(ext.name)>(lookup(#name))
    CE_RESOLVE(zeGraphCreateExt);
    CE_RESOLVE(zeCommandListBeginCaptureIntoGraphExt);
    CE_RESOLVE(zeCommandListBeginGraphCaptureExt);
    CE_RESOLVE(zeCommandListEndGraphCaptureExt);
    CE_RESOLVE(zeGraphInstantiateExt);
    CE_RESOLVE(zeCommandListAppendGraphExt);
    CE_RESOLVE(zeGraphDestroyExt);
    CE_RESOLVE(zeExecutableGraphDestroyExt);
    CE_RESOLVE(zeCommandListGetNextCommandIdExp);
    CE_RESOLVE(zeCommandListUpdateMutableCommandsExp);
    CE_RESOLVE(zeCommandListImmediateAppendCommandListsExp);
    CE_RESOLVE(zeEventCounterBasedCreate);
    CE_RESOLVE(zeEventCounterBasedGetDeviceAddress);
    CE_RESOLVE(zexCounterBasedEventCreate2);
    CE_RESOLVE(zexEventGetDeviceAddress);
    CE_RESOLVE(zeDeviceReserveCacheExt);
    CE_RESOLVE(zeDeviceSetCacheAdviceExt);
#undef CE_RESOLVE
    return ext;
}
} // namespace ce::ze
