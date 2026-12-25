cmake_minimum_required(VERSION 3.25)

project(arclight VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CE_ENABLE_TELEMETRY "Enable compile-time telemetry and verification taps" OFF)
option(CE_USE_COMPILER_CACHE "Automatically use sccache or ccache when available" ON)
option(CE_USE_LLD "Link with lld when available to lower link CPU and memory usage" ON)
option(CE_COMPACT_DEBUG_INFO "Emit -g1 line tables for RelWithDebInfo to cut diagnostic build RAM and disk" ON)

if(CE_USE_COMPILER_CACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(CE_COMPILER_CACHE NAMES sccache ccache)
    if(CE_COMPILER_CACHE)
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CE_COMPILER_CACHE}")
        message(STATUS "Using C++ compiler cache: ${CE_COMPILER_CACHE}")
    endif()
endif()

if(CE_USE_LLD AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    include(CheckLinkerFlag)
    check_linker_flag(CXX "-fuse-ld=lld" CE_HAS_LLD_LINKER_FLAG)
    if(CE_HAS_LLD_LINKER_FLAG)
        add_link_options("-fuse-ld=lld")
        message(STATUS "Using lld linker (-fuse-ld=lld)")
    endif()
endif()

add_library(ce_warnings INTERFACE)
target_compile_options(ce_warnings INTERFACE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
    $<$<AND:$<BOOL:${CE_COMPACT_DEBUG_INFO}>,$<CONFIG:RelWithDebInfo>,$<CXX_COMPILER_ID:GNU,Clang,AppleClang>>:-g1>
)

add_library(ce_contracts INTERFACE)
target_include_directories(ce_contracts INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_compile_definitions(ce_contracts INTERFACE
    "CE_ENABLE_TELEMETRY=$<BOOL:${CE_ENABLE_TELEMETRY}>"
)
target_compile_features(ce_contracts INTERFACE cxx_std_20)

add_library(ce_core STATIC
    src/core/budget.cpp
    src/core/blake3.cpp
    src/model/prefix_cache.cpp
    src/core/scratch.cpp
    src/core/safetensors.cpp
    src/core/qat_reader.cpp
    src/core/exl3_reader.cpp
    src/core/manifest.cpp
)
target_include_directories(ce_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ce_core PUBLIC ce_contracts PRIVATE ce_warnings)

add_library(ce_text STATIC src/text/tokenizer.cpp src/text/chat_template.cpp)
target_include_directories(ce_text PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ce_text PUBLIC ce_contracts PRIVATE ce_warnings)

add_library(ce_quant STATIC src/quant/ref_cpu.cpp)
target_link_libraries(ce_quant PUBLIC ce_core PRIVATE ce_warnings)

add_library(ce_xpu STATIC
    src/xpu/ze_loader.cpp
    src/xpu/ze_device.cpp
    src/xpu/ze_memory.cpp
    src/xpu/ze_graph.cpp
)
target_include_directories(ce_xpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(ce_xpu PUBLIC ce_contracts PRIVATE ce_warnings ${CMAKE_DL_LIBS})

add_executable(arclight-inspect
    apps/inspect/main.cpp
)
target_link_libraries(arclight-inspect PRIVATE ce_core ce_quant ce_xpu ce_warnings)

include(cmake/ce_ocloc.cmake)
find_package(Threads REQUIRED)
add_library(ce_serve STATIC src/serve/sampler_dyn.cpp src/serve/http_server.cpp
    src/serve/openai_api.cpp src/serve/anthropic_api.cpp src/serve/scheduler.cpp)
target_link_libraries(ce_serve PUBLIC ce_text ce_core Threads::Threads PRIVATE ce_warnings)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_telemetry tests/test_telemetry.cpp
        src/telemetry/autobrane.cpp src/telemetry/tap_recorder.cpp)
    target_link_libraries(test_telemetry PRIVATE ce_core Threads::Threads ce_warnings)
    add_test(NAME test_telemetry COMMAND test_telemetry)

    add_executable(test_serve_api tests/test_serve_api.cpp)
    target_link_libraries(test_serve_api PRIVATE ce_serve ce_text ce_core Threads::Threads ce_warnings)
    add_test(NAME test_serve_api COMMAND test_serve_api)

    add_executable(test_logit_metrics tests/test_logit_metrics.cpp)
    target_link_libraries(test_logit_metrics PRIVATE ce_core ce_warnings)
    add_test(NAME test_logit_metrics COMMAND test_logit_metrics)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_link_libraries(test_tokenizer PRIVATE ce_text ce_warnings)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_loaders_and_ref tests/test_loaders_and_ref.cpp)
    target_link_libraries(test_loaders_and_ref PRIVATE ce_quant ce_warnings)
    add_test(NAME test_loaders_and_ref COMMAND test_loaders_and_ref)

    add_executable(test_contracts
        tests/test_contracts.cpp
    )
    target_link_libraries(test_contracts PRIVATE ce_contracts ce_warnings)
    add_test(NAME test_contracts COMMAND test_contracts)

    add_executable(test_xpu_budget tests/test_xpu_budget.cpp)
    target_link_libraries(test_xpu_budget PRIVATE ce_core ce_xpu ce_warnings)
    add_test(NAME test_xpu_budget COMMAND test_xpu_budget)

    add_executable(test_xe2_dpas tests/contract/test_xe2_dpas.cpp)
    target_include_directories(test_xe2_dpas PRIVATE src tests)
    target_link_libraries(test_xe2_dpas PRIVATE ce_contracts ce_warnings)
    add_test(NAME test_xe2_dpas COMMAND test_xe2_dpas)

    if(CE_HAS_OCLOC)
        add_executable(test_5gates_b70 tests/contract/test_5gates_b70.cpp)
        target_include_directories(test_5gates_b70 PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(test_5gates_b70 PRIVATE ce_xpu ce_warnings)
        add_test(NAME test_5gates_b70 COMMAND test_5gates_b70)

        ce_add_ocloc_kernel(TARGET test_5gates_b70 SOURCE src/kernels/opencl/contract_smoke.cl
            HEADER_OUT contract_smoke.hpp SYMBOL contract_smoke GRF_MODE 128)
        ce_add_ocloc_kernel(TARGET test_5gates_b70 SOURCE src/kernels/opencl/contract_dpas.cl
            HEADER_OUT contract_dpas.hpp SYMBOL contract_dpas GRF_MODE 256)
        ce_add_ocloc_kernel(TARGET test_5gates_b70 SOURCE src/kernels/opencl/contract_planted.cl
            HEADER_OUT contract_planted.hpp SYMBOL contract_planted GRF_MODE 128)
        ce_add_ocloc_kernel(TARGET test_5gates_b70 SOURCE src/kernels/opencl/contract_planted.cl
            HEADER_OUT contract_spill.hpp SYMBOL contract_spill GRF_MODE 128
            EXTRA_OPTIONS "-DSPILL_CONTROL" ALLOW_SPILL)
    endif()
endif()

if(CE_HAS_OCLOC)
    add_executable(arclight-bench apps/bench/microbench.cpp apps/bench/bench_phase2.cpp)
    target_include_directories(arclight-bench PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(arclight-bench PRIVATE ce_xpu ce_warnings Threads::Threads)
    ce_add_ocloc_kernel(TARGET arclight-bench SOURCE src/kernels/opencl/microbench.cl
        HEADER_OUT microbench.hpp SYMBOL microbench GRF_MODE 128)
    # LSC overrides are module-wide. Keep them away from compute and GEMM.
    foreach(mode IN ITEMS 1 5)
        ce_add_ocloc_kernel(TARGET arclight-bench SOURCE src/kernels/opencl/microbench.cl
            HEADER_OUT micro_lsc${mode}.hpp SYMBOL micro_lsc${mode} GRF_MODE 128
            EXTRA_OPTIONS "-DSTREAM_ONLY -igc_opts 'LscLoadCacheControlOverride=${mode}'")
    endforeach()
    if(BUILD_TESTING)
        add_executable(test_micro_b70 tests/contract/test_micro_b70.cpp)
        add_dependencies(test_micro_b70 arclight-bench)
        target_include_directories(test_micro_b70 PRIVATE tests apps/bench "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(test_micro_b70 PRIVATE ce_xpu ce_warnings)
        add_test(NAME test_micro_b70 COMMAND test_micro_b70)
    endif()
endif()

if(CE_HAS_OCLOC)
    target_sources(ce_quant PRIVATE src/quant/qat_backend.cpp src/quant/exl3_backend.cpp)
    target_link_libraries(arclight-bench PRIVATE ce_quant)
    # Compile a single prefill variant. Decode modules and dispatch stay identical.
    set(CE_QAT_TILE B1a CACHE STRING "QAT prefill: B1a (64x256 A), B1b (64x256 A+B), B2 (128x128 A+B)")
    set_property(CACHE CE_QAT_TILE PROPERTY STRINGS B1a B1b B2)
    option(CE_QAT_INTERLEAVE "Fold the previous QAT group at the next k=0 DPAS" ON)
    option(CE_QAT_PREFETCH "Hint QAT weight prefetch two groups ahead" ON)
    if(NOT CE_QAT_TILE MATCHES "^(B1a|B1b|B2)$")
        message(FATAL_ERROR "CE_QAT_TILE must be B1a, B1b or B2")
    endif()
    set(qat_options "-cl-fp32-correctly-rounded-divide-sqrt")
    foreach(flag IN ITEMS CE_QAT_INTERLEAVE CE_QAT_PREFETCH)
        if(${flag})
            string(APPEND qat_options " -D${flag}=1")
        endif()
    endforeach()
    if(NOT CE_QAT_TILE STREQUAL "B1a")
        string(APPEND qat_options " -DCE_QAT_SLM_B=1")
    endif()
    if(CE_QAT_TILE STREQUAL "B2")
        string(APPEND qat_options " -DCE_QAT_SQUARE=1")
        target_compile_definitions(ce_quant PUBLIC CE_QAT_SQUARE=1)
    endif()
    target_compile_definitions(arclight-bench PRIVATE CE_QAT_TILE="${CE_QAT_TILE}"
        CE_QAT_INTERLEAVE=$<BOOL:${CE_QAT_INTERLEAVE}> CE_QAT_PREFETCH=$<BOOL:${CE_QAT_PREFETCH}>)
    ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/qat_gemm.cl
        HEADER_OUT qat_gemm.hpp SYMBOL qat_gemm GRF_MODE 256 EXTRA_OPTIONS "${qat_options}")
    foreach(kernel IN ITEMS int8_gemm exl3_gemv)
        ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/${kernel}.cl
            HEADER_OUT ${kernel}.hpp SYMBOL ${kernel} GRF_MODE 256)
    endforeach()
    ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/exl3_gemv.cl
        HEADER_OUT exl3_fixed.hpp SYMBOL exl3_fixed GRF_MODE 128 EXTRA_OPTIONS "-DFIXED_RATES")
    ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/fwht_a8.cl
        HEADER_OUT fwht_a8.hpp SYMBOL fwht_a8 GRF_MODE 128
        EXTRA_OPTIONS "-cl-fp32-correctly-rounded-divide-sqrt")
    ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/repack_exl3.cl
        HEADER_OUT repack_exl3.hpp SYMBOL repack_exl3 GRF_MODE 128)
    target_link_libraries(ce_quant PUBLIC ce_xpu)
    target_include_directories(ce_quant PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/repack_qat.cl
        HEADER_OUT repack_qat.hpp SYMBOL repack_qat GRF_MODE 128)
    ce_add_ocloc_kernel(TARGET ce_quant SOURCE src/kernels/opencl/qat_gemv.cl
        HEADER_OUT qat_gemv.hpp SYMBOL qat_gemv GRF_MODE 256
        EXTRA_OPTIONS "-cl-fp32-correctly-rounded-divide-sqrt")
    if(BUILD_TESTING)
        add_executable(test_exl3_b70 tests/contract/test_exl3_b70.cpp)
        target_include_directories(test_exl3_b70 PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(test_exl3_b70 PRIVATE ce_quant ce_warnings Threads::Threads)
        add_test(NAME test_exl3_b70 COMMAND test_exl3_b70)

        add_executable(test_qat_b70 tests/contract/test_qat_b70.cpp)
        add_dependencies(test_qat_b70 arclight-bench)
        target_include_directories(test_qat_b70 PRIVATE tests apps/bench "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(test_qat_b70 PRIVATE ce_quant ce_warnings Threads::Threads)
        ce_add_ocloc_kernel(TARGET test_qat_b70 SOURCE src/kernels/opencl/qat_gemv.cl
            HEADER_OUT qat_stream.hpp SYMBOL qat_stream GRF_MODE 256
            EXTRA_OPTIONS "-cl-fp32-correctly-rounded-divide-sqrt -igc_opts 'LscLoadCacheControlOverride=5'")
        add_test(NAME test_qat_b70 COMMAND test_qat_b70)
    endif()
endif()

if(CE_HAS_OCLOC)
    add_library(ce_model STATIC src/model/glimmer_ops.cpp src/model/kv_cache.cpp
        src/model/glimmer_weights.cpp src/model/glimmer_runner.cpp
        src/model/session_pool.cpp src/model/prefix_transfer.cpp
        src/model/dflash2.cpp src/model/suffix_cache.cpp src/model/target_sampling.cpp src/model/spec_runner.cpp)
    ce_add_ocloc_kernel(TARGET ce_model SOURCE src/kernels/opencl/dflash2.cl
        HEADER_OUT dflash2_kernels.hpp SYMBOL dflash2 GRF_MODE 256
        EXTRA_OPTIONS "-I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/opencl" DEPENDS src/kernels/opencl/spec_round.clh)
    ce_add_ocloc_kernel(TARGET ce_model SOURCE src/kernels/opencl/spec_round.cl
        HEADER_OUT spec_round.hpp SYMBOL spec_round GRF_MODE 128
        EXTRA_OPTIONS "-I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/opencl" DEPENDS src/kernels/opencl/spec_round.clh)
    ce_add_ocloc_kernel(TARGET ce_model SOURCE src/kernels/opencl/glimmer_attn.cl
        HEADER_OUT glimmer_attn.hpp SYMBOL glimmer_attn GRF_MODE 256)
    ce_add_ocloc_kernel(TARGET ce_model SOURCE src/kernels/opencl/bf16_ref.cl
        HEADER_OUT bf16_ref.hpp SYMBOL bf16_ref GRF_MODE 128)
    target_link_libraries(ce_model PUBLIC ce_core ce_xpu ce_quant PRIVATE ce_warnings)
    target_include_directories(ce_model PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    foreach(kernel IN ITEMS glimmer_seams lm_head)
        ce_add_ocloc_kernel(TARGET ce_model SOURCE src/kernels/opencl/${kernel}.cl
            HEADER_OUT ${kernel}.hpp SYMBOL ${kernel} GRF_MODE 128
            EXTRA_OPTIONS "-cl-fp32-correctly-rounded-divide-sqrt")
    endforeach()
endif()

if(BUILD_TESTING)
    if(CE_HAS_OCLOC)
        add_executable(test_attn_b70 tests/contract/test_attn_b70.cpp)
        target_include_directories(test_attn_b70 PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(test_attn_b70 PRIVATE ce_model ce_warnings Threads::Threads)
        add_test(NAME test_attn_b70 COMMAND test_attn_b70)
        add_executable(test_graph_b70 tests/contract/test_graph_b70.cpp)
        target_link_libraries(test_graph_b70 PRIVATE ce_model ce_warnings Threads::Threads)
        add_test(NAME test_graph_b70 COMMAND test_graph_b70)
        add_executable(test_seams_b70 tests/contract/test_seams_b70.cpp)
        target_include_directories(test_seams_b70 PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(test_seams_b70 PRIVATE ce_model ce_quant ce_warnings)
        add_test(NAME test_seams_b70 COMMAND test_seams_b70)
    else()
        add_executable(test_attn_b70 tests/contract/test_attn_b70.cpp)
        target_include_directories(test_attn_b70 PRIVATE tests)
        target_compile_definitions(test_attn_b70 PRIVATE CE_ATTN_HOST_ONLY)
        target_link_libraries(test_attn_b70 PRIVATE ce_core ce_warnings)
        add_test(NAME test_attn_b70 COMMAND test_attn_b70)
        add_executable(test_scratch tests/contract/test_seams_b70.cpp)
        target_compile_definitions(test_scratch PRIVATE CE_SCRATCH_ONLY)
        target_link_libraries(test_scratch PRIVATE ce_core ce_warnings)
        add_test(NAME test_scratch COMMAND test_scratch)
    endif()
endif()

if(CE_HAS_OCLOC)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    add_executable(arclight-serve apps/serve/main.cpp src/serve/engine_adapter.cpp)
    target_link_libraries(arclight-serve PRIVATE ce_serve ce_model ce_text ce_core OpenSSL::Crypto Threads::Threads ce_warnings)
    add_executable(arclight-verify apps/verify/main.cpp apps/verify/phase5.cpp)
    if(BUILD_TESTING)
        add_executable(trace_production tests/contract/trace_production.cpp)
        target_link_libraries(trace_production PRIVATE ce_model ce_text ce_warnings Threads::Threads)
    endif()
    target_link_libraries(arclight-verify PRIVATE ce_model ce_text ce_warnings OpenSSL::Crypto Threads::Threads)
    if(CE_ENABLE_TELEMETRY)
        # Compile the GPU recorder once with the runner. Host-only tests
        # compile the same source without the Level Zero ring implementation.
        target_compile_definitions(ce_model PUBLIC CE_TELEMETRY_GPU)
        target_sources(ce_model PRIVATE src/telemetry/tap_recorder.cpp src/telemetry/live_tap.cpp)
        target_link_libraries(ce_model PRIVATE Threads::Threads)
        target_sources(arclight-verify PRIVATE apps/verify/phase6.cpp apps/verify/tap_bcs.cpp
            src/telemetry/autobrane.cpp apps/verify/shootout.cpp src/telemetry/replay_abc.cpp src/quant/glimmer_ref.cpp)
        # Track 0 diagnostic profiler: diagnostic builds only. Never in release.
        add_executable(arclight-profile-track0 apps/verify/profile_track0.cpp)
        target_link_libraries(arclight-profile-track0 PRIVATE ce_model ce_text ce_warnings OpenSSL::Crypto Threads::Threads)
    endif()
endif()

if(BUILD_TESTING)
    add_executable(test_prefix_cache tests/test_prefix_cache.cpp)
    target_link_libraries(test_prefix_cache PRIVATE ce_core ce_warnings Threads::Threads)
    add_test(NAME test_prefix_cache COMMAND test_prefix_cache)

    add_executable(test_session_pool_b70 tests/contract/test_session_pool_b70.cpp)
    target_link_libraries(test_session_pool_b70 PRIVATE ce_core ce_warnings)
    if(CE_HAS_OCLOC)
        target_compile_definitions(test_session_pool_b70 PRIVATE CE_SESSION_POOL_GPU)
        target_link_libraries(test_session_pool_b70 PRIVATE ce_model Threads::Threads)
    endif()
    add_test(NAME test_session_pool_b70 COMMAND test_session_pool_b70)

    foreach(dflash2_test IN ITEMS test_dflash2_b70 test_dflash2_dpas_b70 test_dflash2_s8_s1a_b70)
        add_executable(${dflash2_test} tests/contract/${dflash2_test}.cpp)
        target_include_directories(${dflash2_test} PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
        target_link_libraries(${dflash2_test} PRIVATE ce_core ce_warnings)
        if(CE_HAS_OCLOC)
            target_compile_definitions(${dflash2_test} PRIVATE CE_DFLASH_GPU)
            target_link_libraries(${dflash2_test} PRIVATE ce_model Threads::Threads)
        else()
            target_sources(${dflash2_test} PRIVATE src/model/target_sampling.cpp src/model/suffix_cache.cpp)
        endif()
        add_test(NAME ${dflash2_test} COMMAND ${dflash2_test})
    endforeach()
    add_executable(test_runner_b70 tests/contract/test_runner_b70.cpp src/quant/glimmer_ref.cpp)
    target_include_directories(test_runner_b70 PRIVATE tests "${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(test_runner_b70 PRIVATE ce_quant ce_warnings Threads::Threads)
    if(CE_HAS_OCLOC)
        target_compile_definitions(test_runner_b70 PRIVATE CE_RUNNER_GPU)
        target_link_libraries(test_runner_b70 PRIVATE ce_model OpenSSL::Crypto)
    endif()
    add_test(NAME test_runner_b70 COMMAND test_runner_b70)
endif()
