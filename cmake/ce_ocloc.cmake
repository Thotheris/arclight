include_guard(GLOBAL)

option(CE_REQUIRE_OCLOC "Fail configure if ocloc is missing" OFF)
option(CE_OCLOC_CACHE "Cache content-addressed ocloc zebin headers across presets and build dirs" ON)
set(CE_OCLOC_CACHE_DIR "" CACHE PATH "Override directory for content-addressed ocloc header cache")
find_program(CE_OCLOC_EXECUTABLE NAMES ocloc)
set(CE_HAS_OCLOC OFF)
if(CE_OCLOC_EXECUTABLE AND EXISTS "${CE_OCLOC_EXECUTABLE}")
    set(CE_HAS_OCLOC ON)
elseif(CE_REQUIRE_OCLOC)
    message(FATAL_ERROR "CE_REQUIRE_OCLOC is ON but ocloc was not found")
endif()

# Resolve a shared per-user cache directory when CE_OCLOC_CACHE is enabled.
function(_ce_resolve_ocloc_cache_dir out_var)
    if(NOT CE_OCLOC_CACHE)
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()
    if(CE_OCLOC_CACHE_DIR)
        set(${out_var} "${CE_OCLOC_CACHE_DIR}" PARENT_SCOPE)
    elseif(DEFINED ENV{CE_OCLOC_CACHE_DIR} AND NOT "$ENV{CE_OCLOC_CACHE_DIR}" STREQUAL "")
        set(${out_var} "$ENV{CE_OCLOC_CACHE_DIR}" PARENT_SCOPE)
    elseif(DEFINED ENV{XDG_CACHE_HOME} AND NOT "$ENV{XDG_CACHE_HOME}" STREQUAL "")
        set(${out_var} "$ENV{XDG_CACHE_HOME}/arclight/ocloc" PARENT_SCOPE)
    elseif(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
        set(${out_var} "$ENV{HOME}/.cache/arclight/ocloc" PARENT_SCOPE)
    else()
        set(${out_var} "" PARENT_SCOPE)
    endif()
endfunction()

# Attach to an existing consumer or create a standalone generation target.
# Guard consumers with CE_HAS_OCLOC on hosts where AOT is optional.
function(ce_add_ocloc_kernel)
    cmake_parse_arguments(PARSE_ARGV 0 K "ALLOW_SPILL"
        "TARGET;SOURCE;HEADER_OUT;SYMBOL;GRF_MODE;EXTRA_OPTIONS" "DEPENDS")
    if(K_UNPARSED_ARGUMENTS OR K_KEYWORDS_MISSING_VALUES OR NOT K_TARGET OR
       NOT K_SOURCE OR NOT K_HEADER_OUT OR NOT K_SYMBOL MATCHES "^[A-Za-z_][A-Za-z_0-9]*$"
       OR NOT K_GRF_MODE MATCHES "^(128|256)$")
        message(FATAL_ERROR "Expected TARGET, SOURCE, HEADER_OUT, SYMBOL and GRF_MODE 128 or 256")
    endif()
    if(NOT CE_HAS_OCLOC)
        message(STATUS "Skipping ${K_SYMBOL} (ocloc unavailable)")
        return()
    endif()

    get_filename_component(src "${K_SOURCE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
    get_filename_component(src_dir "${src}" DIRECTORY)
    get_filename_component(out "${K_HEADER_OUT}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}")
    set(script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ocloc_embed.cmake")
    set(extra_deps "")
    if(EXISTS "${src_dir}/common.h")
        list(APPEND extra_deps "${src_dir}/common.h")
    endif()
    set(abs_deps "")
    foreach(dep IN LISTS K_DEPENDS extra_deps)
        get_filename_component(dep_abs "${dep}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND abs_deps "${dep_abs}")
    endforeach()
    list(REMOVE_DUPLICATES abs_deps)
    list(JOIN abs_deps "|" deps_joined)
    _ce_resolve_ocloc_cache_dir(ocloc_cache_dir)
    string(SHA256 id "${out}")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${CMAKE_COMMAND}"
            "-DOCLOC=${CE_OCLOC_EXECUTABLE}" "-DSOURCE=${src}"
            "-DHEADER_OUT=${out}" "-DSYMBOL=${K_SYMBOL}"
            "-DGRF_MODE=${K_GRF_MODE}" "-DEXTRA_OPTIONS=${K_EXTRA_OPTIONS}"
            "-DALLOW_SPILL=${K_ALLOW_SPILL}" "-DEXTRA_DEPS=${deps_joined}"
            "-DCACHE_DIR=${ocloc_cache_dir}" -P "${script}"
        DEPENDS ${abs_deps} "${src}" "${script}" "${CMAKE_CURRENT_FUNCTION_LIST_FILE}" "${CE_OCLOC_EXECUTABLE}"
        COMMENT "Compiling ${K_SYMBOL} for BMG-G31 (${K_GRF_MODE} GRF)"
        VERBATIM)
    add_custom_target("ce_ocloc_${id}" DEPENDS "${out}")
    if(NOT TARGET "${K_TARGET}")
        add_custom_target("${K_TARGET}" ALL)
    endif()
    add_dependencies("${K_TARGET}" "ce_ocloc_${id}")
endfunction()
