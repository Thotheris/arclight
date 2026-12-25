cmake_minimum_required(VERSION 3.25)

get_filename_component(dir "${HEADER_OUT}" DIRECTORY)
get_filename_component(src_dir "${SOURCE}" DIRECTORY)
file(MAKE_DIRECTORY "${dir}")

set(options "-cl-std=CL3.0 -cl-intel-${GRF_MODE}-GRF-per-thread -I${src_dir}")
if(EXTRA_OPTIONS)
    string(APPEND options " ${EXTRA_OPTIONS}")
endif()

# Compute a content-addressed cache key covering compiler identity, this embed
# script, source bytes, all declared and #include "..." local headers, options,
# GRF mode, and spill policy. Cache hits bypass ocloc and hex regex rewriting
# across release/diagnostic presets, worktrees, and clean rebuilds.
set(cache_entry "")
if(CACHE_DIR AND NOT CACHE_DIR STREQUAL "")
    file(SHA256 "${OCLOC}" ocloc_bin_sha)
    execute_process(COMMAND "${OCLOC}" --version
        RESULT_VARIABLE ocloc_ver_rc OUTPUT_VARIABLE ocloc_ver_out ERROR_VARIABLE ocloc_ver_err)
    file(SHA256 "${CMAKE_CURRENT_LIST_FILE}" script_sha)
    file(SHA256 "${SOURCE}" source_sha)

    set(dep_files "")
    if(EXTRA_DEPS)
        string(REPLACE "|" ";" dep_files "${EXTRA_DEPS}")
    endif()
    # Discover local #include "..." dependencies relative to src_dir so edits
    # to local .h/.clh files always invalidate cached headers.
    file(STRINGS "${SOURCE}" inc_lines REGEX "^[ \t]*#[ \t]*include[ \t]+\"[^\"]+\"")
    foreach(inc_line IN LISTS inc_lines)
        if(inc_line MATCHES "#[ \t]*include[ \t]+\"([^\"]+)\"")
            set(inc_rel "${CMAKE_MATCH_1}")
            if(EXISTS "${src_dir}/${inc_rel}")
                get_filename_component(inc_abs "${src_dir}/${inc_rel}" ABSOLUTE)
                list(APPEND dep_files "${inc_abs}")
            endif()
        endif()
    endforeach()
    if(dep_files)
        list(REMOVE_DUPLICATES dep_files)
        list(SORT dep_files)
    endif()
    set(deps_manifest "")
    foreach(dep IN LISTS dep_files)
        if(EXISTS "${dep}" AND NOT IS_DIRECTORY "${dep}")
            file(SHA256 "${dep}" dep_sha)
            string(APPEND deps_manifest "${dep}:${dep_sha}\n")
        endif()
    endforeach()

    set(key_material
        "ce_ocloc_cache_v1\n"
        "device=bmg_g31\n"
        "ocloc_sha=${ocloc_bin_sha}\n"
        "ocloc_ver=${ocloc_ver_rc}:${ocloc_ver_out}:${ocloc_ver_err}\n"
        "script_sha=${script_sha}\n"
        "symbol=${SYMBOL}\n"
        "grf=${GRF_MODE}\n"
        "allow_spill=${ALLOW_SPILL}\n"
        "options=${options}\n"
        "source_sha=${source_sha}\n"
        "deps=\n${deps_manifest}"
    )
    string(SHA256 cache_key "${key_material}")
    set(cache_entry "${CACHE_DIR}/${SYMBOL}-${cache_key}.hpp")

    if(EXISTS "${cache_entry}")
        file(READ "${cache_entry}" cached_text)
        set(cache_valid FALSE)
        if(cached_text MATCHES "inline constexpr OclocBinary ${SYMBOL}\\{\n[ \t]*${SYMBOL}_bytes, sizeof\\(${SYMBOL}_bytes\\), ([0-9]+), ([0-9]+), ([0-9]+), \"([0-9a-f]+)\"")
            set(c_grf "${CMAKE_MATCH_1}")
            set(c_spill "${CMAKE_MATCH_2}")
            set(c_slm "${CMAKE_MATCH_3}")
            set(c_sha "${CMAKE_MATCH_4}")
            string(LENGTH "${c_sha}" c_sha_len)
            if(c_grf EQUAL GRF_MODE AND c_sha_len EQUAL 64 AND c_slm LESS_EQUAL 131072 AND
               (c_spill EQUAL 0 OR ALLOW_SPILL))
                set(cache_valid TRUE)
            endif()
        endif()
        if(cache_valid)
            file(COPY_FILE "${cache_entry}" "${HEADER_OUT}")
            return()
        else()
            file(REMOVE "${cache_entry}")
        endif()
    endif()
endif()

set(bin "${HEADER_OUT}.bin")
file(REMOVE "${bin}")
execute_process(COMMAND "${OCLOC}" compile -file "${SOURCE}" -device bmg_g31
    --format zebin -options "${options}" -o "${bin}"
    RESULT_VARIABLE status OUTPUT_VARIABLE log ERROR_VARIABLE log)
if(NOT status STREQUAL "0" OR NOT EXISTS "${bin}")
    message(FATAL_ERROR "ocloc failed for ${SOURCE}\n${log}")
endif()

# Locate SHT_ZEBIN_ZEINFO in little-endian ELF64. Reading only this section
# prevents strings in SPIR-V or build options from impersonating metadata.
function(read_uint out offset width)
    math(EXPR offset "${offset}")
    file(READ "${bin}" hex OFFSET ${offset} LIMIT ${width} HEX)
    string(REGEX MATCHALL ".." bytes "${hex}")
    list(REVERSE bytes)
    list(JOIN bytes "" value)
    math(EXPR value "0x${value}")
    set(${out} "${value}" PARENT_SCOPE)
endfunction()

file(READ "${bin}" magic LIMIT 6 HEX)
if(NOT magic STREQUAL "7f454c460201")
    message(FATAL_ERROR "Expected ELF64 little-endian zebin from ${SOURCE}")
endif()
read_uint(table 40 8)
read_uint(stride 58 2)
read_uint(count 60 2)
math(EXPR last "${count} - 1")
foreach(i RANGE ${last})
    math(EXPR section "${table} + ${stride} * ${i}")
    read_uint(type "${section} + 4" 4)
    if(type EQUAL 0xff000011)
        read_uint(offset "${section} + 24" 8)
        read_uint(length "${section} + 32" 8)
        file(READ "${bin}" info OFFSET ${offset} LIMIT ${length})
        break()
    endif()
endforeach()

# IGC omits zero spill_size/slm_size. The "spilled around" warning
# estimates registers, whereas .ze_info reports actual bytes per kernel.
if(NOT info MATCHES "kernels:" OR NOT info MATCHES "\n[.][.][.]")
    message(FATAL_ERROR "Missing or incomplete .ze_info in ${bin}")
endif()
set(spill_size 0)
set(slm_size 0)
set(environments 0)
set(grfs 0)
string(REPLACE "\n" ";" lines "${info}")
foreach(line IN LISTS lines)
    string(STRIP "${line}" line)
    if(line STREQUAL "execution_env:")
        math(EXPR environments "${environments} + 1")
    elseif(line MATCHES "^(grf_count|spill_size|slm_size):")
        if(NOT line MATCHES "^([a-z_]+):[ \t]+([0-9]+)$")
            message(FATAL_ERROR "Invalid .ze_info field ${line}")
        endif()
        set(field "${CMAKE_MATCH_1}")
        set(value "${CMAKE_MATCH_2}")
        if(field STREQUAL "grf_count")
            math(EXPR grfs "${grfs} + 1")
            if(NOT value EQUAL GRF_MODE)
                message(FATAL_ERROR "${SOURCE} requested ${GRF_MODE} GRF, got ${value}")
            endif()
        elseif(value GREATER ${field})
            set(${field} "${value}")
        endif()
    endif()
endforeach()
if(NOT grfs OR NOT grfs EQUAL environments OR (log MATCHES "spilled around [1-9]" AND NOT spill_size))
    message(FATAL_ERROR "Inconsistent ocloc metadata for ${SOURCE}\n${log}")
endif()
if(slm_size GREATER 131072 OR (spill_size GREATER 0 AND NOT ALLOW_SPILL))
    message(FATAL_ERROR "${SOURCE} exceeds hardware budget (spill ${spill_size} B, SLM ${slm_size} B)\n${log}")
endif()

# Hash the raw bytes, including NULs. string(SHA256) on HEX would hash ASCII.
file(SHA256 "${bin}" sha)
file(READ "${bin}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)" "\\1\n" bytes "${bytes}")
file(WRITE "${HEADER_OUT}" "#pragma once
#include <cstddef>
#include <cstdint>
namespace ce::xpu {
#ifndef CE_XPU_OCLOC_BINARY_DEFINED
#define CE_XPU_OCLOC_BINARY_DEFINED
struct OclocBinary {
    const std::uint8_t* data;
    std::size_t size;
    std::uint32_t grf_mode, spill_bytes, slm_bytes;
    const char* sha256_hex;
};
#endif
inline constexpr std::uint8_t ${SYMBOL}_bytes[] = {
${bytes}
};
inline constexpr OclocBinary ${SYMBOL}{
    ${SYMBOL}_bytes, sizeof(${SYMBOL}_bytes), ${GRF_MODE}, ${spill_size}, ${slm_size}, \"${sha}\"
};
}
")
file(REMOVE "${bin}")

if(cache_entry AND NOT cache_entry STREQUAL "")
    file(MAKE_DIRECTORY "${CACHE_DIR}")
    string(RANDOM LENGTH 12 rand_suffix)
    set(cache_tmp "${cache_entry}.tmp.${rand_suffix}")
    file(COPY_FILE "${HEADER_OUT}" "${cache_tmp}")
    file(RENAME "${cache_tmp}" "${cache_entry}")
endif()
