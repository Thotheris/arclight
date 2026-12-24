cmake_minimum_required(VERSION 3.25)

get_filename_component(dir "${HEADER_OUT}" DIRECTORY)
get_filename_component(src_dir "${SOURCE}" DIRECTORY)
file(MAKE_DIRECTORY "${dir}")
set(bin "${HEADER_OUT}.bin")
file(REMOVE "${bin}")
set(options "-cl-std=CL3.0 -cl-intel-${GRF_MODE}-GRF-per-thread -I${src_dir}")
if(EXTRA_OPTIONS)
    string(APPEND options " ${EXTRA_OPTIONS}")
endif()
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
