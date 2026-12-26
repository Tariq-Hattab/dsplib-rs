# SPDX-FileCopyrightText: 2026 Tariq Hattab
# SPDX-FileContributor: Tariq Hattab
# SPDX-License-Identifier: AGPL-3.0-or-later

cmake_minimum_required(VERSION 3.20)
project(dsplib_infomap LANGUAGES CXX)

set(sha "887ae4a0354c3ef4e145d9d95eb241476601654d901994f15bbdbe7f64c57c17")
set(archive "$ENV{DSPLIB_INFOMAP_ARCHIVE}")
if(NOT archive)
    set(archive "${CMAKE_BINARY_DIR}/infomap-${sha}.tar.gz")
    if(NOT EXISTS "${archive}")
        file(DOWNLOAD
            "https://files.pythonhosted.org/packages/f7/32/5d665ea677565dd0799161ee7d50c0b1cfa77ae64a32a8175d226206260b/infomap-2.16.1.tar.gz"
            "${archive}" TLS_VERIFY ON EXPECTED_HASH "SHA256=${sha}")
    endif()
endif()
file(SHA256 "${archive}" actual)
if(NOT actual STREQUAL sha)
    message(FATAL_ERROR "Infomap 2.16.1 source checksum mismatch")
endif()
set(base "${CMAKE_BINARY_DIR}/infomap-2.16.1")
if(NOT EXISTS "${base}/.extracted")
    file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${CMAKE_BINARY_DIR}")
    file(TOUCH "${base}/.extracted")
endif()

file(GLOB_RECURSE sources "${base}/src/*.cpp")
add_library(dsplib_infomap STATIC bridge.cpp ${sources})
target_compile_features(dsplib_infomap PRIVATE cxx_std_17)
target_compile_definitions(dsplib_infomap PRIVATE AS_LIB NOMINMAX)
# Keep src/io off the search path. On a case-insensitive volume its Features.h
# would hide the Linux system header <features.h>. Infomap includes io/ from src.
target_include_directories(dsplib_infomap PRIVATE
    "${base}" "${base}/src" "${base}/src/core" "${base}/src/core/iterators"
    "${base}/src/utils"
    "${base}/vendor/nlohmann_json/include" "${base}/vendor/fmt/include")
if(MSVC)
    target_compile_options(dsplib_infomap PRIVATE /EHsc /utf-8 /bigobj)
elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    # Round products before summing them to match the reference trial codelengths.
    target_compile_options(dsplib_infomap PRIVATE -ffp-contract=off)
endif()
set_target_properties(dsplib_infomap PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/lib")
