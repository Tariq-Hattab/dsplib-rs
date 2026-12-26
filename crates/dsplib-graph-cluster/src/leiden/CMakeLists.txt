# SPDX-FileCopyrightText: 2026 Tariq Hattab
# SPDX-FileContributor: Tariq Hattab
# SPDX-License-Identifier: AGPL-3.0-or-later

cmake_minimum_required(VERSION 3.23)
project(dsplib_igraph LANGUAGES C CXX)

function(unpack name url sha)
    set(archive "$ENV{DSPLIB_${name}_ARCHIVE}")
    if(NOT archive)
        set(archive "${CMAKE_BINARY_DIR}/${name}-${sha}.tar.gz")
        if(NOT EXISTS "${archive}")
            file(DOWNLOAD "${url}" "${archive}" TLS_VERIFY ON EXPECTED_HASH "SHA256=${sha}")
        endif()
    endif()
    file(SHA256 "${archive}" actual)
    if(NOT actual STREQUAL sha)
        message(FATAL_ERROR "${name} source checksum mismatch")
    endif()
    set(marker "${CMAKE_BINARY_DIR}/${name}-${sha}.extracted")
    if(NOT EXISTS "${marker}")
        file(ARCHIVE_EXTRACT INPUT "${archive}" DESTINATION "${CMAKE_BINARY_DIR}")
        file(TOUCH "${marker}")
    endif()
endfunction()

unpack(IGRAPH
    "https://files.pythonhosted.org/packages/23/be/56bef1919005b4caf1f71522b300d359f7faeb7ae93a3b0baa9b4f146a87/igraph-1.0.0.tar.gz"
    "2414d0be2e4d77ee5357807d100974b40f6082bb1bb71988ec46cfb6728651ee")
set(core "${CMAKE_BINARY_DIR}/igraph-1.0.0/vendor/source/igraph")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(BUILD_TESTING OFF CACHE BOOL "")
foreach(library IN ITEMS ARPACK BLAS LAPACK PLFIT GMP)
    set(IGRAPH_USE_INTERNAL_${library} ON CACHE STRING "")
endforeach()
foreach(feature IN ITEMS GRAPHML GLPK INFOMAP OPENMP)
    set(IGRAPH_${feature}_SUPPORT OFF CACHE STRING "")
endforeach()
set(IGRAPH_ENABLE_TLS ON CACHE STRING "")
set(IGRAPH_ENABLE_LTO OFF CACHE STRING "")
add_subdirectory("${core}" core EXCLUDE_FROM_ALL)
# igraph 1.0.0 references Infomap types even when its Infomap backend is off.
set_source_files_properties("${core}/src/community/infomap.cpp"
    TARGET_DIRECTORY igraph PROPERTIES HEADER_FILE_ONLY ON)

unpack(LEIDEN
    "https://codeload.github.com/vtraag/libleidenalg/tar.gz/refs/tags/0.13.0"
    "134e33bf68222b301cf5fbe93b5a8af222f2910caac34b85e33afac6e9365d2a")
set(leiden "${CMAKE_BINARY_DIR}/libleidenalg-0.13.0")
add_library(dsplib_leiden STATIC
    bridge.cpp
    "${leiden}/src/GraphHelper.cpp"
    "${leiden}/src/Optimiser.cpp"
    "${leiden}/src/MutableVertexPartition.cpp"
    "${leiden}/src/ResolutionParameterVertexPartition.cpp"
    "${leiden}/src/LinearResolutionParameterVertexPartition.cpp"
    "${leiden}/src/RBConfigurationVertexPartition.cpp")
include(GenerateExportHeader)
generate_export_header(dsplib_leiden BASE_NAME libleidenalg)
# libleidenalg includes <igraph/igraph.h>, but the igraph sources provide
# <igraph.h>. This header forwards one to the other.
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/include/igraph/igraph.h" CONTENT "#include <igraph.h>\n")
target_compile_features(dsplib_leiden PRIVATE cxx_std_17)
target_compile_definitions(dsplib_leiden PRIVATE NOMINMAX)
target_include_directories(dsplib_leiden PRIVATE
    "${leiden}/include" "${CMAKE_BINARY_DIR}" "${CMAKE_BINARY_DIR}/include")
target_link_libraries(dsplib_leiden PRIVATE igraph)
if(MSVC)
    target_compile_options(dsplib_leiden PRIVATE /EHsc /utf-8)
endif()
