cmake_minimum_required(VERSION 3.24)
project(hpz VERSION 0.1.0 LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.8 REQUIRED)
find_package(Threads REQUIRED)
find_package(ZLIB 1.2.9 REQUIRED)

add_library(hpz src/codec.cu src/extent.cpp src/format.cpp)
target_include_directories(hpz PUBLIC include)
target_compile_features(hpz PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_link_libraries(hpz PRIVATE CUDA::cudart Threads::Threads ZLIB::ZLIB)

find_package(OpenMP QUIET COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(hpz PRIVATE OpenMP::OpenMP_CXX)
endif()

# Use accelerated IEEE CRC32 when available. zlib remains the portable fallback.
find_package(libdeflate CONFIG QUIET)
set(HPZ_CRC32_IMPLEMENTATION "zlib")
set(HPZ_LIBDEFLATE_LINK_LIBRARY "")
if(TARGET libdeflate::libdeflate_shared)
    target_link_libraries(hpz PRIVATE libdeflate::libdeflate_shared)
    target_compile_definitions(hpz PRIVATE HPZ_LIBDEFLATE_CRC32)
    set(HPZ_CRC32_IMPLEMENTATION "libdeflate")
    set(HPZ_LIBDEFLATE_LINK_LIBRARY "-ldeflate")
elseif(NOT CMAKE_DISABLE_FIND_PACKAGE_libdeflate AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Linux distributions often install the runtime library without the
    # development package that provides libdeflate's CMake configuration.
    find_library(HPZ_LIBDEFLATE_RUNTIME NAMES libdeflate.so.0)
    mark_as_advanced(HPZ_LIBDEFLATE_RUNTIME)
    if(HPZ_LIBDEFLATE_RUNTIME)
        target_link_libraries(hpz PRIVATE "${HPZ_LIBDEFLATE_RUNTIME}")
        target_compile_definitions(hpz PRIVATE HPZ_LIBDEFLATE_CRC32 HPZ_LIBDEFLATE_RUNTIME)
        set(HPZ_CRC32_IMPLEMENTATION "libdeflate")
        set(HPZ_LIBDEFLATE_LINK_LIBRARY "${HPZ_LIBDEFLATE_RUNTIME}")
    endif()
endif()
message(STATUS "HPZ CRC32 implementation: ${HPZ_CRC32_IMPLEMENTATION}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/hpz-crc-libs.txt" "${HPZ_LIBDEFLATE_LINK_LIBRARY}\n")

add_executable(hpz_cli src/cli.cpp)
set_target_properties(hpz_cli PROPERTIES OUTPUT_NAME hpz)
target_link_libraries(hpz_cli PRIVATE hpz CUDA::cudart)

include(CTest)
if(BUILD_TESTING)
    add_executable(hpz_output_tests tests/output.cpp)
    target_link_libraries(hpz_output_tests PRIVATE hpz CUDA::cudart)
    add_test(NAME hpz_output COMMAND hpz_output_tests)

    add_executable(hpz_tests tests/positions.cu)
    target_compile_features(hpz_tests PRIVATE cuda_std_17)
    target_link_libraries(hpz_tests PRIVATE hpz CUDA::cudart ZLIB::ZLIB)
    add_test(NAME hpz_positions COMMAND hpz_tests "${CMAKE_CURRENT_SOURCE_DIR}/tests/packed-k-v1.hpz")
    set_tests_properties(hpz_positions PROPERTIES SKIP_RETURN_CODE 77)

    # GNU ld can intercept CUDA calls from the static library without
    # introducing test hooks in the compressor.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT BUILD_SHARED_LIBS)
        add_executable(hpz_transfer_tests tests/transfers.cpp)
        target_link_libraries(hpz_transfer_tests PRIVATE hpz CUDA::cudart)
        target_link_options(hpz_transfer_tests PRIVATE
            "LINKER:--wrap=cudaMemcpyAsync" "LINKER:--wrap=cudaMemGetInfo" "LINKER:--wrap=cudaMallocAsync")
        add_test(NAME hpz_transfers COMMAND hpz_transfer_tests)
        set_tests_properties(hpz_transfers PROPERTIES SKIP_RETURN_CODE 77)
    endif()
endif()

option(HPZ_BUILD_BENCHMARKS "Build the HACC benchmark with resident input and output" OFF)
if(HPZ_BUILD_BENCHMARKS)
    add_executable(hpz_bench benchmarks/resident.cu)
    target_compile_features(hpz_bench PRIVATE cuda_std_17)
    target_link_libraries(hpz_bench PRIVATE hpz CUDA::cudart)
endif()
