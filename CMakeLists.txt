cmake_minimum_required(VERSION 3.24)
project(hpz VERSION 0.1.0 LANGUAGES CXX CUDA)

find_package(CUDAToolkit 12.8 REQUIRED)
add_library(hpz src/codec.cu src/hpg/codec.cu src/extent.cpp src/format.cpp)
target_include_directories(hpz PUBLIC include)
target_compile_features(hpz PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_link_libraries(hpz PRIVATE CUDA::cudart)

add_executable(hpz_cli src/cli.cpp)
set_target_properties(hpz_cli PROPERTIES OUTPUT_NAME hpz)
target_link_libraries(hpz_cli PRIVATE hpz CUDA::cudart)

include(CTest)
if(BUILD_TESTING)
    add_executable(hpz_hpg_roundtrip tests/hpg_roundtrip.cpp)
    target_link_libraries(hpz_hpg_roundtrip PRIVATE hpz CUDA::cudart)
    add_test(NAME hpz_hpg_roundtrip COMMAND hpz_hpg_roundtrip)
    set_tests_properties(hpz_hpg_roundtrip PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(hpz_hpg_books tests/hpg_books.cu)
    target_compile_features(hpz_hpg_books PRIVATE cuda_std_17)
    target_include_directories(hpz_hpg_books PRIVATE include)
    target_link_libraries(hpz_hpg_books PRIVATE CUDA::cudart)
    add_test(NAME hpz_hpg_books COMMAND hpz_hpg_books)
    set_tests_properties(hpz_hpg_books PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(hpz_tests tests/positions.cu)
    target_compile_features(hpz_tests PRIVATE cuda_std_17)
    target_link_libraries(hpz_tests PRIVATE hpz CUDA::cudart)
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
    add_executable(hpz_hpg_bench benchmarks/hpg.cpp)
    target_link_libraries(hpz_hpg_bench PRIVATE hpz CUDA::cudart)

    add_executable(hpz_hpg_host_bench benchmarks/hpg_host.cpp)
    target_compile_definitions(hpz_hpg_host_bench PRIVATE HPZ_USE_HOST_API=1)
    target_link_libraries(hpz_hpg_host_bench PRIVATE hpz CUDA::cudart)

    add_executable(hpz_bench benchmarks/resident.cu)
    target_compile_features(hpz_bench PRIVATE cuda_std_17)
    target_link_libraries(hpz_bench PRIVATE hpz CUDA::cudart)
endif()
