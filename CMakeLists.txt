cmake_minimum_required(VERSION 3.20)
project(strix_virtual_kv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(STRIX_VIRTUAL_KV_BUILD_TESTS "Build standalone C++20 host tests" ON)
option(STRIX_VIRTUAL_KV_BUILD_BENCH "Build standalone trace-replay bench" ON)
option(STRIX_VIRTUAL_KV_ENABLE_URING "Enable Linux io_uring when liburing is installed" ON)

add_library(strix_virtual_kv STATIC
    src/core/extent_io.cpp
    src/core/io_arbiter.cpp
    src/serve/kv_virtual_pool.cpp
)
target_include_directories(strix_virtual_kv PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(MSVC)
    target_compile_options(strix_virtual_kv PRIVATE /W4 /WX)
else()
    target_compile_options(strix_virtual_kv PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
endif()

find_package(Threads REQUIRED)
target_link_libraries(strix_virtual_kv PUBLIC Threads::Threads)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND STRIX_VIRTUAL_KV_ENABLE_URING)
    find_path(LIBURING_INCLUDE_DIR liburing.h)
    find_library(LIBURING_LIBRARY uring)
    if(LIBURING_INCLUDE_DIR AND LIBURING_LIBRARY)
        target_compile_definitions(strix_virtual_kv PUBLIC STRIX_HAVE_LIBURING=1)
        target_include_directories(strix_virtual_kv PUBLIC "${LIBURING_INCLUDE_DIR}")
        target_link_libraries(strix_virtual_kv PUBLIC "${LIBURING_LIBRARY}")
    endif()
endif()

if(STRIX_VIRTUAL_KV_BUILD_BENCH)
    add_executable(kv_tier_trace_bench tools/bench/kv_tier_trace_bench.cpp)
    target_link_libraries(kv_tier_trace_bench PRIVATE strix_virtual_kv)
    add_executable(kv_baselines_bench tools/bench/kv_baselines_bench.cpp)
    target_link_libraries(kv_baselines_bench PRIVATE strix_virtual_kv)
    if(MSVC)
        target_compile_options(kv_baselines_bench PRIVATE /W4 /WX)
    else()
        target_compile_options(kv_baselines_bench PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror)
    endif()
endif()

if(STRIX_VIRTUAL_KV_BUILD_TESTS)
    enable_testing()
    if(TARGET kv_baselines_bench)
        add_test(NAME kv_baselines_smoke COMMAND kv_baselines_bench --steps 40 --json)
    endif()
    add_executable(kv_slot_allocator_tests tests/kv_slot_allocator_tests.cpp)
    target_link_libraries(kv_slot_allocator_tests PRIVATE strix_virtual_kv)
    add_test(NAME kv_slot_allocator_tests COMMAND kv_slot_allocator_tests)

    add_executable(kv_tier_extent_io_tests tests/kv_tier_extent_io_tests.cpp)
    target_link_libraries(kv_tier_extent_io_tests PRIVATE strix_virtual_kv)
    add_test(NAME kv_tier_extent_io_tests COMMAND kv_tier_extent_io_tests)

    add_executable(kv_virtual_exact_tests tests/kv_virtual_exact_tests.cpp)
    target_link_libraries(kv_virtual_exact_tests PRIVATE strix_virtual_kv)
    add_test(NAME kv_virtual_exact_tests COMMAND kv_virtual_exact_tests)
endif()
