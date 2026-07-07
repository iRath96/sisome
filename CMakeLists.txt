cmake_minimum_required(VERSION 3.24)
project(sisome LANGUAGES C CXX OBJCXX)  # C: LLVM's CMake config probes with it

include(FetchContent)
FetchContent_Declare(metal_cpp
    GIT_REPOSITORY https://github.com/bkaradzic/metal-cpp.git
    GIT_TAG        c9727bc9468a90d7ea8fc89d5ee03b8d8992a570 # metal-cpp_27
)
FetchContent_MakeAvailable(metal_cpp)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

# The libTooling scanner (exact record layouts, fast rescans). Falls back to
# the Python reference implementation when LLVM/Clang dev libs are absent.
option(SISOME_LIBTOOLING "Build the libTooling scanner if Clang libs are found" ON)
if (SISOME_LIBTOOLING)
    find_package(Clang CONFIG QUIET HINTS
        /opt/homebrew/opt/llvm/lib/cmake/clang
        /usr/local/opt/llvm/lib/cmake/clang)
endif()
if (SISOME_LIBTOOLING AND Clang_FOUND)
    add_executable(sisome-scan tools/sisome-scan.cpp)
    target_compile_features(sisome-scan PRIVATE cxx_std_20)
    target_compile_options(sisome-scan PRIVATE -fno-rtti)
    target_include_directories(sisome-scan SYSTEM PRIVATE
        ${CLANG_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
    target_link_directories(sisome-scan PRIVATE ${LLVM_LIBRARY_DIRS})
    target_link_libraries(sisome-scan PRIVATE clang-cpp LLVM)
    # The tool needs its clang's builtin headers and an SDK to parse sources.
    set(SISOME_SCAN_RESOURCE_DIR
        ${LLVM_LIBRARY_DIRS}/clang/${LLVM_VERSION_MAJOR})
    execute_process(COMMAND xcrun --show-sdk-path
        OUTPUT_VARIABLE SISOME_SDK_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
    # Parse with LLVM's own libc++ headers (not the SDK's): an out-of-tree
    # tool doesn't sit next to its driver, so the driver-relative c++/v1
    # discovery fails and mixing the SDK's newer libc++ with an older clang
    # breaks (e.g. <random> vs INFINITY).
    get_filename_component(SISOME_LLVM_PREFIX ${LLVM_LIBRARY_DIRS} DIRECTORY)
    # The macOS SDK's math.h delegates INFINITY/NAN to clang's builtin
    # <float.h> when present; open-source clang predates that contract, so
    # supply them for the parse (host compilation is unaffected).
    set(SISOME_SCAN_EXTRA_FLAGS
        -resource-dir ${SISOME_SCAN_RESOURCE_DIR} -isysroot ${SISOME_SDK_PATH}
        -nostdinc++ -isystem ${SISOME_LLVM_PREFIX}/include/c++/v1
        "-DINFINITY=__builtin_inff()" "-DNAN=__builtin_nanf(\"\")")
    message(STATUS "sisome: using libTooling scanner (LLVM ${LLVM_VERSION_MAJOR})")
else()
    message(STATUS "sisome: LLVM/Clang dev libs not found — using the Python scanner")
endif()

add_library(sisome STATIC src/sisome_impl.cpp src/sisome_window.mm)
target_compile_features(sisome PUBLIC cxx_std_20)
set_source_files_properties(src/sisome_window.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(sisome PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${metal_cpp_SOURCE_DIR})
target_link_libraries(sisome PUBLIC
    "-framework Metal" "-framework Foundation"
    "-framework AppKit" "-framework QuartzCore")

set(SISOME_ROOT ${CMAKE_CURRENT_SOURCE_DIR})
include(cmake/sisome.cmake)

enable_testing()

add_subdirectory(examples/basic)
add_subdirectory(examples/particles)
add_subdirectory(examples/render)
add_subdirectory(examples/texture)
add_subdirectory(examples/reload)
add_subdirectory(examples/triangle)
add_subdirectory(examples/window)
add_subdirectory(examples/waves)
add_subdirectory(examples/reduce)
add_subdirectory(examples/galaxy)
add_subdirectory(examples/histogram)
add_subdirectory(examples/pathtrace)

# Every example is self-verifying (exit code). The window test renders real
# frames to a real window for ~1 second; the reload test only checks that the
# binary starts and dispatches (live-edit behavior is exercised manually).
add_test(NAME basic COMMAND $<TARGET_FILE:basic>)
add_test(NAME particles COMMAND $<TARGET_FILE:particles>)
add_test(NAME render COMMAND $<TARGET_FILE:render>)
add_test(NAME texture COMMAND $<TARGET_FILE:texture>)
add_test(NAME triangle COMMAND $<TARGET_FILE:triangle>)
add_test(NAME reduce COMMAND $<TARGET_FILE:reduce>)
add_test(NAME histogram COMMAND $<TARGET_FILE:histogram>)
add_test(NAME pathtrace COMMAND $<TARGET_FILE:pathtrace>)
add_test(NAME window COMMAND $<TARGET_FILE:window>)
add_test(NAME waves COMMAND $<TARGET_FILE:waves>)
add_test(NAME galaxy COMMAND $<TARGET_FILE:galaxy>)
set_tests_properties(window waves galaxy PROPERTIES ENVIRONMENT "SISOME_FRAMES=60")
set_tests_properties(pathtrace PROPERTIES ENVIRONMENT "SISOME_FRAMES=90")
add_test(NAME reload_starts COMMAND $<TARGET_FILE:reload> 3)
set_tests_properties(reload_starts PROPERTIES
    PASS_REGULAR_EXPRESSION "reload: out\\[1\\] = 1")
# Diagnostics run against whichever scanner the build uses; parity checks the
# libTooling scanner against the Python reference (only when both exist).
if (TARGET sisome-scan)
    add_test(NAME diagnostics COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics.py
        $<TARGET_FILE:sisome-scan>
        ${CMAKE_CURRENT_SOURCE_DIR}/include ${SISOME_SCAN_EXTRA_FLAGS})
    add_test(NAME scanner_parity COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/parity.py
        $<TARGET_FILE:sisome-scan>
        ${CMAKE_CURRENT_SOURCE_DIR} ${SISOME_SCAN_EXTRA_FLAGS})
else()
    add_test(NAME diagnostics COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics.py
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/sisome_scan.py
        ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()
