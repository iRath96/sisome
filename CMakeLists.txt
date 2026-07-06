cmake_minimum_required(VERSION 3.24)
project(sisome LANGUAGES CXX OBJCXX)

include(FetchContent)
FetchContent_Declare(metal_cpp
    GIT_REPOSITORY https://github.com/bkaradzic/metal-cpp.git
    GIT_TAG        c9727bc9468a90d7ea8fc89d5ee03b8d8992a570 # metal-cpp_27
)
FetchContent_MakeAvailable(metal_cpp)

find_package(Python3 REQUIRED COMPONENTS Interpreter)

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

# Every example is self-verifying (exit code). The window test renders real
# frames to a real window for ~1 second; the reload test only checks that the
# binary starts and dispatches (live-edit behavior is exercised manually).
add_test(NAME basic COMMAND $<TARGET_FILE:basic>)
add_test(NAME particles COMMAND $<TARGET_FILE:particles>)
add_test(NAME render COMMAND $<TARGET_FILE:render>)
add_test(NAME texture COMMAND $<TARGET_FILE:texture>)
add_test(NAME triangle COMMAND $<TARGET_FILE:triangle>)
add_test(NAME reduce COMMAND $<TARGET_FILE:reduce>)
add_test(NAME window COMMAND $<TARGET_FILE:window>)
add_test(NAME waves COMMAND $<TARGET_FILE:waves>)
set_tests_properties(window waves PROPERTIES ENVIRONMENT "SISOME_FRAMES=60")
add_test(NAME reload_starts COMMAND $<TARGET_FILE:reload> 3)
set_tests_properties(reload_starts PROPERTIES
    PASS_REGULAR_EXPRESSION "reload: out\\[1\\] = 1")
add_test(NAME diagnostics COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/diagnostics.py
    ${CMAKE_CURRENT_SOURCE_DIR}/tools/sisome_scan.py
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
