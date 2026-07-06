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

add_subdirectory(examples/basic)
add_subdirectory(examples/particles)
add_subdirectory(examples/render)
add_subdirectory(examples/texture)
add_subdirectory(examples/reload)
add_subdirectory(examples/triangle)
add_subdirectory(examples/window)
