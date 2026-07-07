# sisome_add_executable(<target> <source.cpp>)
#
# Single-source Metal build pipeline for one translation unit:
#   1. sisome-scan extracts GPU kernels -> shaders.metal + sisome.gen.h
#   2. xcrun metal/metallib compile the shaders -> <target>.metallib
#   3. the host executable is force-included with the generated binding
#      metadata and loads <target>.metallib (found next to the binary).
function(sisome_add_executable TARGET SRC)
    get_filename_component(SRC_ABS ${SRC} ABSOLUTE)
    set(GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/${TARGET}_sisome)
    set(GEN_H ${GEN_DIR}/sisome.gen.h)
    set(GEN_METAL ${GEN_DIR}/shaders.metal)
    set(GEN_RELOAD ${GEN_DIR}/shaders.reload)
    set(GEN_DEP ${GEN_DIR}/shaders.d)
    set(AIR ${GEN_DIR}/shaders.air)
    set(METALLIB ${CMAKE_CURRENT_BINARY_DIR}/${TARGET}.metallib)

    if (TARGET sisome-scan)
        add_custom_command(
            OUTPUT ${GEN_H} ${GEN_METAL} ${GEN_RELOAD}
            COMMAND $<TARGET_FILE:sisome-scan>
                    --source ${SRC_ABS}
                    --out-header ${GEN_H}
                    --out-metal ${GEN_METAL}
                    --out-reload ${GEN_RELOAD}
                    --out-depfile ${GEN_DEP}
                    -- -std=c++20 -I${SISOME_ROOT}/include ${SISOME_SCAN_EXTRA_FLAGS}
            DEPENDS ${SRC_ABS} sisome-scan ${SISOME_ROOT}/include/sisome.hpp
            DEPFILE ${GEN_DEP}
            COMMENT "sisome-scan: extracting GPU kernels from ${SRC}"
            VERBATIM)
    else()
        add_custom_command(
            OUTPUT ${GEN_H} ${GEN_METAL} ${GEN_RELOAD}
            COMMAND ${Python3_EXECUTABLE} ${SISOME_ROOT}/tools/sisome_scan.py
                    --source ${SRC_ABS}
                    --out-header ${GEN_H}
                    --out-metal ${GEN_METAL}
                    --out-reload ${GEN_RELOAD}
                    --out-depfile ${GEN_DEP}
                    -- -std=c++20 -I${SISOME_ROOT}/include
            DEPENDS ${SRC_ABS}
                    ${SISOME_ROOT}/tools/sisome_scan.py
                    ${SISOME_ROOT}/include/sisome.hpp
            DEPFILE ${GEN_DEP}
            COMMENT "sisome-scan: extracting GPU kernels from ${SRC}"
            VERBATIM)
    endif()

    add_custom_command(
        OUTPUT ${AIR}
# -fno-fast-math -ffp-contract=off keeps GPU arithmetic IEEE-conformant and
        # uncontracted so results can be cross-validated op-for-op against
        # dispatch_cpu() running the identical closure.
        COMMAND xcrun -sdk macosx metal -fno-fast-math -ffp-contract=off
                -c ${GEN_METAL} -o ${AIR}
        DEPENDS ${GEN_METAL}
        COMMENT "metal: compiling ${TARGET} shaders"
        VERBATIM)

    add_custom_command(
        OUTPUT ${METALLIB}
        COMMAND xcrun -sdk macosx metallib ${AIR} -o ${METALLIB}
        DEPENDS ${AIR}
        COMMENT "metallib: linking ${TARGET}.metallib"
        VERBATIM)

    add_custom_target(${TARGET}_gpu DEPENDS ${METALLIB} ${GEN_H})

    add_executable(${TARGET} ${SRC_ABS})
    add_dependencies(${TARGET} ${TARGET}_gpu)
    target_link_libraries(${TARGET} PRIVATE sisome)
    # -ffp-contract=off mirrors the shader flags: no host-side fma contraction,
    # so dispatch_cpu() computes bit-identical results to the GPU.
    target_compile_options(${TARGET} PRIVATE -include ${GEN_H} -ffp-contract=off)
    set_source_files_properties(${SRC_ABS} PROPERTIES OBJECT_DEPENDS ${GEN_H})
    set_target_properties(${TARGET} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
endfunction()
