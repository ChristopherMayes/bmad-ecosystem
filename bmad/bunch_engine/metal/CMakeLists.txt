# The Metal backend of the bunch engine for the GPU of a Mac: libbmad_engine_metal.dylib, single precision. Always built on macOS.
# Bmad loads the library at run time, so nothing links to it: see bunch_engine_backend_mod.f90. The kernels are compiled by the
# system when the library is first used, so the Command Line Tools are enough to build it.

# The frameworks of the system need clang. If Bmad is built with gcc (CC=gcc-15), this one file is compiled with the clang of the
# Command Line Tools. It has no OpenMP then, and the CPU takes the bunch parameters on one core.

IF (NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
  SET (CMAKE_OBJC_COMPILER /usr/bin/clang)
ENDIF ()
enable_language (OBJC)
SET (shader ${CMAKE_CURRENT_SOURCE_DIR}/bunch_engine_metal.metal)
SET (header ${CMAKE_CURRENT_SOURCE_DIR}/../bunch_engine_dev_kern.h)
SET (embedded ${CMAKE_CURRENT_BINARY_DIR}/bunch_engine_metal_source.h)

add_custom_command (OUTPUT ${embedded}
  COMMAND ${CMAKE_COMMAND} -DSHADER=${shader} -DHEADER=${header} -DOUT=${embedded} -P ${CMAKE_CURRENT_SOURCE_DIR}/embed.cmake
  DEPENDS ${shader} ${header} embed.cmake VERBATIM)

add_library (bmad_engine_metal SHARED bunch_engine_metal.m ${embedded})
target_include_directories (bmad_engine_metal PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

# What the host does (see bunch_engine_metal.m) has to give the bits of the Fortran kernels too: no contraction to multiply-add.
target_compile_options (bmad_engine_metal PRIVATE -O2 -ffp-contract=off -fobjc-arc -fvisibility=hidden)
target_link_libraries (bmad_engine_metal PRIVATE "-framework Foundation" "-framework Metal")

IF ("$ENV{ACC_ENABLE_OPENMP}" MATCHES "^[YyTt1]" AND CMAKE_C_COMPILER_ID MATCHES "Clang")
  find_package (OpenMP COMPONENTS C)
  IF (OpenMP_C_FOUND)
    target_compile_options (bmad_engine_metal PRIVATE ${OpenMP_C_FLAGS})
    target_include_directories (bmad_engine_metal PRIVATE ${OpenMP_C_INCLUDE_DIRS})
    target_link_libraries (bmad_engine_metal PRIVATE ${OpenMP_C_LIBRARIES})
  ENDIF ()
ENDIF ()
