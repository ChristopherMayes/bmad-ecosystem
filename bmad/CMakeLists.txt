cmake_minimum_required(VERSION $ENV{ACC_CMAKE_VERSION})
project(ACC)

SET (LIBNAME bmad)

SET (CREATE_SHARED true)

SET (PLOT_LINK_LIBS $ENV{PLOT_LINK_LIBS})

# If this is a conda build, xraylib is contained
# one level deeper in the include folder

IF ($ENV{ACC_CONDA_BUILD})
  SET (INC_DIRS
    $ENV{ACC_CONDA_PATH}/include
    $ENV{ACC_CONDA_PATH}/include/xraylib/
    $ENV{ACC_CONDA_PATH}/include/fgsl/
  )
ELSE ()
  SET (INC_DIRS
  )
ENDIF ()

SET (SRC_DIRS 
  code 
  ### custom  # Using function pointers now
  geometry
  interface
  modules
  multiparticle
  output
  ptc
  photon
  parsing
  low_level
  hdf5
  space_charge
  spin
  bunch_engine
  )

SET (SHARED_DEPS
  sim_utils
  $ENV{ACC_BMAD_LINK_LIBS}
  X11
  readline
  ${CMAKE_DL_LIBS}
)

# The bunch engine: with gfortran on x86-64 the kernels are also compiled for a CPU with AVX2.

IF ("$ENV{DIST_F90}" MATCHES "gfortran" AND "${CMAKE_SYSTEM_PROCESSOR}" MATCHES "x86_64|AMD64")
  SET (BUNCH_ENGINE_AVX2 1)
  ADD_DEFINITIONS (-DBUNCH_ENGINE_AVX2)
ENDIF ()

# gfortran does not define __APPLE__. The name of the device library depends on it.

IF ("${CMAKE_SYSTEM_NAME}" MATCHES "Darwin")
  ADD_DEFINITIONS (-DBUNCH_ENGINE_MACOS)
ENDIF ()

include($ENV{ACC_BUILD_SYSTEM}/Master.cmake)

# The kernels are written to be vectorized and have to give the same bits with every backend, so no contraction to multiply-add.
# So has the space charge field solver in single precision, which the Metal backend has too. In double precision there is only the
# one here, and contraction is allowed.

IF ("$ENV{DIST_F90}" MATCHES "gfortran" AND NOT DEBUG)
  SET (dir ${CMAKE_CURRENT_SOURCE_DIR}/bunch_engine)
  SET (flags "-O3 -fopenmp-simd -fno-math-errno -fno-trapping-math")
  SET (kern_flags "${flags}")
  SET (cav_flags "${flags}")
  # On arm64 Macs the loops that gfortran 15 vectorizes at -O3 beyond those marked with omp simd give wrong results: a few of 10,000
  # particles are lost in gg.bmad of bunch_engine_test ("bunch_engine_test 20 cpu gg" shows it). At -O2 they are right.
  # There gfortran also merges the tests for a live particle into branches (jump threading), and does not vectorize most of the
  # kernels then. The cavity is the other way round: without jump threading its main loop is not vectorized.
  IF ("${CMAKE_SYSTEM_NAME}" MATCHES "Darwin" AND "${CMAKE_SYSTEM_PROCESSOR}" MATCHES "arm64|aarch64")
    STRING (REPLACE "-O3" "-O2 -fno-thread-jumps" kern_flags "${flags}")
    STRING (REPLACE "-O3" "-O2" cav_flags "${flags}")
  ENDIF ()
  SET_PROPERTY (SOURCE ${dir}/bunch_engine_kern32.f90 ${dir}/bunch_engine_kern64.f90 ${dir}/bunch_engine_kern32_avx2.f90 ${dir}/bunch_engine_kern64_avx2.f90
      APPEND_STRING PROPERTY COMPILE_FLAGS " ${kern_flags} -ffp-contract=off")
  SET_PROPERTY (SOURCE ${dir}/bunch_engine_cav32.f90 ${dir}/bunch_engine_cav64.f90 ${dir}/bunch_engine_cav32_avx2.f90 ${dir}/bunch_engine_cav64_avx2.f90
      APPEND_STRING PROPERTY COMPILE_FLAGS " ${cav_flags} -ffp-contract=off")
  SET_PROPERTY (SOURCE ${dir}/bunch_engine_sc32.f90 ${dir}/bunch_engine_sc32_avx2.f90
      APPEND_STRING PROPERTY COMPILE_FLAGS " ${flags} -ffp-contract=off")
  SET_PROPERTY (SOURCE ${dir}/bunch_engine_sc64.f90 ${dir}/bunch_engine_sc64_avx2.f90
      APPEND_STRING PROPERTY COMPILE_FLAGS " ${flags} -ffp-contract=fast")
  SET_PROPERTY (SOURCE ${dir}/bunch_engine_csr_mod.f90 APPEND_STRING PROPERTY COMPILE_FLAGS " -O3")
ENDIF ()

IF (BUNCH_ENGINE_AVX2)
  SET (dir ${CMAKE_CURRENT_SOURCE_DIR}/bunch_engine)
  SET_PROPERTY (SOURCE ${dir}/bunch_engine_kern32_avx2.f90 ${dir}/bunch_engine_kern64_avx2.f90 ${dir}/bunch_engine_sc32_avx2.f90 ${dir}/bunch_engine_sc64_avx2.f90
      ${dir}/bunch_engine_cav32_avx2.f90 ${dir}/bunch_engine_cav64_avx2.f90
      APPEND_STRING PROPERTY COMPILE_FLAGS " -mavx2 -mfma -mbmi -mbmi2")
ENDIF ()

# The device kernels in C for the CPU, which the bunch engine test compares with the Fortran ones.

ADD_SUBDIRECTORY (bunch_engine/cdev)

# The Metal backend needs no toolkit, only the system.

IF ("${CMAKE_SYSTEM_NAME}" MATCHES "Darwin")
  ADD_SUBDIRECTORY (bunch_engine/metal)
ENDIF ()

IF ("$ENV{ACC_ENABLE_CUDA}" MATCHES "^[YyTt1]")
  ADD_SUBDIRECTORY (bunch_engine/cuda)
ENDIF ()
