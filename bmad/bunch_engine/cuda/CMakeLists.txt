# The CUDA backend of the bunch engine: libbmad_engine_cuda.so. Built if ACC_ENABLE_CUDA is set.
# Bmad loads the library at run time, so nothing links to it: see bunch_engine_backend_mod.f90.
#   ACC_CUDA_ARCH  GPU generations to compile for, separated by semicolons. EG "80" for an A100, "89" for an RTX 40.
#   CUDACXX, CUDAHOSTCXX  nvcc and the C++ compiler it uses, if they are not found by themselves.

IF (NOT "$ENV{ACC_CUDA_ARCH}" STREQUAL "")
  SET (CMAKE_CUDA_ARCHITECTURES "$ENV{ACC_CUDA_ARCH}")
ELSE ()
  SET (CMAKE_CUDA_ARCHITECTURES "all-major")
ENDIF ()

cmake_minimum_required (VERSION 3.23)
enable_language (CUDA)
find_package (CUDAToolkit REQUIRED)

add_library (bmad_engine_cuda SHARED bunch_engine_cuda32.cu bunch_engine_cuda64.cu)
target_compile_features (bmad_engine_cuda PRIVATE cuda_std_17)

# Without contraction to multiply-add the results equal those of the Fortran kernels bit for bit.
target_compile_options (bmad_engine_cuda PRIVATE -O3 --fmad=false)
target_link_libraries (bmad_engine_cuda PRIVATE CUDA::cufft)
