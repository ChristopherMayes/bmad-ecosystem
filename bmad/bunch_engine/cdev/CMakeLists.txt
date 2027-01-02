# The device kernels of the bunch engine built for the CPU in C: libbmad_engine_cdev. See bunch_engine_cdev.h.
# Bmad loads the library at run time when it is asked for (eng_device_name in bunch_engine_backend_mod.f90), so nothing
# links to it. regression_tests/bunch_engine_test uses it to compare the device kernels with the Fortran ones.

add_library (bmad_engine_cdev SHARED bunch_engine_cdev32.c bunch_engine_cdev64.c)
set_property (TARGET bmad_engine_cdev PROPERTY C_STANDARD 99)

# Without contraction to multiply-add the results equal those of the Fortran kernels bit for bit.
target_compile_options (bmad_engine_cdev PRIVATE -O2 -ffp-contract=off)
target_link_libraries (bmad_engine_cdev PRIVATE m)

IF ("$ENV{ACC_ENABLE_OPENMP}" MATCHES "^[YyTt1]")
  find_package (OpenMP COMPONENTS C)
  IF (OpenMP_C_FOUND)
    target_link_libraries (bmad_engine_cdev PRIVATE OpenMP::OpenMP_C)
  ENDIF ()
ENDIF ()
