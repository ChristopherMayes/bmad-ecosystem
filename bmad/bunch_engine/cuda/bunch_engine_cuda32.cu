// The CUDA backend in single precision.
#define REAL float
#define ENGP engd32
#include "bunch_engine_cuda.h"

// Must equal eng_interface_version in bunch_engine_backend_mod.f90.
extern "C" int engd_version(void) {
  return 4;
}
