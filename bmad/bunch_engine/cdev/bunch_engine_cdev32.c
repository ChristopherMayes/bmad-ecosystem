/* The device kernels on the CPU in single precision. */
#define REAL float
#define KSQRT(x) sqrtf(x)
#define ENGP engd32
#include "bunch_engine_cdev.h"

/* Must equal eng_interface_version in bunch_engine_backend_mod.f90. */
int engd_version(void) {
  return 3;
}
