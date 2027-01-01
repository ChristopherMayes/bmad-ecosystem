! The cavity of bunch_engine_cav.inc in single precision, for a CPU with AVX2.
#ifdef BUNCH_ENGINE_AVX2
module bunch_engine_cav32_avx2_mod
#define RK c_float
#include "bunch_engine_cav.inc"
end module
#endif
