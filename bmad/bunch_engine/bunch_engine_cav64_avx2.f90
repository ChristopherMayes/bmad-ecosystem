! The cavity of bunch_engine_cav.inc in double precision, for a CPU with AVX2.
#ifdef BUNCH_ENGINE_AVX2
module bunch_engine_cav64_avx2_mod
#define RK c_double
#include "bunch_engine_cav.inc"
end module
#endif
