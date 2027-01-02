! The space charge field solver of bunch_engine_sc.inc in single precision, for a CPU with AVX2.
#ifdef BUNCH_ENGINE_AVX2
module bunch_engine_sc32_avx2_mod
#define RK c_float
#define SOLVE eng32_sc3_solve_avx2
#define GREEN eng32_sc3_green_avx2
#include "bunch_engine_sc.inc"
end module
#endif
