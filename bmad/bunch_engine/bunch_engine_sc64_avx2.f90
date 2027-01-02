! The space charge field solver of bunch_engine_sc.inc in double precision, for a CPU with AVX2.
#ifdef BUNCH_ENGINE_AVX2
module bunch_engine_sc64_avx2_mod
#define RK c_double
#define SOLVE eng64_sc3_solve_avx2
#define GREEN eng64_sc3_green_avx2
#include "bunch_engine_sc.inc"
end module
#endif
