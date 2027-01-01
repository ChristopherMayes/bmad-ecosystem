! The space charge field solver of bunch_engine_sc.inc in double precision, for any CPU.
module bunch_engine_sc64_mod
#define RK c_double
#define SOLVE eng64_sc3_solve_gen
#define GREEN eng64_sc3_green_gen
#include "bunch_engine_sc.inc"
end module
