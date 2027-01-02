! The space charge field solver of bunch_engine_sc.inc in single precision, for any CPU.
module bunch_engine_sc32_mod
#define RK c_float
#define SOLVE eng32_sc3_solve_gen
#define GREEN eng32_sc3_green_gen
#include "bunch_engine_sc.inc"
end module
