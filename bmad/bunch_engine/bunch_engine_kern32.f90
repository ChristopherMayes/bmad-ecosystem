! The kernels of bunch_engine_kern.inc in single precision, for any CPU.
module bunch_engine_kern32_mod
use bunch_engine_cav32_mod, only: cavity_blk
#define RK c_float
#define FP32K 1
#define TRKS eng32_track_sig_gen
#define TRK eng32_track_gen
#define DEPT eng32_dept_gen
#define DEP3 eng32_dep3_gen
#define DEP eng32_dep_gen
#define MOM eng32_mom_gen
#include "bunch_engine_kern.inc"
end module
