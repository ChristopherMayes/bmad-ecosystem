! The kernels of bunch_engine_kern.inc in double precision, for any CPU.
module bunch_engine_kern64_mod
use bunch_engine_cav64_mod, only: cavity_blk
#define RK c_double
#define TRKS eng64_track_sig_gen
#define TRK eng64_track_gen
#define DEPT eng64_dept_gen
#define DEP3 eng64_dep3_gen
#define DEP eng64_dep_gen
#define MOM eng64_mom_gen
#include "bunch_engine_kern.inc"
end module
