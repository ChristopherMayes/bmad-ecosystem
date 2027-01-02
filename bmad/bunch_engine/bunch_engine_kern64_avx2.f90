! The kernels of bunch_engine_kern.inc in double precision, for a CPU with AVX2.
#ifdef BUNCH_ENGINE_AVX2
module bunch_engine_kern64_avx2_mod
use bunch_engine_cav64_avx2_mod, only: cavity_blk
#define RK c_double
#define TRKS eng64_track_sig_avx2
#define TRK eng64_track_avx2
#define DEPT eng64_dept_avx2
#define DEP3 eng64_dep3_avx2
#define DEP eng64_dep_avx2
#define MOM eng64_mom_avx2
#include "bunch_engine_kern.inc"
end module
#endif
