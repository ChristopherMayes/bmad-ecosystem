! The kernels of bunch_engine_kern.inc in single precision, for a CPU with AVX2.
#ifdef BUNCH_ENGINE_AVX2
module bunch_engine_kern32_avx2_mod
use bunch_engine_cav32_avx2_mod, only: cavity_blk
#define RK c_float
#define FP32K 1
#define TRKS eng32_track_sig_avx2
#define TRK eng32_track_avx2
#define DEPT eng32_dept_avx2
#define DEP3 eng32_dep3_avx2
#define DEP eng32_dep_avx2
#define MOM eng32_mom_avx2
#include "bunch_engine_kern.inc"
end module
#endif
