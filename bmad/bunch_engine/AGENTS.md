# The bunch engine: notes for whoever changes it

This directory tracks a bunch through a range of lattice elements with kernels
that also exist in single precision and for a GPU. It gives the results of
Bmad's `track_bunch`. Bmad is the specification, the code here is derived from
it, and `regression_tests/bunch_engine_test` is what holds the two together.

Most of this code was written by an AI model and has not been read line by
line by a person. It is kept correct by its tests and by the rules below, not
by review. Keep to that: a change without a test that fails before it and
passes after it is not finished.

## If a result is in doubt

Open `bunch_engine_cover_mod.f90`. It is a table with one line for each type
of element and each feature (radiation, wakes, CSR, ...) that the engine
tracks. Set the line to `.false.` and build. The engine then leaves those
elements to Bmad's own routines, inside the same call, and the results are
Bmad's. Only speed is lost. Nothing else has to be understood for this, and
`bunch_engine_test` checks every line of the table that way.

A program can do the same while it runs:
`call bunch_engine_cover_set ('wiggler', .false., err)`.

## What is where

| File | What it is |
| --- | --- |
| `bunch_engine_mod.f90` | The interface: `bunch_engine_track`, `bunch_engine_hook_on`, `bunch_engine_com`. Start here. |
| `bunch_engine_cover_mod.f90` | The table of what the engine tracks. |
| `bunch_engine_compile_mod.f90` | Turns each element into a list of slices with their constants, or gives the reason why it cannot (`why`). All decisions are here. |
| `bunch_engine_kern.inc` | The kernels: one routine per kind of slice, arithmetic only. One source, compiled in double and in single precision by `bunch_engine_kern*.f90`. |
| `bunch_engine_cav.inc` | The kernel for the body of an `lcavity`, compiled by `bunch_engine_cav*.f90`: on a Mac it needs other compiler flags than the rest. `bunch_engine_fun.inc` has the functions that both files use. |
| `bunch_engine_dev_kern.h` | The same kernels in C for a GPU, expression for expression. Plain C99, so that CUDA, Metal and a C compiler can all take it. |
| `bunch_engine_coll_mod.f90` | Collective steps: 1D CSR, 3D space charge, short-range wakes. Follows `track1_bunch_csr`. |
| `bunch_engine_csr_mod.f90` | The CSR kick table with a faster search for the source points. Falls back to Bmad's `csr_bin_kicks` when what it assumes does not hold, and counts that. |
| `bunch_engine_sc.inc` | The space charge field solver, compiled by `bunch_engine_sc*.f90`. |
| `bunch_engine_backend_mod.f90` | Picks the kernels for the CPU at hand and loads the GPU library when asked. |
| `cuda/` | The CUDA backend: buffers and dispatch. The physics is in `bunch_engine_dev_kern.h`. |
| `metal/` | The Metal backend for the GPU of a Mac, single precision. Everything is done on the GPU but two things that need double precision: the Green functions of the 3D space charge before their transforms, and the bunch parameters, which the CPU takes with the function of `cdev/`, in the memory that both share. Needs nothing but macOS and is always built there. |
| `cdev/` | The same backend in C for the CPU, 400 lines. The test uses it to check the header on a machine without a GPU, and it is the model for a new backend. |

Nothing in Bmad calls into this directory except through
`track1_bunch_hook_ptr`, and only after `bunch_engine_hook_on`. Tao uses it
when `global%bunch_engine` is not `standard`.

## Rules

1. **Refuse, never approximate.** If an element has anything that the kernels
   do not have exactly as Bmad does it, `bunch_engine_compile_mod` sets `why`
   to a short reason and returns. The element then goes to Bmad. A new case
   that is not understood is refused.
2. **The kernels hold arithmetic only.** Every constant of a slice is worked
   out in `bunch_engine_compile_mod` in double precision from Bmad's own
   bookkeeping (`multipole_ele_to_ab`, `ele%rad_map`, ...). Physical constants
   come from Bmad (`c_light`, `mass_of`, `physical_constants`), never from a
   number typed here.
3. **The C header follows the Fortran.** Each expression in
   `bunch_engine_dev_kern.h` has the operands and the order of the one in
   `bunch_engine_kern.inc` or `bunch_engine_cav.inc`. Change both in the same commit. The `-twin` lines
   of the test are 0 only if they match bit for bit, and the `cdev` ones show
   that in the short run on any machine.
4. **No contraction to multiply-add in the kernels.** The build sets
   `-ffp-contract=off` for `bunch_engine_kern*.f90`, `bunch_engine_cav*.f90` and `bunch_engine_sc32*.f90`
   (see `bmad/CMakeLists.txt`) and for `cdev/`, `--fmad=false` for CUDA, and `#pragma METAL fp contract(off)`
   for Metal, which must not be followed by the `math_mode(safe)` pragma. Without that the backends
   differ in the last bit and the `-twin` and `-one-thread` lines fail.
5. **The particles of a thread stay in the memory near it.** On a computer with more than one memory
   domain a page belongs to the domain of the core that writes it first. `st_put` fills the coordinates with
   `schedule(static)`, and the particle loops of the kernels have `schedule(runtime)`, which `bunch_engine_track` sets to
   static there and to guided elsewhere (`eng_loop_share`). A new loop over the particles does the same.
   Neither changes a result: see the `loop_share-` lines of the test.
6. **A device that fails is an error, never a result.** Every status that a
   device function returns goes through `dev_check`, which sets `st%fail`, and
   nothing that the function handed back is used after that.
   `bunch_engine_track` then returns an error with the bunch as it came. The
   `fail-` lines of the test make each function fail in turn; a new function
   of `eng_device_struct` needs its line there.
7. **The particle loops have no branches.** They use `merge` under
   `!$omp simd` so that they vectorize, and a lost particle is carried along
   with `al <= 0`. An `if` inside such a loop costs a factor of several.
   A short loop inside one needs `!GCC$ unroll` with its number of passes.
   Whether gfortran vectorizes a loop is not to be guessed: compile the file
   with `-fopt-info-vec-all` and look, on x86-64 and on a Mac.
8. **One kernel source for both precisions.** The kind is `rp = RK`; write
   literals as `1.0_rp`. Small differences are computed as such
   (`sqrt_one`, `dbeta_rel`, ...), not as differences of large numbers: single
   precision depends on it.
9. **Bmad style** everywhere that speed does not depend on it: one statement
   per line, the `!+ ... !-` header with Input and Output, two spaces of
   indentation.
10. **Nothing private in this directory:** no local paths and no names of
   machines or of other projects.

Kept in step by hand, so look at all of them when one changes:

- The kind numbers: `k_drift`, ... in `bunch_engine_compile_mod.f90`, the
  `select case` in `bunch_engine_kern.inc`, the `switch` in
  `bunch_engine_dev_kern.h`, and the list at the top of `bunch_engine_kern.inc`.
  The number of `k_rk` is also in `engd32_track` of `metal/bunch_engine_metal.m`.
- The slice: `tslice` in `bunch_engine_struct.f90`, `SL` in
  `bunch_engine_dev_kern.h`, `host_slice` in `cuda/bunch_engine_cuda.h` and in
  `cdev/bunch_engine_cdev.h`, which `metal/` includes.
- The functions of a backend: `eng_device_struct` in
  `bunch_engine_backend_mod.f90`, `cuda/`, `metal/` and `cdev/`. When one changes, so
  does `eng_interface_version` and what `engd_version` returns in each backend.
- The order of the sums for the moments: `MOM` and `SIG` in
  `bunch_engine_kern.inc`, `k_mom` and `k_sig` in `cuda/bunch_engine_cuda.h`,
  `moments` and `sigma` in `cdev/bunch_engine_cdev.h`,
  the first sum of `MOM` also in `k_mean` of `metal/bunch_engine_metal.metal`.
- The step size rule of `odeint_bmad`: it exists in `drift_carry` of
  `bunch_engine_compile_mod.f90`, in `rk_blk` of `bunch_engine_kern.inc` and in
  the header. This is the place most likely to go out of step with Bmad.
- The space charge solver: `SOLVE`, `fft`, `symmetric` and `plan_for` of
  `bunch_engine_sc.inc` and the kernels `k_fft_*`, `k_ifft_*` and `k_green` and
  `make_plan` in `metal/`. They take the same passes in the same order, and the
  field has the same bits in single precision.
- The comb (`comb_ds_save` of Tao, `bunch_track` of `bunch_engine_track`): where
  the points are is decided by `comb_n_slice` in `tao_beam_track`, which
  `eng_compile` has too, and by `save_a_bunch_step`, whose rule is in
  `comb_point`. One difference is on purpose: where the spacing divides the
  length of an element, Bmad leaves out points by round-off, the engine does not.
- The energy that the 3D space charge is calculated with: the mean momentum of
  the live particles at each kick, by Bmad's `sc_mesh_gamma`, which rounds the
  gamma so that the Green function can be used again. Every backend gives the
  mean of pz with that of z / beta. `sc_cav` of the test is for this.
- The bounds of the space charge mesh that Bmad keeps for its next mesh
  (`osc_saved_mesh_min`, ... of `open_spacecharge_mod`) are used by the engine
  too, not copied. An element left to Bmad inside a section with space charge
  finds the mesh it would find in Bmad alone only because of that.

## Building and checking

The engine is part of `libbmad` and is built with it. With gfortran on x86-64
the kernels are also compiled for AVX2, and the CPU decides at run time which
are used. For the GPU set `ACC_ENABLE_CUDA=Y` before building; that makes
`libbmad_engine_cuda.so`, which Bmad loads when a GPU backend is asked for.
On macOS `libbmad_engine_metal.dylib` is always built and takes that place.
`libbmad_engine_cdev` is always built. A program gets it in the place of the
GPU with `bunch_engine_com%device = 'cdev'`; it is for testing and is slower
than the Fortran kernels.

All checks are in `regression_tests/bunch_engine_test` (read its `README.md`):

| When | Run |
| --- | --- |
| After any change here or to Bmad's tracking | `bunch_engine_test` (30 s on one core) |
| After a change to a kernel, and before a release | `bunch_engine_test 20 gpu` if there is a GPU, else `bunch_engine_test 20` |
| After a change to the Tao side | `pytest test_bunch_engine_tao.py` in `regression_tests` |

Every run ends by saying whether all differences are within tolerance.

Without a GPU, the `cdev` lines check the header that the GPU kernels are made
from. What is then not checked is the backend itself (`cuda/` or `metal/`: buffers,
dispatch, the order of its sums) and the space charge field solved on the
device. Those need the run with `gpu`.

## When a Bmad routine changes

1. Find the kernel in the table at the end of this file.
2. Run `bunch_engine_test`. If it passes, the change did not reach the kernel.
3. If it fails and there is no time to follow the change now, set the line of
   that element in `bunch_engine_cover_mod.f90` to `.false.` and say so in the
   commit. The engine is then correct again, and slower for that element.
4. Otherwise change the kernel and its twin in the header to follow Bmad, run
   the thorough test, and set the line back.

## Adding an element or a feature

The list of what the engine tracks is meant to stay short: every addition is
a second copy of a Bmad formula that has to follow Bmad from then on. Add one
only if a real lattice is slow without it.

1. Write a lattice in `regression_tests/bunch_engine_test` that has the
   element in the forms that matter (with offsets, with multipoles, cut by a
   marker, switched off), and add its `test_lattice` call. Run it: the element
   is left to Bmad and the test passes. That is the starting point.
2. In `one_ele` of `bunch_engine_compile_mod.f90`, add the case. Name the Bmad
   routine it follows in a comment. Use the slices that exist (`k_drift`,
   `k_mult`, the offsets, the fringes) where Bmad uses the same pieces.
   Refuse every variant that is not covered.
3. Only if no existing slice will do, add a kernel: a new kind number, a
   routine in `bunch_engine_kern.inc`, and the same in the header (see "kept in
   step by hand").
4. Add a line to the table of `bunch_engine_cover_mod.f90` and to the table
   below.
5. Run `bunch_engine_test correct`, look at the new lines of `output.correct`
   (`-by-bmad` should now be 0 for the lattice and `cover-not-tested` empty),
   then the thorough run with the GPU.

## Adding a backend

A backend is a shared library `libbmad_engine_<name>` with the
functions of `eng_device_struct`, in a directory of its own here. Start from
`cdev/bunch_engine_cdev.h`: it has every function in the simplest form. The
kernels are not written again; the backend includes `bunch_engine_dev_kern.h`.
A function may return before its work is done; if that work fails, the
functions called later must say so, `download` at the latest.
The functions that solve the space charge field on the device (`dep3d`,
`sc3_solve`, `kick3d` and one for the Green functions) can be left out at
first, and the host then solves it. For the Green functions there are three
ways, and the first that the library has is used. `sc3_green_dev` makes them on
the device, which needs double precision there. `sc3_green_r` gets them from the
host as functions of the separation, and the device transforms them.
`sc3_green` gets the transforms. The host does its part while the device
deposits. The host path in single precision also transforms in single
precision, so a device can have the same bits. `dep3d` can return 3
for a mesh that the device cannot solve on. `range_dep` can be left out
too. It takes the range of z and the deposit in one go, so that the host waits
for the device once and not twice, and so does `mean_range` for the mesh of the
3D space charge. With `range_dep` the device then makes the bins by itself,
and the host uses the deposit only if they are its own bins to the last bit.
CUDA makes the bins and the mean in double with the expressions of the host;
Metal has no double precision and uses numbers in two parts.
It also finds the particle where Bmad starts the grid of a tabular wake; without
it the host takes all coordinates from the device to do so.
`sigma_later` and `sigma_finish` can be left out as well. They are `sigma` without
waiting, for a device whose bunch parameters are summed up by the CPU: Metal
copies the particles and goes on tracking, and a thread sums up the copies. The
engine must not read a result before `sigma_finish`. The `sigma-later` line of
the test checks that, on any machine.
`bunch_engine_test 20 gpu` tests the library that the platform loads, and its
`-twin` lines must be 0.

## Which Bmad routine each kernel follows

| Kernel | Bmad routine (file under `bmad/`) |
| --- | --- |
| `drift_blk` | `track_a_drift` (`low_level/track_a_drift.f90`) |
| `quad_blk` | `track_a_quadrupole`, `quad_mat2_calc`, `low_energy_z_correction` (`low_level/`) |
| `sol_blk` | `solenoid_track_and_mat` (`low_level/`), called by `track_a_sol_quad` |
| `hedge_blk`, `sedge_blk` | `hard_multipole_edge_kick`, `soft_quadrupole_edge_kick` (`modules/fringe_mod.f90`) |
| `rfkick_blk` | `track_a_rfcavity`, `apply_energy_kick` (`low_level/`), `particle_rf_time` (`code/`) |
| `bend_blk` | `track_a_bend`, general case (`low_level/track_a_bend.f90`) |
| `bendk_blk` | `sbend_body_with_k1_map` (`low_level/track_a_bend.f90`) |
| `cavity_blk`, `cfringe_blk` | `track_a_lcavity` and its contained routines (`low_level/track_a_lcavity.f90`), `orbit_reference_energy_correction` |
| `bfringe_blk` | `hwang_bend_edge_kick` (`modules/fringe_mod.f90`) |
| `xfringe_blk`, `dip_fringe` | `exact_bend_edge_kick`, `bmad_wedger`, `bmad_rot_xz`, `bmad_fringe_dipoler` (`modules/fringe_mod.f90`) |
| `misalign_blk`, `tilt_blk` | `offset_particle`, `tilt_coords` (`code/`) |
| `patch_blk` | `track_a_patch` (`low_level/track_a_patch.f90`) |
| `mult_blk`, `multn_blk`, `k0l_blk` | `ab_multipole_kicks`, `ab_multipole_kick`, `multipole_kick` (`modules/multipole_mod.f90`) |
| `wig_blk` | `track_a_wiggler` (`low_level/track_a_wiggler.f90`) |
| `aper_blk`, `ap_out`, `wall_blk` | `check_aperture_limit` (`low_level/`), `wall3d_d_radius`, `calc_wall_radius` (`modules/wall3d_mod.f90`) |
| `rad_blk` | `track1_radiation` (`modules/radiation_mod.f90`) |
| `eref_blk`, `large_blk` | `orbit_reference_energy_correction`, `orbit_too_large` (`low_level/`) |
| `rk_blk`, `rk_step`, `rk_kvec`, `rk_xfer`, `pow_m5` | `odeint_bmad`, `rk_adaptive_step`, `rk_step1`, `kick_vector_calc`, `wall_intersection_func` (`modules/runge_kutta_mod.f90`) |
| `rk_field`, `rf_field` | `em_field_calc` (`code/em_field_calc.f90`) |
| `grid_field` | `grid_field_interpolate`, `to_fieldmap_coords` (`modules/em_field_mod.f90`) |
| `gg_eval` | `gg_field_potential_calc` (`modules/gen_gradients_mod.f90`); the coefficients come from `gg_accumulate_coefs` |
| `akick_blk`, `cavedge_blk`, `solf_blk` | `apply_element_edge_kick` (`low_level/apply_element_edge_kick.f90`) |
| `DEP`, `DEPT`, `kick_blk` | `csr_bin_particles`, `csr_and_sc_apply_kicks` (`space_charge/csr_and_space_charge_mod.f90`) |
| `csr_fast_kicks` | `csr_bin_kicks`, `s_source_calc`, `ddz_calc_csr`, `csr_angle_calc`, `I_csr`, `I_csr_point`, `dspline_len` (`space_charge/csr_and_space_charge_mod.f90`) |
| `csr_step`, `csr_setup` | the loop of `track1_bunch_csr` |
| `DEP3`, `kick3_blk` | `deposit_particles`, `interpolate_field_batch` (`space_charge/open_spacecharge_mod.f90`), `apply_fft_3d_kicks` |
| compiler: `emit_rk`, `drift_carry` | `odeint_bmad` (the order of edges and the rule for the next step size) |

## What the engine does not do

Branch 0 only, forward tracking, no spin. No long-range wakes, no transverse
wakes and no wake that depends on the transverse position. No tracking
methods other than `bmad_standard`, `runge_kutta` and
`fixed_step_runge_kutta`. CSR is one-dimensional. Elements that need any of
these are left to Bmad, which is the intended behavior and not a gap to fill.
