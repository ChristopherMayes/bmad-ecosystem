# bunch_engine_test

Tests the bunch engine (`bmad/bunch_engine`) against Bmad's own `track_bunch`.
The engine tracks a bunch through a range of elements with kernels that are
written a second time for single precision and for a GPU. It has its own copy
of each tracking formula, so this test is what tells you that the copies still
agree with Bmad. **Run it after any change to Bmad's tracking code**, not only
after a change to the engine.

Every lattice in this directory is tracked by Bmad and by each backend of the
engine, from the same bunch, and the particles are compared one by one.

The kernels for a GPU are tested without one too: they are built in C for the
CPU (`bmad/bunch_engine/cdev`, part of every build) and must give the bits of
the Fortran kernels.

## Running

| Command | What it does | Time |
| --- | --- | --- |
| `bunch_engine_test` | Short run with the CPU backends and the GPU kernels built for the CPU. Writes `output.now`. This is what `pytest test_fortran.py` runs. | 30 s on one core |
| `bunch_engine_test 20` | Thorough run: 20 times the particles, all space charge meshes, statistics of the radiation fluctuations. Writes `output.thorough`. | a few minutes |
| `bunch_engine_test 20 gpu` | The same, and the GPU backends. Needs a build with `ACC_ENABLE_CUDA`, or a Mac. Metal has no double precision, so `gpu64` is skipped there and the output says so. | a few minutes |
| `bunch_engine_test 20 gpu sc` | One test of the thorough run, by its name in the output. | |
| `bunch_engine_test correct` | The short run, written to `output.correct`. | |

Run it in this directory. Every run ends with a line that says whether all
differences are within tolerance, and before that it prints each line that is
not. Run the thorough mode before a release and after a change to the kernels.

`../test_bunch_engine_tao.py` tests the engine in Tao (`global%bunch_engine`),
with and without a comb (`comb_ds_save`), which cuts the elements into slices.

## Reading the output

Each line is a test name, a tolerance and one or more numbers. Most numbers
are differences between the engine and Bmad, for which the correct value is 0.
`output.correct` has 0 there, not the value of some earlier run, so a
difference that grows fails even if it grows slowly.

The name starts with the test (often the name of the lattice) and the backend:
`cpu64` and `cpu32` are the kernels in double and single precision, `-any`
their build for any CPU (the other build needs AVX2), `gpu64` and `gpu32` the
GPU, `cdev64` and `cdev32` the GPU kernels built in C for the CPU, and `hook`
is `track_bunch` with the engine called for each element
(`bunch_engine_hook_on`).

| Line | Numbers | Correct |
| --- | --- | --- |
| `-vec` | rms difference of x, px, y, py, z, pz over the rms size of the bunch | 0 |
| `-t` | largest difference of c t [m], of beta, and of p0c (relative) | 0 |
| `-state` | difference of the number of live particles; particles alive in one and lost in the other; live particles that differ in `ix_ele`, in `location`, in `s` | 0 |
| `-lost` | of the particles lost in both: how many differ in `state`, `ix_ele`, `location`, `s` | counts, see below |
| `-one-thread` | particles that differ in any bit when the engine runs on one thread | 0 |
| `-twin` | `gpu` and `cdev` only, against the Fortran kernels of the same precision: particles that differ in any bit (coordinates, time, where lost), and moments at the element ends that differ in any bit | 0 |
| `-twin-host` | the same with the 3D space charge field solved on the CPU. Only for a device that solves for it with the bits of the CPU (Metal). For one that does not (CUDA), `-twin` is this | 0 |
| `-params` | the bunch parameters from the moments the engine returns against `calc_bunch_params`: centroid, sigma matrix, time, charge, extent | 0 |
| `mode_short-...-mean`, `-rms` | kick of a pseudo-mode wake that decays within a bin of the engine's table, for a bunch without shot noise: difference of the mean kick, and rms difference, over the mean kick | 0 |
| `csr_far-...` | CSR for a bunch that comes 10 microseconds early, against Bmad with the same bunch on time: as `-vec`, `-t` and `-state` above. Bmad's own CSR depends on this offset | 0 |
| `loop_share-...` | each thread with its own particles against a free thread taking the next (`eng_loop_share`): particles and moments that differ in any bit, and 1 for an error or if the OpenMP schedule of the calling program is not set back | 0 |
| `-by-bmad` | elements left to Bmad by the range call and by the hook | counts |
| `-why-N` | an element left to Bmad and the reason | text |
| `-csr-tables` | CSR kick tables made by the engine's source search, then those it left to Bmad's `csr_bin_kicks` for each of its five reasons (`csr_fall_name` in `bunch_engine_csr_mod.f90`) | counts |
| `-alive` | live particles at the end in Bmad | count |
| `cover-<lattice>-<line>` | with that line of the table in `bunch_engine_cover_mod.f90` set to False: how many more elements were left to Bmad, and for a type of element how many of that type the lattice has | counts, the two equal |
| `cover-<lattice>-<line>-vec`, `-state` | the result with that line set to False, against Bmad, as `-vec` and `-state` above | 0 |
| `cover-not-tested` | the lines of the table that no lattice of the test used | empty |
| `fail-<function>` | with that function of the device made to fail (in the `cdev` library, so without a GPU): 1 if the engine gave no error or no reason, particles that were changed, and 1 if the mesh bounds that Bmad keeps were changed | 0 |
| `fail-<function>-reason` | what the engine says then | text |
| `fail-after` | particles that differ in a run with nothing failing after all that from the run before it | 0 |
| `range-dep` | the deposit that a device takes together with the range of z: particles that differ without that function, particles that differ when the bins of the device are not those of the host, deposits used in that run, and 1 if none was done again | 0 |
| `sigma-later` | the bunch parameters from a device that gives them later, as Metal does: particles that differ, parameters that differ in a bit, and 1 if that way was not taken | 0 |
| `fail-hook` | particles that differ from Bmad's when the device fails in every element and the hook leaves the element to Bmad | 0 |
| `origin-<backend>-twin` | tabular wakes with many particles at the highest and many at the lowest z, some lost before the start, against the Fortran kernels of the same precision: particles that differ, and 1 for an error. This tests which particle the device takes for the start of the grid | 0 |
| `origin-alive` | particles alive at the end of that | a count |
| `mesh-...` | space charge on one mesh: largest difference of a particle over the rms size of the bunch | 0 |
| `mesh-...-state` | difference of the number of live particles; particles that differ in any bit between 1, 3 and 8 threads, for Metal: from the CPU | 0 |
| `fluct-...` | radiation fluctuations: covariance of the random kicks against Bmad's, and correlation between neighbours, in standard errors | below 5 |

The tolerances are 1e-6 for double precision and 1e-2 for single precision
unless the call in `bunch_engine_test.f90` sets another, with the reason in a
comment there or in the lattice file.

The `-lost` counts are not 0 where particles are lost inside an element with
Runge-Kutta tracking. There the engine gives the state `lost$`, or `lost_pz$` if the
particle turns around, and the `s` at the start of the last step, where Bmad
has the side of the wall and the place it was hit. The counts are in
`output.correct` so that a change shows.
`rk_abs_ad` has no `-lost` lines: it amplifies round-off, and where its lost
particles are lost is not the same on every processor.

## When a line fails

1. Find the lattice: the test name is in the call to `test_lattice` in
   `bunch_engine_test.f90`, with the bunch it uses.
2. If Bmad was changed on purpose, the engine's copy of that formula must
   follow. The element types and the rules are in
   `bmad/bunch_engine/bunch_engine_compile_mod.f90`, the formulas in
   `bunch_engine_kern.inc` and, for the GPU, the same expression in
   `bunch_engine_dev_kern.h`.
3. If only single precision fails, the formula is right and loses digits:
   look at how the double precision line of the same test moved.
4. A count (`-alive`, `-lost`, `-by-bmad`) changes when a particle near an
   aperture moves to the other side of it. If the differences next to it are
   still within tolerance, write a new `output.correct`.
5. A `-csr-tables` count that moves from the first number to a later one means
   the engine's CSR source search now gives up where it did not before. The
   results still agree with Bmad (Bmad makes those tables), but more slowly.
   Only `csr_fall.bmad` is meant to have such tables: it has a drift of negative
   length and a patch that only turns the reference line. `csr_patch.bmad` has
   patches of positive length, `csr_3d.bmad` bends in several planes and orbit
   jumps, and they must have none.
6. A `-twin` line that is not 0 means that an expression in
   `bunch_engine_dev_kern.h` no longer has the operands and the order of the
   one in `bunch_engine_kern.inc`, or that one of the two was compiled with
   contraction to multiply-add. For a `gpu` line with the `cdev` line of the
   same test at 0, look in the backend (`bmad/bunch_engine/cuda` or `metal`) and at its
   compiler flags, not in the header.
7. A `cover-...-vec` line out of tolerance means that an element left to Bmad
   between elements tracked by the engine no longer gives Bmad's result. That
   happens if Bmad keeps something from one element to the next that the
   engine does not see. The bounds of the space charge mesh are such a thing
   (`osc_saved_mesh_valid` in `open_spacecharge_mod`), and the engine uses
   Bmad's own.

## The table of what the engine tracks

`bmad/bunch_engine/bunch_engine_cover_mod.f90` has a line for each type of
element and each feature that the engine tracks, and a line set to False
leaves those elements to Bmad. The test sets each line to False in turn, on
lattices that use it, and checks that the result is still Bmad's. A new line
in the table needs a lattice here that uses it, or `cover-not-tested` names it.

Bmad keeps the bounds of its last space charge mesh for the next one. The
test starts every tracking without them (`osc_saved_mesh_valid = .false.`),
so that each run starts as the one it is compared with.

## Adding a lattice

Put the lattice here, start it with a comment that says what it is for, and
add a call to `test_lattice` in `bunch_engine_test.f90`. Then run
`bunch_engine_test correct`, check that it reports all differences within
tolerance, and look at the new lines of `output.correct`: the `-by-bmad`
counts should be 0 unless the lattice is meant to have elements that the
engine leaves to Bmad, and all but the first of the `-csr-tables` counts
likewise.

Keep the short run short. Lattices with collective effects or field maps take
Bmad about a second for a few hundred particles.

## Files

| File | |
| --- | --- |
| `bunch_engine_test.f90` | The program. It uses only the public interface of the engine. |
| `*.bmad` | The lattices. The first lines of each say what it covers. `gg_em.bmad` and `rf_maps.bmad` are field maps that other lattices call. |
| `make_gg.py`, `make_grid.py`, `make_wake.py` | Write the field maps and the wake tables. Needed only to change them. Each gives the files in the repository byte for byte. |
| `tao.init` | For `../test_bunch_engine_tao.py`. |
| `output.correct` | Written by `bunch_engine_test correct`. |
