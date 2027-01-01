# The bunch engine

A second way to track a bunch through a Bmad lattice. It gives the results of
`track_bunch` and is much faster: each element is turned into a list of simple
steps, using Bmad's own bookkeeping, and the steps are done for many particles
at once, on the CPU with OpenMP or on a GPU, in double or in single precision.

It is off unless asked for. A program that does not call it runs exactly as
before, and no existing Bmad routine depends on anything in this directory.

- **In Tao:** `set global bunch_engine = cpu64` (or `cpu32`, `gpu64`, `gpu32`;
  `standard` is the default).
- **In a program:** `call bunch_engine_track (lat, bunch, ix1, ix2, engine_cpu64$, err, reason)`,
  or `call bunch_engine_hook_on (engine_cpu64$)`, after which `track_bunch` and
  `track_beam` use it.

How to use it, what it covers and how accurate single precision is are in the
Bmad manual, section "Bunch Tracking Engines".

## Status

Maintainer: Christopher Mayes (ChristopherMayes on GitHub).

Experimental. Most of this code was written by an AI model and has not been
read line by line by a person. What keeps it correct is that Bmad's own
tracking is the reference and every part of the engine is compared with it
by a test:

- `regression_tests/bunch_engine_test` tracks each of its lattices with
  `track_bunch` and with every backend of the engine and compares the
  particles one by one. It is part of the regression suite and takes 30 s. In
  double precision the engine agrees with Bmad to between 5e-13 and 7e-8 of
  the beam size.
- The engine never approximates. An element with anything in it that the
  engine does not have exactly as Bmad does is tracked by Bmad's own routines
  inside the same call, and the caller is told which elements those were and
  why.

## If a result is in doubt

`bunch_engine_cover_mod.f90` is a table with one line for each type of element
and each feature (radiation, apertures, wakes, CSR, space charge) that the
engine tracks, with the Bmad routine it follows. Set a line to `.false.`, or
call `bunch_engine_cover_set ('wiggler', .false., err)` in a program, and
those elements are tracked by Bmad's routines. The result is then Bmad's and
only speed is lost. Nothing about the engine has to be understood for this,
and the test checks every line of the table in just this way.

## How it works

1. **Compile.** `bunch_engine_compile_mod.f90` goes through the elements once.
   For each it writes a short list of *slices*: a kind number (drift, multipole
   kick, bend body, fringe, offset, RF kick, ...) and the constants of that
   step, worked out in double precision with the routines Bmad itself uses
   (`multipole_ele_to_ab`, the radiation maps, the reference energy and time
   of the element). Or it writes the reason why the element is left to Bmad.
   All decisions are made here.
2. **Track.** The kernels in `bunch_engine_kern.inc` take the particles through
   the slices. They hold arithmetic only: one routine per kind of slice, a
   loop over the particles without branches so that it vectorizes. The file is
   one source that is compiled twice, in double and in single precision. The
   formulas are those of the Bmad routine named for each kernel in
   `AGENTS.md`, arranged so that small differences are computed as such and
   single precision keeps its digits.
3. **Collective effects.** `bunch_engine_coll_mod.f90` follows Bmad's
   `track1_bunch_csr`: the bunch is binned, the kick is worked out on the bins
   (1D CSR, 3D space charge with Bmad's Green functions, short-range wakes)
   and applied. Only the passes over the particles are kernels.
4. **GPU.** `bunch_engine_dev_kern.h` has the same kernels in plain C,
   expression for expression, and a backend wraps them: `cuda/` for NVIDIA
   GPUs, `metal/` for the GPU of a Mac (single precision only). The backend is
   a library of its own that Bmad loads when a GPU is asked for, so a normal
   build needs no CUDA. The one for the Mac needs nothing but the system and is
   always built there. `cdev/` is the same backend
   in C for the CPU. It is slower than the Fortran kernels and is there for
   the test, which checks on any machine that the C kernels give the bits of
   the Fortran ones.

Every backend gives the same bits in the same precision: the kernels are
compiled without contraction to multiply-add, sums are taken in a fixed
order, and charge is deposited in whole numbers. So a run on a GPU can be
checked against a run on the CPU exactly, not within a tolerance. The one
exception is 3D space charge solved by CUDA, whose Fourier transforms round
differently.

## Keeping it in step with Bmad

The engine has its own copy of each tracking formula, so it has to follow
Bmad when Bmad's tracking changes.

- **Run `bunch_engine_test` after any change to Bmad's tracking code.** If it
  passes, the change did not reach the engine.
- If it fails, the quick way out is the table above: switch the line of that
  element off. The engine is correct again and slower for that element, until
  someone brings the kernel into line.
- `AGENTS.md` in this directory has the rest: which Bmad routine each kernel
  follows, the rules the code keeps to, what has to be changed together, and
  how to add an element or a backend. It is written for whoever changes the
  code next, person or AI model.
- `regression_tests/bunch_engine_test/README.md` explains the test, its
  output, and what to do when a line fails.

The list of what the engine tracks is meant to stay short. Each addition is
one more formula that has to follow Bmad from then on.

## What it does not do

Branch 0 only, forward tracking, one species per bunch, no spin. No
long-range wakes, no transverse wakes. No tracking methods other than
`bmad_standard`, `runge_kutta` and `fixed_step_runge_kutta`. CSR is
one-dimensional. Elements that need any of these are tracked by Bmad's
routines.
