!+
! Program bunch_engine_test
!
! The bunch engine compared with Bmad's track_bunch, on lattices that between them have every element and every
! collective effect the engine tracks, and elements that it leaves to Bmad.
!
!   bunch_engine_test                     Short run, for the regression suite. Writes output.now.
!   bunch_engine_test correct             The short run, written to output.correct with 0 in place of every
!                                           difference. For when a lattice or a test is added or changed.
!   bunch_engine_test <n_factor> [gpu|cpu] [name]
!                                         Thorough run: n_factor times the particles (20 is a good number), all
!                                           space charge meshes, the statistics of the radiation fluctuations and,
!                                           with "gpu", the GPU backends. Writes output.thorough and prints the
!                                           lines that are out of tolerance. With a name: that test only
!                                           ("mesh", "fluct", "cover" and "fail" are the names of the last four).
!
! Bmad keeps the bounds of its last space charge mesh for the next one (osc_saved_mesh_valid of open_spacecharge_mod),
! and so does the engine, in the same place. Here every tracking starts without them (osc_saved_mesh_valid = .false.),
! so that each starts as the one it is compared with.
!
! Every difference is written so that the correct value is 0 and the tolerance is what the precision of the kernels
! allows. Differences of the coordinates are rms values over the particles that are alive in both, divided by the
! rms size of the bunch. See the README file in this directory.
!-

program bunch_engine_test

use beam_mod
use bunch_engine_mod
use bunch_engine_backend_mod, only: eng_use_avx2, eng_loop_share, eng_device_load, eng_device_struct, dev32, dev64
use open_spacecharge_mod, only: osc_saved_mesh_valid
!$ use omp_lib

implicit none

type (lat_struct), target :: lat
type (branch_struct), pointer :: branch
type (bunch_struct), target :: bunch0, bunch_ref, bunch, twin(2)
type (coord_struct), allocatable :: centroid(:)
type (eng_device_struct) works                               ! A device before its functions are replaced
real(rp) mom_late(45)                                        ! What sigma_late holds back,
real(rp), pointer :: out_late(:) => null()                   !   where it has to go,
integer n_late                                               !   and how often it was called

integer, parameter :: n_cpu = 4
character(10), parameter :: backend_name(6) = [character(10) :: 'cpu64', 'cpu64-any', 'cpu32', 'cpu32-any', 'gpu64', 'gpu32']
integer, parameter :: backend_id(6) = [engine_cpu64$, engine_cpu64$, engine_cpu32$, engine_cpu32$, engine_gpu64$, engine_gpu32$]
integer, parameter :: main_backend(4) = [1, 3, 5, 6]        ! Without the kernels for any CPU
character(10), parameter :: cdev_name(2) = [character(10) :: 'cdev64', 'cdev32']

integer n_factor, n_ele, n_bad, n_thread_max, iu, i_cover
logical thorough, gpu, make_correct, err, ok
logical :: skip(size(backend_id)) = .false.                  ! Backends that the GPU library does not have
logical :: cover_tested(size(bunch_engine_cover)) = .false.
character(200) arg, reason
character(600) not_tested
character(40) only

! Command line

n_factor = 1
gpu = .false.
make_correct = .false.
if (command_argument_count() > 0) call get_command_argument (1, arg)
if (command_argument_count() > 0) make_correct = (arg == 'correct')
thorough = (command_argument_count() > 0 .and. .not. make_correct)
if (thorough) read (arg, *) n_factor
if (command_argument_count() > 1) then
  call get_command_argument (2, arg)
  gpu = (arg == 'gpu')
endif
only = ''
if (command_argument_count() > 2) call get_command_argument (3, only)

n_bad = 0
n_thread_max = 1
!$ n_thread_max = omp_get_max_threads()

if (thorough) then
  open (newunit = iu, file = 'output.thorough')
elseif (make_correct) then
  open (newunit = iu, file = 'output.correct')
else
  open (newunit = iu, file = 'output.now')
endif

! A GPU without double precision (Metal) has a library without the 64-bit kernels. That is not an error.
! Everything else that is wrong with the library is one, and shows in the first test.

if (gpu) then
  call eng_device_load (dev64, 64, ok, reason)
  if (.not. ok .and. index(reason, 'no 64-bit kernels') == 1) then
    skip = (backend_name == 'gpu64')
    print '(2a)', 'gpu64 is not tested: ', trim(reason)
    write (iu, '(3a)') '"gpu64-not-tested" STR "', trim(reason), '"'
  endif
endif

! One lattice with a bit of everything: equal charges, unequal ones, and a small limit on the size of the orbit
! so that many particles are lost where Bmad's orbit_too_large finds them.

call test_lattice ('basic', lat_file = 'bunch_engine', n = 1000, damping = .true., mesh = [16, 16, 16])
call test_lattice ('basic_w', lat_file = 'bunch_engine', n = 1000, damping = .true., mesh = [16, 16, 16], weight = 1.0_rp)
call test_lattice ('basic_lim', lat_file = 'bunch_engine', n = 1000, damping = .true., mesh = [16, 16, 16], &
                                                                                         aperture_limit = 1.5e-3_rp)

! Elements with bmad_standard tracking

call test_lattice ('arc_err')
call test_lattice ('arc_err_rad', lat_file = 'arc_err', damping = .true.)
call test_lattice ('linac')
call test_lattice ('und')
call test_lattice ('super', emit = 4e-5_rp)
call test_lattice ('zoo', emit = 1e-5_rp)
call test_lattice ('refuse')
call test_lattice ('rare')
call test_lattice ('bends', emit = 2e-6_rp)
call test_lattice ('bend_full', emit = 1e-4_rp)
call test_lattice ('thin')
call test_lattice ('thin_rad', lat_file = 'thin', damping = .true.)
call test_lattice ('k0l')
call test_lattice ('large')

! Runge-Kutta tracking, field maps and generalized gradients. rk_loss: a bunch so large that nearly all of it is
! lost inside the elements. Its particles have angles of 30 mrad and more, and there Bmad's own time is off from
! what its z says by some 1e-5 m, so the time is not compared. rk_tight and rk_xband: cavities where the steps of a
! particle could get too short for FP32. gg_rough and rk_abs_ad: adaptive steps through a rough map, see those
! lattices. In rk_abs_ad a particle that just touches the wall in Bmad can miss it in the engine, hence state_tol.

call test_lattice ('rk')
call test_lattice ('rk_rad', lat_file = 'rk', damping = .true.)
call test_lattice ('rk_loss', lat_file = 'rk', n = 400, sig_pz = 3e-2_rp, emit = 3.0_rp, check_t = .false.)
call test_lattice ('rk0')
call test_lattice ('rk_cav', n = 400)
call test_lattice ('rk_tight', n = 400)
call test_lattice ('rk_xband', n = 400)
call test_lattice ('gg', n = 50)
call test_lattice ('gg_rough', n = 50, tol64 = 1e-3_rp)
call test_lattice ('gg_el', n = 50)

! Absolute time tracking: a multipass linac, and Runge-Kutta cavities in three passes with apertures inside.
! z_off: z is off from what the clock of the particle says, as after reading a beam file without a time offset.
! t_off: the bunch comes early, clock and z.

call test_lattice ('linac_abs')
call test_lattice ('abs_zoff', lat_file = 'linac_abs', charge = 1e-9_rp, sig_z = 1e-3_rp, z_off = -350.0_rp)
call test_lattice ('abs_toff', lat_file = 'linac_abs', charge = 1e-9_rp, sig_z = 1e-3_rp, z_off = 9.0_rp, &
                                                                               t_off = 46.12_rp, weight = 2.0_rp)
call test_lattice ('rk_abs', n = 200, emit = 2e-4_rp)
call test_lattice ('rk_abs_zoff', lat_file = 'rk_abs', n = 200, charge = 1e-9_rp, sig_z = 5e-4_rp, emit = 2e-4_rp, &
                                                                                                 z_off = -20.0_rp)
call test_lattice ('rk_abs_ad', n = 200, emit = 2e-4_rp, tol64 = 1e-2_rp, state_tol = 2e-3_rp)

! Collective effects: CSR, 3D space charge and wakes. With _w: macroparticle charges spread over three decades.
! linac_mode: Bmad sums a pseudo-mode wake particle by particle, the engine puts it on a table. The difference is
! shot noise and falls as 1/sqrt(N).

call test_lattice ('chicane', charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('chicane_w', lat_file = 'chicane', charge = 1e-9_rp, sig_z = 3e-4_rp, weight = 3.0_rp)
call test_lattice ('chicane_bins', n = 2000, charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('chicane_sh', charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('chicane_rk', n = 200, charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('csr_sup', n = 200, charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('csr_patch', charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('csr_3d', charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('csr_3d_sh', n = 200, charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('csr_fall', charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('sc', n = 200, charge = 1e-9_rp, sig_z = 1e-3_rp)
call test_lattice ('sc_w', lat_file = 'sc', n = 200, charge = 1e-9_rp, sig_z = 1e-3_rp, weight = 3.0_rp)
call test_lattice ('sc_cav', n = 200, sig_z = 1e-3_rp)
call test_lattice ('linac_wake', charge = 1e-9_rp, sig_z = 3e-4_rp)
call test_lattice ('linac_wake_w', lat_file = 'linac_wake', charge = 1e-9_rp, sig_z = 3e-4_rp, weight = 3.0_rp)
call test_lattice ('linac_mode', charge = 1e-9_rp, sig_z = 3e-4_rp, tol64 = 1e-1_rp, tol32 = 1e-1_rp)
call test_lattice ('s2e', n = 200, charge = 1e-9_rp, sig_z = 1e-3_rp, damping = .true.)
if (thorough) call test_lattice ('s2e_w', lat_file = 's2e', n = 200, charge = 1e-9_rp, sig_z = 1e-3_rp, &
                                                                               damping = .true., weight = 3.0_rp)

! 3D space charge on meshes of several shapes

if (only == '' .or. only == 'mesh') then
  call test_meshes ('sc', 200)
  if (thorough) call test_meshes ('s2e', 400)
endif

! Radiation fluctuations: the statistics of the random kicks. This takes Bmad a long time.

if (thorough .and. (only == '' .or. only == 'fluct')) call test_fluctuations (4000 * n_factor, 50000 * n_factor)

! The table of what the engine tracks: with a line set to False the elements concerned are left to Bmad and the
! result is still Bmad's. The lattices are chosen so that between them they use every line of the table, and
! "cover-not-tested" lists the lines that none of them used.

if (only == '' .or. only == 'cover') then
  call test_cover ('zoo', emit = 1e-5_rp)
  call test_cover ('bunch_engine', damping = .true.)
  call test_cover ('thin')
  call test_cover ('rare')
  call test_cover ('s2e', charge = 1e-9_rp, sig_z = 1e-3_rp, damping = .true.)
  not_tested = ''
  do i_cover = 1, size(bunch_engine_cover)
    if (cover_tested(i_cover)) cycle
    not_tested = trim(not_tested) // ' ' // bunch_engine_cover_name(bunch_engine_cover(i_cover)%key)
  enddo
  write (iu, '(3a)') '"cover-not-tested" STR "', trim(adjustl(not_tested)), '"'
endif

! A device that fails

if (only == '' .or. only == 'fail') call test_failure ('s2e')

! The particle where the grid of a tabular wake starts

if (only == '' .or. only == 'origin') call test_origin ('linac_wake')

! A pseudo-mode wake that decays within a bin of the engine's table

if (only == '' .or. only == 'mode_short') call test_mode_short ('mode_short')

! CSR for a bunch that is far from z = 0

if (only == '' .or. only == 'csr_far') call test_csr_far ('chicane')

! The two ways to share the particles among the threads

if (only == '' .or. only == 'loop_share') call test_loop_share ('s2e')

! What cannot be done is refused with the bunch untouched

call setup ('bunch_engine', 100, 1e-10_rp, 5e-4_rp, 1e-3_rp, 1e-6_rp)
bmad_com%spin_tracking_on = .true.
bunch = bunch0
osc_saved_mesh_valid = .false.
call bunch_engine_track (lat, bunch, 0, n_ele, engine_cpu64$, err, reason, centroid)
write (iu, '(3a)') '"refused" STR "', trim(reason), '"'
write (iu, '(a, 2l1, a)') '"refused-untouched" STR "', err, all(bunch%particle%vec(1) == bunch0%particle%vec(1)), '"'
bmad_com%spin_tracking_on = .false.

close (iu)

if (n_bad == 0) then
  print '(a)', 'bunch_engine_test: all differences are within tolerance.'
else
  print '(a, i0, a)', 'bunch_engine_test: ', n_bad, ' LINE(S) OUT OF TOLERANCE.'
endif

!------------------------------------------------------------------------------------------------------------------
contains

!+
! Subroutine test_lattice (name, lat_file, n, charge, sig_z, sig_pz, emit, damping, weight, z_off, t_off, &
!                                                      tol64, tol32, aperture_limit, mesh, check_t, state_tol)
!
! One lattice through Bmad and through every backend of the engine, and element by element through the hook.
!
! Input:
!   name            -- character(*): Name of the test in the output.
!   lat_file        -- character(*), optional: Lattice file without ".bmad". Default: name.
!   n               -- integer, optional: Number of particles in the short run. Default: 1000.
!   charge          -- real(rp), optional: Bunch charge. Default: 1e-10.
!   sig_z, sig_pz   -- real(rp), optional: Bunch length and energy spread. Defaults: 5e-4, 1e-3.
!   emit            -- real(rp), optional: Normalized emittance in both planes. Default: 1e-6.
!   damping         -- logical, optional: Radiation damping on? Default: False.
!   weight          -- real(rp), optional: If not 0, the macroparticle charges are spread over this many
!                        decades, and every tenth particle has no charge. Default: 0.
!   z_off, t_off    -- real(rp), optional: Shift of z alone, and of z and time together, in meters. Default: 0.
!   tol64, tol32    -- real(rp), optional: Tolerances for the FP64 and the FP32 kernels. Defaults: 1e-6, 1e-2.
!   aperture_limit  -- real(rp), optional: If present, bmad_com%max_aperture_limit is set to this.
!   mesh(3)         -- integer, optional: If present, the size of the space charge mesh.
!   check_t         -- logical, optional: Compare the time? Default: True.
!   state_tol       -- real(rp), optional: Fraction of the particles that may be alive in one of Bmad and the
!                        engine and lost in the other. Default: 0.
!-

subroutine test_lattice (name, lat_file, n, charge, sig_z, sig_pz, emit, damping, weight, z_off, t_off, &
                                                     tol64, tol32, aperture_limit, mesh, check_t, state_tol)

type (bunch_params_struct) bp, bp_ref
character(*) name
character(*), optional :: lat_file
integer, optional :: n, mesh(3)
real(rp), optional :: charge, sig_z, sig_pz, emit, weight, z_off, t_off, tol64, tol32, aperture_limit, state_tol
logical, optional :: damping, check_t
real(rp), allocatable :: mom_cpu(:,:,:), mom_dev(:,:)
real(rp) tol, d_param(5), sig(6), w(6), t_ave
integer ib, i, j, k, n_host, n_backend, time0, time1, time2, rate, n_csr(6)
logical is64, err2
character(10) suffix

!

if (only /= '' .and. only /= name) return

call setup (string_option(name, lat_file), integer_option(1000, n), real_option(1e-10_rp, charge), &
                    real_option(5e-4_rp, sig_z), real_option(1e-3_rp, sig_pz), real_option(1e-6_rp, emit), &
                    weight, z_off, t_off)
bmad_com%radiation_damping_on = logic_option(.false., damping)
if (present(aperture_limit)) bmad_com%max_aperture_limit = aperture_limit
if (present(mesh)) space_charge_com%space_charge_mesh_size = mesh

allocate (mom_cpu(45,n_ele,2), mom_dev(45,n_ele))

call system_clock (time0, rate)
bunch_ref = bunch0
osc_saved_mesh_valid = .false.
call track_bunch (lat, bunch_ref, branch%ele(0), branch%ele(n_ele), err, centroid)
call system_clock (time1)

! The range call on each backend

n_host = -1
n_backend = n_cpu
if (gpu) n_backend = size(backend_id)

do ib = 1, n_backend
  if (skip(ib)) cycle
  is64 = (index(backend_name(ib), '64') /= 0)
  tol = real_option(1e-6_rp, tol64)
  if (.not. is64) tol = real_option(1e-2_rp, tol32)
  eng_use_avx2 = (index(backend_name(ib), 'any') == 0)

  bunch = bunch0
  if (ib == 1) bunch_engine_com%n_csr_fast = 0
  if (ib == 1) bunch_engine_com%n_csr_fall = 0
  osc_saved_mesh_valid = .false.
  call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid)
  if (ib == 1) n_csr = [bunch_engine_com%n_csr_fast, bunch_engine_com%n_csr_fall]
  if (err) then
    write (iu, '(7a)') '"', name, '-', trim(backend_name(ib)), '-error" STR "', trim(reason), '"'
    n_bad = n_bad + 1
    call bunch_engine_close ()
    cycle
  endif
  call compare (name // '-' // trim(backend_name(ib)), tol, logic_option(.true., check_t), state_tol)

  ! The GPU against the kernels of the same precision on the CPU: bit for bit, also with the 3D space charge field solved
  ! on the CPU (-twin-host). Where the device solves with other bits than the CPU there is only the latter. Two numbers: the
  ! particles that differ in a coordinate, in the time or in where they were lost, and the moments at the element
  ! ends that differ. For the cpu64 kernels the moments are taken below, in the run on one thread.

  if (ib == 1) twin(1) = bunch
  if (ib == 3) then
    twin(2) = bunch
    bunch = bunch0
    osc_saved_mesh_valid = .false.
    mom_cpu(:,:,2) = 0
    call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid, mom = mom_cpu(:,:,2))
  endif
  if (ib > n_cpu) then
    do j = 1, 2
      bunch_engine_com%device_sc_solve = (j == 1 .and. same_solve(backend_id(ib)))
      if (j == 2 .and. (.not. same_solve(backend_id(ib)) .or. all(branch%ele(1:n_ele)%space_charge_method /= fft_3d$))) cycle
      bunch = bunch0
      osc_saved_mesh_valid = .false.
      mom_dev = 0
      call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid, mom = mom_dev)
      suffix = '-twin'
      if (j == 2) suffix = '-twin-host'
      call write_int (name // '-' // trim(backend_name(ib)) // trim(suffix), &
                              [n_particle_diff(bunch, twin(ib-n_cpu)), n_mom_diff(mom_dev, mom_cpu(:,:,ib-n_cpu))], .true.)
    enddo
    bunch_engine_com%device_sc_solve = .true.
  endif

  ! Once more on one thread, with the buffers and tables of the first call in place: the same to the last bit.
  ! Then the bunch parameters from the moments of the engine against Bmad's from the particles.
  ! Bmad's own sigma_t is <t^2> - <t>^2, which loses digits, so that one is worked out here.

  if (ib == 1) then
    n_host = bunch_engine_com%n_host
    bunch = bunch0
    !$ call omp_set_num_threads (1)
    osc_saved_mesh_valid = .false.
    mom_cpu(:,:,1) = 0
    call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid, mom = mom_cpu(:,:,1))
    !$ call omp_set_num_threads (n_thread_max)
    call write_int (name // '-one-thread', [n_particle_diff(bunch, twin(1))], .true.)
    call calc_bunch_params (bunch, bp_ref, err2, .false.)
    call bunch_engine_params (mom_cpu(:,n_ele,1), branch%ele(n_ele), bunch0, sum(bunch0%particle%charge), bp, err2, .false.)
    w = 0
    t_ave = 0
    do i = 1, size(bunch%particle)
      if (bunch%particle(i)%state /= alive$) cycle
      w(1) = w(1) + bunch%particle(i)%charge
      t_ave = t_ave + bunch%particle(i)%charge * bunch%particle(i)%t
    enddo
    t_ave = t_ave / w(1)
    do i = 1, size(bunch%particle)
      if (bunch%particle(i)%state /= alive$) cycle
      w(2) = w(2) + bunch%particle(i)%charge * (bunch%particle(i)%t - t_ave)**2
    enddo
    bp_ref%t = t_ave
    bp_ref%sigma_t = sqrt(w(2) / w(1))
    do j = 1, 6
      sig(j) = sqrt(bp_ref%sigma(j,j))
    enddo
    d_param = 0
    d_param(1) = maxval(abs(bp%centroid%vec - bp_ref%centroid%vec) / sig)
    do j = 1, 6
      do k = 1, 6
        d_param(2) = max(d_param(2), abs(bp%sigma(j,k) - bp_ref%sigma(j,k)) / (sig(j) * sig(k)))
      enddo
    enddo
    d_param(3) = max(abs(bp%t - bp_ref%t), abs(bp%sigma_t - bp_ref%sigma_t)) / bp_ref%sigma_t
    d_param(4) = abs(bp%charge_live / bp_ref%charge_live - 1) + abs(bp%n_particle_live - bp_ref%n_particle_live)
    d_param(5) = max(maxval(abs(bp%rel_max(1:6) - bp_ref%rel_max(1:6)) / sig), &
                     maxval(abs(bp%rel_min(1:6) - bp_ref%rel_min(1:6)) / sig))
    call write_real (name // '-params', 1e-5_rp, d_param)
  endif

  call bunch_engine_close ()
enddo

! The kernels of the GPU backends built in C for the CPU (bmad/bunch_engine/cdev) against the Fortran kernels of the
! same precision: bit for bit. This needs no GPU. Two numbers: the particles that differ in a coordinate, in the
! time or in where they were lost, and the moments at the element ends that differ.

eng_use_avx2 = .true.
bunch_engine_com%device = 'cdev'
do j = 1, 2
  bunch = bunch0
  osc_saved_mesh_valid = .false.
  mom_dev = 0
  call bunch_engine_track (lat, bunch, 0, n_ele, merge(engine_gpu64$, engine_gpu32$, j == 1), err, reason, centroid, &
                                                                                                    mom = mom_dev)
  call bunch_engine_close ()
  if (err) then
    write (iu, '(7a)') '"', name, '-', trim(cdev_name(j)), '-error" STR "', trim(reason), '"'
    n_bad = n_bad + 1
    cycle
  endif
  call write_int (name // '-' // trim(cdev_name(j)) // '-twin', &
                                          [n_particle_diff(bunch, twin(j)), n_mom_diff(mom_dev, mom_cpu(:,:,j))], .true.)
enddo
bunch_engine_com%device = ''

! Element by element through the hook in track1_bunch

bunch_engine_com%n_why = 0
bunch_engine_com%why_count = 0
bunch = bunch0
call bunch_engine_hook_on (engine_cpu64$)
osc_saved_mesh_valid = .false.
call track_bunch (lat, bunch, branch%ele(0), branch%ele(n_ele), err, centroid)
call bunch_engine_hook_off ()
call compare (name // '-hook', real_option(1e-6_rp, tol64), logic_option(.true., check_t), state_tol)
call bunch_engine_close ()

! How many elements were left to Bmad by the range call and by the hook, and why. And the CSR kick tables: how
! many the fast source search of the engine made, and how many it left to Bmad for each of its five reasons
! (csr_fall_name in bunch_engine_csr_mod).
! The number of particles that Bmad has left depends on the number at the start, so only in the short run.

call write_int (name // '-by-bmad', [n_host, bunch_engine_com%n_declined], .false.)
if (any(n_csr /= 0)) call write_int (name // '-csr-tables', n_csr, .false.)
do i = 1, bunch_engine_com%n_why
  write (iu, '(3a, i0, 5a)') '"', name, '-why-', i, '" STR "', trim(bunch_engine_com%why_ele(i)), ': ', &
                                                                      trim(bunch_engine_com%why(i)), '"'
enddo
if (.not. thorough) call write_int (name // '-alive', [count(bunch_ref%particle%state == alive$)], .false.)

call system_clock (time2)
if (thorough) print '(a16, i8, a, f7.2, a, f7.2, a)', name, size(bunch0%particle), ' particles: Bmad', &
                  real(time1 - time0) / rate, ' s, all backends and the hook', real(time2 - time1) / rate, ' s'

end subroutine test_lattice

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Function same_solve (backend) result (same)
!
! True if a 3D space charge field that this device solves for has the bits of the one from the CPU. A device that makes the
! Green functions too (cuda) has its own logarithms for them, and its own FFT. The device has to be loaded.
!-

function same_solve (backend) result (same)

integer backend
logical same

if (backend == engine_gpu32$) then
  same = .not. associated(dev32%sc3_green_dev)
else
  same = .not. associated(dev64%sc3_green_dev)
endif

end function same_solve

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Function n_particle_diff (bunch_a, bunch_b) result (n_diff)
!
! How many particles of the two bunches differ in a coordinate, in the time or in their state.
!-

function n_particle_diff (bunch_a, bunch_b) result (n_diff)

type (bunch_struct) bunch_a, bunch_b
integer n_diff, i

n_diff = 0
do i = 1, size(bunch_a%particle)
  if (any(bunch_a%particle(i)%vec /= bunch_b%particle(i)%vec) .or. bunch_a%particle(i)%t /= bunch_b%particle(i)%t .or. &
                                         bunch_a%particle(i)%state /= bunch_b%particle(i)%state) n_diff = n_diff + 1
enddo

end function n_particle_diff

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Function n_mom_diff (mom_a, mom_b) result (n_diff)
!
! How many of the moments in mom_a differ in a bit from those in mom_b.
!-

function n_mom_diff (mom_a, mom_b) result (n_diff)

real(rp) mom_a(:,:), mom_b(:,:)
integer n_diff

n_diff = count(transfer(mom_a, 1_8, size(mom_a)) /= transfer(mom_b, 1_8, size(mom_a)))

end function n_mom_diff

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine test_cover (lat_file, n, charge, sig_z, emit, damping)
!
! The table of what the engine tracks (bunch_engine_cover_mod): each line that the lattice uses is set to False in
! turn. The elements concerned must then be left to Bmad, and the result must still be Bmad's.
!
!   cover-<lattice>-<line>         -- How many more elements were left to Bmad than with the whole table on and,
!                                       for a type of element, how many elements of that type the lattice has.
!   cover-<lattice>-<line>-vec     -- As for test_lattice: see compare.
!   cover-<lattice>-<line>-state
!
! A line that changes nothing in this lattice gives no output. cover_tested has the lines that did.
!-

subroutine test_cover (lat_file, n, charge, sig_z, emit, damping)

character(*) lat_file
integer, optional :: n
real(rp), optional :: charge, sig_z, emit
logical, optional :: damping
character(40) line_name
character(100) name
integer i, key, n_host_all, n_type

!

call setup (lat_file, integer_option(200, n), real_option(1e-10_rp, charge), real_option(5e-4_rp, sig_z), &
                                                                         1e-3_rp, real_option(1e-6_rp, emit))
bmad_com%radiation_damping_on = logic_option(.false., damping)

bunch_ref = bunch0
osc_saved_mesh_valid = .false.
call track_bunch (lat, bunch_ref, branch%ele(0), branch%ele(n_ele), err, centroid)

bunch = bunch0
osc_saved_mesh_valid = .false.
call bunch_engine_track (lat, bunch, 0, n_ele, engine_cpu64$, err, reason, centroid)
n_host_all = bunch_engine_com%n_host

do i = 1, size(bunch_engine_cover)
  key = bunch_engine_cover(i)%key
  n_type = 0
  if (key > 0) n_type = count(branch%ele(1:n_ele)%key == key)
  if (key > 0 .and. n_type == 0) cycle

  line_name = bunch_engine_cover_name(key)
  name = 'cover-' // trim(lat_file) // '-' // trim(line_name)
  call bunch_engine_cover_set (line_name, .false., err)
  bunch = bunch0
  osc_saved_mesh_valid = .false.
  call bunch_engine_track (lat, bunch, 0, n_ele, engine_cpu64$, err, reason, centroid)
  call bunch_engine_cover_set (line_name, .true., err)

  if (err) then
    write (iu, '(5a)') '"', trim(name), '-error" STR "', trim(reason), '"'
    n_bad = n_bad + 1
    cycle
  endif

  if (bunch_engine_com%n_host == n_host_all) cycle
  cover_tested(i) = .true.
  call write_int (trim(name), [bunch_engine_com%n_host - n_host_all, n_type], .false.)
  call compare (trim(name), 1e-6_rp, .true., brief = .true.)
enddo

call bunch_engine_close ()

end subroutine test_cover

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine test_failure (lat_file)
!
! Each function of a device made to fail in turn. The engine must return an error, and the bunch and the bounds of
! the space charge mesh that Bmad keeps must be as they were. The lattice has to be one that uses all of the functions.
!
!   fail-<function>          -- 1 if there was no error or no reason for it, the number of particles that were
!                                 changed, and 1 if the bounds of the mesh were.
!   fail-<function>-reason   -- What the engine says.
!   fail-after               -- Particles that differ from the first run in a run with nothing failing after all that.
!   fail-hook                -- Particles that differ from Bmad's, if the device fails at the end of every element.
!-

subroutine test_failure (lat_file)

use, intrinsic :: iso_c_binding, only: c_funloc, c_f_procpointer

character(*) lat_file
character(12), parameter :: func(21) = [character(12) :: 'init', 'set_line', 'upload', 'download', 'track', 'range_dep', &
                     'deposit', 'dept', 'kick', 'moments', 'sigma', 'dep3', 'kick3', 'dep3d', 'sc3_green', 'sc3_solve', 'kick3d', &
                     'mean_range', 'sc3_green_r', 'sigma_later', 'sigma_finish']
real(rp), allocatable :: mom(:,:), mom_ref(:,:)
integer i

!

call setup (lat_file, 200, 1e-9_rp, 1e-3_rp, 1e-3_rp, 1e-6_rp)
allocate (mom(45,n_ele))

bunch_engine_com%device = 'cdev'
twin(1) = bunch0
osc_saved_mesh_valid = .false.
call bunch_engine_track (lat, twin(1), 0, n_ele, engine_gpu32$, err, reason, centroid, mom = mom)
works = dev32

do i = 1, size(func)
  call bunch_engine_close ()
  if (func(i) == 'deposit' .or. func(i) == 'dept') dev32%range_dep => null()    ! These are not called where that one works
  if (func(i) == 'moments') dev32%mean_range => null()                          ! The same
  if (any(func(i) == [character(12) :: 'dep3d', 'sc3_green', 'sc3_green_r', 'sc3_solve', 'kick3d'])) then  ! cdev has none of these
    call c_f_procpointer (c_funloc(idle), dev32%dep3d)
    call c_f_procpointer (c_funloc(idle), dev32%sc3_green)
    call c_f_procpointer (c_funloc(idle), dev32%sc3_solve)
    call c_f_procpointer (c_funloc(idle), dev32%kick3d)
  endif
  if (func(i) == 'sigma_later' .or. func(i) == 'sigma_finish') then           ! and not these
    dev32%sigma_later => sigma_late
    dev32%sigma_finish => sigma_late_finish
  endif
  out_late => null()
  select case (func(i))
  case ('init');      call c_f_procpointer (c_funloc(failing), dev32%init)
  case ('set_line');  call c_f_procpointer (c_funloc(failing), dev32%set_line)
  case ('upload');    call c_f_procpointer (c_funloc(failing), dev32%upload)
  case ('download');  call c_f_procpointer (c_funloc(failing), dev32%download)
  case ('track');     call c_f_procpointer (c_funloc(failing), dev32%track)
  case ('mean_range'); call c_f_procpointer (c_funloc(failing), dev32%mean_range)
  case ('range_dep'); call c_f_procpointer (c_funloc(failing), dev32%range_dep)
  case ('deposit');   call c_f_procpointer (c_funloc(failing), dev32%deposit)
  case ('dept');      call c_f_procpointer (c_funloc(failing), dev32%dept)
  case ('kick');      call c_f_procpointer (c_funloc(failing), dev32%kick)
  case ('moments');   call c_f_procpointer (c_funloc(failing), dev32%moments)
  case ('sigma');     call c_f_procpointer (c_funloc(failing), dev32%sigma)
  case ('dep3');      call c_f_procpointer (c_funloc(failing), dev32%dep3)
  case ('kick3');     call c_f_procpointer (c_funloc(failing), dev32%kick3)
  case ('dep3d');     call c_f_procpointer (c_funloc(failing), dev32%dep3d)
  case ('sc3_green'); call c_f_procpointer (c_funloc(failing), dev32%sc3_green)
  case ('sc3_green_r'); call c_f_procpointer (c_funloc(failing), dev32%sc3_green_r)
  case ('sc3_solve'); call c_f_procpointer (c_funloc(failing), dev32%sc3_solve)
  case ('kick3d');    call c_f_procpointer (c_funloc(failing), dev32%kick3d)
  case ('sigma_later'); call c_f_procpointer (c_funloc(failing), dev32%sigma_later)
  case ('sigma_finish'); call c_f_procpointer (c_funloc(failing), dev32%sigma_finish)
  end select
  bunch = bunch0
  osc_saved_mesh_valid = .false.
  call bunch_engine_track (lat, bunch, 0, n_ele, engine_gpu32$, err, reason, centroid, mom = mom)
  call write_int ('fail-' // trim(func(i)), [merge(0, 1, err .and. reason /= ''), n_particle_diff(bunch, bunch0), &
                                                                         merge(1, 0, osc_saved_mesh_valid)], .true.)
  write (iu, '(5a)') '"fail-', trim(func(i)), '-reason" STR "', trim(reason), '"'
  dev32 = works
enddo

bunch = bunch0
osc_saved_mesh_valid = .false.
call bunch_engine_track (lat, bunch, 0, n_ele, engine_gpu32$, err, reason, centroid, mom = mom)
call write_int ('fail-after', [n_particle_diff(bunch, twin(1))], .true.)

! The deposit taken together with the range of z must not change the result: without it, and with bins from the device that
! are not those of the host, so that the deposit is done again.

dev32%range_dep => null()
bunch = bunch0
osc_saved_mesh_valid = .false.
call bunch_engine_track (lat, bunch, 0, n_ele, engine_gpu32$, err, reason, centroid, mom = mom)
i = n_particle_diff(bunch, twin(1))

dev32%range_dep => range_dep_other
bunch = bunch0
osc_saved_mesh_valid = .false.
bunch_engine_com%n_ahead = 0
call bunch_engine_track (lat, bunch, 0, n_ele, engine_gpu32$, err, reason, centroid, mom = mom)
call write_int ('range-dep', [i, n_particle_diff(bunch, twin(1)), bunch_engine_com%n_ahead(1), &
                                                                  merge(0, 1, bunch_engine_com%n_ahead(2) > 0)], .true.)
dev32 = works

! A device that gives the bunch parameters later must give the same ones, and the engine must not look at them before that.

mom_ref = mom
mom = 0
n_late = 0
out_late => null()
dev32%sigma_later => sigma_late
dev32%sigma_finish => sigma_late_finish
bunch = bunch0
osc_saved_mesh_valid = .false.
call bunch_engine_track (lat, bunch, 0, n_ele, engine_gpu32$, err, reason, centroid, mom = mom)
call write_int ('sigma-later', [n_particle_diff(bunch, twin(1)), n_mom_diff(mom, mom_ref), merge(0, 1, n_late > 1)], .true.)
dev32 = works

! On one thread: with more, two runs of Bmad alone differ in the last bits, from the order in which its threads finish.

!$ call omp_set_num_threads (1)
bunch_ref = bunch0
osc_saved_mesh_valid = .false.
call track_bunch (lat, bunch_ref, branch%ele(0), branch%ele(n_ele), err, centroid)

call c_f_procpointer (c_funloc(failing), dev32%download)
bunch = bunch0
call bunch_engine_hook_on (engine_gpu32$)
osc_saved_mesh_valid = .false.
call track_bunch (lat, bunch, branch%ele(0), branch%ele(n_ele), err, centroid)
call bunch_engine_hook_off ()
call write_int ('fail-hook', [n_particle_diff(bunch, bunch_ref)], .true.)
!$ call omp_set_num_threads (n_thread_max)

dev32 = works
call bunch_engine_close ()
bunch_engine_com%device = ''

end subroutine test_failure

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Function failing () result (ierr)
!
! In the place of any function of a device. It looks at no argument, and in C the caller is the one that cleans up.
!-

function failing () bind(c) result (ierr)

use, intrinsic :: iso_c_binding, only: c_int

integer(c_int) ierr

ierr = 1

end function failing

!------------------------------------------------------------------------------------------------------------------
!+
! Function idle () result (ierr)
!
! As failing, but it reports success. It does nothing.
!-

function idle () bind(c) result (ierr)

use, intrinsic :: iso_c_binding, only: c_int

integer(c_int) ierr

ierr = 0

end function idle

!------------------------------------------------------------------------------------------------------------------
!+
! Subroutine test_origin (lat_file)
!
! Bmad starts the grid of a tabular wake at the z of the particle midway, in the numbering, between the first ones with the
! highest and with the lowest z. Here many have the highest and many the lowest z, and they keep it, since particles with the
! same z are the same in everything. Some are lost before the start, the first ones among them.
!-

subroutine test_origin (lat_file)

character(*) lat_file
integer i, j

!

call setup (lat_file, 3000, 1e-9_rp, 3e-4_rp, 1e-3_rp, 1e-6_rp)
do i = 1, size(bunch0%particle)
  associate (p => bunch0%particle(i))
    p%vec = [0.0_rp, 0.0_rp, 0.0_rp, 0.0_rp, max(-3e-4_rp, min(3e-4_rp, p%vec(5))), 0.0_rp]
    p%vec(5) = real(real(p%vec(5), sp), rp)
    call convert_pc_to (p%p0c, p%species, beta = p%beta)
    p%t = branch%ele(0)%ref_time - p%vec(5) / (p%beta * c_light)
    if (i < 20 .or. modulo(i, 7) == 0) p%state = lost$
  end associate
enddo

do j = 1, 2
  twin(j) = bunch0
  call bunch_engine_track (lat, twin(j), 0, n_ele, merge(engine_cpu64$, engine_cpu32$, j == 1), err, reason, centroid)
  bunch_engine_com%device = 'cdev'
  bunch = bunch0
  call bunch_engine_track (lat, bunch, 0, n_ele, merge(engine_gpu64$, engine_gpu32$, j == 1), err, reason, centroid)
  call bunch_engine_close ()
  bunch_engine_com%device = ''
  call write_int ('origin-' // trim(cdev_name(j)) // '-twin', [n_particle_diff(bunch, twin(j)), merge(1, 0, err)], .true.)
enddo

if (.not. thorough) call write_int ('origin-alive', [count(bunch%particle%state == alive$)], .false.)

if (gpu) then
  bunch = bunch0
  bunch_engine_com%n_ahead = 0
  call bunch_engine_track (lat, bunch, 0, n_ele, engine_gpu32$, err, reason, centroid)
  call write_int ('origin-gpu32-twin', [n_particle_diff(bunch, twin(2)), merge(1, 0, err)], .true.)
  print '(a, 2i6)', 'origin: deposits used, done again:', bunch_engine_com%n_ahead
  call bunch_engine_close ()
endif

end subroutine test_origin

!------------------------------------------------------------------------------------------------------------------
!+
! Subroutine test_mode_short (lat_file)
!
! The engine puts a pseudo-mode wake on a table with bins across the bunch. Here one of the modes decays in one bin. In
! linac_mode a wrong sum over the bins would hide in the shot noise, so here the particles have equal distances in z and
! there is none. Written are the difference of the mean kick and the rms difference, over the mean kick. The rms has
! the ends of the bunch in it, where the wake of the short mode builds up within a bin and the table cannot follow.
!-

subroutine test_mode_short (lat_file)

character(*) lat_file
real(rp) mean
integer i, ib, n

!

call setup (lat_file, 20000, 1e-9_rp, 3e-4_rp, 1e-3_rp, 1e-6_rp)
n = size(bunch0%particle)
do i = 1, n
  associate (p => bunch0%particle(i))
    p%vec = [0.0_rp, 0.0_rp, 0.0_rp, 0.0_rp, 3e-4_rp * (2 * i - n - 1) / n, 0.0_rp]
    p%vec(5) = real(real(p%vec(5), sp), rp)
    call convert_pc_to (p%p0c, p%species, beta = p%beta)
    p%t = branch%ele(0)%ref_time - p%vec(5) / (p%beta * c_light)
  end associate
enddo

bunch_ref = bunch0
call track_bunch (lat, bunch_ref, branch%ele(0), branch%ele(n_ele), err, centroid)
mean = sum(bunch_ref%particle%vec(6)) / n

do ib = 1, size(backend_id)
  if (skip(ib) .or. (ib > n_cpu .and. .not. gpu)) cycle
  bunch = bunch0
  eng_use_avx2 = (index(backend_name(ib), 'any') == 0)
  bunch_engine_com%n_why = 0
  call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid)
  associate (d => bunch%particle%vec(6) - bunch_ref%particle%vec(6))
    call write_real ('mode_short-' // trim(backend_name(ib)) // '-mean', 1e-3_rp, [sum(d) / n / mean])
    call write_real ('mode_short-' // trim(backend_name(ib)) // '-rms', 1e-2_rp, [sqrt(sum(d**2) / n) / abs(mean)])
  end associate
  call write_int ('mode_short-' // trim(backend_name(ib)) // '-by-bmad', [merge(1, 0, err), bunch_engine_com%n_why], .true.)
enddo
eng_use_avx2 = .true.
if (gpu) call bunch_engine_close ()

end subroutine test_mode_short

!------------------------------------------------------------------------------------------------------------------
!+
! Subroutine test_csr_far (lat_file)
!
! The engine takes the mean arrival time out of z, so a bunch that comes 10 microseconds early, clock and z, must get the
! CSR kicks of the same bunch on time. The reference is Bmad with the bunch on time: Bmad makes the CSR bins from z as it
! is, and far from z = 0 this has a part in proportion to the velocity of each particle.
!-

subroutine test_csr_far (lat_file)

character(*) lat_file
real(rp), parameter :: t_off = 3000                          ! [m]
integer ib
type (bunch_struct) bunch_far

!

call setup (lat_file, 1000, 1e-9_rp, 3e-4_rp, 1e-3_rp, 1e-6_rp, t_off = t_off)
bunch_far = bunch0
call setup (lat_file, 1000, 1e-9_rp, 3e-4_rp, 1e-3_rp, 1e-6_rp)
bunch_ref = bunch0
call track_bunch (lat, bunch_ref, branch%ele(0), branch%ele(n_ele), err, centroid)

do ib = 1, size(backend_id)
  if (skip(ib) .or. (ib > n_cpu .and. .not. gpu)) cycle
  bunch = bunch_far
  eng_use_avx2 = (index(backend_name(ib), 'any') == 0)
  bunch_engine_com%n_why = 0
  call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid)
  bunch%particle%t = bunch%particle%t + t_off / c_light
  bunch%particle%vec(5) = bunch%particle%vec(5) - t_off * bunch%particle%beta
  call compare ('csr_far-' // trim(backend_name(ib)), merge(1e-6_rp, 1e-2_rp, index(backend_name(ib), '64') /= 0), .true.)
  call write_int ('csr_far-' // trim(backend_name(ib)) // '-by-bmad', [merge(1, 0, err), bunch_engine_com%n_why], .true.)
enddo
eng_use_avx2 = .true.
if (gpu) call bunch_engine_close ()

end subroutine test_csr_far

!------------------------------------------------------------------------------------------------------------------
!+
! Subroutine test_loop_share (lat_file)
!
! On a computer with one memory domain a free thread takes the next particles, and on one with more each thread has its own. The
! result must not depend on it. Written are the particles and the moments that differ in any bit, and 1 if the OpenMP
! schedule of the calling program is another one after the call.
!-

subroutine test_loop_share (lat_file)

character(*) lat_file
real(rp), allocatable :: mom(:,:,:)
integer ib, i, changed
!$ integer (omp_sched_kind) sched
!$ integer chunk

!

call setup (lat_file, 2000, 1e-9_rp, 1e-3_rp, 1e-3_rp, 1e-6_rp)
allocate (mom(45,n_ele,2))

do ib = 1, n_cpu
  eng_use_avx2 = (index(backend_name(ib), 'any') == 0)
  changed = 0
  do i = 1, 2
    eng_loop_share = i
    bunch = bunch0
    osc_saved_mesh_valid = .false.
    !$ call omp_set_schedule (omp_sched_dynamic, 7)
    call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid, mom = mom(:,:,i))
    !$ call omp_get_schedule (sched, chunk)
    !$ if (sched /= omp_sched_dynamic .or. chunk /= 7) changed = 1
    if (err) changed = 1
    if (i == 1) bunch_ref = bunch
  enddo
  call write_int ('loop_share-' // trim(backend_name(ib)), &
                              [n_particle_diff(bunch, bunch_ref), n_mom_diff(mom(:,:,1), mom(:,:,2)), changed], .true.)
enddo

eng_loop_share = 0
eng_use_avx2 = .true.

end subroutine test_loop_share

!------------------------------------------------------------------------------------------------------------------
!+
! Function range_dep_other (shape, mid, b, pbs, nb, r, cnt) result (ierr)
!
! range_dep of the device with other bins than the host will make, and a charge on them that is wrong.
!-

function range_dep_other (shape, mid, b, pbs, nb, r, cnt) bind(c) result (ierr)

use, intrinsic :: iso_c_binding, only: c_int, c_double, c_int64_t

integer(c_int), value :: shape, mid, pbs, nb
real(c_double) b(4), r(6)
integer(c_int64_t) cnt(*)
integer(c_int) ierr

ierr = works%range_dep(shape, mid, b, pbs, nb, r, cnt(1:nb))
r(5) = r(5) * (1 + 3e-7_c_double)
cnt(1:nb) = cnt(1:nb) + 1

end function range_dep_other

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Function sigma_late (ref, prev, mr2, out, central) result (ierr)
!
! Sigma_later of a device: bunch parameters that are there only after the next call or after sigma_late_finish.
! Until then out has numbers that would show in any result that they get into.
!-

function sigma_late (ref, prev, mr2, out, central) bind(c) result (ierr)

use, intrinsic :: iso_c_binding

abstract interface
  subroutine central_def (ref, mom) bind(c)
    import
    real(c_double) ref(8), mom(45)
  end subroutine
end interface

real(c_double) ref(8), r(8)
type (c_ptr), value :: prev, out
type (c_funptr), value :: central
real(c_double), value :: mr2
integer(c_int) ierr
real(c_double), pointer :: m(:)
procedure (central_def), pointer :: center

ierr = sigma_late_finish()
r = ref
if (c_associated(prev)) then
  call c_f_pointer (prev, m, [45])
  r(1:7) = [m(2:7), m(29)]
endif

ierr = works%sigma(r, mr2, mom_late)
call c_f_procpointer (central, center)
call center (r, mom_late)

call c_f_pointer (out, out_late, [45])
out_late = 1e10_rp
n_late = n_late + 1

end function sigma_late

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Function sigma_late_finish () result (ierr)
!
! Sigma_finish of a device, for sigma_late.
!-

function sigma_late_finish () bind(c) result (ierr)

use, intrinsic :: iso_c_binding, only: c_int

integer(c_int) ierr

if (associated(out_late)) out_late = mom_late
out_late => null()
ierr = 0

end function sigma_late_finish

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine setup (lat_file, n, charge, sig_z, sig_pz, emit, weight, z_off, t_off)
!
! Parse a lattice and make the bunch (bunch0) and the reference orbit (centroid) for it.
! The coordinates of the bunch are representable in single precision so that what the FP32 kernels are compared
! with starts from the same place.
!-

subroutine setup (lat_file, n, charge, sig_z, sig_pz, emit, weight, z_off, t_off)

type (beam_init_struct) beam_init
type (coord_struct), pointer :: p
character(*) lat_file
integer n, i
real(rp) charge, sig_z, sig_pz, emit
real(rp), optional :: weight, z_off, t_off
real(rp), parameter :: golden = 0.6180339887498949_rp

! A lattice file can set these, and the next lattice must not inherit them.

bmad_com = bmad_common_struct()
space_charge_com = space_charge_common_struct()

call bmad_parser (trim(lat_file) // '.bmad', lat)
branch => lat%branch(0)
n_ele = branch%n_ele_track

! The same bunch whatever was run before: this starts the quasi-random sequence again.

call ran_seed_put (1)

beam_init%n_particle = n * n_factor
beam_init%random_engine = 'quasi'
beam_init%a_norm_emit = emit
beam_init%b_norm_emit = emit
beam_init%bunch_charge = charge
beam_init%sig_z = sig_z
beam_init%sig_pz = sig_pz
call init_bunch_distribution (branch%ele(0), lat%param, beam_init, 0, bunch0, err)

do i = 1, size(bunch0%particle)
  p => bunch0%particle(i)
  p%vec = real(real(p%vec, sp), rp)
  call convert_pc_to ((1 + p%vec(6)) * p%p0c, p%species, beta = p%beta)
  p%t = branch%ele(0)%ref_time - p%vec(5) / (p%beta * c_light)
enddo

if (real_option(0.0_rp, z_off) /= 0) then
  bunch0%particle%vec(5) = bunch0%particle%vec(5) + z_off * bunch0%particle%beta
endif

if (real_option(0.0_rp, t_off) /= 0) then
  bunch0%particle%t = bunch0%particle%t - t_off / c_light
  bunch0%particle%vec(5) = bunch0%particle%vec(5) + t_off * bunch0%particle%beta
endif

! The charges are not correlated with the quasi-random coordinates.

if (real_option(0.0_rp, weight) /= 0) then
  do i = 1, size(bunch0%particle)
    bunch0%particle(i)%charge = 10**(-weight * modulo(i * golden, 1.0_rp))
  enddo
  bunch0%particle(1::10)%charge = 0
  bunch0%particle%charge = bunch0%particle%charge * (charge / sum(bunch0%particle%charge))
endif

call reallocate_coord (centroid, lat, 0)
call init_coord (centroid(0), lat%particle_start, branch%ele(0), downstream_end$)
call track_all (lat, centroid, 0)

end subroutine setup

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine compare (name, tol, check_t, state_tol, brief)
!
! Write the differences between bunch (from the engine) and bunch_ref (from Bmad). If brief is present and True,
! only the first and the third of these lines.
!
!   name-vec     -- rms difference of each phase space coordinate over the rms size of the bunch.
!   name-t       -- Largest differences of c * t (m), of beta and of p0c (relative).
!   name-state   -- Difference of the number of live particles, the number of particles that are alive in one
!                     and lost in the other, and the number of live particles that differ in ix_ele, in
!                     location, and in s (by more than 1e-9 m for the FP64 kernels, 1e-5 m for the FP32 ones).
!                     The tolerance is the fraction state_tol of the particles, 0 if that is not present.
!   name-lost    -- Of the particles lost in both, the number that differ in the state (lost_neg_x$, ...), in
!                     the element they were lost in (ix_ele), in location, and in s (by more than 1e-6 m and
!                     1e-4 m). These are 0 except where particles are lost inside an element with Runge-Kutta
!                     tracking: there the engine gives the state lost$ (lost_pz$ if it turns around) and the s at the start of the last step,
!                     where Bmad has the side of the wall and the place it was hit. The counts depend on the
!                     number of particles, so this line is written in the short run only. With state_tol it is
!                     not written: a lattice that needs that amplifies round-off, and where its particles are
!                     lost then depends on the compiler and the processor (rk_abs_ad through the hook: two
!                     particles 6 and 23 cm from Bmad's place on x86-64, none on arm64). Bmad loses the same two
!                     at the same other places when the start of the bunch is changed by 1e-15 of its value.
!-

subroutine compare (name, tol, check_t, state_tol, brief)

type (coord_struct), pointer :: p, q
character(*) name
real(rp) tol, d_vec(6), mean(6), var(6), d_t, d_beta, d_p0c, tol_s
real(rp), optional :: state_tol
integer i, n_both, n_state, n_ix_ele, n_location, n_s, n_lost(4)
logical check_t
logical, optional :: brief

!

n_both = 0
mean = 0
do i = 1, size(bunch_ref%particle)
  p => bunch%particle(i)
  q => bunch_ref%particle(i)
  if (p%state /= alive$ .or. q%state /= alive$) cycle
  n_both = n_both + 1
  mean = mean + q%vec
enddo
mean = mean / max(n_both, 1)

d_vec = 0
var = 0
d_t = 0
d_beta = 0
d_p0c = 0
n_state = 0
n_lost = 0
tol_s = max(1e-9_rp, 1e-3_rp * tol)
n_ix_ele = 0
n_location = 0
n_s = 0

do i = 1, size(bunch_ref%particle)
  p => bunch%particle(i)
  q => bunch_ref%particle(i)
  if ((p%state == alive$) .neqv. (q%state == alive$)) n_state = n_state + 1
  if (p%state /= alive$ .and. q%state /= alive$) then
    if (p%state /= q%state) n_lost(1) = n_lost(1) + 1
    if (p%ix_ele /= q%ix_ele) n_lost(2) = n_lost(2) + 1
    if (p%location /= q%location) n_lost(3) = n_lost(3) + 1
    if (abs(p%s - q%s) > max(1e-6_rp, 1e-2_rp * tol)) n_lost(4) = n_lost(4) + 1
  endif
  if (p%state /= alive$ .or. q%state /= alive$) cycle
  if (p%ix_ele /= q%ix_ele) n_ix_ele = n_ix_ele + 1
  if (p%location /= q%location) n_location = n_location + 1
  if (abs(p%s - q%s) > tol_s) n_s = n_s + 1
  d_vec = d_vec + (p%vec - q%vec)**2
  var = var + (q%vec - mean)**2
  d_t = max(d_t, c_light * abs(p%t - q%t))
  d_beta = max(d_beta, abs(p%beta - q%beta))
  d_p0c = max(d_p0c, abs(p%p0c - q%p0c) / q%p0c)
enddo

d_vec = sqrt(d_vec / max(var, tiny(1.0_rp)))
if (.not. check_t) d_t = 0

call write_real (name // '-vec', tol, d_vec)
if (.not. logic_option(.false., brief)) call write_real (name // '-t', 0.1_rp * tol, [d_t, d_beta, d_p0c])
call write_int (name // '-state', [count(bunch%particle%state == alive$) - count(bunch_ref%particle%state == alive$), &
                                                                    n_state, n_ix_ele, n_location, n_s], .true., &
                                                  int(real_option(0.0_rp, state_tol) * size(bunch%particle)))
if (.not. thorough .and. .not. logic_option(.false., brief) .and. .not. present(state_tol)) &
                                                               call write_int (name // '-lost', n_lost, .false.)

end subroutine compare

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine write_real (name, tol, val)
!
! Write a line of differences whose correct value is 0, and count it if a difference is over the tolerance.
!-

subroutine write_real (name, tol, val)

character(*) name
real(rp) tol, val(:)

if (make_correct) then
  write (iu, '(3a, es8.1, 6es11.2)') '"', name, '" ABS', tol, 0 * val
else
  write (iu, '(3a, es8.1, 6es11.2)') '"', name, '" ABS', tol, val
endif
if (all(abs(val) <= tol)) return
n_bad = n_bad + 1
print '(3a, es8.1, 6es11.2)', '  Out of tolerance: "', name, '" ABS', tol, val

end subroutine write_real

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine write_int (name, val, zero_is_correct, tol)
!
! Write a line of counts. If zero_is_correct, they are differences and the line is counted if one is over the
! tolerance, which is 0 if tol is not present.
!-

subroutine write_int (name, val, zero_is_correct, tol)

character(*) name
integer val(:), n_tol
integer, optional :: tol
logical zero_is_correct
character(*), parameter :: fmt = '(3a, i0, 6i7)'

n_tol = integer_option(0, tol)
if (make_correct .and. zero_is_correct) then
  write (iu, fmt) '"', name, '" ABS ', n_tol, 0 * val
else
  write (iu, fmt) '"', name, '" ABS ', n_tol, val
endif
if (.not. zero_is_correct .or. all(abs(val) <= n_tol)) return
n_bad = n_bad + 1
print fmt, '  Out of tolerance: "', name, '" ABS ', n_tol, val

end subroutine write_int

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine test_meshes (lat_file, n)
!
! 3D space charge on meshes of several shapes one after the other, with and without a mesh that follows the
! bunch from step to step, with particles that are dead from the start and one that is far outside the rest.
! The short run has the first mesh following the bunch and the second not. The last one is too long for the solver of the Metal
! backend, which leaves it to the host.
! Written are the largest difference of a particle against Bmad over the rms size of the bunch, and the number
! of particles that the engine tracks differently with 1, 3 and 8 threads, or that a GPU tracks differently from the CPU.
! The engine counts the charge in units of 2^-24 of a particle, and few particles on a fine mesh show that: with
! n_factor = 1 the 400 particles of s2e on 20 x 20 x 1000 cells are 1.05e-6 from Bmad, just outside the
! tolerance. With 20 times as many it is 1.3e-7.
!-

subroutine test_meshes (lat_file, n)

type (bunch_struct) bunch1, bunch_cpu(2)
character(*) lat_file
character(60) name
integer, parameter :: mesh(3,7) = reshape([9, 7, 11, 15, 33, 30, 32, 32, 64, 64, 16, 128, 2, 3, 2, 20, 20, 1000, &
                                                                                                    4, 3, 1100], [3, 7])
integer n, i, j, k, l, ib, jb, it, n_mesh, n_differ, n_backend
real(rp) sig(6), mean(6), d
logical alive(n*n_factor)

!

call setup (lat_file, n, 1e-9_rp, 1e-3_rp, 1e-3_rp, 1e-6_rp)
bmad_com%radiation_damping_on = .true.
bunch0%particle(1::17)%state = lost$
bunch0%particle(2)%vec(1) = 40 * bunch0%particle(2)%vec(1) + 1e-3_rp

n_mesh = 2
if (thorough) n_mesh = size(mesh, 2)
n_backend = 2
if (gpu) n_backend = 4

do k = 1, n_mesh
  do l = 1, 2
    if (l == 2 .and. k > 3) cycle
    if (.not. thorough .and. l /= k) cycle
    space_charge_com%space_charge_mesh_size = mesh(:,k)
    space_charge_com%mesh_growth_factor = merge(0.1_rp, 0.0_rp, l == 1)
    space_charge_com%mesh_shrink_factor = space_charge_com%mesh_growth_factor

    !$ call omp_set_num_threads (min(4, n_thread_max))
    bunch_ref = bunch0
    osc_saved_mesh_valid = .false.
    call track_bunch (lat, bunch_ref, branch%ele(0), branch%ele(n_ele), err, centroid)
    alive = (bunch_ref%particle%state == alive$)
    do j = 1, 6
      mean(j) = sum(bunch_ref%particle%vec(j), alive) / count(alive)
      sig(j) = sqrt(sum((bunch_ref%particle%vec(j) - mean(j))**2, alive) / count(alive))
    enddo

    do jb = 1, n_backend
      ib = main_backend(jb)
      if (skip(ib)) cycle
      eng_use_avx2 = .true.
      n_differ = 0
      do it = 1, 3
        if (ib > n_cpu .and. it > 1) cycle
        !$ call omp_set_num_threads (merge(1, merge(3, 8, it == 2), it == 1))
        bunch = bunch0
        osc_saved_mesh_valid = .false.
        call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid)
        if (it == 1) then
          bunch1 = bunch
        else
          do i = 1, size(bunch%particle)
            if (any(bunch%particle(i)%vec /= bunch1%particle(i)%vec)) n_differ = n_differ + 1
          enddo
        endif
      enddo
      if (ib <= n_cpu) then
        bunch_cpu(jb) = bunch
      elseif (same_solve(backend_id(ib))) then
        n_differ = n_particle_diff(bunch, bunch_cpu(jb-2))
      endif

      d = 0
      do i = 1, size(bunch%particle)
        if (.not. alive(i) .or. bunch%particle(i)%state /= alive$) cycle
        d = max(d, maxval(abs(bunch%particle(i)%vec - bunch_ref%particle(i)%vec) / sig))
      enddo

      write (name, '(3a, 3(i0, a), i0, 2a)') 'mesh-', lat_file, '-', mesh(1,k), 'x', mesh(2,k), 'x', mesh(3,k), &
                                                              '-g', 2 - l, '-', trim(backend_name(ib))
      call write_real (trim(name), merge(1e-6_rp, 1e-2_rp, index(backend_name(ib), '64') /= 0), [d])
      call write_int (trim(name) // '-state', [count(bunch%particle%state == alive$) - count(alive), n_differ], .true.)
    enddo
  enddo
enddo

!$ call omp_set_num_threads (n_thread_max)
call bunch_engine_close ()

end subroutine test_meshes

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine test_fluctuations (n1, n2)
!
! Radiation fluctuations together with collective effects. Bmad and the engine do not draw the same random
! numbers, so the statistics are compared. Each tracks one bunch with the fluctuations off and on. The
! difference, particle by particle, is what the random kicks did. Its covariance must agree with Bmad's within
! counting statistics, and it must be independent of the particle's neighbour in the bunch.
!
! Written, in standard errors (the tolerance is 5): the largest difference of the covariance from Bmad's,
! and the largest covariance with the neighbour. Bmad and the engine track n1 particles. Then the engine alone
! tracks n2 particles, where the statistics are finer.
!-

subroutine test_fluctuations (n1, n2)

real(rp), allocatable :: d(:,:)
real(rp) cov_ref(6,6), sig_ref(6), cov(6,6), sig(6), mean(6), z_cov, z_lag, r
integer n1, n2, n, run, ib, is, j, k, n_source
integer, parameter :: source(6) = [0, 1, -1, 3, 5, 6]     ! 0: Bmad. -1: the engine through the hook. Or a backend.
real(rp), parameter :: z_limit = 5
character(40) name

!

n_source = 4
if (gpu) n_source = 6

do run = 1, 2
  n = merge(n1, n2, run == 1)
  call setup ('fluct', n / n_factor, 1e-9_rp, 1e-4_rp, 1e-5_rp, 5e-7_rp)
  n = size(bunch0%particle)
  bmad_com%radiation_damping_on = .true.
  if (allocated(d)) deallocate (d)
  allocate (d(n,6))

  do is = 1, n_source
    ib = source(is)
    if (run == 2 .and. ib < 1) cycle
    if (skip(max(ib, 1))) cycle
    eng_use_avx2 = .true.
    call track_off_and_on (max(ib, 0), (ib == -1), d)

    do j = 1, 6
      mean(j) = sum(d(:,j)) / n
      d(:,j) = d(:,j) - mean(j)
    enddo
    do j = 1, 6
      do k = 1, 6
        cov(j,k) = sum(d(:,j) * d(:,k)) / n
      enddo
      sig(j) = sqrt(cov(j,j))
    enddo

    if (ib == 0) then
      cov_ref = cov
      sig_ref = sig
      cycle
    endif

    z_lag = 0
    z_cov = 0
    do j = 1, 6
      do k = 1, 6
        z_lag = max(z_lag, abs(sum(d(1:n-1,j) * d(2:n,k))) / (n * sig(j) * sig(k)) * sqrt(real(n, rp)))
        r = cov_ref(j,k) / (sig_ref(j) * sig_ref(k))
        z_cov = max(z_cov, abs(cov(j,k) - cov_ref(j,k)) / (sig_ref(j) * sig_ref(k)) / &
                                                         sqrt((1 + r**2) * (1.0_rp / n + 1.0_rp / n1)))
      enddo
    enddo

    if (ib == -1) then
      name = 'fluct-hook'
    else
      name = 'fluct-' // backend_name(ib)
    endif
    if (run == 2) name = trim(name) // '-many'
    call write_real (trim(name), z_limit, [z_cov, z_lag])
  enddo
enddo

call bunch_engine_close ()

end subroutine test_fluctuations

!------------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine track_off_and_on (ib, by_hook, d)
!
! Track bunch0 with the radiation fluctuations off and then on. d is the difference of the coordinates.
! ib = 0: Bmad. Otherwise: the backend of the engine, through the hook if by_hook.
!-

subroutine track_off_and_on (ib, by_hook, d)

real(rp) d(:,:)
integer ib, on, j
logical by_hook

!

do on = 0, 1
  bmad_com%radiation_fluctuations_on = (on == 1)
  bunch = bunch0
  call ran_seed_put (4711)
  if (ib == 0 .or. by_hook) then
    if (by_hook) call bunch_engine_hook_on (engine_cpu64$)
    osc_saved_mesh_valid = .false.
    call track_bunch (lat, bunch, branch%ele(0), branch%ele(n_ele), err, centroid)
    if (by_hook) call bunch_engine_hook_off ()
  else
    osc_saved_mesh_valid = .false.
    call bunch_engine_track (lat, bunch, 0, n_ele, backend_id(ib), err, reason, centroid)
  endif

  do j = 1, 6
    if (on == 0) then
      d(:,j) = bunch%particle%vec(j)
    else
      d(:,j) = bunch%particle%vec(j) - d(:,j)
    endif
  enddo
enddo

bmad_com%radiation_fluctuations_on = .false.

end subroutine track_off_and_on

end program
