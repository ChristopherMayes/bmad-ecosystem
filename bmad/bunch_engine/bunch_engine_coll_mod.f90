! Collective effects for the bunch engine. The bunch stays where the chosen path keeps it
! (host FP64, host FP32, device FP32, device FP64). Each collective step is: a reduction and a fixed-point
! deposit over the particles, a solve on the bins or on the mesh, and a kick pass over the particles.
! The solve is by default the engine's own: bunch_engine_csr_mod for the 1D CSR kick table (Bmad's
! csr_bin_kicks if that declines or with image charges) and bunch_engine_sc.inc for the 3D space-charge field
! (Bmad's space_charge_3d with fast_sc off); the z wake is Bmad's convolution. Nothing of Bmad is modified:
! the loop of track1_bunch_csr and the bin bookkeeping of csr_bin_particles are repeated here around those solves.
module bunch_engine_coll_mod
use bunch_engine_compile_mod
use bunch_engine_csr_mod
use bunch_engine_backend_mod
use beam_mod
use csr_and_space_charge_mod
use open_spacecharge_mod
implicit none

integer, parameter :: p_f64 = 1, p_f32 = 2, p_d32 = 3, p_d64 = 4
character(18), parameter :: path_name(4) = [character(18) :: 'Fortran FP64', 'Fortran FP32 twin', 'CUDA FP32', 'CUDA FP64']
integer, parameter :: t_track = 1, t_reduce = 2, t_deposit = 3, t_solve = 4, t_kick = 5, t_host = 6, t_green = 7
real(rp), parameter :: ticks = 16777216.0_rp

! bunch_engine_csr_mod.f90 for the 1D CSR kick table (without image charges); else Bmad's csr_bin_kicks
logical, save :: fast_csr = .true.
! bunch_engine_sc.inc for the 3D space-charge field on the host; else Bmad's space_charge_3d
logical, save :: fast_sc = .true.
integer, save :: n_wake_bin = 2048      ! bins across the bunch for pseudo-mode wakes

type eng_state_struct
  integer :: path = p_f64, n = 0, nbin = 0, seed = 0
  real(c_double), allocatable :: v(:,:), al(:)
  real(c_float), allocatable :: w(:,:), a(:), aux4(:)   ! aux4: the constants of the line in FP32
  real(rp) :: t(7) = 0                      ! seconds by phase
  logical :: timing = .false.               ! device paths: wait for the device before each reading of the clock
  integer :: n_coll = 0, n_host = 0         ! collective steps taken, elements left to the host
  ! CSR kick tables made by csr_fast_kicks, and those it left to Bmad's csr_bin_kicks, by reason (csr_fall_name)
  integer :: n_csr_fast = 0, n_csr_fall(5) = 0
  type (coord_struct), allocatable :: lost(:)           ! the particles Bmad lost in those elements, as it left them,
  integer, allocatable :: ix_lost(:)                    ! and which they are
  type (bunch_params_struct), allocatable :: host_pt(:) ! Comb points in those elements
  real(rp) :: charge1 = 0                   ! charge of a macroparticle of weight 1 (al)
  logical :: bmad_z_ave = .false.           ! take the wake grid origin the way Bmad does (needs the coordinates on the host)
  logical :: skip = .false.
  character(160) :: fail = ''               ! set when a step cannot be done: eng_run returns and the caller decides
  logical :: dev_solve = .false.            ! device paths: solve the 3D space-charge field on the device (cuFFT)
  real(rp) :: g_delta(3) = 0, g_gamma = 0   ! geometry of the Green functions now on the device
  integer :: g_nn(3) = 0, n_green = 0
  ! CPU paths: a kick that waits for the next pass over the bunch, and the range of z after the last pass
  ! (nk = -1: the 3D space-charge kick) and, for mr2e >= 0, the sums of z / beta and of pz.
  integer :: nk = 0, k_nn(3) = 0
  real(rp) :: k_zmin = 0, k_inv = 0, k_mr2 = 0, rng(5) = 0, mr2e = -1, rng_mr2 = -1, k_mn(3) = 0, k_inv3(3) = 0, k_dct = 0, &
          k_g2i = 0
  real(rp), allocatable :: f8(:,:)          ! kick field on the mesh, (1:3, node), and the Green functions behind it
  real(c_float), allocatable :: f4(:,:), g4(:,:,:,:)
  real(rp), allocatable :: g8(:,:,:,:)
  logical :: mesh_kept = .false.
  real(rp), allocatable :: k_tab(:)
  logical :: rng_ok = .false.
  type (csr_struct) :: csr
  ! Device paths: a deposit taken together with the range of z, before the host has made the bins. See st_ahead.
  logical :: ah_ok = .false.                          ! There is one, and the particles are still where they were
  integer :: ah_shape = 0, ah_pbs = 0, ah_nb = 0
  integer(c_int64_t), allocatable :: ah_cnt(:)
  real(rp) :: ah_r(6) = 0
  integer :: ah_csr(2) = 0                            ! n_bin and particle_bin_span that ah_b belongs to
  real(rp) :: ah_b(4) = 0
  integer :: n_ahead(2) = 0                           ! How many could be used, and how many had to be done again
  integer :: n_geo = -1                     ! csr%eleinfo is filled up to this element
end type

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_open (st, path, n, nbin, line, seed, ok, reason)
!
! Set up the tracking state for n particles on the backend path. For a device this loads the library and
! uploads the slices of the line. ok = F, with the reason, if the backend cannot be used.
!-

subroutine st_open (st, path, n, nbin, line, seed, ok, reason)

type (eng_state_struct) st
type (eng_line_struct) line
integer path, n, nbin, seed, ierr
logical ok
character(*) reason
character(c_char) r(200)
integer i

st%path = path
st%n = n
st%nbin = nbin
st%seed = seed
st%t = 0
st%n_coll = 0
st%n_host = 0
st%n_csr_fast = 0
st%n_csr_fall = 0
st%mesh_kept = .false.
st%fail = ''
st%g_nn = 0
st%n_green = 0
st%ah_ok = .false.
st%nk = 0
st%rng_ok = .false.
st%mr2e = -1
st%n_geo = -1
ok = .true.
reason = ''
r = c_null_char
call eng_backend_init ()
if (allocated(st%v)) deallocate (st%v, st%al, st%w, st%a)
allocate (st%v(n,6), st%al(n), st%w(n,6), st%a(n))
if (path == p_f32) st%aux4 = real(line%aux(1:line%naux), c_float)
select case (path)
case (p_d32)
  call eng_device_load (dev32, 32, ok, reason)
  if (.not. ok) return
  ierr = dev32%init (n, nbin, r, size(r))
  if (ierr == 0) ierr = dev32%set_line (line%ns, line%s, line%naux, line%aux, seed)
case (p_d64)
  call eng_device_load (dev64, 64, ok, reason)
  if (.not. ok) return
  ierr = dev64%init (n, nbin, r, size(r))
  if (ierr == 0) ierr = dev64%set_line (line%ns, line%s, line%naux, line%aux, seed)
case default
  ierr = 0
end select
if (ierr /= 0) then
  ok = .false.
  do i = 1, size(r)
    if (r(i) == c_null_char) exit
    reason(i:i) = r(i)
  enddo
  if (reason == '') reason = 'the device failed: no memory for the particles or the slices'
endif

end subroutine st_open

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_reline (st, line, seed, ok)
!
! A new slice list for a state that is open: on a device the buffers stay.
!-

subroutine st_reline (st, line, seed, ok)

type (eng_state_struct) st
type (eng_line_struct) line
integer seed, ierr
logical ok

! The space-charge mesh bounds stay, as Bmad keeps them (saved in deposit_particles) from one element to the next.
st%seed = seed
st%t = 0
st%n_coll = 0
st%n_host = 0
st%n_csr_fast = 0
st%n_csr_fall = 0
st%fail = ''
st%nk = 0
st%rng_ok = .false.
st%mr2e = -1
st%n_geo = -1
ierr = 0
if (st%path == p_f32) st%aux4 = real(line%aux(1:line%naux), c_float)
if (st%path == p_d32) ierr = dev32%set_line (line%ns, line%s, line%naux, line%aux, seed)
if (st%path == p_d64) ierr = dev64%set_line (line%ns, line%s, line%naux, line%aux, seed)
ok = ierr == 0

end subroutine st_reline

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_close (st)
!
! Close the device, if the state is on one.
!-

subroutine st_close (st)

type (eng_state_struct) st

if (st%path == p_d32) call dev32%close()
if (st%path == p_d64) call dev64%close()

end subroutine st_close

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_sync (st)
!
! Wait until the device has finished the work queued so far, so that times can be taken. Nothing on the CPU.
!-

subroutine st_sync (st)

type (eng_state_struct) st

if (st%path == p_d32) call dev32%sync()
if (st%path == p_d64) call dev64%sync()

end subroutine st_sync

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_put (st, v, al)
!
! Coordinates in (FP64 on the host) and out.
!-

subroutine st_put (st, v, al)

type (eng_state_struct) st
real(rp) v(:,:), al(:)
integer ierr, i, j

! Each thread writes its share of the particles, and so the memory for them is near it: see eng_loop_share.

st%nk = 0
st%rng_ok = .false.
st%ah_ok = .false.
select case (st%path)
case (p_f64)
  !$omp parallel private(j)
  do j = 1, 6
    !$omp do schedule(static)
    do i = 1, st%n
      st%v(i,j) = v(i,j)
    enddo
  enddo
  !$omp end parallel
  !$omp parallel do
  do i = 1, st%n
    st%al(i) = al(i)
  enddo
case (p_f32, p_d32)
  !$omp parallel private(j)
  do j = 1, 6
    !$omp do schedule(static)
    do i = 1, st%n
      st%w(i,j) = real(v(i,j), c_float)
    enddo
  enddo
  !$omp end parallel
  !$omp parallel do
  do i = 1, st%n
    st%a(i) = real(al(i), c_float)
  enddo
  ierr = 0
  if (st%path == p_d32) ierr = dev32%upload (st%w, st%a)
  call dev_check (st, ierr, 'upload')
case (p_d64)
  ierr = dev64%upload (v, al)
  call dev_check (st, ierr, 'upload')
end select

end subroutine st_put

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_get (st, v, al)
!
! Coordinates and survival flags out (FP64 on the host), after a kick that still waits is applied.
! They are good only if st%fail is blank afterwards.
!-

subroutine st_get (st, v, al)

type (eng_state_struct) st
real(rp) v(:,:), al(:)
integer ierr, i, j

call st_flush (st)
select case (st%path)
case (p_f64)
  !$omp parallel private(j)
  do j = 1, 6
    !$omp do schedule(static)
    do i = 1, st%n
      v(i,j) = st%v(i,j)
    enddo
  enddo
  !$omp end parallel
  !$omp parallel do
  do i = 1, st%n
    al(i) = st%al(i)
  enddo
case (p_f32, p_d32)
  ierr = 0
  if (st%path == p_d32) ierr = dev32%download (st%w, st%a)
  call dev_check (st, ierr, 'download')
  !$omp parallel private(j)
  do j = 1, 6
    !$omp do schedule(static)
    do i = 1, st%n
      v(i,j) = st%w(i,j)
    enddo
  enddo
  !$omp end parallel
  !$omp parallel do
  do i = 1, st%n
    al(i) = st%a(i)
  enddo
case (p_d64)
  ierr = dev64%download (v, al)
  call dev_check (st, ierr, 'download')
end select

end subroutine st_get

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine dev_check (st, ierr, func)
!
! Set st%fail if the function func of the device has returned an error. The first one stays: what comes after it may be
! only a consequence. Whatever the device has handed back is not to be used then.
!-

subroutine dev_check (st, ierr, func)

type (eng_state_struct) st
integer ierr
character(*) func

if (ierr == 0 .or. st%fail /= '') return
st%fail = 'the device failed: ' // func

end subroutine dev_check

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function on_cpu (st)
!
! True if the state is on one of the CPU kernels.
!-

logical function on_cpu (st)

type (eng_state_struct) st

on_cpu = (st%path == p_f64 .or. st%path == p_f32)

end function on_cpu

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_track (st, line, k0, k1, km, mr2, ref, mom)
!
! Slices k0..k1 (none if k1 < k0) with the beam moments after the slices km (k0 - 1: before the first).
! On the CPU this is one loop, which also applies the kick that waits and leaves the range of z.
!-

subroutine st_track (st, line, k0, k1, km, mr2, ref, mom)

type (eng_state_struct) st
type (eng_line_struct) line
integer k0, k1, km(:), ierr, i, k, kf
real(rp) mr2(:), ref(8), mom(:,:), t0

if (on_cpu(st)) then
  kf = min(k0, line%ns)
  call cpu_pass (st, k1 - k0 + 1, line%s(kf:), line%naux, line%aux, k0 - 1, km - k0 + 1, mr2, ref, mom)
else
  k = k0
  ierr = 0
  if (k1 >= k0) st%ah_ok = .false.
  do i = 1, size(km)
    if (km(i) >= k) call dev_track (k, km(i))
    k = km(i) + 1
    t0 = tick(st)
    if (st%path == p_d32) ierr = dev32%sigma (ref, mr2(i), mom(:,i))
    if (st%path == p_d64) ierr = dev64%sigma (ref, mr2(i), mom(:,i))
    call dev_check (st, ierr, 'sigma')
    if (st%fail /= '') return
    t0 = tick(st) - t0
    st%t(t_reduce) = st%t(t_reduce) + t0
    st%t(t_track) = st%t(t_track) - t0
  enddo
  if (k <= k1) call dev_track (k, k1)
endif
do i = 1, size(km)
  call central (ref, mom(:,i))
enddo

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine dev_track (ka, kb)
!
! Slices ka..kb on the device.
!-

subroutine dev_track (ka, kb)

integer ka, kb

if (st%path == p_d32) ierr = dev32%track (ka - 1, kb)
if (st%path == p_d64) ierr = dev64%track (ka - 1, kb)
call dev_check (st, ierr, 'track')

end subroutine dev_track

end subroutine st_track

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine cpu_pass (st, ns, s, naux, aux, koff, km, mr2, ref, mom)
!
! One pass of the CPU kernel over the slices s(1:ns): applies the kick that waits, tracks, and takes the beam
! moments after the slices km.
!-

subroutine cpu_pass (st, ns, s, naux, aux, koff, km, mr2, ref, mom)

type (eng_state_struct) st
type (tslice) s(*)
integer ns, naux, koff, km(:)
real(rp) aux(*), mr2(:), ref(8), mom(:,:)

if (.not. allocated(st%k_tab)) allocate (st%k_tab(1))
if (.not. allocated(st%f8)) allocate (st%f8(4,1))
if (.not. allocated(st%f4)) allocate (st%f4(4,1))
if (st%path == p_f64) then
  call eng64_track_sig (st%n, st%v, st%al, st%nk, st%k_zmin, st%k_inv, st%k_tab, st%k_mr2, st%k_mn, st%k_inv3, st%k_nn, &
          st%k_dct, st%k_g2i, st%f8, &
                       ns, s, naux, aux, st%seed, koff, size(km), km, mr2, ref, mom, st%mr2e, st%rng)
else
  call eng32_track_sig (st%n, st%w, st%a, st%nk, st%k_zmin, st%k_inv, st%k_tab, st%k_mr2, st%k_mn, st%k_inv3, st%k_nn, &
          st%k_dct, st%k_g2i, st%f4, &
                       ns, s, naux, st%aux4, st%seed, koff, size(km), km, mr2, ref, mom, st%mr2e, st%rng)
endif
st%nk = 0
st%rng_ok = .true.
st%rng_mr2 = st%mr2e

end subroutine cpu_pass

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_flush (st)
!
! Apply the kick that waits. Everything that reads the particles outside st_track calls this first.
!-

subroutine st_flush (st)

type (eng_state_struct) st
type (tslice) s(1)
real(rp) x(8), m(45,0), t0
integer km(0)

if (st%nk == 0) return
t0 = tick(st)
x = 0
call cpu_pass (st, 0, s, 0, x, 0, km, x(1:0), x, m)
st%t(t_kick) = st%t(t_kick) + tick(st) - t0

end subroutine st_flush

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function z_range (st) result (r)
!
! Live particles, smallest and largest z.
!-

function z_range (st) result (r)

type (eng_state_struct) st
type (tslice) s(1)
real(rp) r(3), out(25), x(8), m(45,0)
integer km(0)

if (on_cpu(st)) then
  x = 0
  if (st%nk /= 0 .or. .not. st%rng_ok) call cpu_pass (st, 0, s, 0, x, 0, km, x(1:0), x, m)
  r = st%rng(1:3)
elseif (st%ah_ok) then
  r = st%ah_r(1:3)
else
  call st_mom (st, 0, 0.0_rp, 0.0_rp, out)
  r = [out(1), out(6), out(12)]
endif

end function z_range

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine zb_mean (st, mr2, na, ave, pz)
!
! The mean of z / beta and that of pz, and the number of live particles.
!-

subroutine zb_mean (st, mr2, na, ave, pz)

type (eng_state_struct) st
type (tslice) s(1)
real(rp) mr2, na, ave, pz, out(25), x(8), m(45,0)
integer km(0)

if (on_cpu(st)) then
  x = 0
  st%mr2e = mr2
  if (st%nk /= 0 .or. .not. st%rng_ok .or. st%rng_mr2 /= mr2) call cpu_pass (st, 0, s, 0, x, 0, km, x(1:0), x, m)
  st%mr2e = -1
  na = st%rng(1)
  ave = st%rng(4) / na
  pz = st%rng(5) / na
else
  call st_mom (st, 1, mr2, 0.0_rp, out)
  na = 0
  ave = 0
  pz = 0
  if (st%fail /= '') return
  na = out(1)
  ave = out(18) / out(1)
  pz = out(19) / out(1)
endif

end subroutine zb_mean

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine mean_range (st, mr2, na, ave, pz, rg, ok)
!
! What zb_mean gives, and st_dep3 with mode 2 then, from a device that takes both in one go, so that the host waits once and
! not twice. ok = False: this is not such a device.
!-

subroutine mean_range (st, mr2, na, ave, pz, rg, ok)

type (eng_state_struct) st
real(rp) mr2, na, ave, pz, rg(6), out(9)
integer ierr
logical ok

ok = .false.
if (st%path == p_d32) ok = associated(dev32%mean_range)
if (st%path == p_d64) ok = associated(dev64%mean_range)
if (.not. ok) return

if (st%path == p_d32) then
  ierr = dev32%mean_range (mr2, out)
else
  ierr = dev64%mean_range (mr2, out)
endif
call dev_check (st, ierr, 'mean_range')
if (ierr /= 0) out = 0
na = out(1)
ave = out(2)
rg = out(3:8)
pz = out(9)

end subroutine mean_range

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_mom (st, mode, mr2, dct, out)
!
! Beam moments of the live particles on whichever backend holds them: see eng64_mom in bunch_engine_kern.inc.
! All 0, as if no particle were alive, if the device fails.
!-

subroutine st_mom (st, mode, mr2, dct, out)

type (eng_state_struct) st
integer mode, ierr
real(rp) mr2, dct, out(25), ref(6)

ref = 0
ierr = 0
call st_flush (st)
select case (st%path)
case (p_f64)
  call eng64_mom (st%n, st%v, st%al, ref, mode, mr2, dct, out)
case (p_f32)
  call eng32_mom (st%n, st%w, st%a, ref, mode, mr2, dct, out)
case (p_d32)
  ierr = dev32%moments (ref, mode, mr2, dct, out)
case (p_d64)
  ierr = dev64%moments (ref, mode, mr2, dct, out)
end select
call dev_check (st, ierr, 'moments')
if (ierr /= 0) out = 0

end subroutine st_mom

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_ahead (st, shape, mid, b, pbs, nb)
!
! For a z_range and an st_dep that come next: a device that can takes both in one go, so that the host waits once and not
! twice. The device makes the bins from the range by itself, zmin = lo + b(1) (hi - lo) + b(2) and
! inv = 1 / (b(3) (hi - lo)), or b(4) if b(3) = 0. With mid = 1 the z of one particular particle is in the place of lo: see
! engd_range_dep_def. st_dep then has the bins from the host and takes this deposit only
! if zmin and inv are the same to the last bit. If not it deposits as always. So the results do not depend on this.
!-

subroutine st_ahead (st, shape, mid, b, pbs, nb)

type (eng_state_struct) st
integer shape, mid, pbs, nb, ierr
real(rp) b(4)

st%ah_ok = .false.
if (st%path == p_d32) then
  if (.not. associated(dev32%range_dep)) return
elseif (st%path == p_d64) then
  if (.not. associated(dev64%range_dep)) return
else
  return
endif

if (allocated(st%ah_cnt)) then
  if (size(st%ah_cnt) < nb) deallocate (st%ah_cnt)
endif
if (.not. allocated(st%ah_cnt)) allocate (st%ah_cnt(nb))
if (st%path == p_d32) ierr = dev32%range_dep (shape, mid, b, pbs, nb, st%ah_r, st%ah_cnt)
if (st%path == p_d64) ierr = dev64%range_dep (shape, mid, b, pbs, nb, st%ah_r, st%ah_cnt)
call dev_check (st, ierr, 'range_dep')
if (ierr /= 0) return
st%ah_ok = .true.
st%ah_shape = shape
st%ah_pbs = pbs
st%ah_nb = nb

end subroutine st_ahead

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_dep (st, shape, zmin, inv, pbs, nb, cnt)
!
! Shape 1: linear weights; 2: Bmad's CSR triangle
!-

subroutine st_dep (st, shape, zmin, inv, pbs, nb, cnt)

type (eng_state_struct) st
integer shape, pbs, nb, ierr
real(rp) zmin, inv
integer(c_int64_t) cnt(nb)
logical same

ierr = 0
call st_flush (st)
if (st%ah_ok) then
  st%ah_ok = .false.
  same = (st%ah_shape == shape .and. st%ah_pbs == pbs .and. st%ah_nb == nb)
  if (st%path == p_d32) same = same .and. all(real(st%ah_r(4:5), c_float) == real([zmin, inv], c_float))
  if (st%path == p_d64) same = same .and. all(st%ah_r(4:5) == [zmin, inv])
  st%n_ahead = st%n_ahead + merge([1, 0], [0, 1], same)
  if (same) then
    cnt = st%ah_cnt(1:nb)
    return
  endif
endif
if (shape == 1) then
  select case (st%path)
  case (p_f64)
    call eng64_dep (st%n, st%v(:,5), st%al, zmin, inv, nb, cnt)
  case (p_f32)
    call eng32_dep (st%n, st%w(:,5), st%a, zmin, inv, nb, cnt)
  case (p_d32)
    ierr = dev32%deposit (zmin, inv, nb, cnt)
  case (p_d64)
    ierr = dev64%deposit (zmin, inv, nb, cnt)
  end select
else
  select case (st%path)
  case (p_f64)
    call eng64_dept (st%n, st%v(:,5), st%al, zmin, inv, pbs, nb, cnt)
  case (p_f32)
    call eng32_dept (st%n, st%w(:,5), st%a, zmin, inv, pbs, nb, cnt)
  case (p_d32)
    ierr = dev32%dept (zmin, inv, pbs, nb, cnt)
  case (p_d64)
    ierr = dev64%dept (zmin, inv, pbs, nb, cnt)
  end select
endif
call dev_check (st, ierr, 'deposit')
if (ierr /= 0) cnt = 0

end subroutine st_dep

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_kick (st, zmin, inv, nb, tab, mr2)
!
! On the CPU the kick waits for the next pass.
!-

subroutine st_kick (st, zmin, inv, nb, tab, mr2)

type (eng_state_struct) st
integer nb, ierr
real(rp) zmin, inv, tab(nb), mr2

call st_flush (st)
st%ah_ok = .false.
ierr = 0
select case (st%path)
case (p_d32)
  ierr = dev32%kick (zmin, inv, nb, tab, mr2)
case (p_d64)
  ierr = dev64%kick (zmin, inv, nb, tab, mr2)
case default
  st%nk = nb
  st%k_zmin = zmin
  st%k_inv = inv
  st%k_mr2 = mr2
  st%k_tab = tab
end select
call dev_check (st, ierr, 'kick')

end subroutine st_kick

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_dep3 (st, mode, mn, inv, nn, dct, mr2, cnt, rg)
!
! mode as in eng64_dep3: 1: deposit; 2: range rg of the positions; 3 (CPU only): both.
!-

subroutine st_dep3 (st, mode, mn, inv, nn, dct, mr2, cnt, rg)

type (eng_state_struct) st
integer mode, nn(3), ierr
real(rp) mn(3), inv(3), dct, mr2, rg(6), out(25)
integer(c_int64_t) cnt(product(nn))

call st_flush (st)
if (mode == 2 .and. .not. on_cpu(st)) then
  call st_mom (st, 2, mr2, dct, out)
  rg = [out(2), out(4), out(6), out(8), out(10), out(12)]
  return
endif
ierr = 0
select case (st%path)
case (p_f64)
  call eng64_dep3 (st%n, st%v, st%al, mn, inv, nn, dct, mr2, mode, osc_saved_mesh_min, osc_saved_mesh_max, cnt, rg)
case (p_f32)
  call eng32_dep3 (st%n, st%w, st%a, mn, inv, nn, dct, mr2, mode, osc_saved_mesh_min, osc_saved_mesh_max, cnt, rg)
case (p_d32)
  ierr = dev32%dep3 (mn, inv, nn, dct, mr2, cnt)
case (p_d64)
  ierr = dev64%dep3 (mn, inv, nn, dct, mr2, cnt)
end select
call dev_check (st, ierr, 'dep3')
if (ierr /= 0) cnt = 0

end subroutine st_dep3

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_kick3 (st, mn, inv, nn, dct, mr2, g2i)
!
! The kick by the field st%f8 or st%f4. On the CPU it waits for the next pass.
!-

subroutine st_kick3 (st, mn, inv, nn, dct, mr2, g2i)

type (eng_state_struct) st
integer nn(3), ierr, i, nc
real(rp) mn(3), inv(3), dct, mr2, g2i
real(rp), allocatable :: fld(:,:)

call st_flush (st)
st%ah_ok = .false.
ierr = 0
nc = product(nn)
select case (st%path)
case (p_d32)
  allocate (fld(nc,3))
  do i = 1, 3
    fld(:,i) = st%f4(i,:)
  enddo
  ierr = dev32%kick3 (mn, inv, nn, dct, mr2, fld, g2i)
case (p_d64)
  allocate (fld(nc,3))
  do i = 1, 3
    fld(:,i) = st%f8(i,:)
  enddo
  ierr = dev64%kick3 (mn, inv, nn, dct, mr2, fld, g2i)
case default
  st%nk = -1
  st%k_mn = mn
  st%k_inv3 = inv
  st%k_nn = nn
  st%k_dct = dct
  st%k_mr2 = mr2
  st%k_g2i = g2i
end select
call dev_check (st, ierr, 'kick3')

end subroutine st_kick3

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function tick (st) result (t)
!
! Wall time. With st%timing, after the device has finished the work queued so far. Without it a device works on while the
! host goes ahead, and its time is counted where the host next needs something from it.
!-

function tick (st) result (t)

type (eng_state_struct) st
real(rp) t

if (st%timing) call st_sync (st)
t = eng_wtime()

end function tick

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine eng_run (st, lat, line, centroid, bunch0, ka, kb, mom)
!
! Track the bunch through the whole line.
! Slices ka..kb, the whole line by default. With mom, the beam moments at the places line%place(1:size(mom,2))
! are left there: mom(1) charge of the live particles in units of charge1, (45) their number, (2:7)
! centroid, (8:28) central second moments (upper
! triangle, row by row), (29) mean and (30) rms of z beta_ref / beta, (31:37) minima and (38:44) maxima of the
! coordinates and of that.
!-

subroutine eng_run (st, lat, line, centroid, bunch0, ka, kb, mom)

type (eng_state_struct), target :: st
type (lat_struct), target :: lat
type (eng_line_struct) line
type (coord_struct) centroid(0:)
type (bunch_struct) bunch0
integer, optional :: ka, kb
real(rp), optional, target :: mom(:,:)
integer, parameter :: nm_max = 64          ! places with moments per pass
real(rp) t0, mr2(nm_max), ref(8), mk(45,nm_max)
integer i, k, j, k_end, ip, nm, ke, km(nm_max), at(nm_max), ierr
integer, allocatable :: same(:)           ! same(i): the place whose moments place i has
logical later

if (allocated(st%lost)) deallocate (st%lost, st%ix_lost)
allocate (st%lost(0), st%ix_lost(0))
if (allocated(st%host_pt)) deallocate (st%host_pt)
allocate (st%host_pt(0))
k = 1
if (present(ka)) k = ka
k_end = line%ns
if (present(kb)) k_end = kb
ip = 1
st%n_geo = -1
if (st%fail /= '') return                  ! already in st_put
! Can the device go on while the moments are summed up? They are then in mom only after sigma_finish.
later = .false.
if (present(mom)) then
  allocate (same(size(mom, 2)))
  if (st%path == p_d32) later = (associated(dev32%sigma_later) .and. .not. st%timing .and. is_contiguous(mom))
endif
line_loop: do
  j = k - 1
  do while (j < k_end)
    if (line%s(j+1)%kind == k_host .or. (line%s(j+1)%kind >= k_wake .and. line%s(j+1)%kind < k_rk)) exit
    j = j + 1
  enddo
  ! The places in k-1..j. An element without slices shares the moments of the element before it.
  nm = 0
  if (present(mom)) then
    do i = ip, size(mom, 2)
      ke = line%place(i)%k
      if (ke > j) exit
      ke = max(ke, k - 1)
      if (nm > 0) then
        if (ke == km(nm)) cycle
      endif
      if (nm == nm_max) then
        j = km(nm)
        exit
      endif
      nm = nm + 1
      km(nm) = ke
      mr2(nm) = (mass_of(lat%branch(0)%param%particle) / line%place(i)%p0c)**2
    enddo
  endif
  if (j >= k .or. nm > 0) then
    t0 = tick(st)
    ref = 0
    if (nm > 0) ref(5) = eng_z_off / sqrt(1 + mr2(1))
    if (nm > 0 .and. ip > 1 .and. .not. later) ref(1:7) = [mom(2:7,ip-1), mom(29,ip-1)]
    ref(8) = eng_z_off
    st%mr2e = -1                           ! a space-charge step without CSR is next: it needs the means of z / beta and pz
    if (j < line%ns .and. line%s(min(j+1, line%ns))%kind == k_csr) then
      associate (sl => line%s(j+1))
        associate (e => lat%branch(0)%ele(nint(sl%c(1))))
          if (e%space_charge_method == fft_3d$ .and. &
                  e%csr_method /= one_dim$) st%mr2e = (mass_of(lat%branch(0)%param%particle) / sl%c(2))**2
        end associate
      end associate
    endif
    if (later .and. nm > 0) then
      i = ip
      do ke = 1, nm                        ! at: the first place with these moments
        at(ke) = i
        do while (i <= size(mom, 2))
          if (max(line%place(i)%k, k - 1) /= km(ke)) exit
          same(i) = at(ke)
          i = i + 1
        enddo
      enddo
      ke = 0
      if (ip > 1) ke = same(ip-1)
      call st_track_later (st, line, k, j, km(1:nm), mr2(1:nm), ref, mom, at(1:nm), ke)
      ip = i
      nm = 0
    else
      call st_track (st, line, k, j, km(1:nm), mr2(1:nm), ref, mk(:,1:nm))
    endif
    if (st%fail /= '') exit line_loop
    st%t(t_track) = st%t(t_track) + tick(st) - t0
    do i = 1, nm
      do while (ip <= size(mom, 2))
        if (max(line%place(ip)%k, k - 1) /= km(i)) exit
        mom(:,ip) = mk(:,i)
        ip = ip + 1
      enddo
    enddo
    k = j + 1
    cycle line_loop
  endif
  if (k > k_end) exit line_loop
  select case (line%s(k)%kind)
  case (k_host)
    call host_step (st, lat, line%s(k), centroid, bunch0, k)
  case (k_wake)
    call wake_step (st, lat, line%s(k))
  case (k_csr)
    call csr_step (st, lat, line%s(k), centroid)
  end select
  if (st%fail /= '') exit line_loop
  k = k + 1
enddo line_loop
if (st%fail == '') call st_flush (st)
if (.not. later) return
ierr = dev32%sigma_finish()                ! also after a failure: until then the library writes to mom
call dev_check (st, ierr, 'sigma')
do i = 1, ip - 1
  if (same(i) /= i) mom(:,i) = mom(:,same(i))
enddo

end subroutine eng_run

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine st_track_later (st, line, k0, k1, km, mr2, ref, mom, at, ix_prev)
!
! St_track for a device that can go on while the moments are summed up. Those after the slices km(i) will be in mom(:,at(i)), and
! are taken about the centroid in mom(:,ix_prev) if ix_prev is not 0.
!-

subroutine st_track_later (st, line, k0, k1, km, mr2, ref, mom, at, ix_prev)

type (eng_state_struct) st
type (eng_line_struct) line
integer k0, k1, km(:), at(:), ix_prev, ierr, i, k
real(rp) mr2(:), ref(8)
real(rp), target, contiguous :: mom(:,:)
type (c_ptr) prev

prev = c_null_ptr
if (ix_prev > 0) prev = c_loc(mom(1,ix_prev))
k = k0
if (k1 >= k0) st%ah_ok = .false.
do i = 1, size(km)
  if (km(i) >= k) then
    ierr = dev32%track (k - 1, km(i))
    call dev_check (st, ierr, 'track')
  endif
  k = km(i) + 1
  ierr = dev32%sigma_later (ref, prev, mr2(i), c_loc(mom(1,at(i))), c_funloc(central_c))
  call dev_check (st, ierr, 'sigma')
  if (st%fail /= '') return
enddo
if (k <= k1) then
  ierr = dev32%track (k - 1, k1)
  call dev_check (st, ierr, 'track')
endif

end subroutine st_track_later

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine central_c (ref, mom)
!
! Central for a call from the device library.
!-

subroutine central_c (ref, mom) bind(c)

real(c_double) ref(8), mom(45)

call central (ref, mom)

end subroutine central_c

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine central (ref, mom)
!
! From sums about ref to the centroid and the central moments.
!-

subroutine central (ref, mom)

real(rp) ref(8), mom(45), n, d(7)
integer i, j, h

n = mom(1)
if (n == 0) return
d(1:6) = mom(2:7) / n
d(7) = mom(29) / n
h = 7
do i = 1, 6
  do j = i, 6
    h = h + 1
    mom(h) = mom(h) / n - d(i) * d(j)
  enddo
enddo
mom(30) = sqrt(max(0.0_rp, mom(30) / n - d(7)**2))
mom(29) = ref(7) + d(7)
mom(2:7) = ref(1:6) + d(1:6)

end subroutine central

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine host_step (st, lat, sl, centroid, bunch0, k)
!
! The refusal path: the bunch comes back to the host and Bmad tracks it through the element. With a comb
! (sl%c(2) > 0) the element is cut as tao_beam_track cuts it, and the points are appended to st%host_pt.
!-

subroutine host_step (st, lat, sl, centroid, bunch0, k)

type (eng_state_struct) st
type (lat_struct), target :: lat
type (tslice) sl
type (coord_struct) centroid(0:)
type (bunch_struct) bunch0, b
type (bunch_track_struct) track
type (ele_struct), pointer :: ele
type (ele_struct) slice
real(rp), allocatable :: v(:,:), al(:)
integer, allocatable :: ix(:)
real(rp) t0, q
integer ie, i, k
logical err
procedure(track1_bunch_hook_def), pointer :: hook

t0 = tick(st)
ie = sl%ib
ele => lat%branch(0)%ele(ie)
allocate (v(st%n,6), al(st%n))
call st_get (st, v, al)
if (st%fail /= '') return
b = bunch0
do i = 1, st%n
  q = b%particle(i)%charge
  if (al(i) > 0 .and. eng_t_bunch /= 0) v(i,5) = v(i,5) - eng_t_bunch * c_light * beta_of(v(i,6), ele%value(p0c_start$))
  call init_coord (b%particle(i), v(i,:), ele, upstream_end$, bunch0%particle(i)%species)
  b%particle(i)%charge = q
  if (al(i) <= 0) b%particle(i)%state = lost$
enddo
! a hook that calls this driver must not see this call
hook => track1_bunch_hook_ptr
nullify (track1_bunch_hook_ptr)
if (sl%c(2) > 0) then
  allocate (track%pt(0:100))
  track%ds_save = sl%c(2) - bmad_com%significant_length            ! see comb_point of eng_compile
  track%n_pt = 0
  track%pt(0)%s = sl%c(3)
endif
if (nint(sl%c(1)) > 1) then
  do i = 1, nint(sl%c(1))
    call element_slice_iterator (ele, lat%branch(0)%param, i, nint(sl%c(1)), slice)
    call track1_bunch (b, slice, err, centroid, bunch_track = track)
    if (err) exit
    call save_a_bunch_step (slice, b, track, slice%value(l$))           ! track1_bunch does this with a wake only
  enddo
  call deallocate_ele_pointers (slice)
else
  call track1_bunch (b, ele, err, centroid, bunch_track = track)
  if (.not. err) call save_a_bunch_step (ele, b, track, ele%value(l$))
endif
if (err) then
  st%fail = 'Bmad could not track element ' // trim(ele%name)
  track1_bunch_hook_ptr => hook
  return
endif
if (track%n_pt > 0) st%host_pt = [st%host_pt, track%pt(1:track%n_pt)]
track1_bunch_hook_ptr => hook
do i = 1, 6
  v(:,i) = b%particle%vec(i)
enddo
if (eng_t_bunch /= 0) then
  do i = 1, st%n
    if (b%particle(i)%state == alive$) v(i,5) = v(i,5) + eng_t_bunch * c_light * b%particle(i)%beta
  enddo
endif
ix = pack([(i, i = 1, st%n)], al > 0 .and. b%particle%state /= alive$)
if (size(ix) > 0) then
  st%lost = [st%lost, b%particle(ix)]
  st%ix_lost = [st%ix_lost, ix]
  al(ix) = -k
endif
call st_put (st, v, al)
st%n_host = st%n_host + 1
st%t(t_host) = st%t(t_host) + tick(st) - t0

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function beta_of (pz, p0c) result (beta)
!
! v/c of a particle with relative momentum deviation pz at the reference momentum p0c.
!-

function beta_of (pz, p0c) result (beta)

real(rp) pz, p0c, beta

call convert_pc_to ((1 + pz) * p0c, lat%branch(0)%param%particle, beta = beta)

end function beta_of

end subroutine host_step

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine wake_step (st, lat, sl)
!
! Bmad's sr_z_long_wake: the tabular longitudinal wake, a convolution on the wake's own grid.
!-

subroutine wake_step (st, lat, sl)

type (eng_state_struct) st
type (lat_struct), target :: lat
type (tslice) sl
type (ele_struct), pointer :: ele
type (wake_sr_struct), pointer :: sr
type (wake_sr_z_long_struct), pointer :: srz
integer(c_int64_t), allocatable :: cnt(:)
real(rp), allocatable :: tab(:), v(:,:), al(:)
real(rp) r(3), p0c, mr2, z_ave, f0, inv, zm, t0, b(4)
integer nn, n2, k, i1, i2, n_mode, n_mb, mid

if (.not. bmad_com%sr_wakes_on) return
ele => lat%branch(sl%ia)%ele(sl%ib)
sr => ele%wake%sr
srz => sr%z_long
p0c = sl%c(1)
mr2 = sl%c(2)
n_mode = size(sr%long)
if (sr%amp_scale == 0 .or. (srz%dz == 0 .and. n_mode == 0)) return

if (srz%dz /= 0) then       ! The grid of the tabular wake
  nn = size(srz%w_out)
  n2 = (nn - 1) / 2
  inv = sr%z_scale / srz%dz
  mid = 0
  b = [0.5_rp, -n2 / inv, 0.0_rp, inv]
  if (st%bmad_z_ave) then   ! Bmad's origin is the z of one particular particle
    mid = 1
    b(1) = 0
  endif
endif

t0 = tick(st)
if (n_mode > 0) then
  n_mb = n_wake_bin         ! as in mode_wake
  call st_ahead (st, 1, 0, [-2.0_rp / (n_mb - 5), 0.0_rp, 1.0_rp / (n_mb - 5), 0.0_rp], 0, n_mb)
else
  call st_ahead (st, 1, mid, b, 0, nn)
endif
r = z_range(st)
st%t(t_reduce) = st%t(t_reduce) + tick(st) - t0
if (r(1) == 0 .or. st%fail /= '') return
if (sr%z_max > 0 .and. r(3) - r(2) > sr%z_max) then
  st%fail = 'The bunch is longer than the sr wake can handle: ' // trim(ele%name)
  return
endif
f0 = sr%amp_scale
if (sr%scale_with_length) f0 = f0 * ele%value(l$)

if (n_mode > 0) call mode_wake (st, sr, f0, p0c, mr2, r(2), r(3))
if (srz%dz == 0 .or. st%fail /= '') return

z_ave = (r(2) + r(3)) / 2
if (mid == 1) then
  if (n_mode > 0) call st_ahead (st, 1, mid, b, 0, nn)
  if (st%fail /= '') return
  if (st%ah_ok) then
    z_ave = st%ah_r(6)
  else
    allocate (v(st%n,6), al(st%n))
    call st_get (st, v, al)
    if (st%fail /= '') return
    i1 = maxloc(v(:,5), 1, mask = al > 0)
    i2 = minloc(v(:,5), 1, mask = al > 0)
    z_ave = v((i1+i2)/2, 5)
  endif
endif

zm = z_ave - n2 / inv
allocate (cnt(nn), tab(nn))
t0 = tick(st)
call st_dep (st, 1, zm, inv, 0, nn, cnt)
st%t(t_deposit) = st%t(t_deposit) + tick(st) - t0
if (st%fail /= '') return

t0 = tick(st)
srz%w_out = cnt * (st%charge1 / ticks)
call fft_1d (srz%w_out, -1)
srz%w_out = srz%w_out * srz%fw * f0 / nn
call fft_1d (srz%w_out, 1)
do k = 1, nn
  tab(k) = -real(srz%w_out(mod(k + n2 - 1, nn) + 1), rp) / p0c
enddo
st%t(t_solve) = st%t(t_solve) + tick(st) - t0

t0 = tick(st)
call st_kick (st, zm, inv, nn, tab, mr2)
st%t(t_kick) = st%t(t_kick) + tick(st) - t0
st%n_coll = st%n_coll + 1

end subroutine wake_step

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine mode_wake (st, sr, f0, p0c, mr2, z_min, z_max)
!
! Longitudinal pseudo-mode wakes (without transverse dependence), on a table. Bmad sums the modes particle by
! particle from the head; here the charge is binned on n_wake_bin points across the bunch, the sum runs over the
! bins, and the kick is interpolated. z does not change in a wake, so the order of this and the z_long wake does
! not matter.
!
! A mode can decay within a bin, so the wake is not sampled at the points but averaged over the bins (the
! integrated Green function). With F(s) the integral of the wake from 0 to the distance s behind its source,
! the wake at a point is
!   from the charge k bins ahead:   (F((k+1/2)*dz) - F((k-1/2)*dz)) / dz
!   from the charge of its own bin:  F(dz/2) / dz
! The second is the half of the bin that is ahead. For dz -> 0 it is half the wake at zero distance, with which a
! particle acts on itself in Bmad. Since a mode is a decaying phasor, exp(-a*s), these are constants times its value
! at the points, and the sum over the bins is still done in one pass.
!-

subroutine mode_wake (st, sr, f0, p0c, mr2, z_min, z_max)

type (eng_state_struct) st
type (wake_sr_struct) sr
real(rp) f0, p0c, mr2, z_min, z_max, inv, zm, t0, dz
complex(rp) a, c, step, ph, own, ahead
integer(c_int64_t), allocatable :: cnt(:)
real(rp), allocatable :: tab(:), q(:)
integer nn, i, k

nn = n_wake_bin
dz = max(z_max - z_min, 1e-12_rp) / (nn - 5)                    ! two spare points at each end
zm = z_min - 2 * dz
inv = 1 / dz
allocate (cnt(nn), tab(nn), q(nn))
t0 = tick(st)
call st_dep (st, 1, zm, inv, 0, nn, cnt)
st%t(t_deposit) = st%t(t_deposit) + tick(st) - t0
if (st%fail /= '') return

t0 = tick(st)
q = cnt * (st%charge1 / ticks) * f0 / p0c
tab = 0
do i = 1, size(sr%long)
  associate (m => sr%long(i))
    ph = m%amp * exp(cmplx(0.0_rp, twopi * m%phi, rp))
    a = cmplx(m%damp, m%k, rp) * (sr%z_scale * dz)              ! Decay and phase advance over a bin
    step = exp(-a)
    if (abs(a) < 1e-2_rp) then                                  ! Series: The differences below lose digits
      own = 0.5_rp - a / 8 + a**2 / 48 - a**3 / 384 + a**4 / 3840
      ahead = step * (1 + a**2 / 24 + a**4 / 1920)
    else
      own = (1 - exp(-a/2)) / a
      ahead = exp(-a/2) * (1 - step) / a                        ! From the next bin. No exp(a/2), which can overflow
    endif
    own = ph * own
    ahead = ph * ahead
    c = 0                                                       ! Charge ahead, each bin with its decay since the next point
    do k = nn, 1, -1
      tab(k) = tab(k) - aimag(own * q(k) + ahead * c)
      c = c * step + q(k)
    enddo
  end associate
enddo
st%t(t_solve) = st%t(t_solve) + tick(st) - t0

t0 = tick(st)
call st_kick (st, zm, inv, nn, tab, mr2)
st%t(t_kick) = st%t(t_kick) + tick(st) - t0
st%n_coll = st%n_coll + 1

end subroutine mode_wake

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine csr_step (st, lat, sl, centroid)
!
! One step of Bmad's track1_bunch_csr: bin, kernel, kick. Marker ia = 0 is the start of the element,
! where the centroid geometry is set up.
!-

subroutine csr_step (st, lat, sl, centroid)

type (eng_state_struct), target :: st
type (lat_struct), target :: lat
type (tslice) sl
type (coord_struct) centroid(0:)
type (branch_struct), pointer :: branch
type (ele_struct), pointer :: ele
type (csr_struct), pointer :: csr
integer(c_int64_t), allocatable :: cnt(:)
real(rp), allocatable :: tab(:)
real(rp) r(3), p0c, mr2, mc2, s0_step, z_maxval, z_minval, dz, z_min, t0
integer ie, i_step, n_step, n_bin, pbs, ns, why_fall
logical err_flag, do_csr, ok

branch => lat%branch(0)
ie = nint(sl%c(1))
p0c = sl%c(2)
i_step = sl%ia
n_step = sl%ib
ele => branch%ele(ie)
csr => st%csr
mc2 = mass_of(branch%param%particle)
mr2 = (mc2 / p0c)**2
do_csr = (ele%csr_method == one_dim$)

if (i_step == 0) then
  t0 = tick(st)
  call csr_setup (st, branch, ele, centroid, n_step)
  st%t(t_solve) = st%t(t_solve) + tick(st) - t0
  if (st%fail /= '') return
endif
if (st%skip) return

s0_step = i_step * csr%ds_track_step

! ---- csr_bin_particles, with the particle loops replaced by a reduction and a deposit
if (do_csr) then
  n_bin = space_charge_com%n_bin
  pbs = space_charge_com%particle_bin_span
  t0 = tick(st)
  if (.not. on_cpu(st)) then
    if (any(st%ah_csr /= [n_bin, pbs])) then               ! the bins of a bunch from 0 to 1 say how Bmad makes them
      call csr_slice_grid_calc (0.0_rp, 1.0_rp, csr, err_flag)
      st%ah_b = [csr%slice(1)%z0_edge, 0.0_rp, csr%dz_slice, 0.0_rp]
      st%ah_csr = [n_bin, pbs]
    endif
    call st_ahead (st, 2, 0, st%ah_b, pbs, n_bin)
  endif
  r = z_range(st)
  st%t(t_reduce) = st%t(t_reduce) + tick(st) - t0
  if (st%fail /= '') return
  if (r(1) < n_bin) then
    st%fail = 'Fewer live particles than CSR bins.'
    return
  endif
  z_minval = r(2)
  z_maxval = r(3)
  dz = z_maxval - z_minval
  if (dz == 0) then
    st%fail = 'Longitudinal width of beam is zero.'
    return
  endif
  call csr_slice_grid_calc (z_minval, z_maxval, csr, err_flag)
  z_min = csr%slice(1)%z0_edge
  allocate (cnt(n_bin), tab(n_bin))
  t0 = tick(st)
  call st_dep (st, 2, z_min, 1 / csr%dz_slice, pbs, n_bin, cnt)
  st%t(t_deposit) = st%t(t_deposit) + tick(st) - t0
  if (st%fail /= '') return
  t0 = tick(st)
  csr%slice(1:n_bin)%n_particle = cnt / ticks
  csr%slice(1:n_bin)%charge = csr%slice(1:n_bin)%n_particle * st%charge1
  call csr_slice_density_calc (csr)
  csr%x0_bunch = 0
  csr%y0_bunch = 0
else
  t0 = tick(st)
endif

! ---- the energy at the kick point and its place on the centroid spline
call csr_kick_point_calc (ele, s0_step, csr)
csr%step_factor = 1
if (i_step == 0 .or. i_step == n_step) csr%step_factor = 0.5_rp

if (do_csr) then
  do ns = 0, space_charge_com%n_shield_images
    csr%kick_factor = (-1)**ns * csr%step_factor
    if (ns /= 0) csr%kick_factor = 2 * csr%kick_factor
    csr%y_source = ns * space_charge_com%beam_chamber_height
    if (ns == 1) call csr_plate_calc (csr)
    if (ns == 0 .and. fast_csr) then
      call csr_fast_kicks (csr, tab, ok, why_fall)
      if (ok) then
        csr%slice(1:n_bin)%kick_csr = tab
        st%n_csr_fast = st%n_csr_fast + 1
        cycle
      endif
      st%n_csr_fall(why_fall) = st%n_csr_fall(why_fall) + 1
    endif
    call csr_bin_kicks (ele, s0_step, csr, err_flag)
    if (err_flag) then
      st%fail = 'csr_bin_kicks failed'
      return
    endif
  enddo
  tab = csr%slice(1:n_bin)%kick_csr
  st%t(t_solve) = st%t(t_solve) + tick(st) - t0
  t0 = tick(st)
  call st_kick (st, csr%slice(1)%z_center, 1 / csr%dz_slice, n_bin, tab, mr2)
  st%t(t_kick) = st%t(t_kick) + tick(st) - t0
else
  st%t(t_solve) = st%t(t_solve) + tick(st) - t0
endif

if (ele%space_charge_method == fft_3d$) call sc3_step (st, csr, p0c, mr2)
if (st%fail /= '') return

! space_charge_com%diagnostic_output_file is ignored: the wake is never written to a file here.
st%n_coll = st%n_coll + 1

end subroutine csr_step

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine sc3_step (st, csr, p0c, mr2)
!
! Bmad's apply_fft_3d_kicks: deposit on the 3D mesh, free-space field, gather and kick. The field comes from
! bunch_engine_sc.inc (or Bmad's own solver) on the host, or stays on the device.
!-

subroutine sc3_step (st, csr, p0c, mr2)

type (eng_state_struct) st
type (csr_struct), target :: csr
type (mesh3d_struct), pointer :: m
integer(c_int64_t), allocatable :: cnt(:)
real(rp) p0c, mr2, na, dct_ave, pz_ave, rg(6), mn(3), mx(3), delta(3), t0, gf, sf, scale
real(rp), parameter :: fpei = 1 / (fourpi * eps_0_vac)
integer nn(3), nc, ierr, i, mb
logical resized, done, dev_green, raw_green, have_rg

m => csr%mesh3d
nn = m%nhi - m%nlo + 1
nc = product(nn)
allocate (cnt(nc))
t0 = tick(st)
call mean_range (st, mr2, na, dct_ave, pz_ave, rg, have_rg)
if (.not. have_rg) call zb_mean (st, mr2, na, dct_ave, pz_ave)
st%t(t_reduce) = st%t(t_reduce) + tick(st) - t0
if (st%fail /= '') return
m%gamma = sc_mesh_gamma ((1 + pz_ave) * p0c, csr%species)        ! As apply_fft_3d_kicks has it: the energy at this kick

! The mesh bounds, as deposit_particles sets them, and with the bounds that Bmad keeps from its last mesh
! (osc_saved_mesh_min, ... of open_spacecharge_mod): an element that is left to Bmad between two that are tracked
! here, or the other way round, then finds the mesh that it would find in Bmad alone.
! On the CPU, if the last step kept its mesh, the range is taken while depositing on that mesh: the deposit stands
! if the mesh is kept again.
t0 = tick(st)
done = .false.
gf = space_charge_com%mesh_growth_factor
sf = space_charge_com%mesh_shrink_factor
if (on_cpu(st) .and. osc_saved_mesh_valid .and. st%mesh_kept .and. .not. (gf == 0 .and. sf == 0)) then
  call st_dep3 (st, 3, osc_saved_mesh_min, 1 / spacing_of(osc_saved_mesh_min, osc_saved_mesh_max), nn, dct_ave, mr2, cnt, rg)
  done = .true.
  st%t(t_deposit) = st%t(t_deposit) + tick(st) - t0
elseif (.not. have_rg) then
  call st_dep3 (st, 2, osc_saved_mesh_min, osc_saved_mesh_max, nn, dct_ave, mr2, cnt, rg)
  st%t(t_reduce) = st%t(t_reduce) + tick(st) - t0
  if (st%fail /= '') return
endif
call mesh3d_bounds_calc (rg(1:3), rg(4:6), m, gf, sf, osc_saved_mesh_min, osc_saved_mesh_max, osc_saved_mesh_valid, resized)
if (.not. (gf == 0 .and. sf == 0)) then
  if (resized) done = .false.
  st%mesh_kept = .not. resized
endif
mn = m%min
mx = m%max
delta = spacing_of(mn, mx)
m%min = mn
m%max = mx
m%delta = delta
scale = csr%step_factor * csr%actual_track_step / p0c

! ---- device solve: the charge never leaves the device, and the host only supplies the Green functions when the mesh changes. It
! makes them while the device deposits, unless the device makes them too.
if (st%dev_solve .and. .not. on_cpu(st)) then
  t0 = tick(st)
  if (st%path == p_d32) then
    ierr = dev32%dep3d (mn, 1 / delta, nn, dct_ave, mr2)
  else
    ierr = dev64%dep3d (mn, 1 / delta, nn, dct_ave, mr2)
  endif
  if (ierr == 3) st%dev_solve = .false.       ! This mesh is too large for the device
endif
if (st%dev_solve .and. .not. on_cpu(st)) then
  call dev_check (st, ierr, 'dep3d')
  if (st%fail /= '') return
  st%t(t_deposit) = st%t(t_deposit) + tick(st) - t0
  if (any(nn /= st%g_nn) .or. any(delta /= st%g_delta) .or. m%gamma /= st%g_gamma) then
    t0 = tick(st)
    if (st%path == p_d32) then
      dev_green = associated(dev32%sc3_green_dev)
      raw_green = associated(dev32%sc3_green_r)
    else
      dev_green = associated(dev64%sc3_green_dev)
      raw_green = associated(dev64%sc3_green_r)
    endif
    if (dev_green) then
      if (st%path == p_d32) then
        ierr = dev32%sc3_green_dev (nn, delta, m%gamma)
      else
        ierr = dev64%sc3_green_dev (nn, delta, m%gamma)
      endif
      st%g_nn = nn
      st%g_delta = delta
      st%g_gamma = m%gamma
      st%n_green = st%n_green + 1
      call dev_check (st, ierr, 'sc3_green_dev')
    elseif (raw_green) then
      call green (nn(1) + 1, .true.)
      if (st%path == p_d32) then
        ierr = dev32%sc3_green_r (nn, st%g4)
      else
        ierr = dev64%sc3_green_r (nn, st%g8)
      endif
      call dev_check (st, ierr, 'sc3_green_r')
    else
      call green (nn(1) + 1, .false.)
      if (st%path == p_d32) then
        ierr = dev32%sc3_green (nn, st%g4)
      else
        ierr = dev64%sc3_green (nn, st%g8)
      endif
      call dev_check (st, ierr, 'sc3_green')
    endif
    if (st%fail /= '') return
    st%t(t_green) = st%t(t_green) + tick(st) - t0
  endif
  scale = fpei / (8.0_rp * nc) * scale * st%charge1        ! as below
  t0 = tick(st)
  if (st%path == p_d32) then
    ierr = dev32%sc3_solve (nn, 1 / ticks, scale)
  else
    ierr = dev64%sc3_solve (nn, 1 / ticks, scale)
  endif
  call dev_check (st, ierr, 'sc3_solve')
  if (st%fail /= '') return
  st%t(t_solve) = st%t(t_solve) + tick(st) - t0
  t0 = tick(st)
  if (st%path == p_d32) then
    ierr = dev32%kick3d (mn, 1 / delta, nn, dct_ave, mr2, 1 / m%gamma**2)
  else
    ierr = dev64%kick3d (mn, 1 / delta, nn, dct_ave, mr2, 1 / m%gamma**2)
  endif
  call dev_check (st, ierr, 'kick3d')
  st%t(t_kick) = st%t(t_kick) + tick(st) - t0
  return
endif

t0 = tick(st)
if (.not. done) call st_dep3 (st, 1, mn, 1 / delta, nn, dct_ave, mr2, cnt, rg)
st%t(t_deposit) = st%t(t_deposit) + tick(st) - t0
if (st%fail /= '') return

! ---- the field, in the precision of the path
t0 = tick(st)
if (st%path == p_f64 .or. st%path == p_d64) then
  if (allocated(st%f8)) then
    if (size(st%f8, 2) /= nc) deallocate (st%f8)
  endif
  if (.not. allocated(st%f8)) then
    allocate (st%f8(4,nc))
    !$omp parallel do schedule(static)               ! not "source": one thread would write it all
    do i = 1, nc
      st%f8(:,i) = 0
    enddo
  endif
else
  if (allocated(st%f4)) then
    if (size(st%f4, 2) /= nc) deallocate (st%f4)
  endif
  if (.not. allocated(st%f4)) then
    allocate (st%f4(4,nc))
    !$omp parallel do schedule(static)               ! not "source": one thread would write it all
    do i = 1, nc
      st%f4(:,i) = 0
    enddo
  endif
endif
if (fast_sc) then
  mb = 8 * ((nn(1) + 8) / 8)
  if (any(nn /= st%g_nn) .or. any(delta /= st%g_delta) .or. m%gamma /= st%g_gamma) then
    call green (mb, .false.)
    st%t(t_green) = st%t(t_green) + tick(st) - t0
    t0 = tick(st)
  endif
  scale = fpei / (8.0_rp * nc) * scale * st%charge1
  if (st%path == p_f64 .or. st%path == p_d64) then
    call eng64_sc3_solve (nn(1), nn(2), nn(3), mb, cnt, 1 / ticks, st%g8, scale, st%f8)
  else
    call eng32_sc3_solve (nn(1), nn(2), nn(3), mb, cnt, 1 / ticks, st%g4, scale, st%f4)
  endif
else
  if (allocated(m%rho)) then
    if (any(shape(m%rho) /= nn)) deallocate (m%rho, m%phi, m%efield, m%bfield)
  endif
  if (.not. allocated(m%rho)) then
    allocate (m%rho(m%nlo(1):m%nhi(1), m%nlo(2):m%nhi(2), m%nlo(3):m%nhi(3)), m%phi(m%nlo(1):m%nhi(1), m%nlo(2):m%nhi(2), &
            m%nlo(3):m%nhi(3)))
    allocate (m%efield(m%nlo(1):m%nhi(1), m%nlo(2):m%nhi(2), m%nlo(3):m%nhi(3), 3), m%bfield(m%nlo(1):m%nhi(1), &
            m%nlo(2):m%nhi(2), m%nlo(3):m%nhi(3), 3))
  endif
  m%rho = reshape(cnt * (st%charge1 / ticks), nn)
  m%charge = na * st%charge1
  call space_charge_3d (m)
  do i = 1, 3
    if (st%path == p_f64 .or. st%path == p_d64) then
      st%f8(i,:) = reshape(m%efield(:,:,:,i), [nc]) * scale
    else
      st%f4(i,:) = real(reshape(m%efield(:,:,:,i), [nc]) * scale, c_float)
    endif
  enddo
endif
st%t(t_solve) = st%t(t_solve) + tick(st) - t0

t0 = tick(st)
call st_kick3 (st, mn, 1 / delta, nn, dct_ave, mr2, 1 / m%gamma**2)
st%t(t_kick) = st%t(t_kick) + tick(st) - t0

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function spacing_of (a, b) result (d)
!
! Mesh spacing between the corners a and b. A direction of zero extent gets a small spacing.
!-

function spacing_of (a, b) result (d)

real(rp) a(3), b(3), d(3)

d = (b - a) / (m%nhi - m%nlo)
where (d == 0) d = 1d-10

end function spacing_of

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine green (mb, raw)
!
! The Green functions for this mesh, st%g8 or st%g4: their transforms, as bunch_engine_sc.inc and the device use them, or, if raw,
! the functions of the separation for a device that transforms them.
!-

subroutine green (mb, raw)

integer mb
logical raw
real(rp), allocatable :: g8(:,:,:,:)
real(c_float), allocatable :: g4(:,:,:,:)

if (st%path == p_f64 .or. st%path == p_d64) then
  allocate (g8(0:nn(1), 0:nn(2), 0:nn(3), 3))
  if (raw) then
    call eng64_sc3_green (nn(1), nn(2), nn(3), mb, delta, m%gamma, g8)
    call move_alloc (g8, st%g8)
  else
    if (allocated(st%g8)) deallocate (st%g8)
    allocate (st%g8(mb, 0:nn(3), 0:nn(2), 3))
    call eng64_sc3_green (nn(1), nn(2), nn(3), mb, delta, m%gamma, g8, st%g8)
  endif
else
  allocate (g4(0:nn(1), 0:nn(2), 0:nn(3), 3))
  if (raw) then
    call eng32_sc3_green (nn(1), nn(2), nn(3), mb, delta, m%gamma, g4)
    call move_alloc (g4, st%g4)
  else
    if (allocated(st%g4)) deallocate (st%g4)
    allocate (st%g4(mb, 0:nn(3), 0:nn(2), 3))
    call eng32_sc3_green (nn(1), nn(2), nn(3), mb, delta, m%gamma, g4, st%g4)
  endif
endif
st%g_nn = nn
st%g_delta = delta
st%g_gamma = m%gamma
st%n_green = st%n_green + 1

end subroutine green

end subroutine sc3_step

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine csr_setup (st, branch, ele, centroid, n_step)
!
! The element setup of track1_bunch_csr. The centroid geometry comes from Bmad (csr_ele_geometry_calc) and is
! only worked out for the elements that an earlier element of this call did not reach.
!-

subroutine csr_setup (st, branch, ele, centroid, n_step)

type (eng_state_struct), target :: st
type (branch_struct), target :: branch
type (ele_struct), target :: ele
type (coord_struct), target :: centroid(0:)
type (csr_struct), pointer :: csr
integer n_step, n
logical err_flag
character(*), parameter :: r_name = 'csr_setup'

csr => st%csr
st%skip = .false.
csr%kick_ele => ele
if (ele%space_charge_method == fft_3d$) csr%mesh3d%nhi = space_charge_com%space_charge_mesh_size
if (centroid(ele%ix_ele)%state /= alive$) then
  st%fail = 'Centroid lost at ' // trim(ele%name)
  return
endif
csr%ds_track_step = ele%value(l$) / n_step
! The bins of an earlier call stay if their number is right. Not if there were more: csr_plate_calc takes the last one.
if (allocated(csr%slice)) then
  if (size(csr%slice) /= space_charge_com%n_bin) deallocate (csr%slice, csr%kick1)
endif

n = min(ele%ix_ele+10, branch%n_ele_track)
! Nothing here depends on the kicked element, so what an earlier element of this call worked out stays. With image
! charges Bmad's routine takes the size of eleinfo as the end of the known orbit, so there it is made to fit.
if (space_charge_com%n_shield_images > 0 .or. .not. fast_csr) st%n_geo = -1
if (st%n_geo < 0) then
  if (allocated(csr%eleinfo)) deallocate (csr%eleinfo)
  if (space_charge_com%n_shield_images > 0 .or. .not. fast_csr) then
    allocate (csr%eleinfo(0:n))
  else
    allocate (csr%eleinfo(0:branch%n_ele_track))
  endif
endif
call csr_ele_geometry_calc (ele, centroid, csr, st%n_geo + 1, n, err_flag)
if (err_flag) then
  st%n_geo = -1
  st%fail = 'Very confused CSR calculation at ' // trim(ele%name)
  return
endif
st%n_geo = max(st%n_geo, n)
if (csr%eleinfo(ele%ix_ele)%L_chord < 0) then      ! As in track1_bunch_csr
  call out_io (s_warn$, r_name, 'BEAM CENTROID TAKES A BACKSTEP THROUGH ELEMENT: ' // ele_full_name(ele), &
                                'NO CSR OR SPACE CHARGE KICKS WILL BE APPLIED IN THIS ELEMENT.')
  st%skip = .true.
  return
endif
csr%species = branch%param%particle
csr%plate_warn = .false.
call csr_kick_ele_setup (ele, csr)
if (csr%eleinfo(ele%ix_ele)%large_angle) then
  call csr_large_angle_warn (csr%eleinfo(ele%ix_ele))
  csr%eleinfo(ele%ix_ele)%large_angle = .false.
endif
if (fast_csr) call csr_fast_prep (csr)

end subroutine csr_setup

end module
