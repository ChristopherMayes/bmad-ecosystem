!+
! The callable interface of the bunch engine.
!
!   call bunch_engine_track (lat, bunch, ix1, ix2, backend, err, reason)
!
! tracks a Bmad bunch from the end of element ix1 to the end of element ix2 of branch 0, as Bmad's
! track_bunch does, and leaves ordinary coord_struct particles in the bunch. The elements are compiled at
! the call, so the lattice may change between calls. Elements the kernels do not cover are tracked by
! Bmad's own track1_bunch inside the same call. The table of bunch_engine_cover_mod has a line for each type of
! element and each feature that the kernels do cover; a line that is set to False is left to Bmad as well.
!
!   call bunch_engine_hook_on (backend)
!
! makes Bmad's track1_bunch (and so track_bunch, track_beam, Tao) use the kernels element by element
! through track1_bunch_hook_ptr. Nothing in Bmad is changed. An element the kernels do not cover is left
! to Bmad untouched.
!
! Limits: branch 0, forward tracking, no spin. The macroparticle charges may differ (none negative). A lost particle gets
! the element it was lost in and, at an aperture or where Bmad's orbit_too_large finds it, the side it left on. One that turns
! around in Runge-Kutta tracking gets lost_pz$; elsewhere the state is the general lost$.
!-
module bunch_engine_mod
use bunch_engine_coll_mod
!$ use omp_lib
implicit none
private
public :: bunch_engine_track, bunch_engine_params, bunch_engine_hook_on, bunch_engine_hook_off, bunch_engine_close, &
        bunch_engine_com, eng_wtime
! The table of what the engine tracks: see bunch_engine_cover_mod
public :: bunch_engine_cover, bunch_engine_cover_struct, bunch_engine_cover_set, bunch_engine_cover_name

integer, parameter, public :: engine_cpu64$ = p_f64, engine_cpu32$ = p_f32, engine_gpu32$ = p_d32, engine_gpu64$ = p_d64

type bunch_engine_param_struct
  logical :: bmad_wake_origin = .true.     ! take the wake grid origin as Bmad does
                                           !   (on a device without range_dep this costs a download per wake)
  logical :: device_sc_solve = .true.      ! on a device, solve 3D space charge there (cuda: with other last bits than the CPU)
  character(40) :: device = ''             ! device library: libbmad_engine_<device>. Blank: cuda (macOS: metal), or the file
                                           !   named by BMAD_BUNCH_ENGINE_LIB. "cdev": the device kernels on the CPU, in C
  logical :: device_timing = .false.       ! on a device, wait for the end of each stage, so that t_stage is right. This costs
                                           !   time: with many collective steps and few particles more than the tracking
  integer :: n_host = 0                    ! elements the last call left to Bmad
  integer :: n_engine = 0, n_declined = 0    ! hook: elements tracked by the kernels, and elements left to Bmad
  character(200) :: why_declined = ''      ! hook: why the last element was left to Bmad
  integer :: n_why = 0                     ! hook: the distinct reasons, how often each, and the first element it hit
  character(200) :: why(40) = ''
  character(40) :: why_ele(40) = ''
  integer :: why_count(40) = 0
  real(rp) :: why_time(40) = 0             ! seconds until the next hook call: about the time Bmad (and Tao) then needed
  real(rp) :: t_stage(8) = 0               ! seconds per stage (eng_state_struct%t) and, last, compiling the elements
                                           !   On a device without device_timing: the time the host spent there
  integer :: n_coll = 0                    ! collective steps
  integer :: n_ahead(2) = 0                ! device: charge on bins in z that came together with the range of z, and how many
                                           !   of these had to be taken again because the bins of the host were others
  ! CSR kick tables made by the fast source search, and those it left to Bmad's csr_bin_kicks, by reason:
  ! see csr_fall_name in bunch_engine_csr_mod
  integer :: n_csr_fast = 0, n_csr_fall(5) = 0
  real(rp) :: t_hook = 0                   ! seconds inside the hook for elements it tracked
  real(rp) :: charge_ref = 0               ! last call: the charge of a particle of weight 1 (the unit of mom(1))
  ! last call, average: t - (t_ref - z_k / (beta c)) and (z - z_k) / (beta c), z_k the kernels' z
  real(rp) :: dt_t = 0, dt_z = 0
end type
type (bunch_engine_param_struct), save :: bunch_engine_com

type (eng_state_struct), save :: st
! kept between calls: fresh pages each call cost more than a small element
real(rp), allocatable, save :: v(:,:), al(:), dt0(:)
type (eng_line_struct), save :: line
logical, save :: is_open = .false.
integer, save :: hook_backend = p_f64
procedure(track1_bunch_hook_def), pointer, save :: hook_before => null()

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_track (lat, bunch, ix1, ix2, backend, err, reason, centroid, no_host, mom, bunch_track)
!
! Track a bunch from the end of element ix1 to the end of element ix2 of branch 0, as Bmad's track_bunch does.
!
! Input:
!   lat      -- lat_struct: Lattice.
!   bunch    -- bunch_struct: Bunch at the end of element ix1.
!   ix1, ix2 -- integer: Element range, 0 <= ix1 < ix2 <= n_ele_track.
!   backend  -- integer: engine_cpu64$, engine_cpu32$, engine_gpu32$ or engine_gpu64$.
!   centroid(0:) -- coord_struct, optional: Reference orbit. Needed for CSR, as in track_bunch.
!   no_host  -- logical, optional: If True, fail if an element would have to be tracked by Bmad. Default False.
!   bunch_track -- bunch_track_struct, optional: Existing track. The points of this call are appended to it. With %n_pt = -1
!                 it is overwritten, and the first point is the bunch at the end of element ix1. As in track_bunch, but the
!                 elements are cut for the points as Tao does it with comb_ds_save. No points if %ds_save is not positive.
!
! Output:
!   bunch    -- bunch_struct: Bunch at the end of element ix2.
!   err      -- logical: True if the bunch was not tracked. The bunch is unchanged then.
!   reason   -- character(*): Why, if err is True.
!   mom(:,:) -- real(rp), optional: Beam moments at the end of the elements ix1+1..ix2. See bunch_engine_params.
!   bunch_track -- bunch_track_struct, optional: The track with the new points. Unchanged if err is True.
!-

subroutine bunch_engine_track (lat, bunch, ix1, ix2, backend, err, reason, centroid, no_host, mom, bunch_track)

type (lat_struct), target :: lat
type (bunch_struct), target :: bunch
type (coord_struct), optional :: centroid(0:)
type (coord_struct), allocatable :: cen(:)
type (branch_struct), pointer :: branch
type (ele_struct), pointer :: ele
type (coord_struct), pointer :: p
type (bunch_track_struct), optional :: bunch_track
type (bunch_params_struct) pt0
integer ix1, ix2, backend
logical err
character(*) reason
logical, optional :: no_host
real(rp), optional :: mom(:,:)          ! beam moments at the end of elements ix1+1..ix2: see bunch_engine_params
real(rp) q1, p0c1, t_ref1, xa, ya, t_c, sum_t, sum_d, q_min, q_max, q_sum, s1, s2, p1, p2
real(rp), allocatable :: term(:,:), mom_pl(:,:)
real(rp) ds_comb, s_comb, ran
integer n, i, ie, k, ka, kb, nbin, ix_first, bad, n_live, seed
!$ integer (omp_sched_kind) sched
!$ integer chunk
real(rp) mesh_min(3), mesh_max(3)
logical ok, need_cen, clock, mesh_valid, new_track
real(rp), parameter :: max_weight = 64          ! the deposits count in 2^-24 of weight 1 and take up to 2^30 per particle

err = .true.
reason = ''
branch => lat%branch(0)
n = size(bunch%particle)
if (ix1 < 0 .or. ix2 > branch%n_ele_track .or. ix2 <= ix1) then
  reason = 'bad element range'
  return
endif
if (bmad_com%spin_tracking_on) then
  reason = 'spin tracking is on'
  return
endif
if (bunch%drift_between_t_and_s) then
  reason = 'bunch is between time and s tracking'
  return
endif

! What the kernels assume of the bunch, and its coordinates as arrays. (The loops over coord_struct are
! threaded: at a million particles they would otherwise cost more than the tracking.)
ix_first = 0
do i = 1, n
  if (bunch%particle(i)%state == alive$) then
    ix_first = i
    exit
  endif
enddo
! nothing alive
if (ix_first == 0) then
  err = .false.
  bunch%ix_ele = ix2
  return
endif
q1 = bunch%particle(ix_first)%charge
p0c1 = branch%ele(ix1)%value(p0c$)
t_ref1 = branch%ele(ix1)%ref_time
if (allocated(v)) then
  if (size(al) /= n) deallocate (v, al, dt0)
endif
if (.not. allocated(v)) allocate (v(n,6), al(n), dt0(n))
! In absolute time the cavities follow the particle's clock, so the kernels get the z that belongs to the clock, not the one the
! particle came with (a beam file without a time offset leaves the two far apart). And if the bunch as a whole
! is off the reference time, that offset goes into the RF phases (eng_t_bunch): the kernels' z stays small
! enough for FP32 and for their series.
! The sums of real numbers over the particles are not left to an OpenMP reduction: see ordered_sum.
clock = bmad_com%absolute_time_tracking
bad = 0
n_live = 0
q_min = huge(1.0_rp)
q_max = -huge(1.0_rp)
allocate (term(n,2))
!$omp parallel do private(p) reduction(max:bad, q_max) reduction(min:q_min) reduction(+:n_live)
do i = 1, n
  p => bunch%particle(i)
  v(i,:) = p%vec
  al(i) = 0
  dt0(i) = 0
  term(i,:) = 0
  if (p%state /= alive$) cycle
  if (p%ix_branch /= 0) bad = max(bad, 1)
  if (p%direction /= 1 .or. p%time_dir /= 1) bad = max(bad, 2)
  q_min = min(q_min, p%charge)
  q_max = max(q_max, p%charge)
  term(i,1) = p%charge
  if (p%species /= branch%param%particle) bad = max(bad, 4)
  if (p%p0c /= p0c1) bad = max(bad, 5)
  al(i) = 1
  dt0(i) = p%t - (t_ref1 - p%vec(5) / (p%beta * c_light))
  if (clock) v(i,5) = -p%beta * c_light * (p%t - t_ref1)
  n_live = n_live + 1
  term(i,2) = -v(i,5) / (p%beta * c_light)
enddo
q_sum = ordered_sum(term(:,1))
sum_t = ordered_sum(term(:,2))
sum_d = ordered_sum(dt0)
if (q_min /= q_max .and. q_min < 0) bad = 3
select case (bad)
case (1)
  reason = 'particle not in branch 0'
case (2)
  reason = 'particle not moving forward'
case (3)
  reason = 'negative macroparticle charge'
case (4)
  reason = 'particle species differs from the lattice'
case (5)
  reason = 'particle p0c differs from the element'
end select
if (bad /= 0) return

! A live particle carries its weight in al: charge / q1, with q1 the mean charge, so that a tick of the
! fixed-point deposits is the same small part of the bunch charge whatever the weights are. Equal charges have
! weight 1 exactly.
if (q_min /= q_max) then
  q1 = max(q_sum / n_live, q_max / max_weight)
  !$omp parallel do
  do i = 1, n
    term(i,1) = 0
    if (al(i) > 0) then
      al(i) = max(bunch%particle(i)%charge / q1, 1e-30_rp)
      term(i,1) = al(i) * dt0(i)
    endif
  enddo
  sum_d = ordered_sum(term(:,1)) * q1 / q_sum * n_live
endif
bunch_engine_com%charge_ref = q1

eng_t_bunch = sum_t / n_live
if (abs(eng_t_bunch) * c_light < 1e-3_rp) eng_t_bunch = 0
if (eng_t_bunch /= 0) then
  !$omp parallel do
  do i = 1, n
    if (al(i) > 0) v(i,5) = v(i,5) + bunch%particle(i)%beta * c_light * eng_t_bunch
  enddo
endif
bunch_engine_com%dt_t = eng_t_bunch
bunch_engine_com%dt_z = -eng_t_bunch
if (clock) then
  bunch_engine_com%dt_z = bunch_engine_com%dt_z + sum_d / n_live
else
  bunch_engine_com%dt_t = bunch_engine_com%dt_t + sum_d / n_live
endif
eng_z_off = c_light * bunch_engine_com%dt_z
if (abs(eng_z_off) < 1e-12_rp) eng_z_off = 0

ds_comb = 0
s_comb = 0
new_track = .false.
if (present(bunch_track)) then
  if (bunch_track%ds_save > 0) then
    ds_comb = bunch_track%ds_save
    new_track = (bunch_track%n_pt < 0 .or. .not. allocated(bunch_track%pt))
    if (new_track) then
      call calc_bunch_params (bunch, pt0, ok, ele = branch%ele(ix1))
      s_comb = pt0%s
    else
      s_comb = bunch_track%pt(bunch_track%n_pt)%s
    endif
  endif
endif

t_c = eng_wtime()
call eng_compile (branch, line, .true., ix1 + 1, ix2, present(mom), ds_comb, s_comb)
bunch_engine_com%t_stage(8) = bunch_engine_com%t_stage(8) + eng_wtime() - t_c
ka = line%k0(ix1+1)
kb = line%k1(ix2)
if (logic_option(.false., no_host)) then
  do ie = ix1 + 1, ix2
    if (line%why(ie) /= '') then
      reason = trim(branch%ele(ie)%name) // ': ' // line%why(ie)
      return
    endif
  enddo
endif

! The reference orbit for CSR.
need_cen = any(line%s(ka:kb)%kind == k_csr) .or. any(line%s(ka:kb)%kind == k_host)
if (present(centroid)) then
  allocate (cen(0:ubound(centroid, 1)))
  cen = centroid
elseif (need_cen) then
  call reallocate_coord (cen, lat, 0)
  call init_coord (cen(0), lat%particle_start, branch%ele(0), downstream_end$)
  call track_all (lat, cen, 0)
else
  allocate (cen(0:branch%n_ele_max))
endif

nbin = max(256, space_charge_com%n_bin, n_wake_bin)
do ie = ix1 + 1, ix2
  ele => branch%ele(ie)
  if (.not. associated(ele%wake)) cycle
  if (allocated(ele%wake%sr%z_long%w_out)) nbin = max(nbin, size(ele%wake%sr%z_long%w_out))
enddo

! The kernels have their own random numbers for the radiation fluctuations. The seed is from Bmad's generator, so that
! ran_seed_put has the effect it has with Bmad's tracking. Without fluctuations the generator is left as it is.

seed = 0
if (bmad_com%radiation_fluctuations_on .and. line%n_rad > 0) then
  call ran_uniform (ran)
  seed = int(ran * huge(seed))
endif

if (is_open .and. (st%path /= backend .or. st%n /= n .or. st%nbin < nbin)) call bunch_engine_close ()
! Another device library: the one in use closes first
if (is_open .and. eng_device_name /= bunch_engine_com%device .and. (st%path == p_d32 .or. st%path == p_d64)) then
  call bunch_engine_close ()
endif
eng_device_name = bunch_engine_com%device
if (is_open) then
  call st_reline (st, line, seed, ok)
  if (.not. ok) then
    reason = 'device refused the slice list'
    call bunch_engine_close ()
    return
  endif
else
  call st_open (st, backend, n, nbin, line, seed, ok, reason)
  if (.not. ok) return
  is_open = .true.
endif
st%charge1 = q1
st%bmad_z_ave = bunch_engine_com%bmad_wake_origin
st%timing = bunch_engine_com%device_timing
st%n_ahead = 0
st%dev_solve = .false.
if (bunch_engine_com%device_sc_solve .and. backend == p_d32) st%dev_solve = associated(dev32%sc3_solve)
if (bunch_engine_com%device_sc_solve .and. backend == p_d64) st%dev_solve = associated(dev64%sc3_solve)
st%g_nn = 0
st%n_green = 0

mesh_min = osc_saved_mesh_min
mesh_max = osc_saved_mesh_max
mesh_valid = osc_saved_mesh_valid
! How the kernels share the particles among the threads. The schedule of the calling program is set back after that.
!$ call omp_get_schedule (sched, chunk)
!$ if (eng_loop_share == 1 .or. (eng_loop_share /= 2 .and. eng_many_memories())) then
!$   call omp_set_schedule (omp_sched_static, 0)
!$ else
!$   call omp_set_schedule (omp_sched_guided, 0)
!$ endif
call st_put (st, v, al)
allocate (mom_pl(45, line%n_place))
call eng_run (st, lat, line, cen, bunch, ka, kb, mom_pl)
if (st%fail == '') call st_get (st, v, al)
!$ call omp_set_schedule (sched, chunk)
if (st%fail /= '') then           ! without host elements all is as it was, and Bmad can take over
  reason = st%fail
  err = .true.
  osc_saved_mesh_min = mesh_min
  osc_saved_mesh_max = mesh_max
  osc_saved_mesh_valid = mesh_valid
  if (.not. on_cpu(st)) call bunch_engine_close ()          ! the next call starts the device anew
  return
endif
if (present(mom)) then
  do i = 1, line%n_place
    if (line%place(i)%ele_end) mom(:,line%place(i)%ix_ele-ix1) = mom_pl(:,i)
  enddo
endif
if (ds_comb > 0) call add_comb_points (bunch_track)
bunch_engine_com%n_host = st%n_host
do ie = ix1 + 1, ix2
  if (line%why(ie) == '') cycle
  call note_declined (line%why(ie), branch%ele(ie)%name, i)
enddo
bunch_engine_com%t_stage(1:size(st%t)) = bunch_engine_com%t_stage(1:size(st%t)) + st%t
bunch_engine_com%n_coll = bunch_engine_com%n_coll + st%n_coll
bunch_engine_com%n_ahead = bunch_engine_com%n_ahead + st%n_ahead
bunch_engine_com%n_csr_fast = bunch_engine_com%n_csr_fast + st%n_csr_fast
bunch_engine_com%n_csr_fall = bunch_engine_com%n_csr_fall + st%n_csr_fall

! Back to coord_struct.
n_live = 0
!$omp parallel do private(p, ele, k, ie, xa, ya, s1, s2, p1, p2) reduction(+:n_live)
do i = 1, n
  p => bunch%particle(i)
  term(i,1) = 0
  if (p%state /= alive$) cycle
  if (al(i) > 0) then
    n_live = n_live + 1
    term(i,1) = p%charge
  endif
  p%vec = v(i,:)
  if (al(i) > 0) then
    ele => branch%ele(ix2)
    p%p0c = ele%value(p0c$)
    call convert_pc_to (p%p0c * (1 + p%vec(6)), p%species, beta = p%beta)
    p%vec(5) = p%vec(5) + p%beta * c_light * (merge(dt0(i), 0.0_rp, clock) - eng_t_bunch)
    p%s = ele%s
    p%t = ele%ref_time - p%vec(5) / (p%beta * c_light) + dt0(i)
    p%ix_ele = ix2
    p%location = downstream_end$
  else
    k = int(-al(i))
    p%state = lost$
    do ie = ix1 + 1, ix2
      if (k >= line%k0(ie) .and. k <= line%k1(ie)) exit
    enddo
    ie = min(ie, ix2)
    ele => branch%ele(ie)
    p%ix_ele = ie
    p%location = inside$
    p%s = ele%s_start
    p%p0c = ele%value(p0c_start$)
    if (k >= ka .and. k <= kb) then
      call piece (ie, k, s1, s2, p1, p2)
      p%s = s1
      p%p0c = p1
      ! the body is tracked at the final energy
      if (line%s(k)%kind == k_rk) then
        p%s = s1 + min(1.0_rp, (-al(i) - k) / 0.9_rp) * (s2 - s1)
        p%p0c = p2
      endif
      if (line%s(k)%kind == k_wall) then
        p%location = upstream_end$
        if (line%s(k)%c(1) > 0) then
          p%location = downstream_end$
          p%s = ele%s
          p%p0c = ele%value(p0c$)
        endif
      endif
      select case (line%s(k)%kind)
      case (k_rk)
        call too_large_state (p, .true.)
        if (p%state /= lost$) p%location = upstream_end$
        ! odeint_bmad: turning around
        if (p%state == lost$ .and. (sqrt(p%vec(2)**2 + p%vec(4)**2) > 0.9_rp * (1 + p%vec(6)) .or. p%vec(6) < -0.99_rp)) then
          p%state = lost_pz$
        endif
      ! track_a_drift
      case (k_drift)
        p%state = lost_pz$
      end select
      ! as track1 leaves the particle: at the far end, the location not updated
      if (line%s(k)%lim > 0 .and. line%s(k)%kind /= k_rk) then
        call too_large_state (p, line%s(k)%kind /= k_drift)
        if (p%state /= lost$ .and. p%state /= lost_pz$) then
          p%s = s2
          p%p0c = p2
          p%location = upstream_end$
        endif
      endif
      if (line%s(k)%kind == k_aper) then
        if (k - line%k0(ie) < line%k1(ie) - k) then
          p%location = upstream_end$
        else
          p%location = downstream_end$
          p%s = ele%s
          p%p0c = ele%value(p0c$)
        endif
        associate (c => line%s(k)%c)
          xa = p%vec(1)
          ya = p%vec(3)
          if (nint(c(5)) /= 0) then
            xa = c(6) * p%vec(1) + c(7) * p%vec(3) + c(8)
            ya = c(9) * p%vec(1) + c(10) * p%vec(3) + c(11)
          endif
          if (nint(c(5)) == 2) then
            if (abs(xa * c(12)) > abs(ya * c(13))) then
              p%state = merge(lost_pos_x$, lost_neg_x$, xa > 0)
            else
              p%state = merge(lost_pos_y$, lost_neg_y$, ya > 0)
            endif
          else
            call rectangle_state (p, xa, ya, c(1:4))
          endif
        end associate
      endif
    endif
    if (1 + p%vec(6) > 0) call convert_pc_to (p%p0c * (1 + p%vec(6)), p%species, beta = p%beta)
  endif
enddo
do i = 1, size(st%ix_lost)                   ! lost in an element that Bmad tracked
  p => bunch%particle(st%ix_lost(i))
  associate (q => st%lost(i))
    p%state = q%state
    p%s = q%s
    p%location = q%location
    p%p0c = q%p0c
    p%beta = q%beta
  end associate
enddo
bunch%ix_ele = ix2
bunch%n_live = n_live
bunch%charge_live = merge(n_live * q1, ordered_sum(term(:,1)), q_min == q_max)
if (branch%ele(ix2)%s /= branch%ele(ix1)%s) bunch%t0 = real_garbage$
err = .false.

contains

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function ordered_sum (x) result (total)
!
! The sum of an array, the same to the last bit whatever the number of threads: partial sums over blocks, and
! the blocks added in order. An OpenMP reduction adds the sums of the threads in the order the threads finish,
! and then the last bits of everything that follows change from run to run.
!-

function ordered_sum (x) result (total)

real(rp) x(:), total
real(rp), allocatable :: part(:)
integer, parameter :: n_block = 4096
integer ib, nb

nb = (size(x) + n_block - 1) / n_block
allocate (part(nb))

!$omp parallel do
do ib = 1, nb
  part(ib) = sum(x((ib-1)*n_block+1:min(size(x), ib*n_block)))
enddo

total = 0
do ib = 1, nb
  total = total + part(ib)
enddo

end function ordered_sum

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine piece (ie, k, s1, s2, p1, p2)
!
! The stretch of element ie that slice k is in, with the reference momentum at its two ends: the collective steps cut elements up.
!-

subroutine piece (ie, k, s1, s2, p1, p2)

integer ie, k, j
real(rp) s1, s2, p1, p2

s1 = branch%ele(ie)%s_start
p1 = branch%ele(ie)%value(p0c_start$)
s2 = branch%ele(ie)%s
p2 = branch%ele(ie)%value(p0c$)
do j = k - 1, line%k0(ie), -1
  if (line%s(j)%kind == k_csr) then
    p1 = line%s(j)%c(2)
    s1 = line%s(j)%c(3)
    exit
  endif
  if (line%s(j)%kind == k_wake) then
    p1 = line%s(j)%c(1)
    s1 = line%s(j)%c(3)
    exit
  endif
enddo
do j = k + 1, line%k1(ie)
  if (line%s(j)%kind == k_csr) then
    p2 = line%s(j)%c(2)
    s2 = line%s(j)%c(3)
    exit
  endif
  if (line%s(j)%kind == k_wake) then
    p2 = line%s(j)%c(1)
    s2 = line%s(j)%c(3)
    exit
  endif
enddo

end subroutine piece

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine rectangle_state (p, x, y, lim)
!
! The state of a particle outside a rectangular aperture, as check_aperture_limit gives it: that of the side at
! which the particle is furthest out, in units of the width. lim(1:4) are the x1, x2, y1 and y2 limits as the kernel
! has them, with a large number where there is no limit.
!-

subroutine rectangle_state (p, x, y, lim)

type (coord_struct) p
real(rp) x, y, lim(4), r(2), f, f_max
integer i, j
integer, parameter :: side_state(4) = [lost_neg_x$, lost_pos_x$, lost_neg_y$, lost_pos_y$]

r = [x, y]
f_max = 0

do i = 1, 2
  do j = 1, 2
    if (lim(2*i-2+j) > 1d29) cycle
    if (j == 1 .and. r(i) >= -lim(2*i-1)) cycle
    if (j == 2 .and. r(i) <= lim(2*i)) cycle
    f = abs((r(i) - (2*j - 3) * lim(2*i-2+j)) / (lim(2*i-1) + lim(2*i)))
    if (f <= f_max) cycle
    f_max = f
    p%state = side_state(2*i-2+j)
  enddo
enddo

end subroutine rectangle_state

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine too_large_state (p, check_momentum)
!
! The state that Bmad's orbit_too_large gives, unchanged if the orbit is not too large.
!-

subroutine too_large_state (p, check_momentum)

type (coord_struct) p
integer state
logical check_momentum

state = p%state
if (.not. orbit_too_large (p, check_momentum = check_momentum)) p%state = state

end subroutine too_large_state

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine add_comb_points (track)
!
! Append the comb points of this call to track: those with moments (mom_pl) and those of the elements that Bmad has tracked.
!-

subroutine add_comb_points (track)

type (bunch_track_struct), target :: track
type (bunch_params_struct), allocatable :: tmp(:)
type (ele_struct) at
real(rp) charge_tot
integer i, j, n_pt
logical err_pt

if (new_track) track%n_pt = -1
n_pt = max(track%n_pt, 0) + count(line%place(1:line%n_place)%comb) + size(st%host_pt)
if (.not. allocated(track%pt)) then
  allocate (track%pt(0:n_pt))
elseif (ubound(track%pt, 1) < n_pt) then
  call move_alloc (track%pt, tmp)
  allocate (track%pt(0:n_pt))
  if (track%n_pt >= 0) track%pt(0:track%n_pt) = tmp(0:track%n_pt)
endif
if (new_track) then
  track%n_pt = 0
  track%pt(0) = pt0
endif

charge_tot = sum(bunch%particle%charge)
j = 0
do i = 1, line%n_place
  associate (pl => line%place(i))
    if (.not. pl%comb) cycle
    if (pl%host) then
      do while (j < size(st%host_pt))
        if (st%host_pt(j+1)%ix_ele /= pl%ix_ele) exit
        j = j + 1
        track%n_pt = track%n_pt + 1
        track%pt(track%n_pt) = st%host_pt(j)
        ! host_step leaves out how far the bunch as a whole is off: see bunch_engine_param_struct
        associate (bp => track%pt(track%n_pt))
          bp%t = bp%t + bunch_engine_com%dt_t - eng_t_bunch
          bp%centroid%t = bp%t
          bp%centroid%vec(5) = bp%centroid%vec(5) + bp%centroid%beta * c_light * (bunch_engine_com%dt_z + eng_t_bunch)
        end associate
      enddo
    else
      if (nint(mom_pl(45,i)) == 0) exit                ! nothing alive from here on
      at%ix_ele = pl%ix_ele
      at%s = pl%s
      at%ref_time = pl%ref_time
      at%value(p0c$) = pl%p0c
      at%value(e_tot$) = pl%e_tot
      track%n_pt = track%n_pt + 1
      call bunch_engine_params (mom_pl(:,i), at, bunch, charge_tot, track%pt(track%n_pt), err_pt, .false.)
    endif
  end associate
enddo

end subroutine add_comb_points

end subroutine bunch_engine_track

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_params (mom, ele, bunch0, charge_tot, bp, err, print_err)
!
! Bmad's bunch_params_struct at the end of element ele, from the moments of bunch_engine_track. bunch0 is the
! bunch at the start of the range (for the size and the species).
!-

subroutine bunch_engine_params (mom, ele, bunch0, charge_tot, bp, err, print_err)

real(rp) mom(45), charge_tot, w0
type (ele_struct) ele
type (bunch_struct) bunch0
type (bunch_params_struct) bp
logical err
logical, optional :: print_err
integer i, j, h

bp = bunch_params_struct()
err = .true.
bp%n_particle_tot = size(bunch0%particle)
bp%n_particle_live = nint(mom(45))
bp%charge_tot = charge_tot
bp%charge_live = mom(1) * bunch_engine_com%charge_ref
bp%centroid%species = bunch0%particle(1)%species
bp%centroid%charge = bp%charge_live
if (bp%n_particle_live == 0) return
bp%ix_ele = ele%ix_ele
bp%location = downstream_end$
bp%s = ele%s
call init_coord (bp%centroid, mom(2:7), ele, downstream_end$, bunch0%particle(1)%species)
bp%centroid%charge = bp%charge_live
bp%centroid%s = ele%s
w0 = 1 / (c_light * ele%value(p0c$) / ele%value(e_tot$))        ! t = t_ref - z beta_ref/beta w0 + dt_t
bp%t = ele%ref_time - mom(29) * w0 + bunch_engine_com%dt_t
bp%centroid%t = bp%t
bp%sigma_t = mom(30) * w0
h = 7
do i = 1, 6
  do j = i, 6
    h = h + 1
    bp%sigma(i,j) = mom(h)
    bp%sigma(j,i) = mom(h)
  enddo
enddo
bp%rel_min(1:6) = mom(31:36) - mom(2:7)
bp%rel_max(1:6) = mom(38:43) - mom(2:7)
bp%rel_min(7) = -(mom(44) - mom(29)) * w0
bp%rel_max(7) = -(mom(37) - mom(29)) * w0
if (bp%n_particle_live < 6) return
call calc_emittances_and_twiss_from_sigma_matrix (bp%sigma, bp, err, print_err)

end subroutine bunch_engine_params

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_close ()
!
! Free the device. The next call of bunch_engine_track opens it again.
!-

subroutine bunch_engine_close ()

if (is_open) call st_close (st)
is_open = .false.

end subroutine bunch_engine_close

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_hook_on (backend)
!
! Make Bmad's track1_bunch (and so track_bunch, track_beam and Tao) use the kernels, element by element.
!
! Input:
!   backend  -- integer: engine_cpu64$, engine_cpu32$, engine_gpu32$ or engine_gpu64$.
!-

subroutine bunch_engine_hook_on (backend)

integer backend

hook_backend = backend
if (.not. associated(track1_bunch_hook_ptr, bunch_engine_hook)) hook_before => track1_bunch_hook_ptr
track1_bunch_hook_ptr => bunch_engine_hook
bunch_engine_com%n_engine = 0
bunch_engine_com%n_declined = 0
bunch_engine_com%why_declined = ''

end subroutine bunch_engine_hook_on

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_hook_off ()
!
! Give track1_bunch_hook_ptr back what it pointed to before bunch_engine_hook_on.
!-

subroutine bunch_engine_hook_off ()

if (associated(track1_bunch_hook_ptr, bunch_engine_hook)) track1_bunch_hook_ptr => hook_before

end subroutine bunch_engine_hook_off

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_hook (bunch, ele, err, centroid, direction, finished, bunch_track)
!
! The hook itself: Bmad's track1_bunch calls it first. It tracks the element if the kernels cover it and
! otherwise sets finished = F, which leaves the element to Bmad. Arguments as track1_bunch_hook_def.
!-

subroutine bunch_engine_hook (bunch, ele, err, centroid, direction, finished, bunch_track)

type (bunch_struct), target :: bunch
type (ele_struct), target :: ele
type (coord_struct), optional :: centroid(0:)
type (bunch_track_struct), optional :: bunch_track
integer, optional :: direction
logical err, finished
character(200) reason
real(rp) t0
integer i
integer, save :: i_last = 0
real(rp), save :: t_last = 0

t0 = eng_wtime()
if (i_last > 0) bunch_engine_com%why_time(i_last) = bunch_engine_com%why_time(i_last) + t0 - t_last
i_last = 0
finished = .false.
reason = ''
if (integer_option(1, direction) /= 1) then
  reason = 'backward tracking'
elseif (bunch_track_wanted(bunch_track)) then
  reason = 'bunch parameters are saved along the element (ds_save >= 0)'
elseif (.not. associated(ele%branch)) then
  reason = 'element is not in a lattice'
elseif (ele%ix_branch /= 0 .or. ele%ix_ele < 1 .or. ele%ix_ele > ele%branch%n_ele_track) then
  reason = 'element is not in the tracking part of branch 0'
elseif (.not. associated(ele%branch%lat)) then
  reason = 'element is not in a lattice'
else
  call bunch_engine_track (ele%branch%lat, bunch, ele%ix_ele - 1, ele%ix_ele, hook_backend, err, reason, centroid, &
          no_host = .true.)
endif
if (reason == '') then
  finished = .true.
  bunch_engine_com%n_engine = bunch_engine_com%n_engine + 1
  bunch_engine_com%t_hook = bunch_engine_com%t_hook + eng_wtime() - t0
else
  bunch_engine_com%n_declined = bunch_engine_com%n_declined + 1
  bunch_engine_com%why_declined = reason
  ! without the element name
  i = index(reason, ': ')
  if (i > 0) reason = reason(i+2:)
  call note_declined (reason, ele%name, i)
  if (i > 0) then
    i_last = i
    t_last = eng_wtime()
  endif
endif

end subroutine bunch_engine_hook

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine note_declined (reason, name, ix)
!
! Counts an element left to Bmad by its reason. ix = place in the list, 0 if that is full.
!-

subroutine note_declined (reason, name, ix)

character(*) reason, name
integer ix

do ix = 1, bunch_engine_com%n_why
  if (bunch_engine_com%why(ix) == reason) exit
enddo
if (ix > size(bunch_engine_com%why)) then
  ix = 0
  return
endif
if (ix > bunch_engine_com%n_why) then
  bunch_engine_com%n_why = ix
  bunch_engine_com%why(ix) = reason
  bunch_engine_com%why_ele(ix) = name
endif
bunch_engine_com%why_count(ix) = bunch_engine_com%why_count(ix) + 1

end subroutine note_declined

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function bunch_track_wanted (bunch_track) result (wanted)
!
! save_a_bunch_step does nothing with a negative ds_save, which is how Tao calls unless comb_ds_save is set.
!-

function bunch_track_wanted (bunch_track) result (wanted)

type (bunch_track_struct), optional :: bunch_track
logical wanted

wanted = .false.
if (present(bunch_track)) wanted = bunch_track%ds_save >= 0

end function bunch_track_wanted

end module
