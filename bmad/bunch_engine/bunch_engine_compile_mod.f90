! The host side of the bunch engine: Bmad elements are expanded into slice lists for the
! kernels of bunch_engine_kern.inc / bunch_engine_dev_kern.h. All constants are formed here in FP64 from Bmad's own
! bookkeeping (multipole_ele_to_ab, ele%rf%steps, ele%rad_map, ...), so the kernels hold arithmetic only.
! An element this file cannot expand becomes a HOST slice (kind 0): the caller brings the bunch back and
! runs Bmad's track1 on it, the refusal path of the device seam. So does an element of a type, or with a feature,
! whose line in the table of bunch_engine_cover_mod is off.
module bunch_engine_compile_mod
use bmad
use radiation_mod, only: radiation_map_setup
use csr_and_space_charge_mod, only: csr_track_step_calc
use bunch_engine_struct
use bunch_engine_cover_mod
use, intrinsic :: iso_c_binding
implicit none

integer, parameter :: k_host = 0, k_drift = 1, k_quad = 2, k_sol = 3, k_bend = 4, k_bfringe = 5, k_hedge = 6, k_sedge = 7, &
        k_bendk = 8, k_cfringe = 11, k_rfkick = 13, k_solf = 14, k_eref = 15, k_xfringe = 16, k_cavity = 17, k_rk = 60, &
        k_akick = 61, k_cavedge = 62, k_wall = 42, &
                      k_misalign = 20, k_tilt = 21, k_mult = 22, k_patch = 23, k_multn = 24, k_k0l = 25, k_wig = 30, &
                              k_rad = 40, k_aper = 41, &
                      k_wake = 50, k_csr = 51        ! markers: the driver stops there and runs a collective step

! A place on the line where the beam moments are taken: after slice k, at the end of an element or a comb point inside.

type eng_place_struct
  integer :: k = 0
  integer :: ix_ele = 0
  logical :: ele_end = .false.                ! The end of element ix_ele
  logical :: comb = .false.                   ! A comb point (see bunch_track of bunch_engine_track)
  logical :: host = .false.                   ! Stands for all comb points in an element that Bmad tracks: host_step has them
  real(rp) :: s = 0, p0c = 0, e_tot = 0, ref_time = 0         ! The reference particle there
end type

type eng_line_struct
  type (tslice), allocatable :: s(:)
  real(c_double), allocatable :: aux(:)
  integer :: ns = 0, naux = 0, n_rad = 0
  integer, allocatable :: k0(:), k1(:)        ! slices of element ie are s(k0(ie):k1(ie)); k1 < k0 if none
  character(200), allocatable :: why(:)       ! per element: reason for a HOST slice, else blank
  type (eng_place_struct), allocatable :: place(:)      ! in the order of the slices
  integer :: n_place = 0
end type

real(c_double), save, private :: gauss_saved(eng_ngt+1)
logical, save, private :: gauss_done = .false.
! The kernels hold z + beta c eng_t_bunch in the place of z, which stays small for a bunch that is far from the reference
! time of the lattice. The RF phases that eng_compile writes include eng_t_bunch.
real(rp), save :: eng_t_bunch = 0
! the z that the bunch really has is that of the kernels plus beta eng_z_off (for the moments)
real(rp), save :: eng_z_off = 0

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine eng_compile (branch, line, collective, ie1, ie2, want_ends, ds_comb, s_comb)
!
! Expand elements 1..n_ele_track of a branch into slices.
! collective = True: the expansion follows Bmad's track1_bunch instead of track1. An element with CSR or
! space charge is cut into its tracking steps with a k_csr marker before the first and after each, and
! an element with a short-range wake is cut at the wake point with a k_wake marker there.
!
! Input:
!   branch      -- branch_struct: Lattice branch.
!   collective  -- logical, optional: See above. Default False.
!   ie1, ie2    -- integer, optional: Elements ie1..ie2 only.
!   want_ends   -- logical, optional: Put the ends of the elements into line%place? Default False.
!   ds_comb     -- real(rp), optional: If > 0, put the points of a comb with this spacing into line%place. The elements are
!                    cut for them as Tao does it with comb_ds_save. Needs collective = True.
!   s_comb      -- real(rp), optional: The s-position of the last comb point there is. Needed with ds_comb.
!
! Output:
!   line        -- eng_line_struct: The slices and the places.
!-

subroutine eng_compile (branch, line, collective, ie1, ie2, want_ends, ds_comb, s_comb)

type (branch_struct), target :: branch
type (eng_line_struct), target :: line
integer, optional :: ie1, ie2
type (ele_struct), pointer :: ele
type (ele_struct), target :: runt, half
type (coord_struct) orb
logical, optional :: collective, want_ends
real(rp), optional :: ds_comb, s_comb
real(rp) ds_pt, s_pt, s_pt0
logical coll
integer ie, n_ele, n_place0
character(200) why

n_ele = branch%n_ele_track
if (allocated(line%s)) deallocate (line%s, line%aux, line%k0, line%k1, line%why)
allocate (line%s(64), line%aux(eng_ngt + 1), line%k0(n_ele), line%k1(n_ele), line%why(n_ele))
line%ns = 0
line%naux = eng_ngt + 1
line%n_rad = 0
line%n_place = 0
if (.not. allocated(line%place)) allocate (line%place(64))
ds_pt = real_option(0.0_rp, ds_comb)
s_pt = real_option(-1e30_rp, s_comb)
! 82,000 erfc calls: once
if (.not. gauss_done) then
  call gauss_table (gauss_saved)
  gauss_done = .true.
endif
line%aux(1:eng_ngt+1) = gauss_saved
coll = .false.
if (present(collective)) coll = collective
call init_coord (orb, branch%lat%particle_start, branch%ele(0), downstream_end$)

line%why = ''
do ie = 1, n_ele
  ele => branch%ele(ie)
  line%k0(ie) = line%ns + 1
  line%k1(ie) = line%ns
  if (present(ie1)) then
    if (ie < ie1) cycle
  endif
  if (present(ie2)) then
    if (ie > ie2) cycle
  endif
  n_place0 = line%n_place
  s_pt0 = s_pt
  if (coll) then
    call coll_ele (ele, why)
  else
    call one_ele (ele, why)
  endif
  if (why /= '') then             ! roll back whatever was emitted and hand the element to the host
    line%ns = line%k0(ie) - 1
    line%n_place = n_place0
    s_pt = s_pt0
    if (ds_pt > 0) then
      call comb_host (ele)
    else
      call emit (k_host, ib = ie)
    endif
  endif
  if (logic_option(.false., want_ends)) call add_place (ele, .true.)
  line%why(ie) = why
  line%k1(ie) = line%ns
enddo
call deallocate_ele_pointers (runt)
call deallocate_ele_pointers (half)

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine emit (kind, c, n_step, ia, ib)
!
! Append one slice to the line.
!
! Input:
!   kind    -- integer: Slice kind (k_drift, k_quad, ...).
!   c(:)    -- real(rp), optional: Constants of the slice, at most 20.
!   n_step  -- integer, optional: Number of times the kernel repeats the slice. Default 1.
!   ia, ib  -- integer, optional: Range of line%aux the slice uses.
!-

subroutine emit (kind, c, n_step, ia, ib)

integer kind
real(rp), optional :: c(:)
integer, optional :: n_step, ia, ib
type (tslice), allocatable :: tmp(:)

if (line%ns == size(line%s)) then
  allocate (tmp(2 * line%ns))
  tmp(1:line%ns) = line%s
  call move_alloc (tmp, line%s)
endif
line%ns = line%ns + 1
line%s(line%ns) = tslice()
line%s(line%ns)%kind = kind
if (present(c)) line%s(line%ns)%c(1:size(c)) = c
if (present(n_step)) line%s(line%ns)%n_step = n_step
if (present(ia)) line%s(line%ns)%ia = ia
if (present(ib)) line%s(line%ns)%ib = ib

end subroutine emit

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine add_place (ele, is_end)
!
! The end of ele, which the slices so far reach, becomes a place for moments: a comb point, or the end of the
! element (is_end = True). One that is both is one place.
!-

subroutine add_place (ele, is_end)

type (ele_struct) ele
type (eng_place_struct), allocatable :: tmp(:)
logical is_end
integer n

n = line%n_place
if (is_end .and. n > 0) then
  if (line%place(n)%k == line%ns .and. line%place(n)%ix_ele == ie .and. .not. line%place(n)%host) then
    line%place(n)%ele_end = .true.
    return
  endif
endif
if (n == size(line%place)) then
  allocate (tmp(2 * n))
  tmp(1:n) = line%place
  call move_alloc (tmp, line%place)
endif
line%n_place = n + 1
line%place(n+1) = eng_place_struct(line%ns, ie, is_end, .not. is_end, .false., &
                                    ele%s, ele%value(p0c$), ele%value(e_tot$), ele%ref_time)

end subroutine add_place

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function comb_point (s) result (is_point)
!
! Is s far enough from the last comb point? Then it is the next one. The rule of Bmad's save_a_bunch_step, but round-off
! in s does not decide where the element length is a multiple of the spacing.
!-

function comb_point (s) result (is_point)

real(rp) s
logical is_point

is_point = .false.
if (ds_pt <= 0) return
is_point = (s >= s_pt + ds_pt - bmad_com%significant_length)
if (is_point) s_pt = s

end function comb_point

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function comb_n_slice (ele) result (n_slice)
!
! The number of slices for the comb: tao_beam_track has the same function.
!-

function comb_n_slice (ele) result (n_slice)

type (ele_struct) ele
integer n_slice

n_slice = 1
if (ds_pt <= 0) return
select case (ele%key)
case (taylor$, match$, custom$, hybrid$)
case default
  n_slice = max(1, int(1.01_rp * ele%value(l$) / ds_pt))
end select

end function comb_n_slice

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine comb_host (ele)
!
! An element that Bmad tracks, with a comb: host_step does as Tao does, and Bmad finds the comb points. Here it is only
! worked out if there are any, and where the last one is.
!-

subroutine comb_host (ele)

type (ele_struct) ele
real(rp) ds
integer i, n, n_step, n_slice
logical err

n_slice = comb_n_slice(ele)
n = n_slice
if (has_csr(ele)) then
  n_slice = 1
  call csr_track_step_calc (ele, n_step, ds, err)
  if (.not. err) n = n_step
endif
call emit (k_host, [real(n_slice, rp), ds_pt, s_pt], ib = ie)
n_step = 0
do i = 1, n
  if (comb_point(ele%s_start + i * ele%value(l$) / n)) n_step = n_step + 1
enddo
if (n_step == 0) return
call add_place (ele, .false.)
line%place(line%n_place)%host = .true.

end subroutine comb_host

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function has_csr (ele) result (csr_on)
!
! True if Bmad's track1_bunch tracks the element with CSR or space charge.
!-

function has_csr (ele) result (csr_on)

type (ele_struct) ele
logical csr_on

csr_on = bmad_com%csr_and_space_charge_on .and. (ele%csr_method /= off$ .or. ele%space_charge_method /= off$) .and. &
        ele%key /= match$ .and. ele%key /= taylor$ .and. ele%value(l$) /= 0

end function has_csr

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine coll_ele (ele, why)
!
! Bmad's track1_bunch for one element.
!-

subroutine coll_ele (ele, why)

type (ele_struct), target :: ele
character(*) why
real(rp) ds
integer i, n_step
logical err

why = ''
if (.not. has_csr(ele)) then
  n_step = comb_n_slice(ele)
  if (n_step == 1) then
    call hom_ele (ele, why)
    if (why == '' .and. comb_point(ele%s)) call add_place (ele, .false.)
    return
  endif
  do i = 1, n_step
    call element_slice_iterator (ele, branch%param, i, n_step, runt)
    call hom_ele (runt, why)
    if (why /= '') return
    if (comb_point(runt%s)) call add_place (runt, .false.)
  enddo
  return
endif
if (ele%csr_method /= off$ .and. ele%csr_method /= one_dim$) then
  why = 'csr_method other than one_dim'
  return
endif
if (ele%space_charge_method /= off$ .and. ele%space_charge_method /= fft_3d$) then
  why = 'space_charge_method other than fft_3d'
  return
endif
if (ele%csr_method /= off$) then
  if (.not. eng_covers (eng_csr$, why)) return
endif
if (ele%space_charge_method /= off$) then
  if (.not. eng_covers (eng_space_charge$, why)) return
endif
select case (ele%tracking_method)
case (bmad_standard$, runge_kutta$, fixed_step_runge_kutta$)
case default
  why = 'tracking_method is ' // trim(tracking_method_name(ele%tracking_method))
  return
end select
if (space_charge_com%n_shield_images /= 0 .and. ele%csr_method == one_dim$) then
  ! Supported (the image kernel runs on the host); nothing to refuse.
endif
call csr_track_step_calc (ele, n_step, ds, err)
if (err) then
  why = 'no CSR track step set'
  return
endif
call emit (k_csr, [real(ie, rp), ele%value(p0c_start$), ele%s_start], ia = 0, ib = n_step)
do i = 1, n_step
  call element_slice_iterator (ele, branch%param, i, n_step, runt)
  call hom_ele (runt, why)
  if (why /= '') return
  call emit (k_csr, [real(ie, rp), runt%value(p0c$), runt%s], ia = i, ib = n_step)
  if (comb_point(runt%s)) call add_place (runt, .false.)
enddo

end subroutine coll_ele

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine hom_ele (ele, why)
!
! Bmad's track1_bunch_hom for one element or slice: with a short-range wake the element is tracked to
! the wake point, kicked, and tracked to its end.
!-

subroutine hom_ele (ele, why)

type (ele_struct), target :: ele
type (ele_struct), pointer :: wake_ele
character(*) why
real(rp) ds_wake, p0c, mc2
logical err

why = ''
wake_ele => pointer_to_wake_ele (ele, ds_wake)
if (associated(wake_ele)) then
  if (bmad_com%lr_wakes_on .and. size(wake_ele%wake%lr%mode) /= 0) then
    why = 'long-range wake'
    return
  endif
  if (associated(track1_wake_hook_ptr) .and. (bmad_com%sr_wakes_on .or. bmad_com%lr_wakes_on)) then
    why = 'wake hook'
    return
  endif
  if (.not. bmad_com%sr_wakes_on) nullify (wake_ele)
endif
if (associated(wake_ele)) then
  if (size(wake_ele%wake%sr%trans) /= 0) then
    why = 'transverse pseudo-mode wake'
    return
  endif
  if (any(wake_ele%wake%sr%long%position_dependence /= none$)) then
    why = 'longitudinal pseudo-mode wake with transverse dependence'
    return
  endif
  if (size(wake_ele%wake%sr%z_long%w) == 0 .and. size(wake_ele%wake%sr%long) == 0) nullify (wake_ele)
endif
if (.not. associated(wake_ele)) then
  call one_ele (ele, why)
  return
endif
if (.not. eng_covers (eng_sr_wake$, why)) return
if (wake_ele%wake%sr%z_long%position_dependence /= none$) then
  why = 'z wake with transverse dependence'
  return
endif
mc2 = mass_of(branch%param%particle)
if (ele%value(l$) == 0) then
  call one_ele (ele, why)
  p0c = ele%value(p0c$)
  call emit (k_wake, [p0c, (mc2 / p0c)**2, ele%s], ia = wake_ele%ix_branch, ib = wake_ele%ix_ele)
  return
endif
call transfer_ele (ele, half, .true.)
call create_element_slice (half, ele, ds_wake, 0.0_rp, branch%param, .true., .false., err)
if (err) then
  why = 'could not slice at the wake point'
  return
endif
call one_ele (half, why)
if (why /= '') return
p0c = half%value(p0c$)
call emit (k_wake, [p0c, (mc2 / p0c)**2, half%s], ia = wake_ele%ix_branch, ib = wake_ele%ix_ele)
call create_element_slice (half, ele, ele%value(l$) - ds_wake, ds_wake, branch%param, .false., .true., err, half)
if (err) then
  why = 'could not slice at the wake point'
  return
endif
call one_ele (half, why)

end subroutine hom_ele

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine one_ele (ele, why)
!
! Compile one element into slices. Each case names the Bmad routine it follows.
!
! Input:
!   ele  -- ele_struct: Element.
!
! Output:
!   why  -- character(*): Blank if the slices were appended. Otherwise the reason the element is not covered,
!             and the element goes to Bmad.
!-

subroutine one_ele (ele, why)

type (ele_struct), target :: ele
type (fringe_field_info_struct) finfo
character(*) why
real(rp) an(0:n_pole_maxx), bn(0:n_pole_maxx), ae(0:n_pole_maxx), be(0:n_pole_maxx)
real(rp) knl(0:n_pole_maxx), ksl(0:n_pole_maxx), tn(0:n_pole_maxx)
real(rp) len, mr2, mc2, p0c, b1, k1, g, dg, g_tot, step, angle, kss0, phi, kz, vn
integer ix_mag, ix_elec, n_step, i, key, n_slice, ns0
logical rad, rk

why = ''
len = ele%value(l$)
p0c = ele%value(p0c$)
mc2 = mass_of(branch%param%particle)
mr2 = (mc2 / p0c)**2

if (.not. eng_covers (ele%key, why)) return

select case (ele%key)
case (marker$, fiducial$, detector$, fork$, photon_fork$, floor_shift$, fixer$)
  if (len /= 0) then
    why = 'marker with length'
    return
  endif
  call emit_aperture (ele, first_track_edge$, why)
  if (why /= '') return
  call emit_aperture (ele, second_track_edge$, why)
  return
end select

rk = ele%tracking_method == runge_kutta$ .or. ele%tracking_method == fixed_step_runge_kutta$
if (ele%tracking_method /= bmad_standard$ .and. .not. rk) then
  why = 'tracking_method is ' // trim(tracking_method_name(ele%tracking_method))
  return
endif
if (ele%orientation /= 1) then
  why = 'reversed element'
  return
endif

! track1_bmad: an element that is off is a drift, or nothing at all.
key = ele%key
if (rk .and. key == patch$) then
  ! track1_runge_kutta: track_a_patch to the entrance frame and then the straight line to the exit face is
  ! integrated. Without a field that is the map of the bmad_standard patch.
  if (ele%n_lord_field /= 0 .or. ele%field_calc /= bmad_standard$) then
    why = 'patch with a field'
    return
  endif
  if (is_true(ele%value(user_sets_length$))) then
    why = 'Runge-Kutta patch with its length set'
    return
  endif
  rk = .false.
elseif (rk .and. ele%value(l$) == 0) then
  ! track_a_zero_length_element: offsets, edge kicks and one multipole kick (the cavity goes to track1_bmad).
  ! track1_bmad gives the same kicks at zero length, the multipole kick in two halves at one position.
  if (.not. ele%is_on) then
    why = 'zero length Runge-Kutta element that is off'
    return
  endif
  select case (key)
  case (drift$, quadrupole$, sextupole$, octupole$, thick_multipole$, rcollimator$, ecollimator$, monitor$, instrument$, &
        pipe$, kicker$, hkicker$, vkicker$, rfcavity$)
    rk = .false.
  case default
    why = 'zero length with Runge-Kutta'
    return
  end select
endif
if (rk) then
  if (.not. eng_covers (eng_runge_kutta$, why)) return
  key = -2
endif
if (.not. ele%is_on .and. .not. rk) then
  select case (key)
  case (ab_multipole$, multipole$, taylor$, match$)
    key = -1
  case (lcavity$, sbend$, patch$)
    why = 'element is off'
    return
  case default
    key = drift$
  end select
endif

call emit_aperture (ele, first_track_edge$, why)
if (why /= '') return

rad = (bmad_com%radiation_damping_on .or. bmad_com%radiation_fluctuations_on) .and. len /= 0 .and. ele%is_on
select case (ele%key)
case (drift$, pipe$, taylor$, multipole$, ab_multipole$, mask$, patch$)
  rad = .false.
end select
if (rad) then
  if (.not. eng_covers (eng_radiation$, why)) return
  call emit_rad (ele, start_edge$, why)
endif
if (why /= '') return
ns0 = line%ns

select case (key)
case (-1)

case (-2)
  call emit_rk (ele, why)

case (drift$)
  if (len /= 0) call emit (k_drift, [len, mr2])

case (quadrupole$)
  if (len == 0) then
    call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
    b1 = 0
  else
    call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$, b1)
  endif
  call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
  if (ix_elec > -1) then
    why = 'electric multipoles'
    return
  endif
  n_step = 1
  if (ix_mag > -1) n_step = max(nint(abs(len) / ele%value(ds_step$)), 1)
  if (len == 0) n_step = 0
  call emit_offset (ele, .true.)
  call emit_quad_fringe (ele, first_track_edge$, why)
  if (why /= '') return
  if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp / max(n_step, 1))
  do i = 1, n_step
    k1 = b1 / len
    call emit (k_quad, [len / n_step, k1, mr2, quarterings(k1 * (len / n_step / 2)**2)])
    if (ix_mag > -1) call emit_mult (an, bn, merge(0.5_rp, 1.0_rp, i == n_step) / n_step)
  enddo
  if (n_step == 0 .and. ix_mag > -1) call emit_mult (an, bn, 0.5_rp)
  call emit_quad_fringe (ele, second_track_edge$, why)
  if (why /= '') return
  call emit_offset (ele, .false.)

! track_a_thick_multipole: drifts with multipole kicks between them.
case (sextupole$, octupole$, thick_multipole$, rcollimator$, ecollimator$, monitor$, instrument$, pipe$, kicker$, hkicker$, &
        vkicker$)
  call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
  call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
  if (ix_elec > -1) then
    why = 'electric multipoles'
    return
  endif
  n_step = 1
  if (ix_mag > -1) n_step = max(nint(abs(len / ele%value(ds_step$))), 1)
  call init_fringe_info (finfo, ele)
  call emit_offset (ele, .true.)
  if (finfo%has_fringe .and. key == sextupole$) call emit_hard_edge (ele, first_track_edge$, 2, 0.5_rp * ele%value(k2$))
  if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp / n_step)
  do i = 1, n_step
    if (len /= 0) call emit (k_drift, [len / n_step, mr2])
    if (ix_mag > -1) call emit_mult (an, bn, merge(0.5_rp, 1.0_rp, i == n_step) / n_step)
  enddo
  if (finfo%has_fringe .and. key == sextupole$) call emit_hard_edge (ele, second_track_edge$, 2, 0.5_rp * ele%value(k2$))
  call emit_offset (ele, .false.)

! track_a_sol_quad for a solenoid. Its edge kick is part of the map in canonical coordinates.
case (solenoid$)
  call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
  call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
  if (ix_elec > -1) then
    why = 'electric multipoles'
    return
  endif
  n_step = 1
  if (ix_mag > -1) n_step = max(nint(len / ele%value(ds_step$)), 1)
  kss0 = 0.5_rp * ele%value(bs_field$) * charge_of(branch%param%particle) * c_light / p0c
  call emit_offset (ele, .true.)
  if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp / n_step)
  do i = 1, n_step
    call emit (k_sol, [len / n_step, kss0, mr2, quarterings((kss0 * len / n_step)**2)])
    if (ix_mag > -1) call emit_mult (an, bn, merge(0.5_rp, 1.0_rp, i == n_step) / n_step)
  enddo
  call emit_offset (ele, .false.)

! track_a_rfcavity: n_slice + 1 energy kicks with drifts between them.
case (rfcavity$)
  if (ele%value(rf_frequency$) == 0 .and. ele%value(voltage$) /= 0) then
    why = 'rfcavity with zero frequency'
    return
  endif
  if (ele%value(coupler_strength$) /= 0) then
    why = 'rfcavity coupler kick'
    return
  endif
  call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
  call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
  if (ix_elec > -1) then
    why = 'electric multipoles'
    return
  endif
  n_slice = max(1, nint(abs(len) / ele%value(ds_step$)))
  phi = twopi * (ele%value(phi0$) + ele%value(phi0_multipass$))
  if (absolute_time_tracking(ele)) phi = twopi * (ele%value(phi0$) - clock_turns(rf_lord(ele), ele%value(rf_frequency$), 0.0_rp))
  phi = phi - twopi * lag_turns(ele%value(rf_frequency$))
  kz = twopi * ele%value(rf_frequency$) / c_light
  vn = e_accel_field(ele, voltage$, .true.) / p0c
  call emit_offset (ele, .true.)
  if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp)
  do i = 0, n_slice
    call emit (k_rfkick, [kz, cos(phi), sin(phi), vn * merge(0.5_rp, 1.0_rp, i == 0 .or. i == n_slice) / n_slice, mr2, mc2 / p0c])
    if (i /= n_slice .and. len /= 0) call emit (k_drift, [len / n_slice, mr2])
  enddo
  if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp)
  call emit_offset (ele, .false.)

! track_a_bend. Without a gradient the exact sector map; with one, the paraxial map sbend_body_with_k1_map.
case (sbend$)
  if (nint(ele%value(exact_multipoles$)) /= off$) then
    why = 'bend with exact multipoles'
    return
  endif
  call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$, b1)
  call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
  if (ix_elec > -1) then
    why = 'electric multipoles'
    return
  endif
  if (abs(b1) < 1d-10) then
    bn(1) = b1
    b1 = 0
  endif
  if (len == 0) then
    why = 'zero length bend'
    return
  endif
  g = ele%value(g$)
  dg = bn(0) / len
  bn(0) = 0
  g_tot = g + dg
  n_step = 1
  if (ix_mag > -1) n_step = max(nint(abs(len) / ele%value(ds_step$)), 1)
  if (all(an == 0) .and. all(bn == 0)) ix_mag = -1         ! Bmad still takes n_step steps
  select case (nint(ele%value(fringe_type$)))
  case (none$, basic_bend$, hard_edge_only$, full$)
  case default
    why = 'bend fringe_type ' // trim(fringe_type_name(nint(ele%value(fringe_type$))))
    return
  end select
  step = len / n_step
  angle = g * step
  if (b1 == 0 .and. g_tot == 0 .and. g /= 0) then
    why = 'bend with no field'
    return
  endif
  if (b1 /= 0) then
    k1 = b1 / len
    if (k1 + g * g_tot == 0) then
      why = 'bend with k1 + g g_tot = 0'
      return
    endif
  endif
  call emit_bend_offset (ele, .true.)
  call emit_bend_edge (ele, first_track_edge$)
  if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp / n_step, g)
  do i = 1, n_step
    if (b1 /= 0) then
      call emit (k_bendk, [step, g, dg, k1, k1 + g * g_tot, mr2, quarterings((k1 + g * g_tot) * step**2), &
              quarterings(k1 * step**2)])
    elseif (g == 0 .and. dg == 0) then
      call emit (k_drift, [step, mr2])
    elseif (g == 0) then
      why = 'bend with g = 0 and a field'
      return
    else
      call emit (k_bend, [step, g_tot, (g_tot - g) / g, cos(angle), sin(angle), sin(angle) / g_tot, &
              2 * sin(angle / 2)**2 / g_tot, &
                          step * g / g_tot, mr2])
    endif
    if (ix_mag > -1) call emit_mult (an, bn, merge(0.5_rp, 1.0_rp, i == n_step) / n_step, g)
  enddo
  call emit_bend_edge (ele, second_track_edge$)
  call emit_bend_offset (ele, .false.)

case (patch$)
  call emit_patch (ele, why)

! The element tilt is part of the multipoles here. knl and tn are what track1_bmad uses.
case (multipole$, ab_multipole$)
  call multipole_ele_to_kt (ele, .true., ix_mag, knl, tn)
  ksl = 0
  call multipole_kt_to_ab (knl, ksl, tn, an, bn)
  call emit_offset (ele, .true., .true.)
  ! with bends_reference the dipole part belongs to a bend of the reference orbit; else it is a kick like the others
  if (key == multipole$ .and. ix_mag > -1 .and. nint(ele%value(k0l_status$)) == bends_reference$) then
    if (knl(0) /= 0) call emit (k_k0l, [knl(0) * cos(tn(0)), knl(0) * sin(tn(0))])
    an(0) = 0
    bn(0) = 0
  endif
  if (any(an /= 0) .or. any(bn /= 0)) call emit_mult (an, bn, 1.0_rp)
  call emit_offset (ele, .false., .true.)

case (lcavity$)
  call emit_lcavity (ele, why)

case (wiggler$, undulator$)
  call emit_wiggler (ele, why)

case (crab_cavity$)               ! only as the drift it is without voltage
  call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
  call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
  if (ele%value(voltage$) /= 0 .or. ix_mag > -1 .or. ix_elec > -1) then
    why = 'crab cavity with voltage, multipoles or kicks'
    return
  endif
  call emit_offset (ele, .true.)
  if (len /= 0) call emit (k_drift, [len, mr2])
  call emit_offset (ele, .false.)

case default
  why = 'element type ' // trim(key_name(ele%key))
end select
if (why /= '') return
! track1's orbit_too_large. A bend's own two are left out
if (line%ns > ns0) line%s(line%ns)%lim = max(bmad_com%max_aperture_limit, 1e-30_rp)

if (rad) call emit_rad (ele, end_edge$, why)
if (why /= '') return
call emit_aperture (ele, second_track_edge$, why)

end subroutine one_ele

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function aux_take (n) result (ia)
!
! Reserves n places at the end of the aux array and returns the offset of the first.
!-

function aux_take (n) result (ia)

integer n, ia
real(c_double), allocatable :: tmp(:)

ia = line%naux
if (ia + n > size(line%aux)) then
  allocate (tmp(2 * (ia + n)))
  tmp(1:ia) = line%aux(1:ia)
  call move_alloc (tmp, line%aux)
endif
line%aux(ia+1:ia+n) = 0
line%naux = ia + n

end function aux_take

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_rk (ele, why)
!
! track1_runge_kutta, forward: offsets, then odeint_bmad's sequence of hard edge kicks and stretches of
! integration, which is taken from Bmad's own calc_next_fringe_edge. The field of the element (its own, or
! that of its one lord) goes into an aux block: see rk_field in bunch_engine_kern.inc.
!-

subroutine emit_rk (ele, why)

type (ele_struct), target :: ele
type (ele_struct), pointer :: fe
type (fringe_field_info_struct) finfo
type (coord_struct) o2
character(*) why
real(rp) len, p0c, mc2, mr2, beta_ref, beta0, s_off, s_body, s_edge, ds_tiny, c(19), s_mid, s_act, ds_carry, phi_mp
real(rp), allocatable :: blk(:), ap(:)
integer ia, iter, n_seg, n_stop, k_last
real(rp) stops(40)
logical fixed, cav_only, seen_field

why = ''
len = ele%value(l$)
p0c = ele%value(p0c$)
mc2 = mass_of(branch%param%particle)
mr2 = (mc2 / p0c)**2
beta_ref = p0c / ele%value(e_tot$)
if (ele%key == patch$) then
  why = 'patch with Runge-Kutta'
  return
endif
if (len <= 0) then
  why = 'Runge-Kutta element without positive length'
  return
endif
if (.not. ele%is_on) then
  why = 'Runge-Kutta element that is off'
  return
endif
if (ele%value(p0c_start$) /= p0c .and. ele%key /= lcavity$) then
  why = 'Runge-Kutta with a reference energy change'
  return
endif
fixed = ele%tracking_method == fixed_step_runge_kutta$

call field_ele (ele, fe, s_off, phi_mp, why)
if (why /= '') return
if (ele%n_lord_field /= 0 .or. fe%n_lord_field /= 0) then
  why = 'overlapping fields'
  return
endif
if (.not. fe%is_on) then
  why = 'Runge-Kutta element that is off'
  return
endif

call rk_field_block (ele, fe, s_off, .false., blk, why, 0.0_rp, phi_mp)
if (why /= '') return
if (bmad_com%aperture_limit_on) then
  allocate (ap(1))
  ap = 0
  call rk_apertures (ele, ele, ap, why)
  if (why /= '') return
  if (ap(1) > 0) then
    blk(22) = size(blk)
    blk = [blk, ap]
  endif
endif
ia = aux_take (size(blk))
line%aux(ia+1:ia+size(blk)) = blk
beta0 = track_beta0(ele)

c = 0
c(2) = merge(ele%value(ds_step$), bmad_com%init_ds_adaptive_tracking, fixed)
c(4) = mr2
if (ele%key == sbend$) c(5) = ele%value(g$)
c(6) = beta_ref / beta0 - 1
if (abs(c(6)) < 1d-14) c(6) = 0
c(7) = len
c(8) = merge(0, 1, fixed)
c(9) = bmad_com%rel_tol_adaptive_tracking
c(10) = bmad_com%abs_tol_adaptive_tracking
c(11) = len
c(12) = bmad_com%min_ds_adaptive_tracking
c(13) = bmad_com%fatal_ds_adaptive_tracking
c(14) = bmad_com%max_num_runge_kutta_step
if (fixed) c(14) = max(bmad_com%max_num_runge_kutta_step, 2 * nint(ele%value(num_steps$)))
ds_tiny = bmad_com%significant_length / 100
c(15) = ds_tiny
c(16) = bmad_com%max_aperture_limit
c(17) = 1d-9 * c_light * beta_ref
c(18) = c(10) * c_light * beta_ref
if (c(2) <= 0) then
  why = 'Runge-Kutta step is not positive'
  return
endif

if (ele%key == sbend$) then
  call emit_bend_offset (ele, .true.)
else
  call emit_offset (ele, .true.)
endif
! odeint_bmad: ele_reference_energy_correction at the first edge. The body is tracked at the final reference energy.
if (ele%value(p0c_start$) /= p0c) call emit (k_eref, [ele%value(p0c_start$) / p0c, (ele%value(p0c_start$) - p0c) / p0c])

o2 = orb
o2%location = upstream_end$
o2%direction = 1
o2%time_dir = 1
o2%s = ele%s_start
s_body = 0
n_seg = 0
! A cavity shorter than the element has stretches without any field around the active length. Bmad carries the
! step size through the edges. In a stretch without field the error estimate is zero and the steps follow from
! the lengths alone, so the step size handed to the active stretch is known here. After the active stretch
! there is no field left to integrate, and any step gives the same straight line.
cav_only = blk(18) > 0.5_rp .and. all(blk(1:17) == 0) .and. blk(20) == 0
seen_field = .false.
ds_carry = c(2)
call calc_next_fringe_edge (ele, s_edge, finfo, o2, .true.)
n_stop = 0
k_last = 0
do iter = 1, 100
  do
    if (.not. finfo%has_fringe .or. .not. associated(finfo%hard_ele)) exit
    if (s_body - s_edge < -ds_tiny) exit
    call emit_rk_edge (ele, finfo, why)
    if (why /= '') return
    if (finfo%particle_at == first_track_edge$) then
      finfo%hard_location = inside$
    else
      finfo%hard_location = exit_end$
    endif
    call calc_next_fringe_edge (ele, s_edge, finfo, o2)
    if (abs(s_body - len) > ds_tiny) then
      s_body = s_body + ds_tiny
      o2%s = o2%s + ds_tiny
    endif
  enddo
  if (s_body - len > -ds_tiny) exit
  ! an edge where nothing happens: the same stretch goes on
  if (k_last > 0 .and. line%ns == k_last .and. blk(18) < 0.5_rp) then
    if (n_stop == size(stops) / 2) then
      why = 'too many hard edges'
      return
    endif
    stops(2*n_stop+1:2*n_stop+2) = [s_body, s_edge]
    n_stop = n_stop + 1
    s_body = s_edge - 0.5_rp * ds_tiny
    o2%s = ele%s_start + s_body
    cycle
  endif
  if (n_stop > 0) call rk_stops (line%s(k_last), size(blk), stops(1:2*n_stop))
  n_stop = 0
  n_seg = n_seg + 1
  if (n_seg > 1 .and. .not. fixed .and. .not. cav_only) then
    why = 'adaptive Runge-Kutta with a hard edge inside the element'
    return
  endif
  c(1) = s_body
  c(3) = s_edge
  if (.not. fixed) c(2) = merge(bmad_com%init_ds_adaptive_tracking, ds_carry, seen_field)
  c(19) = 0                               ! em_field_calc: the cavity field exists inside the active length only
  if (blk(18) > 0.5_rp) then
    s_mid = (s_body + s_edge) / 2 + s_off
    s_act = (fe%value(l$) - fe%value(l_active$)) / 2
    if (s_mid >= s_act .and. s_mid <= s_act + fe%value(l_active$)) c(19) = 1
  endif
  call emit (k_rk, c, ia = ia)
  k_last = line%ns
  if (c(19) > 0.5_rp .or. .not. cav_only) then
    seen_field = .true.
  elseif (.not. fixed .and. .not. seen_field) then
    ds_carry = drift_carry (s_body, s_edge, ds_carry, c)
  endif
  s_body = s_edge - 0.5_rp * ds_tiny
  o2%s = ele%s_start + s_body
  if (iter == 100) then
    why = 'too many hard edges'
    return
  endif
enddo
if (n_stop > 0) call rk_stops (line%s(k_last), size(blk), stops(1:2*n_stop))

if (ele%key == sbend$) then
  call emit_bend_offset (ele, .false.)
else
  call emit_offset (ele, .false.)
endif

end subroutine emit_rk

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine field_ele (ele, fe, s_off, phi_mp, why)
!
! em_field_calc: a slave takes the field of its lord at the lord's s. fe: the element with the field, s_off: its s less that of
! ele. phi_mp: the phi0_multipass that Bmad adds for a bmad_standard cavity, that of the element one level below fe.
!-

subroutine field_ele (ele, fe, s_off, phi_mp, why)

type (ele_struct), target :: ele
type (ele_struct), pointer :: fe, slave, ele0
real(rp) s_off, phi_mp
character(*) why
integer lev, i, n_lord

why = ''
fe => ele
s_off = 0
phi_mp = ele%value(phi0_multipass$)
do lev = 1, 4                        ! a slice of a super slave of a multipass slave
  if (fe%field_calc /= refer_to_lords$) exit
  n_lord = 0
  slave => fe
  do i = 1, slave%n_lord
    ele0 => pointer_to_lord(slave, i)
    if (ele0%field_calc == no_field$) cycle
    n_lord = n_lord + 1
    fe => ele0
  enddo
  if (n_lord /= 1) then
    why = 'field of several lords'
    return
  endif
  phi_mp = slave%value(phi0_multipass$)
  if (fe%lord_status /= multipass_lord$) s_off = s_off + (slave%s_start - fe%s_start)
  if (fe%value(l$) > 0 .and. fe%s_start > fe%s) then
    why = 'lord wraps around the end of the lattice'
    return
  endif
enddo
if (fe%field_calc == refer_to_lords$) why = 'field of a lord too many levels up'

end subroutine field_ele

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function track_beta0 (ele) result (beta0)
!
! kick_vector_calc: the speed of the reference time.
!-

function track_beta0 (ele) result (beta0)

type (ele_struct), target :: ele
type (ele_struct), pointer :: ele0
real(rp) beta0

ele0 => ele
if ((ele%slave_status == slice_slave$ .or. ele%slave_status == super_slave$) .and. &
        .not. ele_has_constant_ds_dt_ref(ele)) ele0 => pointer_to_super_lord(ele)
if (ele0%value(delta_ref_time$) == 0) then
  beta0 = ele0%value(p0c$) / ele0%value(e_tot$)
else
  beta0 = ele0%value(l$) / (c_light * ele0%value(delta_ref_time$))
endif

end function track_beta0

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine rf_clock (ele, fe, s_off, s_trk, active_edge, freq, t0, ts)
!
! The time that sets the phase of the field of fe, for a particle with z = 0 at s of the block, as t0 + ts s (particle_rf_time,
! which is linear in s). The block's s is s_trk more than that of the tracked element ele, and s_off less than that of fe.
! t0 is in RF turns.
!-

subroutine rf_clock (ele, fe, s_off, s_trk, active_edge, freq, t0, ts)

type (ele_struct), target :: ele, fe
type (coord_struct) o
real(rp) s_off, s_trk, freq, t0, ts, t(2), s, beta0
logical active_edge
integer i

beta0 = track_beta0(ele)
o%species = branch%param%particle
o%beta = 0.5_rp
o%vec = 0
do i = 1, 2
  s = s_trk
  if (i == 2) s = s + ele%value(l$)
  o%t = ele%value(ref_time_start$) + (s - s_trk) / (beta0 * c_light)
  t(i) = particle_rf_time(o, fe, active_edge, s + s_off)
enddo
ts = (t(2) - t(1)) / ele%value(l$)
t0 = modulo2((t(1) - ts * s_trk) * freq, 0.5_rp) + lag_turns(freq)

end subroutine rf_clock

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine rk_apertures (ele, trk, ap, why)
!
! The apertures that odeint_bmad checks after every step inside ele (check_aperture_limit with in_between$), added to the kernel
! block ap of ap_out. trk: the element that is tracked, whose s the block goes by.
!-

recursive subroutine rk_apertures (ele, trk, ap, why)

type (ele_struct), target :: ele, trk
type (ele_struct), pointer :: lord
real(rp), allocatable :: ap(:), one(:)
character(*) why
integer i

if (ele%aperture_at == lord_defined$ .or. ele%aperture_type == lord_defined$) then
  do i = 1, ele%n_lord
    lord => pointer_to_lord(ele, i)
    if (lord%lord_status /= super_lord$) cycle
    if (lord%aperture_at == continuous$ .or. lord%aperture_at == wall_transition$) call rk_apertures (lord, trk, ap, why)
    if (why /= '') return
  enddo
  return
endif
if (ele%aperture_at == wall_transition$) then
  why = 'aperture_at = wall_transition or surface'
  return
endif
if (ele%aperture_at /= continuous$) return
call aperture_block (ele, trk, one, why)
if (why /= '' .or. .not. allocated(one)) return
if (.not. eng_covers (eng_aperture$, why)) return
ap(1) = ap(1) + 1
ap = [ap, one]

end subroutine rk_apertures

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine aperture_block (ele, trk, p, why)
!
! One aperture as ap_out takes it; not allocated if there is none.
!-

subroutine aperture_block (ele, trk, p, why)

type (ele_struct), target :: ele, trk
real(rp), allocatable :: p(:)
character(*) why
real(rp) c(13)
logical none

call flat_aperture (ele, c, none, why)
if (why /= '') return
if (ele%aperture_type == wall3d$) then
  call round_wall (ele, trk, p, why)
elseif (none) then
  return
elseif (nint(c(5)) == 2) then
  p = [2.0_rp, 10.0_rp, c(6:13)]
else
  p = [1.0_rp, 12.0_rp, c(6:11), c(1:4)]
endif

end subroutine aperture_block

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine round_wall (ele, trk, p, why)
!
! The wall of the lattice branch (wall3d_d_radius) over the element trk, if each section is one circle or
! ellipse about its centre.
!-

subroutine round_wall (ele, trk, p, why)

type (ele_struct), target :: ele, trk
type (wall3d_struct), pointer :: wall
type (wall3d_vertex_struct), pointer :: v
real(rp), allocatable :: p(:), q(:)
real(rp) s0, ds, s1, s2, far(5), sec(5), s_wrap
integer i, n, i1, i2, k
character(*) why
logical open

wall => pointer_to_wall3d(ele, 1, ds)
if (.not. associated(wall)) return
n = size(wall%section)
if (n == 0) return
s0 = trk%s_start - (ele%s_start - ds)               ! block s + s0 = s of the sections
s1 = s0
s2 = s0 + trk%value(l$)
open = branch%param%geometry == open$
i1 = 1
do i = 1, n
  if (wall%section(i)%s < s1) i1 = i
enddo
i2 = n
do i = n, 1, -1
  if (wall%section(i)%s > s2) i2 = i
enddo
allocate (q(0))
s_wrap = branch%param%total_length
far(2:5) = [0.0_rp, 0.0_rp, 1d10, 1d10]
do k = i1 - 1, i2 + 1
  i = k
  if (k < 1) i = n
  if (k > n) i = 1
  if ((k < 1 .or. k > n) .and. (open .or. wall%section(1)%type == wall_start$ .or. wall%section(n)%type == wall_end$)) cycle
  if (k < i1 .and. k >= 1 .or. k > i2 .and. k <= n) cycle
  associate (se => wall%section(i))
    if (any(se%p1_coef /= 0) .or. any(se%p2_coef /= 0)) then
      why = 'wall3d with a spline between sections'
      return
    endif
    if (se%patch_in_region) then
      why = 'wall3d across a patch'
      return
    endif
    if (size(se%v) /= 1) then
      why = 'wall3d section that is not one circle or ellipse'
      return
    endif
    v => se%v(1)
    if (v%radius_x <= 0 .or. v%radius_y < 0 .or. v%x0 /= 0 .or. v%y0 /= 0 .or. (v%tilt /= 0 .and. v%radius_y /= 0)) then
      why = 'wall3d section that is not one circle or ellipse'
      return
    endif
    sec = [se%s - s0, se%r0(1), se%r0(2), v%radius_x, merge(v%radius_x, v%radius_y, v%radius_y == 0)]
    if (k < 1) sec(1) = sec(1) - s_wrap
    if (k > n) sec(1) = sec(1) + s_wrap
    far(1) = sec(1)
    if (se%type == wall_start$) q = [q, far]         ! no wall between a wall_end and the next wall_start
    q = [q, sec]
    if (se%type == wall_end$) q = [q, far]
  end associate
enddo
p = [3.0_rp, 9.0_rp + size(q), 1.0_rp, 0.0_rp, 0.0_rp, 0.0_rp, 1.0_rp, 0.0_rp, size(q) / 5.0_rp, q]

end subroutine round_wall

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine rk_stops (sl, n, stops)
!
! Gives a Runge-Kutta slice the edges where it stops on its way, in a copy of its block of size n.
!-

subroutine rk_stops (sl, n, stops)

type (tslice) sl
real(rp) stops(:)
integer n, ia, ns

ns = size(stops)
ia = aux_take (n + ns)
line%aux(ia+1:ia+n) = line%aux(sl%ia+1:sl%ia+n)
line%aux(ia+n+1:ia+n+ns) = stops
line%aux(ia+23) = ns / 2
line%aux(ia+24) = n
sl%ia = ia

end subroutine rk_stops

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function drift_carry (s0, s_edge, ds0, c) result (dsn)
!
! The step that rk_seg (odeint_bmad) leaves for the next stretch after one without field, where every step is
! accepted with zero error and the next one is five times longer.
!-

function drift_carry (s0, s_edge, ds0, c) result (dsn)

real(rp) s0, s_edge, ds0, c(:), dsn, s, ds, dsv, dtry
integer n
logical hard

s = s0
dsn = ds0
dsv = 0
do n = 1, int(c(14))
  if (.not. (s - s_edge < -c(15))) return
  ds = dsn
  hard = .false.
  if (s + ds - s_edge > 0) then
    hard = .true.
    dsv = ds
    ds = s_edge - s - 0.5_rp * c(15)
  endif
  dtry = ds
  dsn = 5 * ds
  s = s + ds
  if (hard .and. abs(dsn) >= abs(dtry)) dsn = max(abs(dsv), abs(dsn))
  if (s + dsn - c(7) > 0) dsn = c(7) - s
  if (abs(dsn) < c(12)) dsn = c(12)
enddo

end function drift_carry

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_rk_edge (ele, finfo, why)
!
! apply_element_edge_kick at the edge that finfo points to.
!-

subroutine emit_rk_edge (ele, finfo, why)

type (ele_struct), target :: ele
type (ele_struct), pointer :: hard, lord, fe
type (fringe_field_info_struct) finfo
character(*) why
real(rp) at_sign, ks4, ae(0:n_pole_maxx), be(0:n_pole_maxx), beta_ref, t_shift, s_off, phi_mp, ds, s_act
real(rp), allocatable :: blk(:)
integer particle_at, physical_end, hfc, ix_elec, ia

hard => finfo%hard_ele
particle_at = finfo%particle_at
physical_end = exit_end$
if (particle_at == first_track_edge$) physical_end = entrance_end$
at_sign = -1
if (particle_at == first_track_edge$) at_sign = 1
hfc = hard%field_calc
if (hfc == refer_to_lords$) then
  lord => pointer_to_lord(hard, 1)
  hfc = lord%field_calc
endif
if (associated(apply_element_edge_kick_hook_ptr)) then
  why = 'edge kick hook'
  return
endif
if (hard%key /= solenoid$ .and. hard%key /= sol_quad$ .and. hard%key /= sad_mult$) then
  if (.not. at_this_ele_end(physical_end, nint(ele%value(fringe_at$)))) return
endif

if (hfc /= bmad_standard$ .and. hard%tracking_method /= bmad_standard$) then      ! p = p - q A at the edge of a field map
  call field_ele (hard, fe, s_off, phi_mp, why)
  if (why /= '') return
  call rk_field_block (hard, fe, s_off, .true., blk, why, 0.0_rp, phi_mp, finfo%s_edge_hard)
  if (why /= '') return
  if (blk(14) == 0) return                   ! a grid has a potential only where it has a longitudinal magnetic field
  ia = aux_take (size(blk))
  line%aux(ia+1:ia+size(blk)) = blk
  call emit (k_akick, [at_sign, finfo%s_edge_hard], ia = ia)
  return
endif

call multipole_ele_to_ab (hard, .false., ix_elec, ae, be, electric$)
if (ix_elec > -1) then
  why = 'electric multipoles'
  return
endif
select case (hard%key)
case (quadrupole$)
  call emit_quad_fringe (ele, particle_at, why)
case (sextupole$)
  call emit_hard_edge (ele, particle_at, 2, 0.5_rp * ele%value(k2$))
case (sbend$)
  select case (nint(ele%value(fringe_type$)))
  case (none$, basic_bend$, hard_edge_only$, full$)
    call emit_bend_edge (ele, particle_at)
  case default
    why = 'bend fringe_type ' // trim(fringe_type_name(nint(ele%value(fringe_type$))))
  end select
case (solenoid$, sol_quad$)
  ks4 = at_sign * charge_of(branch%param%particle) * hard%value(bs_field$) * c_light / (4 * ele%value(p0c$))
  if (ks4 /= 0) call emit (k_solf, [2 * ks4])
case (lcavity$, rfcavity$)
  if (.not. at_this_ele_end(physical_end, nint(hard%value(fringe_at$))) .or. hard%value(l$) == 0) return
  if (hfc /= bmad_standard$) then
    why = 'edge of a cavity whose field is not bmad_standard'
    return
  endif
  if (hard%value(coupler_strength$) /= 0) then
    why = 'cavity coupler kick'
    return
  endif
  ds = ele%s_start - hard%s_start
  call field_ele (hard, fe, s_off, phi_mp, why)
  if (why /= '') return
  ! A slice has edges where the element has none. Outside of the active length there is no field, and so no kick.
  s_act = finfo%s_edge_hard + at_sign * bmad_com%significant_length / 10 + s_off - (fe%value(l$) - fe%value(l_active$)) / 2
  if (s_act < 0 .or. s_act > fe%value(l_active$)) return
  call rk_field_block (ele, fe, s_off, .false., blk, why, ds, phi_mp)
  if (why /= '') return
  if (blk(18) < 0.5_rp) return
  ia = aux_take (size(blk))
  line%aux(ia+1:ia+size(blk)) = blk
  beta_ref = ele%value(p0c$) / ele%value(e_tot$)
  t_shift = 0                                ! in absolute time the field does not ask for z
  if (.not. absolute_time_tracking(fe)) t_shift = (ele%value(ref_time_start$) - hard%value(ref_time_start$)) - &
                                                  ds / (c_light * hard%value(p0c$) / hard%value(e_tot$))
  call emit (k_cavedge, [at_sign * beta_ref / 2, finfo%s_edge_hard + at_sign * bmad_com%significant_length / 10, &
                         (mass_of(branch%param%particle) / ele%value(p0c$))**2, beta_ref * c_light * t_shift], ia = ia)
case (sad_mult$, e_gun$, elseparator$, crab_cavity$, rf_bend$)
  why = 'edge of a '// trim(key_name(hard%key)) // ' with Runge-Kutta'
end select

end subroutine emit_rk_edge

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine rk_field_block (ele, fe, s_off, potential, blk, why, s_trk, phi_mp, s_edge)
!
! The field of fe as em_field_calc gives it in the body frame, as a kernel block. s_off is added to the
! s of the block to get that of fe; s_trk is what the block's s has more than that of the tracked element. With potential the
! block holds A_x, A_y in the place of B, for use at s_edge. phi_mp: see field_ele.
!-

subroutine rk_field_block (ele, fe, s_off, potential, blk, why, s_trk, phi_mp, s_edge)

use gen_gradients_mod
type (ele_struct), target :: ele, fe
type (gen_gradients_struct), pointer :: gg
real(rp) s_off, s_trk, phi_mp
real(rp), optional :: s_edge
logical potential
real(rp), allocatable :: blk(:), mb(:), tmp(:), acc(:)
character(*) why
real(rp) an(0:n_pole_maxx), bn(0:n_pole_maxx), ae(0:n_pole_maxx), be(0:n_pole_maxx)
real(rp) fa(20), len, rc, qc, s0, scale, norm, coef, p0c, beta_ref, g_left, d_res
real(rp) gval(3, 0:gg_coef_max_n$, 0:gg_coef_max_m$+1)
real(rp) kcoef(6, 0:gg_coef_max_pq$, 0:gg_coef_max_pq$), kbump(4:6, 0:gg_coef_max_pq$, 0:gg_coef_max_pq$)
real(rp) rf(8), l_act, s_act, phase, grad, kw, t0, ts
logical is_rf
integer ix_mag, ix_elec, n, i, j, m, im, ng, nt, stride, np, cp, key, o, pmax, kk, nb, ip, iq
integer cidx(3, 0:gg_coef_max_n$), coff(200), gidx(200, 0:gg_coef_max_m$+1), gdesc(2, 128), j_res, c_res

why = ''
fa = 0
is_rf = .false.
len = fe%value(l$)
p0c = ele%value(p0c$)
beta_ref = p0c / ele%value(e_tot$)
qc = charge_of(branch%param%particle)
rc = 0
if (charge_of(fe%ref_species) /= 0) rc = qc / charge_of(fe%ref_species)
allocate (blk(24))
blk = 0

select case (fe%field_calc)
case (bmad_standard$)
  if (potential) then
    why = 'potential of a bmad_standard field'
    return
  endif
  select case (fe%key)
  case (drift$, ecollimator$, rcollimator$, instrument$, monitor$, pipe$, thick_multipole$, hkicker$, vkicker$, kicker$, &
        sextupole$, octupole$)
  case (quadrupole$, sol_quad$, solenoid$)
    fa(13) = fe%value(ks$)
  case (lcavity$, rfcavity$)
    is_rf = .true.
  case (sbend$)
    if (nint(fe%value(exact_multipoles$)) /= off$ .and. fe%value(g$) /= 0) then
      why = 'bend with exact multipoles'
      return
    endif
  case default
    why = 'bmad_standard field of a ' // trim(key_name(fe%key))
    return
  end select
  ! The strength of the element itself, its multipoles and its kicks (in a bend with dg: the kernel takes By - g).
  call multipole_ele_to_ab (fe, .false., ix_mag, an, bn, magnetic$, include_kicks$)
  call multipole_ele_to_ab (fe, .false., ix_elec, ae, be, electric$)
  if (ix_elec > -1) then
    why = 'electric multipoles'
    return
  endif
  if (ix_mag > 5) then
    why = 'multipole order above 5'
    return
  endif
  do n = 0, ix_mag
    fa(2*n+1) = fa(2*n+1) + bn(n) / len
    fa(2*n+2) = fa(2*n+2) + an(n) / len
  enddo
  blk(1:13) = rc * fa(1:13)
  if (fe%key == sbend$) blk(1) = blk(1) + (rc - 1) * fe%value(g$)       ! the kernel takes By - g

  ! em_field_calc for a cavity. The phase of the field is omega t + phase with t from particle_rf_time.
  if (is_rf) then
    if (ix_mag > -1 .or. fe%value(hkick$) /= 0 .or. fe%value(vkick$) /= 0) then
      why = 'cavity with multipoles or kicks under Runge-Kutta'
      return
    endif
    if (fe%key == lcavity$) then
      if (fe%value(ks$) /= 0) then
        why = 'lcavity with solenoid'
        return
      endif
    endif
    l_act = fe%value(l_active$)
    if (fe%value(rf_frequency$) /= 0 .and. l_act > 0) then
      phase = twopi * (fe%value(phi0$) + fe%value(phi0_err$) + fe%value(phi0_autoscale$))
      if (.not. bmad_com%absolute_time_tracking) phase = phase + twopi * phi_mp
      if (fe%key == rfcavity$) phase = pi / 2 - phase
      grad = (e_accel_field(fe, gradient$) + gradient_shift_sr_wake(fe, branch%param)) / charge_of(fe%ref_species) * len / l_act
      kw = twopi * fe%value(rf_frequency$) / c_light
      s_act = (len - l_act) / 2
      call rf_clock (ele, fe, s_off, s_trk, .true., fe%value(rf_frequency$), t0, ts)
      rf(1) = kw
      rf(2) = qc * grad / (p0c * beta_ref)
      rf(3) = qc * grad / p0c
      rf(4) = s_off - s_act
      rf(5) = l_act
      rf(6) = modulo2(phase + twopi * t0, pi)
      rf(7) = twopi * fe%value(rf_frequency$) * ts
      rf(8) = kw / beta_ref
      if (nint(fe%value(cavity_type$)) == traveling_wave$) then
        blk(18) = 1
      elseif (nint(fe%value(longitudinal_mode$)) == 0) then
        blk(18) = 2
      elseif (nint(fe%value(longitudinal_mode$)) == 1) then
        blk(18) = 3
      else
        why = 'cavity longitudinal_mode'
        return
      endif
      blk(19) = size(blk)
      blk = [blk, rf]
    endif
  endif

case (fieldmap$)
  ! the kernel takes By - g
  g_left = 0
  if (fe%key == sbend$ .and. .not. potential) g_left = fe%value(g$)
  if (associated(fe%cylindrical_map) .or. associated(fe%cartesian_map)) then
    why = 'field map that is neither generalized gradients nor a grid'
    return
  endif
  if (.not. associated(fe%gen_gradients) .and. .not. associated(fe%grid_field)) then
    why = 'no field map'
    return
  endif
  if (fe%key == ac_kicker$ .and. associated(fe%grid_field)) then
    why = 'grid field of an ac_kicker'
    return
  endif
  if (associated(fe%gen_gradients)) then
    allocate (acc(0:4*16*16*128-1))
    do im = 1, size(fe%gen_gradients)
      gg => fe%gen_gradients(im)
      if (gg%field_type == magnetic$) then
        norm = qc * c_light / p0c
      else
        if (potential) cycle                 ! Bmad has no scalar potential for these maps: no kick at the edge
        norm = qc / (p0c * beta_ref)
      endif
      scale = norm * gg%field_scale * master_parameter_value(gg%master_parameter, fe)
      select case (gg%ele_anchor_pt)
      case (anchor_beginning$)
        s0 = 0
      case (anchor_center$)
        s0 = len / 2
      case (anchor_end$)
        s0 = len
      case default
        why = 'bad anchor point'
        return
      end select
      if ((fe%key == sbend$ .or. fe%key == rf_bend$) .and. fe%value(g$) /= 0 .and. gg%g_ref == 0) then
        why = 'straight field map in a bend'
        return
      endif
      if (size(gg%curve) > 200) then
        why = 'too many curves in a generalized gradient map'
        return
      endif
      cidx = 0
      stride = 0
      do j = 1, size(gg%curve)
        if (gg%curve(j)%m_max > 12) then
          why = 'generalized gradient derivative order above 12'
          return
        endif
        cidx(gg%curve(j)%kind, gg%curve(j)%n) = j
        coff(j) = stride
        stride = stride + 2 * gg%curve(j)%m_max + 2
      enddo
      ! What each function of the map (the derivative of order m of curve j) adds to the term x^p y^q of each
      ! component: Bmad's coefficients for that function at 1 and all others at 0. A function that adds nothing
      ! gets no place in the block.
      acc = 0
      gidx = 0
      ng = 0
      pmax = 0
      do j = 1, size(gg%curve)
        if (cidx(gg%curve(j)%kind, gg%curve(j)%n) /= j) cycle
        do m = 0, gg%curve(j)%m_max
          gval = 0
          gval(gg%curve(j)%kind, gg%curve(j)%n, m) = 1
          call gg_accumulate_coefs (gg%g_ref, gval, .not. potential, potential, kcoef, kbump)
          do cp = 1, merge(2, 3, potential)
            do ip = 0, gg_coef_max_pq$
              do iq = 0, gg_coef_max_pq$
                coef = kcoef(merge(cp + 3, cp, potential), ip, iq) * scale
                if (coef == 0) cycle
                if (gidx(j, m) == 0) then
                  if (ng == 128) then
                    why = 'too many generalized gradient functions'
                    return
                  endif
                  ng = ng + 1
                  gidx(j, m) = ng
                  gdesc(:, ng) = [coff(j) + m, 2 * gg%curve(j)%m_max + 1 - m]
                endif
                acc(cp + 4 * (ip + 16 * (iq + 16 * (gidx(j, m) - 1)))) = coef
                pmax = max(pmax, ip, iq)
              enddo
            enddo
          enddo
        enddo
      enddo
      ! By - g without cancellation in the kernel: the dipole function of the map, which carries g, is stored
      ! a second time with g taken off, and the constant term of By uses that copy.
      j_res = 0
      if (g_left /= 0 .and. gg%field_type == magnetic$ .and. ng < 128) then
        j = cidx(gg_b$, 1)
        if (j /= 0) then
          if (gidx(j, 0) /= 0) then
            kk = 2 + 4 * 16 * 16 * (gidx(j, 0) - 1)
            if (acc(kk) /= 0) then
              j_res = j
              c_res = stride
              stride = stride + 2 * gg%curve(j)%m_max + 2
              ng = ng + 1
              gdesc(:, ng) = [c_res, 2 * gg%curve(j)%m_max + 1]
              acc(2 + 4 * 16 * 16 * (ng - 1)) = acc(kk)
              d_res = g_left / acc(kk)
              acc(kk) = 0
              g_left = 0
            endif
          endif
        endif
      endif
      nt = count(acc /= 0)
      np = gg%iz1 - gg%iz0 + 1
      nb = 38 + 2 * ng + 2 * nt + np * stride
      if (nb > 16000000) then
        why = 'generalized gradient map too large'
        return
      endif
      allocate (mb(nb))
      mb = 0
      mb(1:12) = [real(rp) :: nt, ng, gg%iz0, gg%iz1, gg%dz, gg%r0(1), gg%r0(2), s_off - s0 - gg%r0(3), &
                  merge(0, 1, gg%field_type == magnetic$), stride, nb, pmax]
      do j = 0, 25
        mb(13 + j) = 1 / factorial(j)
      enddo
      do i = 1, ng
        mb(38 + 2*i - 1) = gdesc(1, i)
        mb(38 + 2*i) = gdesc(2, i)
      enddo
      o = 38 + 2 * ng
      do kk = 0, ubound(acc, 1)
        if (acc(kk) == 0) cycle
        mb(o + 1) = kk
        mb(o + 2) = acc(kk)
        o = o + 2
      enddo
      do i = gg%iz0, gg%iz1
        do j = 1, size(gg%curve)
          m = 2 * gg%curve(j)%m_max + 1
          mb(o + coff(j) + 1 : o + coff(j) + m + 1) = gg%curve(j)%deriv(i, 0:m)
        enddo
        if (j_res /= 0) then
          m = 2 * gg%curve(j_res)%m_max + 1
          mb(o + c_res + 1 : o + c_res + m + 1) = gg%curve(j_res)%deriv(i, 0:m)
          mb(o + c_res + 1) = mb(o + c_res + 1) - d_res
        endif
        o = o + stride
      enddo
      allocate (tmp(size(blk) + nb))
      tmp(1:size(blk)) = blk
      tmp(size(blk)+1:) = mb
      call move_alloc (tmp, blk)
      deallocate (mb)
      blk(14) = blk(14) + 1
    enddo
  endif
  if (associated(fe%grid_field)) then
    blk(21) = size(blk)
    do im = 1, size(fe%grid_field)
      if (potential) then
        call grid_potential_is_zero (fe, fe%grid_field(im), s_edge + s_off, why)
      else
        call grid_block (ele, fe, fe%grid_field(im), s_off, s_trk, mb, why)
      endif
      if (why /= '') return
      if (.not. allocated(mb)) cycle
      blk = [blk, mb]
      deallocate (mb)
      blk(20) = blk(20) + 1
    enddo
  endif

  blk(1) = blk(1) - g_left             ! whatever of g no map took

case default
  why = 'field_calc is ' // trim(field_calc_name(fe%field_calc))
end select

end subroutine rk_field_block

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine grid_block (ele, fe, gr, s_off, s_trk, g, why)
!
! One grid_field as grid_field in bunch_engine_kern.inc takes it (em_field_calc). Not allocated if there is no field in it.
!-

subroutine grid_block (ele, fe, gr, s_off, s_trk, g, why)

type (ele_struct), target :: ele, fe
type (grid_field_struct) gr
real(rp) s_off, s_trk
real(rp), allocatable :: g(:)
character(*) why
real(rp) sc(6), t0, ts, turns, p0c, beta_ref, qc, freq, z1, z2, len_g, zs
integer lo(3), hi(3), code(12), na, i, j, k, m, c, o, n_pt, iz
logical rz

p0c = ele%value(p0c$)
beta_ref = p0c / ele%value(e_tot$)
qc = charge_of(branch%param%particle)
rz = gr%geometry == rotationally_symmetric_rz$
if (.not. rz .and. gr%geometry /= xyz$) then
  why = 'geometry of a grid field'
  return
endif
if (gr%interpolation_order /= 1) then
  why = 'cubic interpolation of a grid field'
  return
endif
if ((fe%key == sbend$ .or. fe%key == rf_bend$) .and. fe%value(g$) /= 0 .and. .not. gr%curved_ref_frame) then
  why = 'straight field map in a bend'
  return
endif
if (gr%harmonic /= 0 .and. fe%value(rf_frequency$) == 0) then
  why = 'grid field with a harmonic but no frequency'
  return
endif
lo = lbound(gr%ptr%pt)
hi = ubound(gr%ptr%pt)
if (rz) hi(3) = lo(3)
if (any(hi(1:merge(2,3,rz)) - lo(1:merge(2,3,rz)) < 1)) then
  why = 'grid field with a single layer'
  return
endif

sc = gr%field_scale * master_parameter_value(gr%master_parameter, fe) * qc / p0c
select case (fe%key)
case (e_gun$, em_field$, lcavity$, rfcavity$)
  sc = sc * fe%value(field_autoscale$)
end select
sc(1:3) = sc(1:3) * c_light
sc(4:6) = sc(4:6) / beta_ref

! The components that are there: 2 m for the part in phase, 2 m + 1 for the other.
na = 0
do m = 0, 5
  do c = 0, 1
    if (c == 1 .and. gr%harmonic == 0) cycle
    if (sc(m+1) == 0) cycle
    if (.not. grid_has(gr, m, c, lo, hi)) cycle
    na = na + 1
    code(na) = 2 * m + c
  enddo
enddo
if (na == 0) return

iz = merge(2, 3, rz)
select case (gr%ele_anchor_pt)
case (anchor_beginning$)
  zs = s_off
case (anchor_center$)
  zs = s_off - fe%value(l$) / 2
case (anchor_end$)
  zs = s_off - fe%value(l$)
case default
  why = 'bad anchor point'
  return
end select
zs = zs - gr%r0(3)
! Bmad loses a particle that is more than the length of the grid away from its centre.
z1 = zs + s_trk
z2 = z1 + ele%value(l$)
len_g = (hi(iz) - lo(iz)) * gr%dr(iz)
t0 = (hi(iz) + lo(iz)) * gr%dr(iz) / 2
if (abs(z1 - t0) >= len_g .or. abs(z2 - t0) >= len_g) then
  why = 'element that reaches far beyond its grid field'
  return
endif

n_pt = product(hi - lo + 1)
if (real(n_pt, rp) * na > 1.6e7_rp) then
  why = 'grid field too large'
  return
endif
allocate (g(32 + n_pt * na))
g = 0
g(1) = merge(1, 2, rz)
g(2) = size(g)
g(3) = na
g(4:6) = [gr%r0(1), gr%r0(2), zs]
g(7:9) = 1
g(7:6+iz) = 1 / gr%dr(1:iz)
g(10:15) = [lo(1), hi(1), lo(2), hi(2), lo(3), hi(3)]
if (gr%harmonic /= 0) then            ! exp(-i 2 pi freq (t + t_ref))
  freq = fe%value(rf_frequency$)
  call rf_clock (ele, fe, s_off, s_trk, .false., freq, t0, ts)
  turns = fe%value(phi0$) + fe%value(phi0_err$) + gr%phi0_fieldmap
  select case (fe%key)
  case (e_gun$, em_field$, lcavity$, rfcavity$)
    turns = turns + fe%value(phi0_autoscale$)
  end select
  if (.not. bmad_com%absolute_time_tracking) turns = turns + fe%value(phi0_multipass$)
  if (fe%key == rfcavity$) turns = 0.25_rp - turns
  g(16) = twopi * modulo2(gr%harmonic * (t0 + turns), 0.5_rp)
  g(17) = twopi * gr%harmonic * freq * ts
  g(18) = twopi * gr%harmonic * freq / (c_light * beta_ref)
  g(19) = 1
endif
g(21:20+na) = code(1:na)
o = 32
do k = lo(3), hi(3)
  do j = lo(2), hi(2)
    do i = lo(1), hi(1)
      do c = 1, na
        m = code(c) / 2
        if (m < 3) then
          g(o+c) = grid_part(gr%ptr%pt(i,j,k)%b(m+1), code(c)) * sc(m+1)
        else
          g(o+c) = grid_part(gr%ptr%pt(i,j,k)%e(m-2), code(c)) * sc(m+1)
        endif
      enddo
      o = o + na
    enddo
  enddo
enddo

end subroutine grid_block

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function grid_part (f, code) result (r)
!
! The real part of a complex field value for an even code, else the imaginary part.
!-

function grid_part (f, code) result (r)

complex(rp) f
integer code
real(rp) r

r = real(f, rp)
if (mod(code, 2) == 1) r = aimag(f)

end function grid_part

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function grid_has (gr, m, c, lo, hi) result (yes)
!
! True if part c (real or imaginary) of field component m (0..2: B, 3..5: E) is nonzero somewhere in the
! index range lo..hi of the grid.
!-

function grid_has (gr, m, c, lo, hi) result (yes)

type (grid_field_struct) gr
integer m, c, i, j, k, lo(3), hi(3)
logical yes

yes = .true.
do k = lo(3), hi(3)
  do j = lo(2), hi(2)
    do i = lo(1), hi(1)
      if (m < 3) then
        if (grid_part(gr%ptr%pt(i,j,k)%b(m+1), c) /= 0) return
      else
        if (grid_part(gr%ptr%pt(i,j,k)%e(m-2), c) /= 0) return
      endif
    enddo
  enddo
enddo
yes = .false.

end function grid_has

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine grid_potential_is_zero (fe, gr, s, why)
!
! The edge of an element takes q A / p0c off the momenta. Bmad has A for an rz grid only: from its longitudinal
! magnetic field, whose integral over r the kernels do not have. An RF map has none.
!-

subroutine grid_potential_is_zero (fe, gr, s, why)

type (ele_struct), target :: fe
type (grid_field_struct) gr
real(rp) s, z
integer k, i, k3
character(*) why

if (gr%geometry /= rotationally_symmetric_rz$) return
z = s - gr%r0(3)
if (gr%ele_anchor_pt == anchor_center$) z = z - fe%value(l$) / 2
if (gr%ele_anchor_pt == anchor_end$) z = z - fe%value(l$)
k3 = lbound(gr%ptr%pt, 3)
do i = 0, 1
  k = floor(z / gr%dr(2)) + i
  if (k < lbound(gr%ptr%pt, 2) .or. k > ubound(gr%ptr%pt, 2)) cycle
  if (any(gr%ptr%pt(:,k,k3)%b(3) /= 0)) why = 'edge of a grid field inside a solenoid field'
enddo

end subroutine grid_potential_is_zero

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_quad_fringe (ele, particle_at, why)
!
! The quadrupole end kicks of apply_element_edge_kick: hard edge then soft edge going in, the reverse going out.
!-

subroutine emit_quad_fringe (ele, particle_at, why)

type (ele_struct) ele
integer particle_at, ft
character(*) why
real(rp) f1, f2

ft = nint(ele%value(fringe_type$))
if (ft == none$) return
if (.not. fringe_here(ele, orb, particle_at)) return
if (associated(ele%a_pole_elec)) then
  why = 'electric multipoles'
  return
endif
f1 = 0
f2 = 0
if (ft == soft_edge_only$ .or. ft == full$) then
  f1 = ele%value(k1$) * ele%value(fq1$)
  f2 = ele%value(k1$) * ele%value(fq2$)
  if (abs(f1) > 0.5_rp) then
    why = 'quadrupole soft edge too strong for the series'
    return
  endif
  if (particle_at == second_track_edge$) f1 = -f1
endif
if (particle_at == first_track_edge$) then
  if (ft == hard_edge_only$ .or. ft == full$) call emit_hard_edge (ele, particle_at, 1, ele%value(k1$))
  if (f1 /= 0 .or. f2 /= 0) call emit (k_sedge, [f1, f2])
else
  if (f1 /= 0 .or. f2 /= 0) call emit (k_sedge, [f1, f2])
  if (ft == hard_edge_only$ .or. ft == full$) call emit_hard_edge (ele, particle_at, 1, ele%value(k1$))
endif

end subroutine emit_quad_fringe

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_hard_edge (ele, particle_at, n, bp)
!
! hard_multipole_edge_kick for multipole order n of normal strength bp.
!-

subroutine emit_hard_edge (ele, particle_at, n, bp)

type (ele_struct) ele
integer particle_at, n, ft
real(rp) bp, c0

ft = nint(ele%value(fringe_type$))
if (ft /= hard_edge_only$ .and. ft /= full$) return
if (.not. fringe_here(ele, orb, particle_at)) return
c0 = bp / (4 * (n + 2))
if (particle_at == first_track_edge$) c0 = -c0
if (c0 /= 0) call emit (k_hedge, [c0, real(n, rp), real(n + 3, rp) / (n + 1)])

end subroutine emit_hard_edge

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function quarterings (w) result (nd)
!
! The number of argument quarterings that brings a focusing phase advance squared w into the range of
! the kernels' series (with room for off-momentum particles).
!-

function quarterings (w) result (nd)

real(rp) w, a, nd

a = abs(w)
nd = 0
do while (a > 0.5_rp)
  a = a / 4
  nd = nd + 1
enddo

end function quarterings

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine emit_offset (ele, set, no_tilt)
!
! offset_particle for a straight element, without the hkick/vkick part (those ride with the multipoles).
!-

subroutine emit_offset (ele, set, no_tilt)

type (ele_struct) ele
logical set, is_mis
logical, optional :: no_tilt
real(rp) tilt

if (.not. has_orientation_attributes(ele)) return
tilt = ele%value(tilt_tot$)
if (present(no_tilt) .or. ele%value(dispatch$) == no_misalignment$) tilt = 0
if (.not. set .and. tilt /= 0) call emit (k_tilt, [cos(tilt), -sin(tilt)])
call emit_misalign (ele, set, is_mis)
if (set .and. tilt /= 0) call emit (k_tilt, [cos(tilt), sin(tilt)])

end subroutine emit_offset

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_misalign (ele, set, is_mis)
!
! The offsets and pitches of offset_particle (and the roll and ref_tilt of a misaligned bend) at the face of the
! element, with the drift to the face of the body (forward tracking). The position comes from Bmad's
! ele_misalignment_transform. That is a rotation and a shift, so the point x = y = 0 and the rotation matrix
! give the whole map. is_mis: the element is misaligned (if not, nothing is emitted).
!-

subroutine emit_misalign (ele, set, is_mis)

type (ele_struct) ele
type (floor_position_struct) pos
logical set, is_mis
real(rp) lh, c(15)

lh = ele%value(l$) / 2
call ele_misalignment_transform (ele, set, 0.0_rp, 0.0_rp, merge(lh, -lh, set), .true., 1, pos, is_mis)
if (.not. is_mis) return
c(1:4) = [pos%w(1,1), pos%w(1,2), pos%w(2,1), pos%w(2,2)]
c(5:6) = pos%r(1:2)
! the drift to the face: s_target - s, with s_target = 0 going in and the length going out
c(7:9) = [-pos%w(3,1), -pos%w(3,2), merge(0.0_rp, 2 * lh, set) - pos%r(3)]
c(10:15) = [pos%w(1,1), pos%w(1,2), pos%w(1,3), pos%w(2,1), pos%w(2,2), pos%w(2,3)]
call emit (k_misalign, c)

end subroutine emit_misalign

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_mult (an, bn, scale, g)
!
! The multipole kick. Orders above 5 go to a kernel that takes any number of them. There x and y are in units of 1/128 m, since
! the coefficients of high orders can be out of the range of single precision in units of a meter.
!-

subroutine emit_mult (an, bn, scale, g)

real(rp) an(0:), bn(0:), scale, c(13)
real(rp), parameter :: r_scale = 128
real(rp), optional :: g
integer n, ia, nm

nm = max_nonzero(0, an, bn)
if (nm > 5) then
  ia = aux_take (2 * nm + 2)
  do n = 0, nm
    line%aux(ia+2*n+1) = scale * bn(n) / r_scale**n
    line%aux(ia+2*n+2) = scale * an(n) / r_scale**n
  enddo
  c(1:2) = [r_scale, 0.0_rp]
  if (present(g)) c(2) = g
  call emit (k_multn, c(1:2), ia = ia, ib = nm)
  return
endif
do n = 0, 5
  c(2*n+1) = scale * bn(n)
  c(2*n+2) = scale * an(n)
enddo
c(13) = 0
if (present(g)) c(13) = g
call emit (k_mult, c)

end subroutine emit_mult

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_bend_offset (ele, set)
!
! offset_particle for a bend (forward tracking), with its drift to the body's face.
!-

subroutine emit_bend_offset (ele, set)

type (ele_struct) ele
logical set, is_mis
real(rp) tlt

if (.not. ele%bookkeeping_state%has_misalign) return
call emit_misalign (ele, set, is_mis)
if (is_mis .or. ele%value(dispatch$) == no_misalignment$) return
tlt = ele%value(ref_tilt$)
if (tlt /= 0) call emit (k_tilt, [cos(tlt), merge(sin(tlt), -sin(tlt), set)])

end subroutine emit_bend_offset

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_patch (ele, why)
!
! track_a_patch (forward, no change of direction). Up to the end of the patch the momentum is in units of the
! reference at its start.
!-

subroutine emit_patch (ele, why)

type (ele_struct), target :: ele
character(*) why
real(rp) ww(3,3), xo, yo, zo, c(18), mc2, p0c, p0c_start, beta_start

if (ele%value(upstream_coord_dir$) /= 1 .or. ele%value(downstream_coord_dir$) /= 1) then
  why = 'reflection patch'
  return
endif
if (ele%field_calc == custom$) then
  why = 'custom patch'
  return
endif
xo = ele%value(x_offset$)
yo = ele%value(y_offset$)
zo = ele%value(z_offset$)
call mat_make_unit (ww)
if (ele%value(x_pitch$) /= 0 .or. ele%value(y_pitch$) /= 0 .or. ele%value(tilt$) /= 0) &
  call floor_angles_to_w_mat (ele%value(x_pitch$), ele%value(y_pitch$), ele%value(tilt$), w_mat_inv = ww)
mc2 = mass_of(branch%param%particle)
p0c = ele%value(p0c$)
p0c_start = ele%value(p0c_start$)
beta_start = p0c_start / ele%value(e_tot_start$)
c(1:4) = [ww(1,1), ww(1,2), ww(2,1), ww(2,2)]
c(5) = -(ww(1,1) * xo + ww(1,2) * yo + ww(1,3) * zo)
c(6) = -(ww(2,1) * xo + ww(2,2) * yo + ww(2,3) * zo)
c(7:8) = [-ww(3,1), -ww(3,2)]
c(9) = ww(3,1) * xo + ww(3,2) * yo + ww(3,3) * zo - ele%value(l$)
c(10:15) = [ww(1,1), ww(1,2), ww(1,3), ww(2,1), ww(2,2), ww(2,3)]
c(16) = ele%value(l$)
c(17) = (mc2 / p0c_start)**2
c(18) = c_light * ele%value(t_offset$) * beta_start
! The reference particle has the final reference energy all the way.
if (p0c /= p0c_start) c(18) = c(18) + ele%value(l$) * (beta_start * ele%value(e_tot$) / p0c - 1)
call emit (k_patch, c)
if (p0c /= p0c_start) call emit (k_eref, [p0c_start / p0c, (p0c_start - p0c) / p0c])

end subroutine emit_patch

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine emit_bend_edge (ele, particle_at)
!
! The fringe kick of a bend at one end (particle_at = first_track_edge$ or second_track_edge$), as Bmad's
! bend_edge_kick.
!-

subroutine emit_bend_edge (ele, particle_at)

type (ele_struct) ele
integer particle_at
real(rp) e, fint_gap, g_tot, tan_e, sec_e, sin_e, c_b, k1

if (nint(ele%value(fringe_type$)) == none$) return
if (.not. fringe_here(ele, orb, particle_at)) return
g_tot = ele%value(g$) + ele%value(dg$)
k1 = ele%value(k1$)
if (particle_at == first_track_edge$) then
  e = ele%value(e1$)
  fint_gap = ele%value(fint$) * ele%value(hgap$)
  c_b = g_tot / 2
else
  e = ele%value(e2$)
  fint_gap = ele%value(fintx$) * ele%value(hgapx$)
  c_b = -g_tot / 2
endif
if (nint(ele%value(fringe_type$)) == full$) then      ! the edge of the gradient is outside of the exact dipole edge
  if (particle_at == first_track_edge$ .and. k1 /= 0) call emit_hard_edge (ele, particle_at, 1, k1)
  call emit (k_xfringe, [merge(1.0_rp, 0.0_rp, particle_at == first_track_edge$), g_tot, 2 * c_b, 4 * c_b * fint_gap, sin(e), &
          cos(e)])
  if (particle_at == second_track_edge$ .and. k1 /= 0) call emit_hard_edge (ele, particle_at, 1, k1)
  return
endif
if (nint(ele%value(fringe_type$)) == hard_edge_only$) fint_gap = 0
sin_e = sin(e)
tan_e = sin_e / cos(e)
sec_e = 1 / cos(e)
call emit (k_bfringe, [g_tot * tan_e, fint_gap * g_tot**2 * sec_e**3 * (1 + sin_e**2), &
        (4 * k1 * tan_e - g_tot**2 * tan_e**3) / 12, &
                       (-4 * k1 * tan_e + g_tot**2 * tan_e * sec_e**2) / 4, c_b * tan_e**2, -c_b * sec_e**2, -2 * c_b * tan_e**2])

end subroutine emit_bend_edge

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_lcavity (ele, why)
!
! The stair-step model of track_a_lcavity: per step a drift, [entrance fringe], a ponderomotive half
! kick, the energy kick with the reference-energy step, a ponderomotive half kick, [exit fringe].
! ele may be a slice: the steps are its lord's, and the slice covers part of them.
!-

subroutine emit_lcavity (ele, why)

type (ele_struct), target :: ele
type (ele_struct), pointer :: lord
character(*) why
type (rf_stair_step_struct), pointer :: st
real(rp) an(0:n_pole_maxx), bn(0:n_pole_maxx), mc2, cphi, sphi, kz, v_amp, grad, l_act, ds, p0, p1, pe, pond, tail, s_now, s_end
real(rp), allocatable :: phi(:)
integer ix_mag, ix_elec, nn, i, i0, i1, ia, j, ka, kb
logical standing

lord => pointer_to_super_lord(ele)
if (.not. associated(lord%rf)) then
  why = 'lcavity without rf steps'
  return
endif
if (.not. allocated(lord%rf%steps)) then
  why = 'lcavity without rf steps'
  return
endif
if (lord%value(ks$) /= 0) then
  why = 'lcavity with solenoid'
  return
endif
if (lord%value(coupler_strength$) /= 0) then
  why = 'lcavity coupler kick'
  return
endif
if (lord%value(rf_frequency$) == 0) then
  why = 'lcavity with zero frequency'
  return
endif
if (ele%value(l$) == 0) then
  why = 'zero length lcavity'
  return
endif
call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
call multipole_ele_to_ab (ele, .false., ix_elec, an, bn, electric$)
if (ix_mag > -1 .or. ix_elec > -1) then
  why = 'lcavity with multipoles or kicks'
  return
endif

mc2 = mass_of(branch%param%particle)
nn = ubound(lord%rf%steps, 1) - 1
call lcavity_phases (lord, phi)
cphi = cos(phi(0))
sphi = sin(phi(0))
kz = twopi * lord%value(rf_frequency$) / c_light
l_act = lord%value(l_active$)
grad = 0
if (l_act /= 0) grad = lord%value(voltage_tot$) * lord%value(field_autoscale$) / l_act
standing = (nint(lord%value(cavity_type$)) /= traveling_wave$) .and. l_act /= 0

s_now = ele%s_start - lord%s_start
s_end = ele%s - lord%s_start
i0 = ele_rf_step_index(ele%value(E_tot_start$), s_now, lord)
i1 = ele_rf_step_index(ele%value(E_tot$), s_end, lord)
if (i0 < 0 .or. i1 < 0) then
  why = 'lcavity step bookkeeping'
  return
endif

call emit_offset (ele, .true.)
st => lord%rf%steps(i0)
pe = st%p0c
if (i0 == i1) then
  ds = s_end - s_now
  s_now = s_end
else
  ds = st%s - s_now
  s_now = st%s
endif
if (ds /= 0) call emit (k_drift, [ds, (mc2 / pe)**2])
if (i0 == 0 .and. s_now == st%s .and. l_act /= 0) then
  if (fringe_here(lord, orb, first_track_edge$)) call emit (k_cfringe, [kz, cphi, sphi, 0.5_rp * grad / pe, (mc2 / pe)**2, &
          mc2 / pe])
endif

! The energy kicks i0 ... i1-1, each with the drift behind it. One slice takes the kicks that share a phase: all of them
! in relative time, and in absolute time one at a time.
p1 = pe
tail = 0
ka = i0
do while (ka < i1)
  kb = ka
  do while (kb + 1 < i1)
    if (abs(phi(kb+1) - phi(ka)) > 1d-13) exit
    kb = kb + 1
  enddo
  cphi = cos(phi(ka))
  sphi = sin(phi(ka))
  pe = lord%rf%steps(ka)%p0c
  ia = aux_take (8 * (kb - ka + 1))
  do i = ka, kb
    st => lord%rf%steps(i)
    p0 = st%p0c
    p1 = st%p1c
    if (i + 1 == i1) then
      ds = s_end - s_now
      s_now = s_end
    else
      ds = lord%rf%steps(i+1)%s - s_now
      s_now = lord%rf%steps(i+1)%s
    endif
    ! the exit fringe comes right after the last kick
    if (i == nn) then
      tail = ds
      ds = 0
    endif
    v_amp = (lord%value(voltage$) + lord%value(voltage_err$)) * st%scale * lord%value(field_autoscale$)
    pond = 0
    if (standing) pond = grad**2 * l_act / (16 * nint(lord%value(n_rf_steps$)))
    j = ia + 8 * (i - ka)
    line%aux(j+1:j+8) = [v_amp / pe, (v_amp * cphi - (st%E_tot1 - st%E_tot0)) / pe, pe / p1, st%E_tot1 / p1, (mc2 / p1)**2, ds, &
                         merge(pond, 0.0_rp, i /= 0) / (p0 * pe), merge(pond, 0.0_rp, i /= nn) / (p1 * pe)]
  enddo
  call emit (k_cavity, [kz, cphi, sphi, pe / p1, (mc2 / pe)**2, lord%rf%steps(ka)%E_tot0 / pe], ia = ia, ib = kb - ka + 1)
  ka = kb + 1
enddo

cphi = cos(phi(nn))
sphi = sin(phi(nn))
if (i1 >= nn .and. s_now - tail == lord%rf%steps(nn)%s .and. l_act /= 0) then
  p1 = lord%rf%steps(nn)%p1c
  if (fringe_here(lord, orb, second_track_edge$)) call emit (k_cfringe, [kz, cphi, sphi, -0.5_rp * grad / p1, (mc2 / p1)**2, &
          mc2 / p1])
endif
if (tail /= 0) call emit (k_drift, [tail, (mc2 / p1)**2])
call emit_offset (ele, .false.)

end subroutine emit_lcavity

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine lcavity_phases (lord, phi)
!
! The RF phase of a particle with z = 0 at each step of a cavity (this_rf_phase of track_a_lcavity).
!-

subroutine lcavity_phases (lord, phi)

type (ele_struct), target :: lord
type (ele_struct), pointer :: mlord
real(rp), allocatable :: phi(:)
real(rp) t
integer i, nn

nn = ubound(lord%rf%steps, 1) - 1
allocate (phi(0:nn))
if (.not. absolute_time_tracking(lord)) then
  phi = twopi * (lord%value(phi0$) + lord%value(phi0_err$) + lord%value(phi0_multipass$) + lag_turns(lord%value(rf_frequency$)))
  return
endif
! In absolute time the field runs with the clock, so the time the reference particle of this pass takes to a step counts
! against the step's nominal time, which is that of the multipass lord.
mlord => lord
if (lord%slave_status == multipass_slave$) mlord => pointer_to_lord(lord, 1)
t = 0
do i = 0, nn
  associate (st => lord%rf%steps(i))
    t = t + (st%s - st%s0) * st%E_tot0 / (st%p0c * c_light)
    phi(i) = twopi * (lord%value(phi0$) + lord%value(phi0_err$) + &
                      clock_turns(lord, lord%value(rf_frequency$), &
                              t - mlord%rf%steps(i)%time) + lag_turns(lord%value(rf_frequency$)))
  end associate
enddo

end subroutine lcavity_phases

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function clock_turns (ele, freq, dt) result (turns)
!
! The clock as Bmad's cavities read it in absolute time, for the reference particle at the start of cavity ele plus dt, in RF
! turns: the time since the first pass began (since the start of the lattice without absolute_time_ref_shift).
!-

function clock_turns (ele, freq, dt) result (turns)

type (ele_struct), target :: ele
type (ele_pointer_struct), allocatable :: chain(:)
real(rp) freq, dt, turns, t0
integer ix_pass, n_links

t0 = 0
if (bmad_com%absolute_time_ref_shift) then
  t0 = ele%value(ref_time_start$)
  call multipass_chain (ele, ix_pass, n_links, chain)
  if (ix_pass > 1) t0 = chain(1)%ele%value(ref_time_start$)
endif
turns = modulo2((ele%value(ref_time_start$) - t0) * freq, 0.5_rp) + dt * freq

end function clock_turns

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function lag_turns (freq) result (turns)
!
! What the bunch's own time offset (eng_t_bunch) is in RF turns.
!-

function lag_turns (freq) result (turns)

real(rp) freq, turns

turns = modulo2(eng_t_bunch * freq, 0.5_rp)

end function lag_turns

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function rf_lord (ele) result (lord)
!
! The cavity that a slice or a superimposed-on piece belongs to.
!-

function rf_lord (ele) result (lord)

type (ele_struct), target :: ele
type (ele_struct), pointer :: lord
integer i

lord => ele
if (ele%slave_status /= super_slave$ .and. ele%slave_status /= slice_slave$) return
do i = 1, ele%n_lord
  lord => pointer_to_lord(ele, i)
  select case (lord%key)
  case (crab_cavity$, e_gun$, rfcavity$, lcavity$, rf_bend$)
    exit
  end select
enddo

end function rf_lord

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine emit_wiggler (ele, why)
!
! A wiggler or undulator with bmad_standard tracking (planar or helical model), as Bmad's track_a_wiggler.
! why is set if the element is not covered.
!-

subroutine emit_wiggler (ele, why)

type (ele_struct), target :: ele
type (ele_struct), pointer :: field_ele
character(*) why
real(rp) an(0:n_pole_maxx), bn(0:n_pole_maxx), ae(0:n_pole_maxx), be(0:n_pole_maxx), len, kz, factor, mc2, k1x, k1y, step, f_osc
integer ix_mag, ix_elec, n_step, i
logical helical

field_ele => pointer_to_field_ele(ele, 1)
helical = (field_ele%field_calc == helical_model$)
if (field_ele%field_calc /= planar_model$ .and. .not. helical) then
  why = 'wiggler field_calc is not planar_model or helical_model'
  return
endif
if (ele%value(l_period$) == 0) then
  why = 'wiggler without l_period'
  return
endif
call multipole_ele_to_ab (ele, .false., ix_mag, an, bn, magnetic$, include_kicks$)
call multipole_ele_to_ab (ele, .false., ix_elec, ae, be, electric$)
if (ix_elec > -1) then
  why = 'electric multipoles'
  return
endif
len = ele%value(l$)
mc2 = mass_of(branch%param%particle)
kz = twopi / ele%value(l_period$)
factor = 0.5_rp * (c_light * ele%value(b_max$) / ele%value(p0c$))**2
if (helical) then
  k1x = -factor
  k1y = -factor
else
  k1x = factor * (ele%value(kx$) / kz)**2
  k1y = -factor * (kz**2 + ele%value(kx$)**2) / kz**2
endif
f_osc = (kz * ele%value(osc_amplitude$))**2 / merge(2, 4, helical)

! Bmad takes the steps of ds_step only if there are multipoles.

n_step = 1
if (ix_mag > -1) n_step = max(nint(len / ele%value(ds_step$)), 1)
step = len / n_step
call emit_offset (ele, .true.)
if (ix_mag > -1) call emit_mult (an, bn, 0.5_rp / n_step)
do i = 1, n_step
  call emit (k_wig, [step, k1x, k1y, kz**2, step * f_osc, (mc2 / ele%value(p0c$))**2, quarterings(k1y * step**2), &
                     merge(1.0_rp, 0.0_rp, helical)])
  if (ix_mag > -1) call emit_mult (an, bn, merge(0.5_rp, 1.0_rp, i == n_step) / n_step)
enddo
call emit_offset (ele, .false.)

end subroutine emit_wiggler

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_rad (ele, edge, why)
!
! Bmad's radiation map for one end of the element: 84 constants in aux, with Bmad's switches folded in.
!-

subroutine emit_rad (ele, edge, why)

type (ele_struct), target :: ele
integer edge, i, ia
character(*) why
type (rad_map_struct) rm
real(rp) rr
real(c_double), allocatable :: tmp(:)
logical err

err = .false.
if (.not. associated(ele%rad_map) .or. ele%slave_status == slice_slave$) then      ! as track1_bunch_hom does for a slice
  call radiation_map_setup (ele, err)
elseif (ele%rad_map%stale) then
  call radiation_map_setup (ele, err)
endif
if (err .or. .not. associated(ele%rad_map)) then
  why = 'no radiation map'
  return
endif
if (edge == start_edge$) then
  rm = ele%rad_map%rm0
else
  rm = ele%rad_map%rm1
endif
ia = line%naux
if (ia + 84 > size(line%aux)) then
  allocate (tmp(2 * (ia + 84)))
  tmp(1:ia) = line%aux(1:ia)
  call move_alloc (tmp, line%aux)
endif
line%aux(ia+1:ia+84) = 0
rr = bmad_com%synch_rad_scale
if (bmad_com%radiation_damping_on) then
  do i = 1, 6
    line%aux(ia+6*(i-1)+1:ia+6*i) = rr * rm%damp_dmat(i,:)
  enddo
  line%aux(ia+37:ia+42) = rm%ref_orb
  if (.not. bmad_com%radiation_zero_average) line%aux(ia+43:ia+48) = rr * rm%xfer_damp_vec
endif
if (bmad_com%radiation_fluctuations_on) then
  do i = 1, 6
    line%aux(ia+48+6*(i-1)+1:ia+48+6*i) = rr * rm%stoc_mat(i,:)
  enddo
endif
line%naux = ia + 84
line%n_rad = line%n_rad + 1
call emit (k_rad, ia = ia, ib = line%n_rad)

end subroutine emit_rad

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine emit_aperture (ele, edge, why, slave)
!
! check_aperture_limit at one edge of the element, without its orbit_too_large test: that is made
! once per element, with the last slice of the body. A super slave of several lords takes the aperture of each
! lord whose end is here.
!-

recursive subroutine emit_aperture (ele, edge, why, slave)

type (ele_struct), target :: ele
type (ele_struct), optional, target :: slave
type (ele_struct), pointer :: lord, at
integer edge, i, physical_end
character(*) why
real(rp) c(13), s_here
real(rp), allocatable :: p(:), one(:)
integer ia
logical none

if (.not. bmad_com%aperture_limit_on) return
! the element whose edge the particle is at
at => ele
if (present(slave)) at => slave
s_here = at%s_start
if (edge == second_track_edge$) s_here = at%s

if (ele%aperture_at == lord_defined$ .or. ele%aperture_type == lord_defined$) then
  do i = 1, ele%n_lord
    lord => pointer_to_lord(ele, i)
    if (lord%lord_status /= super_lord$) cycle
    if (s_here == lord%s_start) then
      physical_end = entrance_end$
      if (lord%orientation == -1) physical_end = exit_end$
    elseif (s_here == lord%s) then
      physical_end = exit_end$
      if (lord%orientation == -1) physical_end = entrance_end$
    else
      physical_end = in_between$
    endif
    if (.not. lord_edge_aligned (ele, physical_end, &
            lord) .and. lord%aperture_at /= continuous$ .and. lord%aperture_at /= wall_transition$) cycle
    call emit_aperture (lord, edge, why, at)
    if (why /= '') return
  enddo
  return
endif

if (ele%orientation /= 1) then
  why = 'aperture of a reversed element'
  return
endif
physical_end = entrance_end$
if (edge == second_track_edge$) physical_end = exit_end$
if (.not. at_this_ele_end (physical_end, ele%aperture_at)) return
if (ele%aperture_type == wall3d$) then
  allocate (p(1))
  p = 1
  call round_wall (ele, at, one, why)
  if (why /= '' .or. .not. allocated(one)) return
  if (.not. eng_covers (eng_aperture$, why)) return
  p = [p, one]
  ia = aux_take (size(p))
  line%aux(ia+1:ia+size(p)) = p
  call emit (k_wall, [merge(0.0_rp, at%value(l$), edge == first_track_edge$)], ia = ia)
  return
endif
call flat_aperture (ele, c, none, why, s_here - ele%s_start)
if (why /= '' .or. none) return
if (.not. eng_covers (eng_aperture$, why)) return
call emit (k_aper, c)

end subroutine emit_aperture

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine flat_aperture (ele, c, none, why, s_rel)
!
! A rectangular or elliptical aperture as the constants of a k_aper slice. none: it has no limits (or is a wall).
! s_rel: where the aperture is, from the upstream end of the element. Without it the aperture is one for any
! place in the element.
!-

subroutine flat_aperture (ele, c, none, why, s_rel)

type (ele_struct) ele
type (floor_position_struct) pos
character(*) why
real(rp), optional :: s_rel
real(rp) lim(4), c(13), rx(3), ry(3), lh, tilt, wx, wy, x0, y0
logical none, moved

none = .true.
c = 0
lim = [ele%value(x1_limit$), ele%value(x2_limit$), ele%value(y1_limit$), ele%value(y2_limit$)]
select case (ele%key)
case (ecollimator$, rcollimator$)
  if (ele%value(px_aperture_width2$) /= 0 .or. ele%value(py_aperture_width2$) /= 0 .or. ele%value(z_aperture_width2$) /= 0 .or. &
      ele%value(pz_aperture_width2$) /= 0) then; why = 'collimator with a momentum or z aperture'; return; endif
end select
if (all(lim == 0) .or. ele%aperture_type == wall3d$) return
none = .false.
select case (ele%aperture_at)
case (wall_transition$, surface$)
  why = 'aperture_at = wall_transition or surface'
  return
end select

! The aperture moves with the element: what offset_particle (set, at this s, no drift) does to x and y. In a
! straight element that is a rotation and a shift. In a misaligned bend it is not, so that goes to Bmad.
c = 0
c(6) = 1
c(10) = 1
moved = .false.
if (ele%offset_moves_aperture) then
  if (ele%key == sbend$ .or. ele%key == rf_bend$) then
    if (any(ele%value([x_offset_tot$, y_offset_tot$, z_offset_tot$, x_pitch_tot$, y_pitch_tot$, roll_tot$, &
                       ref_tilt_tot$]) /= 0)) then
      why = 'aperture that moves with a misaligned bend'
      return
    endif
  elseif (has_orientation_attributes(ele)) then
    if (.not. present(s_rel) .and. (ele%value(x_pitch_tot$) /= 0 .or. ele%value(y_pitch_tot$) /= 0)) then
      why = 'aperture inside a pitched element that moves with it'
      return
    endif
    lh = ele%value(l$) / 2
    call ele_misalignment_transform (ele, set$, 0.0_rp, 0.0_rp, lh - real_option(lh, s_rel), .false., 1, pos, moved)
    if (moved) then
      c(6:8) = [pos%w(1,1), pos%w(1,2), pos%r(1)]
      c(9:11) = [pos%w(2,1), pos%w(2,2), pos%r(2)]
    endif
    tilt = 0
    if (ele%key == ecollimator$ .or. ele%key == rcollimator$) tilt = ele%value(tilt_tot$)
    if (ele%value(dispatch$) == no_misalignment$) tilt = 0
    if (tilt /= 0) then
      moved = .true.
      rx = c(6:8)
      ry = c(9:11)
      c(6:8) = cos(tilt) * rx + sin(tilt) * ry
      c(9:11) = cos(tilt) * ry - sin(tilt) * rx
    endif
  endif
endif

select case (ele%aperture_type)
case (rectangular$, auto_aperture$)
  where (lim == 0) lim = 1d30
  c(1:4) = lim
  c(5) = merge(1, 0, moved)
case (elliptical$)
  if ((lim(1) == 0 .neqv. lim(2) == 0) .or. (lim(3) == 0 .neqv. lim(4) == 0)) then
    why = 'elliptical aperture with a limit missing'
    return
  endif
  wx = (lim(2) + lim(1)) / 2
  x0 = (lim(2) - lim(1)) / 2
  wy = (lim(4) + lim(3)) / 2
  y0 = (lim(4) - lim(3)) / 2
  if (wx == 0) wx = bmad_com%max_aperture_limit
  if (wy == 0) wy = bmad_com%max_aperture_limit
  wx = max(wx, 0.0_rp)
  wy = max(wy, 0.0_rp)
  if (wx == 0 .or. wy == 0) then
    why = 'elliptical aperture of zero width'
    return
  endif
  c(8) = c(8) - x0
  c(11) = c(11) - y0
  c(12) = 1 / wx
  c(13) = 1 / wy
  c(5) = 2
case default
  why = 'aperture_type ' // trim(aperture_type_name(ele%aperture_type))
  return
end select

end subroutine flat_aperture

end subroutine eng_compile

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine gauss_table (t)
!
! The inverse normal distribution on eng_ngt intervals of the uniform variate, scaled so that linear
! interpolation of the table has unit variance.
!-

subroutine gauss_table (t)

real(c_double) t(0:eng_ngt), p, lo, hi, mid, var
integer i, j

do i = 0, eng_ngt
  p = real(i, rp) / eng_ngt
  p = min(max(p, 0.25_rp / eng_ngt), 1 - 0.25_rp / eng_ngt)
  lo = -10
  hi = 10
  do j = 1, 80
    mid = (lo + hi) / 2
    if (0.5_rp * erfc(-mid / sqrt(2.0_rp)) < p) then
      lo = mid
    else
      hi = mid
    endif
  enddo
  t(i) = (lo + hi) / 2
enddo
var = 0
do i = 1, eng_ngt
  var = var + (t(i-1)**2 + t(i-1) * t(i) + t(i)**2) / 3
enddo
t = t / sqrt(var / eng_ngt)

end subroutine gauss_table

end module
