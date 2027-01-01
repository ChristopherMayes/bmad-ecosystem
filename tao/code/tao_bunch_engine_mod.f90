!+
! Beam tracking in Tao with the bunch engine of Bmad (bmad/bunch_engine): used if s%global%bunch_engine is not "standard".
!-
module tao_bunch_engine_mod

use tao_interface
use bunch_engine_mod
use bunch_engine_csr_mod, only: csr_fall_name
use beam_utils, only: calc_bunch_params
use beam_file_io, only: write_beam_file
use wake_mod, only: zero_lr_wakes_in_lat

implicit none

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine tao_engine_beam_track (u, tao_lat, ix_branch, beam, calc_ok, done)
!
! Does the work of tao_beam_track with the kernels. The particles stay in the arrays of the kernels (on the
! device) from one place where Tao wants the particles themselves (saved_at, dump_at, the end of tracking) to
! the next. The bunch parameters that Tao keeps for every element, and those of the comb (comb_ds_save), come from moments
! taken there.
!
! Elements the kernels do not handle are tracked by Bmad's track1_bunch.
!
! Input:
!   u, tao_lat, ix_branch, beam   -- See tao_beam_track.
!
! Output:
!   beam      -- beam_struct: Tracked beam if done = T.
!   calc_ok   -- logical: See tao_beam_track.
!   done      -- logical: False if nothing was touched and tao_beam_track has to do the tracking. This is so with several
!                 bunches, spin tracking, or a branch other than the first.
!-

subroutine tao_engine_beam_track (u, tao_lat, ix_branch, beam, calc_ok, done)

type (tao_universe_struct), target :: u
type (tao_lattice_struct), target :: tao_lat
type (beam_struct), target :: beam
type (lat_struct), pointer :: lat
type (branch_struct), pointer :: branch
type (tao_lattice_branch_struct), pointer :: tb
type (tao_model_branch_struct), pointer :: mb
type (bunch_struct), pointer :: bunch
real(rp), allocatable :: mom(:,:)
real(rp) t0
integer backend
integer ix_branch, i, i1, i2, ie_start, ie_end, n_lost, n_was, n, live
logical calc_ok, done, err, print_err, new_file
character(200) reason
character(*), parameter :: r_name = 'tao_engine_beam_track'

done = .false.
select case (s%global%bunch_engine)
case ('cpu64')
  backend = engine_cpu64$
case ('cpu32')
  backend = engine_cpu32$
case ('gpu64')
  backend = engine_gpu64$
case ('gpu32')
  backend = engine_gpu32$
case default
  return
end select

if (s%com%use_saved_beam_in_tracking) return
tb => tao_lat%tao_branch(ix_branch)
mb => u%model_branch(ix_branch)
lat => tao_lat%lat
branch => lat%branch(ix_branch)

reason = ''
if (ix_branch /= 0) reason = 'Lattice branch is not the first one'
if (bmad_com%spin_tracking_on) reason = 'Spin tracking is on'
if (size(beam%bunch) /= 1) reason = 'More than one bunch'
if (reason /= '') then
  call out_io (s_warn$, r_name, 'The bunch engine cannot be used. Using standard tracking instead. Reason:', reason)
  return
endif

ie_start = mb%beam%ix_track_start
ie_end = mb%beam%ix_track_end
if (ie_start == not_set$ .or. ie_end == not_set$ .or. ie_end <= ie_start) return
bunch => beam%bunch(1)
n = size(bunch%particle)

s%com%have_tracked_beam = .true.
calc_ok = .true.
print_err = .true.
tb%track_state = moving_forward$
tb%bunch_params(:)%n_particle_lost_in_ele = 0
tb%bunch_params(:)%n_particle_live = 0
tb%bunch_params(:)%twiss_valid = .false.
if (.not. allocated(tb%bunch_params_comb)) allocate (tb%bunch_params_comb(1))
tb%bunch_params_comb%ds_save = tb%comb_ds_save
tb%bunch_params_comb%n_pt = -1

do i = 1, branch%n_ele_max                   ! Long-range wakes: As in tao_beam_track. Bmad tracks the elements with them.
  if (associated(branch%ele(i)%wake)) branch%ele(i)%wake%lr%mode = u%design%lat%branch(ix_branch)%ele(i)%wake%lr%mode
enddo
call zero_lr_wakes_in_lat (lat)

mb%ele(ie_start)%beam = beam
call calc_bunch_params (bunch, tb%bunch_params(ie_start), err, print_err)
tb%bunch_params(ie_start)%n_particle_lost_in_ele = 0
n_was = n - tb%bunch_params(ie_start)%n_particle_live

bunch_engine_com%n_why = 0
bunch_engine_com%why_count = 0
bunch_engine_com%n_csr_fast = 0
bunch_engine_com%n_csr_fall = 0
t0 = eng_wtime()
i1 = ie_start
new_file = .true.
do while (i1 < ie_end)
  do i2 = i1 + 1, ie_end - 1                 ! up to the next place where the particles are wanted
    if (wanted(i2) .or. dumped(i2)) exit
  enddo
  i2 = min(i2, ie_end)
  allocate (mom(45, i2 - i1))
  call bunch_engine_track (lat, bunch, i1, i2, backend, err, reason, tb%orbit, mom = mom, &
          bunch_track = tb%bunch_params_comb(1))
  if (err) then
    if (i1 == ie_start) then                 ! nothing tracked yet: Tao can do it all
      call out_io (s_warn$, r_name, 'The bunch engine cannot be used. Using standard tracking instead. Reason:', reason)
      beam = mb%ele(ie_start)%beam
      return
    endif
    call out_io (s_error$, r_name, 'The bunch engine stopped at element ' // trim(branch%ele(i1)%name) // ': ' // trim(reason))
    calc_ok = .false.
    tb%track_state = i1
    mb%ele(i1)%beam = beam
    done = .true.
    return
  endif
  if (i1 == ie_start .and. dumped(i1)) call dump (mb%ele(i1)%beam)      ! now that it is clear that Tao will not start over

  do i = i1 + 1, i2
    call bunch_engine_params (mom(:,i-i1), branch%ele(i), bunch, tb%bunch_params(ie_start)%charge_tot, tb%bunch_params(i), err, &
            print_err)
    if (err) print_err = .false.
    live = tb%bunch_params(i)%n_particle_live
    n_lost = n - live
    tb%bunch_params(i)%n_particle_lost_in_ele = tb%bunch_params(i-1)%n_particle_live - live
    if (n_lost /= n_was) call out_io (s_blank$, r_name, &
            '\i0\ particle(s) lost at element ' // trim(ele_loc_name(branch%ele(i))) // &
          ': ' // trim(branch%ele(i)%name) // '  Total lost: \i0\  of \i0\ ', i_array = [n_lost - n_was, n_lost, n])
    n_was = n_lost
    if (i == i2 .and. dumped(i)) call dump (beam)
    if (n_lost * 1.0000001_rp >= n * s%global%beam_dead_cutoff) then      ! the particles themselves are those at i2
      call out_io (s_warn$, r_name, 'TOO MANY PARTICLES HAVE BEEN LOST AT ELEMENT ' // trim(branch%ele(i)%name))
      tb%track_state = i
      mb%ele(i)%beam = beam
      call cut_comb (tb%bunch_params_comb(1), i)
      done = .true.
      return
    endif
  enddo
  deallocate (mom)
  if (i2 == ie_end .or. wanted(i2)) mb%ele(i2)%beam = beam
  i1 = i2
enddo
if (n_was /= 0) call out_io (s_blank$, r_name, 'Total number of lost particles by the end of universe \I2\: \I0\.', &
        i_array = [u%ix_uni, n_was])
done = .true.
call out_io (s_blank$, r_name, &
        'Bunch engine (' // trim(s%global%bunch_engine) // '), \i0\ elements. Time [sec]: \f10.3\ ', &
                                          i_array = [ie_end - ie_start], r_array = [eng_wtime() - t0])

do i = 1, bunch_engine_com%n_why
  call out_io (s_info$, r_name, &
          'Tracked by standard Bmad routines: \i0\ element(s), first: ' // trim(bunch_engine_com%why_ele(i)) // &
        '. Reason: ' // bunch_engine_com%why(i), i_array = [bunch_engine_com%why_count(i)])
enddo
do i = 1, size(csr_fall_name)
  if (bunch_engine_com%n_csr_fall(i) == 0) cycle
  call out_io (s_info$, r_name, 'CSR kick tables made by standard Bmad routines: \i0\ of \i0\. Reason: ' // csr_fall_name(i), &
          i_array = [bunch_engine_com%n_csr_fall(i), bunch_engine_com%n_csr_fast + sum(bunch_engine_com%n_csr_fall)])
enddo

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine cut_comb (comb, ie)
!
! Too many particles are lost at element ie: Take away the points of the comb after that.
!-

subroutine cut_comb (comb, ie)

type (bunch_track_struct) comb
integer ie, j

do j = 0, comb%n_pt
  if (comb%pt(j)%ix_ele > ie) exit
  if ((n - comb%pt(j)%n_particle_live) * 1.0000001_rp >= n * s%global%beam_dead_cutoff) then
    comb%n_pt = j
    return
  endif
enddo
comb%n_pt = j - 1

end subroutine cut_comb

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function wanted (ie)
!
! Where Tao keeps a copy of the beam, and where it writes the beam to its dump file (dump_at), as in tao_beam_track.
!-

logical function wanted (ie)

integer ie

wanted = mb%ele(ie)%save_beam_internally .or. branch%ele(ie)%key == fork$ .or. branch%ele(ie)%key == photon_fork$

end function wanted

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function dumped (ie)
!
! The files are those of plain Tao, with one difference in the ASCII format: the columns phase_x, phase_y are
! not there. For charged particles they hold the RF phase in the last cavity passed, which nothing in Bmad or
! Tao reads again.
!-

logical function dumped (ie)

integer ie

dumped = u%beam%dump_file /= '' .and. mb%ele(ie)%save_beam_to_file

end function dumped

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine dump (bm)
!
! Write the beam to u%beam%dump_file.
!-

subroutine dump (bm)

type (beam_struct), target :: bm
integer form

form = hdf5$
if (index(u%beam%dump_file, '.h5') == 0 .and. index(u%beam%dump_file, '.hdf5') == 0) form = ascii$
call write_beam_file (u%beam%dump_file, bm, new_file, form, lat)
new_file = .false.

end subroutine dump

end subroutine tao_engine_beam_track

end module
