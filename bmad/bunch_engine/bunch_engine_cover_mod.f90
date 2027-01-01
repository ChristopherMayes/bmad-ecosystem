!+
! Module bunch_engine_cover_mod
!
! The table of what the bunch engine tracks with its own kernels: one line for each type of element and one for
! each feature (radiation, wakes, ...).
!
! Whatever the engine does not track is tracked by Bmad's own routines inside the same call, with Bmad's result.
! So any line can be set to False at any time: the results stay those of Bmad and only speed is lost. That is the
! thing to do when a kernel is in doubt, for example after a change to the Bmad routine it follows, until
! bunch_engine_test has been run and the kernel has been brought into line with Bmad. No knowledge of the kernel
! is needed for it.
!
! An element is tracked by the engine if the line of its type is on, the line of each feature it uses is on, and
! bunch_engine_compile_mod finds nothing in it that the kernels do not have. Tao and bunch_engine_test show the
! reason for each element that is left to Bmad.
!
! A type of element that has no line here is tracked by the engine in two cases only: when the element is switched
! off (is_on = F) and so is a drift or nothing at all, and when it is tracked with Runge-Kutta through its field.
!
! A program can change a line while it runs:
!   call bunch_engine_cover_set ('wiggler', .false., err)
!-

module bunch_engine_cover_mod

use bmad_struct

implicit none

type bunch_engine_cover_struct
  integer :: key = 0                  ! Type of element (quadrupole$, ...) or feature (eng_radiation$, ...).
  logical :: on = .true.              ! Does the engine track it?
  character(60) :: follows = ''       ! The Bmad routine that the kernels follow.
end type

! The features. An element that uses one whose line is off is left to Bmad.

integer, parameter :: eng_runge_kutta$ = -1, eng_radiation$ = -2, eng_aperture$ = -3
integer, parameter :: eng_sr_wake$ = -4, eng_csr$ = -5, eng_space_charge$ = -6

character(16), parameter :: eng_feature_name(6) = [character(16) :: 'runge_kutta', 'radiation', 'aperture', &
                                                                              'sr_wake', 'csr', 'space_charge']

! The table.

type (bunch_engine_cover_struct), save, target :: bunch_engine_cover(36) = [ &
  !                           Type or feature     On?      Bmad routine that the kernels follow
  bunch_engine_cover_struct (drift$,             .true.,  'track_a_drift'), &
  bunch_engine_cover_struct (pipe$,              .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (quadrupole$,        .true.,  'track_a_quadrupole'), &
  bunch_engine_cover_struct (sextupole$,         .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (octupole$,          .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (thick_multipole$,   .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (solenoid$,          .true.,  'track_a_sol_quad'), &
  bunch_engine_cover_struct (sbend$,             .true.,  'track_a_bend'), &
  bunch_engine_cover_struct (rfcavity$,          .true.,  'track_a_rfcavity'), &
  bunch_engine_cover_struct (lcavity$,           .true.,  'track_a_lcavity'), &
  bunch_engine_cover_struct (crab_cavity$,       .true.,  'track_a_crab_cavity, without voltage only'), &
  bunch_engine_cover_struct (wiggler$,           .true.,  'track_a_wiggler'), &
  bunch_engine_cover_struct (undulator$,         .true.,  'track_a_wiggler'), &
  bunch_engine_cover_struct (multipole$,         .true.,  'multipole_kicks, called by track1_bmad'), &
  bunch_engine_cover_struct (ab_multipole$,      .true.,  'multipole_kicks, called by track1_bmad'), &
  bunch_engine_cover_struct (kicker$,            .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (hkicker$,           .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (vkicker$,           .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (rcollimator$,       .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (ecollimator$,       .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (monitor$,           .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (instrument$,        .true.,  'track_a_thick_multipole'), &
  bunch_engine_cover_struct (patch$,             .true.,  'track_a_patch'), &
  bunch_engine_cover_struct (marker$,            .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (fiducial$,          .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (detector$,          .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (fork$,              .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (photon_fork$,       .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (floor_shift$,       .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (fixer$,             .true.,  'track1_bmad, which does nothing'), &
  bunch_engine_cover_struct (eng_runge_kutta$,   .true.,  'track1_runge_kutta, odeint_bmad, em_field_calc'), &
  bunch_engine_cover_struct (eng_radiation$,     .true.,  'track1_radiation'), &
  bunch_engine_cover_struct (eng_aperture$,      .true.,  'check_aperture_limit'), &
  bunch_engine_cover_struct (eng_sr_wake$,       .true.,  'track1_sr_wake'), &
  bunch_engine_cover_struct (eng_csr$,           .true.,  'track1_bunch_csr with csr_method = one_dim'), &
  bunch_engine_cover_struct (eng_space_charge$,  .true.,  'track1_bunch_csr with space_charge_method = fft_3d')]

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function bunch_engine_cover_name (key) result (name)
!
! The name of a line of the table: the name of the type of element in lower case, or the name of the feature.
!
! Input:
!   key   -- integer: Type of element or feature, as in bunch_engine_cover%key.
!
! Output:
!   name  -- character(40): Name.
!-

function bunch_engine_cover_name (key) result (name)

integer key
character(40) name

!

if (key < 0) then
  name = eng_feature_name(-key)
else
  name = downcase(key_name(key))
endif

end function bunch_engine_cover_name

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bunch_engine_cover_set (name, on, err)
!
! Switch a line of the table on or off.
!
! Input:
!   name  -- character(*): Name of the line (see bunch_engine_cover_name), in any case. "all" is every line.
!   on    -- logical: True if the engine is to track it, False to leave it to Bmad.
!
! Output:
!   err   -- logical: True if there is no line of this name.
!-

subroutine bunch_engine_cover_set (name, on, err)

character(*) name
logical on, err
integer i

!

err = .true.

do i = 1, size(bunch_engine_cover)
  if (downcase(name) /= 'all' .and. downcase(name) /= bunch_engine_cover_name(bunch_engine_cover(i)%key)) cycle
  bunch_engine_cover(i)%on = on
  err = .false.
enddo

end subroutine bunch_engine_cover_set

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function eng_covers (key, why) result (covered)
!
! Whether the table leaves a type of element or a feature to the engine.
!
! Input:
!   key      -- integer: Type of element or feature.
!
! Output:
!   covered  -- logical: False if the line is off. True if it is on or if there is no such line.
!   why      -- character(*): Set to the reason if not covered. Otherwise not changed.
!-

function eng_covers (key, why) result (covered)

integer key, i
character(*) why
logical covered

!

covered = .true.

do i = 1, size(bunch_engine_cover)
  if (bunch_engine_cover(i)%key /= key) cycle
  covered = bunch_engine_cover(i)%on
  exit
enddo

if (.not. covered) why = trim(bunch_engine_cover_name(key)) // ' is off in the table of bunch_engine_cover_mod'

end function eng_covers

end module
