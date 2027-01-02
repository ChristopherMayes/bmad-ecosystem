!+
! The kernels of the bunch engine behind procedure pointers.
!
! CPU: the kernels are compiled for any CPU and, with gfortran on x86-64, also for one with AVX2. eng_backend_init picks.
!
! Device: a backend is a shared library that is loaded when it is asked for. Bmad itself neither needs nor knows CUDA or Metal
! when it is built. eng_device_load looks for the file named by the environment variable BMAD_BUNCH_ENGINE_LIB, or else for
! libbmad_engine_cuda.so (macOS: libbmad_engine_metal.dylib) where the system finds libraries, beside the Bmad libraries, and
! in $ACC_ROOT_DIR/production/lib. With eng_device_name set it is libbmad_engine_<eng_device_name> instead, and the environment
! variable is not looked at. The library has the functions of eng_device_struct as engd32_NAME for single precision and as
! engd64_NAME for double precision. A library without one of the two precisions is fine, and so is one without the functions
! that solve the 3D space charge field on the device: the host then solves it.
!
! The directory cdev has such a library in plain C for the CPU ("cdev"), which is the shortest example of one.
!-
module bunch_engine_backend_mod
use sim_utils, only: rp, lunget
use bunch_engine_struct
use bunch_engine_kern64_mod
use bunch_engine_kern32_mod
use bunch_engine_sc64_mod
use bunch_engine_sc32_mod
#ifdef BUNCH_ENGINE_AVX2
use bunch_engine_kern64_avx2_mod
use bunch_engine_kern32_avx2_mod
use bunch_engine_sc64_avx2_mod
use bunch_engine_sc32_avx2_mod
#endif
implicit none

integer, parameter :: eng_interface_version = 4        ! Changes with the functions below or with tslice.

logical, save :: eng_use_avx2 = .true.                 ! False: always use the kernels for any CPU. Set before tracking.
logical, save :: eng_avx2_on = .false.                 ! Which ones are in use.
integer, save :: eng_loop_share = 0                    ! How the threads share the particles on the CPU. 1: each thread has its
                                                       !   own ones, which are in the memory near it. 2: a thread that is free
                                                       !   takes the next, for cores that are not equally fast.
                                                       !   0: 1 if the computer has more than one memory domain (NUMA), else 2.
character(40), save :: eng_device_name = ''            ! Device library to load: see above. Blank: the one of the platform.

! ---- CPU kernels: bunch_engine_kern.inc and bunch_engine_sc.inc

procedure (eng64_track_gen), pointer, save     :: eng64_track => null()
procedure (eng64_track_sig_gen), pointer, save :: eng64_track_sig => null()
procedure (eng64_dep_gen), pointer, save       :: eng64_dep => null()
procedure (eng64_dept_gen), pointer, save      :: eng64_dept => null()
procedure (eng64_mom_gen), pointer, save       :: eng64_mom => null()
procedure (eng64_dep3_gen), pointer, save      :: eng64_dep3 => null()
procedure (eng64_sc3_solve_gen), pointer, save :: eng64_sc3_solve => null()
procedure (eng64_sc3_green_gen), pointer, save :: eng64_sc3_green => null()
procedure (eng32_track_gen), pointer, save     :: eng32_track => null()
procedure (eng32_track_sig_gen), pointer, save :: eng32_track_sig => null()
procedure (eng32_dep_gen), pointer, save       :: eng32_dep => null()
procedure (eng32_dept_gen), pointer, save      :: eng32_dept => null()
procedure (eng32_mom_gen), pointer, save       :: eng32_mom => null()
procedure (eng32_dep3_gen), pointer, save      :: eng32_dep3 => null()
procedure (eng32_sc3_solve_gen), pointer, save :: eng32_sc3_solve => null()
procedure (eng32_sc3_green_gen), pointer, save :: eng32_sc3_green => null()

! ---- Device functions. All but close and sync return 0 if they succeed. type(*): in the precision of the backend.
! A function may return before its work is done. If that work then fails, the functions called later return an error, so that
! download at the latest does.

abstract interface
  function engd_init_def (n, nbin, reason, reason_len) bind(c) result (ierr)
    import
    integer(c_int), value :: n, nbin, reason_len
    character(c_char) reason(*)
    integer(c_int) ierr
  end function
  function engd_set_line_def (ns, s, naux, aux, seed) bind(c) result (ierr)
    import
    integer(c_int), value :: ns, naux, seed
    type (tslice) s(*)
    real(c_double) aux(*)
    integer(c_int) ierr
  end function
  subroutine engd_sub_def () bind(c)
  end subroutine
  function engd_coords_def (v, al) bind(c) result (ierr)
    import
    type(*) v(*), al(*)
    integer(c_int) ierr
  end function
  function engd_track_def (k0, k1) bind(c) result (ierr)
    import
    integer(c_int), value :: k0, k1
    integer(c_int) ierr
  end function
  function engd_deposit_def (zmin, inv, nb, cnt) bind(c) result (ierr)
    import
    real(c_double), value :: zmin, inv
    integer(c_int), value :: nb
    integer(c_int64_t) cnt(*)
    integer(c_int) ierr
  end function
  function engd_dept_def (zmin, inv, pbs, nb, cnt) bind(c) result (ierr)
    import
    real(c_double), value :: zmin, inv
    integer(c_int), value :: pbs, nb
    integer(c_int64_t) cnt(*)
    integer(c_int) ierr
  end function
  ! The range of z and, in the same call, a deposit on bins that follow from it: as deposit (shape 1) or dept (shape 2), with
  ! zmin = org + b(1) (hi - lo) + b(2) and inv = 1 / (b(3) (hi - lo)), or b(4) if b(3) is 0. org is lo, or z_mid if mid is 1.
  ! z_mid is the z of the particle where Bmad starts the grid of a tabular wake: number (i1 + i2) / 2 of the bunch, with i1 and
  ! i2 the first live particles with the highest and with the lowest z.
  ! r = number of live particles, lo, hi, the zmin and inv used, as rounded to the precision of the backend, and z_mid.
  function engd_range_dep_def (shape, mid, b, pbs, nb, r, cnt) bind(c) result (ierr)
    import
    integer(c_int), value :: shape, mid, pbs, nb
    real(c_double) b(4), r(6)
    integer(c_int64_t) cnt(*)
    integer(c_int) ierr
  end function
  ! For the mesh of the 3D space charge: the number n of live particles, the mean of eng_zpos in mode 1, and the range of x, y
  ! and eng_zpos in mode 2 about that mean, and the mean of pz: out = n, mean, lo(3), hi(3), mean of pz. What two calls of moments
  ! give, in one go.
  function engd_mean_range_def (mr2, out) bind(c) result (ierr)
    import
    real(c_double), value :: mr2
    real(c_double) out(9)
    integer(c_int) ierr
  end function
  function engd_kick_def (zmin, inv, nb, tab, mr2) bind(c) result (ierr)
    import
    real(c_double), value :: zmin, inv, mr2
    integer(c_int), value :: nb
    real(c_double) tab(*)
    integer(c_int) ierr
  end function
  function engd_moments_def (ref, mode, mr2, dct, out) bind(c) result (ierr)
    import
    real(c_double) ref(6), out(25)
    integer(c_int), value :: mode
    real(c_double), value :: mr2, dct
    integer(c_int) ierr
  end function
  function engd_sigma_def (ref, mr2, out) bind(c) result (ierr)
    import
    real(c_double) ref(8), out(45)
    real(c_double), value :: mr2
    integer(c_int) ierr
  end function
  ! The bunch parameters later: the device keeps a copy of the particles and goes on. ref(1:7) is taken from the result prev of an
  ! earlier call if prev is not c_null_ptr. central (ref, out) is called when the sums are in out. out has to stay where it is, and
  ! is good only after sigma_finish, which tells whether all went well.
  function engd_sigma_later_def (ref, prev, mr2, out, central) bind(c) result (ierr)
    import
    real(c_double) ref(8)
    type (c_ptr), value :: prev, out
    type (c_funptr), value :: central
    real(c_double), value :: mr2
    integer(c_int) ierr
  end function
  function engd_finish_def () bind(c) result (ierr)
    import
    integer(c_int) ierr
  end function
  function engd_dep3_def (mn, inv, nn, dct, mr2, cnt) bind(c) result (ierr)
    import
    real(c_double) mn(3), inv(3)
    integer(c_int) nn(3)
    real(c_double), value :: dct, mr2
    integer(c_int64_t) cnt(*)
    integer(c_int) ierr
  end function
  function engd_kick3_def (mn, inv, nn, dct, mr2, fld, g2i) bind(c) result (ierr)
    import
    real(c_double) mn(3), inv(3), fld(*)
    integer(c_int) nn(3)
    real(c_double), value :: dct, mr2, g2i
    integer(c_int) ierr
  end function
  ! For sc3_solve: the charge stays on the device. 3 if the device cannot solve on a mesh of this size: the host then does.
  function engd_dep3d_def (mn, inv, nn, dct, mr2) bind(c) result (ierr)
    import
    real(c_double) mn(3), inv(3)
    integer(c_int) nn(3)
    real(c_double), value :: dct, mr2
    integer(c_int) ierr
  end function
  function engd_kick3d_def (mn, inv, nn, dct, mr2, g2i) bind(c) result (ierr)
    import
    real(c_double) mn(3), inv(3)
    integer(c_int) nn(3)
    real(c_double), value :: dct, mr2, g2i
    integer(c_int) ierr
  end function
  ! sc3_green: grn(0:nx, 0:nz, 0:ny, 3), transformed, gk of GREEN in bunch_engine_sc.inc.  sc3_green_r: grn(0:nx, 0:ny, 0:nz, 3),
  ! the functions of the separation, gs of GREEN. The device transforms them.
  function engd_green_def (nn, grn) bind(c) result (ierr)
    import
    integer(c_int) nn(3)
    type(*) grn(*)
    integer(c_int) ierr
  end function
  function engd_green_dev_def (nn, delta, gamma) bind(c) result (ierr)
    import
    integer(c_int) nn(3)
    real(c_double) delta(3)
    real(c_double), value :: gamma
    integer(c_int) ierr
  end function
  function engd_solve_def (nn, q, scale) bind(c) result (ierr)
    import
    integer(c_int) nn(3)
    real(c_double), value :: q, scale
    integer(c_int) ierr
  end function
  function engd_version_def () bind(c) result (iv)
    import
    integer(c_int) iv
  end function
end interface

type eng_device_struct
  logical :: loaded = .false.
  character(40) :: name = ''                                                      ! eng_device_name when it was loaded
  character(400) :: file = ''                                                     ! Library in use
  procedure (engd_init_def), pointer, nopass      :: init => null()               ! Buffers for n particles and nbin bins
  procedure (engd_set_line_def), pointer, nopass  :: set_line => null()           ! Slices and their auxiliary constants
  procedure (engd_sub_def), pointer, nopass       :: close => null()
  procedure (engd_sub_def), pointer, nopass       :: sync => null()               ! Wait for the device
  procedure (engd_coords_def), pointer, nopass    :: upload => null()
  procedure (engd_coords_def), pointer, nopass    :: download => null()
  procedure (engd_track_def), pointer, nopass     :: track => null()              ! Slices k0+1 to k1
  procedure (engd_deposit_def), pointer, nopass   :: deposit => null()            ! Charge on bins in z: linear, and
  procedure (engd_dept_def), pointer, nopass      :: dept => null()               !   the triangles of Bmad's CSR bins
  procedure (engd_kick_def), pointer, nopass      :: kick => null()               ! Energy kick from a table in z
  procedure (engd_moments_def), pointer, nopass   :: moments => null()            ! Range, mean, spread
  procedure (engd_sigma_def), pointer, nopass     :: sigma => null()              ! Bunch parameters
  procedure (engd_sigma_later_def), pointer, nopass :: sigma_later => null()      !   the same without waiting. Not in every library
  procedure (engd_finish_def), pointer, nopass    :: sigma_finish => null()       !   and the end of that
  procedure (engd_dep3_def), pointer, nopass      :: dep3 => null()               ! 3D mesh: charge to the host,
  procedure (engd_kick3_def), pointer, nopass     :: kick3 => null()              !   and a kick with a field from there
  procedure (engd_range_dep_def), pointer, nopass :: range_dep => null()          ! Range and deposit in one. Not in every library
  procedure (engd_mean_range_def), pointer, nopass :: mean_range => null()        ! Mean and range for the 3D mesh. As above
  ! The same with the field solved on the device. A library has the first three of these and one of the others, or none.
  procedure (engd_dep3d_def), pointer, nopass     :: dep3d => null()
  procedure (engd_solve_def), pointer, nopass     :: sc3_solve => null()
  procedure (engd_kick3d_def), pointer, nopass    :: kick3d => null()
  procedure (engd_green_def), pointer, nopass     :: sc3_green => null()          ! Green functions from the host, or
  procedure (engd_green_def), pointer, nopass     :: sc3_green_r => null()        !   from the host and transformed on the device,
  procedure (engd_green_dev_def), pointer, nopass :: sc3_green_dev => null()      !   or made on the device
end type

type (eng_device_struct), save :: dev32, dev64

private engd_init_def, engd_set_line_def, engd_coords_def, engd_track_def, engd_deposit_def, engd_dept_def, engd_kick_def
private engd_range_dep_def, engd_mean_range_def
private engd_sigma_later_def, engd_finish_def
private engd_moments_def, engd_sigma_def, engd_dep3_def, engd_kick3_def, engd_dep3d_def, engd_kick3d_def, engd_green_def, &
        engd_green_dev_def
private engd_solve_def, engd_version_def, c_dlopen, c_dlsym, c_dlerror, cpu_has_avx2, dl_message

interface
  function c_dlopen (file, mode) bind(c, name = 'dlopen') result (h)
    import
    character(c_char) file(*)
    integer(c_int), value :: mode
    type (c_ptr) h
  end function
  function c_dlsym (h, name) bind(c, name = 'dlsym') result (p)
    import
    type (c_ptr), value :: h
    character(c_char) name(*)
    type (c_funptr) p
  end function
  function c_dlerror () bind(c, name = 'dlerror') result (p)
    import
    type (c_ptr) p
  end function
end interface

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function cpu_has_avx2 () result (yes)
!
! Whether the CPU can run the kernels compiled for AVX2 (see bmad/CMakeLists.txt for the flags). Asks Linux. On another
! system the answer is no, and the kernels for any CPU are used, which are slower.
!
! This is not done in C on purpose. With a C file in the Bmad library, CMake links the library with the directories of the
! C compiler. If that is not the one that belongs to the Fortran compiler (EG: gcc of Homebrew and gfortran of conda),
! Bmad can get another Fortran run-time library than sim_utils, and lunget does not see the files that Bmad has open.
!
! Output:
!   yes   -- logical: Can it?
!-

function cpu_has_avx2 () result (yes)

integer iu, ios
logical yes
logical, save :: known = .false., has = .false.
character(8000) line

!

if (.not. known) then
  iu = lunget()
  open (iu, file = '/proc/cpuinfo', status = 'old', action = 'read', iostat = ios)
  if (ios == 0) then
    do
      read (iu, '(a)', iostat = ios) line
      if (ios /= 0) exit
      if (line(1:5) /= 'flags') cycle
      has = (index(line, ' avx2 ') /= 0 .and. index(line, ' fma ') /= 0 .and. index(line, ' bmi1 ') /= 0 .and. &
                                                                                 index(line, ' bmi2 ') /= 0)
      exit
    enddo
    close (iu)
  endif
  known = .true.
endif

yes = has

end function cpu_has_avx2

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function eng_many_memories () result (yes)
!
! Whether the cores of this computer are in more than one memory domain (NUMA). Asks Linux, which has the numbers
! of the domains with cores in a file, EG: 0-7. On another system the answer is no.
!
! Output:
!   yes   -- logical: Are they?
!-

function eng_many_memories () result (yes)

integer iu, ios
logical yes
logical, save :: known = .false., many = .false.
character(200) line

!

if (.not. known) then
  iu = lunget()
  open (iu, file = '/sys/devices/system/node/has_cpu', status = 'old', action = 'read', iostat = ios)
  if (ios == 0) then
    read (iu, '(a)', iostat = ios) line
    if (ios == 0) many = (scan(line, ',-') /= 0)
    close (iu)
  endif
  known = .true.
endif

yes = many

end function eng_many_memories

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine eng_backend_init ()
!
! Picks the CPU kernels.
!-

subroutine eng_backend_init ()

eng_avx2_on = .false.
#ifdef BUNCH_ENGINE_AVX2
if (eng_use_avx2) eng_avx2_on = cpu_has_avx2()
if (eng_avx2_on) then
  eng64_track => eng64_track_avx2
  eng64_track_sig => eng64_track_sig_avx2
  eng64_dep => eng64_dep_avx2
  eng64_dept => eng64_dept_avx2
  eng64_mom => eng64_mom_avx2
  eng64_dep3 => eng64_dep3_avx2
  eng64_sc3_solve => eng64_sc3_solve_avx2
  eng64_sc3_green => eng64_sc3_green_avx2
  eng32_track => eng32_track_avx2
  eng32_track_sig => eng32_track_sig_avx2
  eng32_dep => eng32_dep_avx2
  eng32_dept => eng32_dept_avx2
  eng32_mom => eng32_mom_avx2
  eng32_dep3 => eng32_dep3_avx2
  eng32_sc3_solve => eng32_sc3_solve_avx2
  eng32_sc3_green => eng32_sc3_green_avx2
  return
endif
#endif

eng64_track => eng64_track_gen
eng64_track_sig => eng64_track_sig_gen
eng64_dep => eng64_dep_gen
eng64_dept => eng64_dept_gen
eng64_mom => eng64_mom_gen
eng64_dep3 => eng64_dep3_gen
eng64_sc3_solve => eng64_sc3_solve_gen
eng64_sc3_green => eng64_sc3_green_gen
eng32_track => eng32_track_gen
eng32_track_sig => eng32_track_sig_gen
eng32_dep => eng32_dep_gen
eng32_dept => eng32_dept_gen
eng32_mom => eng32_mom_gen
eng32_dep3 => eng32_dep3_gen
eng32_sc3_solve => eng32_sc3_solve_gen
eng32_sc3_green => eng32_sc3_green_gen

end subroutine eng_backend_init

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine eng_device_load (dev, n_bit, ok, reason)
!
! Loads the device library if that was not done yet, and connects the functions of the precision with n_bit = 32 or 64 bits.
! If eng_device_name has changed since, the library of that name is loaded. The device must be closed then.
!-

subroutine eng_device_load (dev, n_bit, ok, reason)

type (eng_device_struct) dev
type (c_ptr) lib
type (c_funptr) f
procedure (engd_version_def), pointer :: version
integer n_bit, i, ix
logical ok
character(*) reason
logical optional
character(400) try(3), msg, name

ok = dev%loaded .and. dev%name == eng_device_name
reason = ''
if (ok) return
dev = eng_device_struct()

#ifdef BUNCH_ENGINE_MACOS
name = 'libbmad_engine_metal.dylib'
if (eng_device_name /= '') name = 'libbmad_engine_' // trim(eng_device_name) // '.dylib'
#else
name = 'libbmad_engine_cuda.so'
if (eng_device_name /= '') name = 'libbmad_engine_' // trim(eng_device_name) // '.so'
#endif

try = ''
if (eng_device_name == '') call get_environment_variable ('BMAD_BUNCH_ENGINE_LIB', try(1))
if (try(1) == '') then
  try(1) = name
  call get_environment_variable ('ACC_ROOT_DIR', try(2))
  if (try(2) /= '') try(2) = trim(try(2)) // '/production/lib/' // name
endif

lib = c_null_ptr
do i = 1, size(try)
  if (try(i) == '') cycle
  lib = c_dlopen(trim(try(i)) // c_null_char, 2_c_int)          ! 2 = RTLD_NOW
  if (c_associated(lib)) then
    dev%file = try(i)
    exit
  endif
  msg = dl_message()
  ! Not there, or there but something it needs is missing? The latter is worth telling.
  if (index(msg, trim(try(i)) // ': cannot open') /= 1 .and. index(msg, 'no such file') == 0) reason = msg
enddo
if (.not. c_associated(lib)) then
  if (reason == '') reason = 'no device library: ' // trim(try(1)) // ' not found'
  return
endif

f = c_dlsym(lib, 'engd_version' // c_null_char)
if (.not. c_associated(f)) then
  reason = 'not a Bmad device library: ' // dev%file
  return
endif
call c_f_procpointer (f, version)
if (version() /= eng_interface_version) then
  reason = 'device library is from another version of Bmad: ' // dev%file
  return
endif

optional = .false.
call get ('init', f)
if (c_associated(f)) call c_f_procpointer (f, dev%init)
if (.not. c_associated(f)) then
  write (reason, '(a, i0, 2a)') 'no ', n_bit, '-bit kernels in ', trim(dev%file)
  return
endif
call get ('set_line', f)
call c_f_procpointer (f, dev%set_line)
call get ('close', f)
call c_f_procpointer (f, dev%close)
call get ('sync', f)
call c_f_procpointer (f, dev%sync)
call get ('upload', f)
call c_f_procpointer (f, dev%upload)
call get ('download', f)
call c_f_procpointer (f, dev%download)
call get ('track', f)
call c_f_procpointer (f, dev%track)
call get ('deposit', f)
call c_f_procpointer (f, dev%deposit)
call get ('dept', f)
call c_f_procpointer (f, dev%dept)
call get ('kick', f)
call c_f_procpointer (f, dev%kick)
call get ('moments', f)
call c_f_procpointer (f, dev%moments)
call get ('sigma', f)
call c_f_procpointer (f, dev%sigma)
call get ('dep3', f)
call c_f_procpointer (f, dev%dep3)
call get ('kick3', f)
call c_f_procpointer (f, dev%kick3)
if (reason /= '') return

! What a library can be without. The 3D space charge field solved on the device: sc3_solve, dep3d, kick3d and one that takes or
! makes the Green functions, or none of them.

optional = .true.
call get ('range_dep', f)
if (c_associated(f)) call c_f_procpointer (f, dev%range_dep)
call get ('mean_range', f)
if (c_associated(f)) call c_f_procpointer (f, dev%mean_range)
call get ('sigma_finish', f)
if (c_associated(f)) call c_f_procpointer (f, dev%sigma_finish)
call get ('sigma_later', f)
if (c_associated(f) .and. associated(dev%sigma_finish)) call c_f_procpointer (f, dev%sigma_later)
call get ('sc3_solve', f)
if (c_associated(f)) then
  call c_f_procpointer (f, dev%sc3_solve)
  optional = .false.
  call get ('dep3d', f)
  call c_f_procpointer (f, dev%dep3d)
  call get ('kick3d', f)
  call c_f_procpointer (f, dev%kick3d)
  optional = .true.
  call get ('sc3_green_dev', f)
  if (c_associated(f)) call c_f_procpointer (f, dev%sc3_green_dev)
  call get ('sc3_green_r', f)
  if (c_associated(f)) call c_f_procpointer (f, dev%sc3_green_r)
  optional = (associated(dev%sc3_green_dev) .or. associated(dev%sc3_green_r))
  call get ('sc3_green', f)
  if (c_associated(f)) call c_f_procpointer (f, dev%sc3_green)
  if (reason /= '') then
    dev%sc3_solve => null()
    return
  endif
endif

dev%name = eng_device_name
dev%loaded = .true.
ok = .true.

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine get (func, f)
!
! Look up the function engd<bits>_<func> in the device library. Sets reason if it is missing and not optional.
!-

subroutine get (func, f)

type (c_funptr) f
character(*) func
character(40) full

write (full, '(a, i0, 2a)') 'engd', n_bit, '_', func
f = c_dlsym(lib, trim(full) // c_null_char)
if (.not. c_associated(f) .and. .not. optional) reason = 'no function ' // trim(full) // ' in ' // dev%file

end subroutine get

end subroutine eng_device_load

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function dl_message () result (msg)
!
! The message of the last error of the dynamic loader, blank if there is none.
!-

function dl_message () result (msg)

type (c_ptr) p
character(c_char), pointer :: c(:)
character(400) msg
integer i

msg = ''
p = c_dlerror()
if (.not. c_associated(p)) return
call c_f_pointer (p, c, [len(msg)])
do i = 1, len(msg)
  if (c(i) == c_null_char) exit
  msg(i:i) = c(i)
enddo

end function dl_message

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function eng_wtime () result (t)
!
! Wall clock in seconds.
!-

function eng_wtime () result (t)

real(rp) t
integer(c_int64_t) n, rate

call system_clock (n, rate)
t = real(n, rp) / rate

end function eng_wtime

end module
