!+
! What the kernels, the backends, and the host side of the bunch engine share.
!-
module bunch_engine_struct
use, intrinsic :: iso_c_binding
implicit none

integer, parameter :: eng_nc = 20           ! Constants of a slice
integer, parameter :: eng_ngt = 1024        ! Intervals of the Gaussian table

! One slice of an element: the kernel that tracks it and its constants. See bunch_engine_kern.inc.
! struct host_slice of the device backends is the same thing.

type, bind(c) :: tslice
  integer(c_int) :: kind = 0, n_step = 1, ia = 0, ib = 0
  real(c_double) :: c(eng_nc) = 0
  real(c_double) :: lim = 0            ! > 0: orbit_too_large is tested after the slice, with this limit
end type

end module
