!+
! The free-space field of a charge mesh on the CPU: what Bmad's osc_freespace_solver2 computes for Ex, Ey, Ez
! (integrated Green functions on a doubled mesh), arranged for speed. One source, compiled in FP64 and in FP32.
!
!  - The charge fills one octant of the doubled mesh and the field is wanted on one octant. Lines that are empty are not
!    transformed, and neither the empty half of a line nor the unwanted half of a result is worked on.
!  - Charge and field are real: x lines go through the transform in pairs, and only kx = 0..nx is kept.
!  - Each Green function is odd in its own direction and even in the other two, so its transform is -i times a real
!    function that one octant holds.
!  - A transform runs over many lines at once with the line as the first (vector) index. Radix 4, 2 and any other factor.
!
! This file is the inside of a module. The files bunch_engine_sc*.f90 define the kind RK and the names SOLVE and GREEN of its two
! entries and include it. All is done in RK but the Green functions before their transforms, which are FP64 work.
!-
use, intrinsic :: iso_c_binding
implicit none
private
integer, parameter :: rp = RK, dp = c_double
real(dp), parameter :: pi = 3.141592653589793238462643383279502884_dp
public :: SOLVE, GREEN

type plan_struct
  integer :: n = 0, used = 0, nf = 0, fac(32) = 0, off(32) = 0
  real(rp), allocatable :: wr(:), wi(:)
end type
type (plan_struct), save, target :: plans(8)
integer, save :: n_use = 0

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function plan_for (n) result (p)
!
! The factors and twiddles for transforms of length n. Not to be called from a parallel region. A new length takes the place of
! the one not used for longest, so the last few results stay valid.
!-

function plan_for (n) result (p)

type (plan_struct), pointer :: p
integer n, i, m, l, r, j, q, two

n_use = n_use + 1
do i = 1, size(plans)
  p => plans(i)
  if (p%n == n) then
    p%used = n_use
    return
  endif
enddo
p => plans(minloc(plans%used, 1))
p%used = n_use
p%n = n
p%nf = 0
m = n
two = 0
do while (mod(m, 4) == 0)
  p%nf = p%nf + 1
  p%fac(p%nf) = 4
  m = m / 4
enddo
if (mod(m, 2) == 0) then
  two = 1
  m = m / 2
endif
r = 3
do while (m > 1)
  if (mod(m, r) == 0) then
    p%nf = p%nf + 1
    p%fac(p%nf) = r
    m = m / r
  else
    r = r + 2
  endif
enddo
if (two == 1) then
  p%nf = p%nf + 1
  p%fac(p%nf) = 2
endif
! A 4 first and a 4 last, where the empty and the unwanted halves are skipped.
i = count(p%fac(1:p%nf) == 4)
if (i > 1) then
  p%fac(i) = p%fac(p%nf)
  p%fac(p%nf) = 4
endif
m = 0
l = n
do i = 1, p%nf
  p%off(i) = m
  m = m + (l / p%fac(i)) * (p%fac(i) - 1)
  l = l / p%fac(i)
enddo
if (allocated(p%wr)) deallocate (p%wr, p%wi)
allocate (p%wr(m), p%wi(m))
l = n
do i = 1, p%nf
  r = p%fac(i)
  q = p%off(i)
  do m = 0, l / r - 1
    do j = 1, r - 1
      q = q + 1
      p%wr(q) = real(cos(2 * pi * mod(j * m, l) / l), rp)
      p%wi(q) = real(-sin(2 * pi * mod(j * m, l) / l), rp)
    enddo
  enddo
  l = l / r
enddo

end function plan_for

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine fft (p, mb, xr, xi, yr, yi, half_in, half_out, in_x)
!
! mb transforms sum_j x(j) exp(-2 pi i j k / n) at once (Stockham, natural order in and out). The result is in x
! if in_x, else in y.
! half_in: x(:, n/2:) is taken as zero. half_out: only k < n/2 is wanted. The inverse is the same with xr and xi
! (yr, yi) exchanged.
!-

subroutine fft (p, mb, xr, xi, yr, yi, half_in, half_out, in_x)

type (plan_struct), intent(in) :: p
integer, intent(in) :: mb
real(rp), intent(inout) :: xr(mb, 0:p%n-1), xi(mb, 0:p%n-1), yr(mb, 0:p%n-1), yi(mb, 0:p%n-1)
logical, intent(in) :: half_in, half_out
logical, intent(out) :: in_x
integer i, l, s

if (half_in .and. p%fac(1) /= 4) then
  xr(:, p%n/2:) = 0
  xi(:, p%n/2:) = 0
endif
l = p%n
s = 1
in_x = .true.
do i = 1, p%nf
  if (in_x) then
    call pass (p%fac(i), l / p%fac(i), mb * s, xr, xi, yr, yi, p%wr(p%off(i)+1), p%wi(p%off(i)+1), half_in .and. i == 1, &
            half_out .and. i == p%nf)
  else
    call pass (p%fac(i), l / p%fac(i), mb * s, yr, yi, xr, xi, p%wr(p%off(i)+1), p%wi(p%off(i)+1), half_in .and. i == 1, &
            half_out .and. i == p%nf)
  endif
  l = l / p%fac(i)
  s = s * p%fac(i)
  in_x = .not. in_x
enddo

end subroutine fft

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine pass (r, m, ms, xr, xi, yr, yi, wr, wi, lo_in, lo_out)
!
! One pass of radix r: m butterflies, each over ms contiguous numbers.
!-

subroutine pass (r, m, ms, xr, xi, yr, yi, wr, wi, lo_in, lo_out)

integer, intent(in) :: r, m, ms
real(rp), intent(in) :: xr(ms, 0:m-1, 0:r-1), xi(ms, 0:m-1, 0:r-1), wr(r-1, 0:m-1), wi(r-1, 0:m-1)
real(rp), intent(inout) :: yr(ms, 0:r-1, 0:m-1), yi(ms, 0:r-1, 0:m-1)
logical, intent(in) :: lo_in, lo_out
real(rp) t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, ur, ui, w1r, w1i, w2r, w2i, w3r, w3i, cr(0:r-1), ci(0:r-1)
integer p, i, j, k, q

select case (r)
case (4)
  do p = 0, m - 1
    w1r = wr(1,p)
    w1i = wi(1,p)
    w2r = wr(2,p)
    w2i = wi(2,p)
    w3r = wr(3,p)
    w3i = wi(3,p)
    if (lo_in) then
      !$omp simd private(ur, ui)
      do i = 1, ms
        yr(i,0,p) = xr(i,p,0) + xr(i,p,1)
        yi(i,0,p) = xi(i,p,0) + xi(i,p,1)
        ur = xr(i,p,0) + xi(i,p,1)
        ui = xi(i,p,0) - xr(i,p,1)
        yr(i,1,p) = ur * w1r - ui * w1i
        yi(i,1,p) = ur * w1i + ui * w1r
        ur = xr(i,p,0) - xr(i,p,1)
        ui = xi(i,p,0) - xi(i,p,1)
        yr(i,2,p) = ur * w2r - ui * w2i
        yi(i,2,p) = ur * w2i + ui * w2r
        ur = xr(i,p,0) - xi(i,p,1)
        ui = xi(i,p,0) + xr(i,p,1)
        yr(i,3,p) = ur * w3r - ui * w3i
        yi(i,3,p) = ur * w3i + ui * w3r
      enddo
    elseif (p == 0 .and. lo_out) then
      !$omp simd
      do i = 1, ms
        yr(i,0,p) = (xr(i,p,0) + xr(i,p,2)) + (xr(i,p,1) + xr(i,p,3))
        yi(i,0,p) = (xi(i,p,0) + xi(i,p,2)) + (xi(i,p,1) + xi(i,p,3))
        yr(i,1,p) = (xr(i,p,0) - xr(i,p,2)) + (xi(i,p,1) - xi(i,p,3))
        yi(i,1,p) = (xi(i,p,0) - xi(i,p,2)) - (xr(i,p,1) - xr(i,p,3))
      enddo
    elseif (p == 0) then
      !$omp simd private(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i)
      do i = 1, ms
        t0r = xr(i,p,0) + xr(i,p,2)
        t0i = xi(i,p,0) + xi(i,p,2)
        t1r = xr(i,p,0) - xr(i,p,2)
        t1i = xi(i,p,0) - xi(i,p,2)
        t2r = xr(i,p,1) + xr(i,p,3)
        t2i = xi(i,p,1) + xi(i,p,3)
        t3r = xr(i,p,1) - xr(i,p,3)
        t3i = xi(i,p,1) - xi(i,p,3)
        yr(i,0,p) = t0r + t2r
        yi(i,0,p) = t0i + t2i
        yr(i,1,p) = t1r + t3i
        yi(i,1,p) = t1i - t3r
        yr(i,2,p) = t0r - t2r
        yi(i,2,p) = t0i - t2i
        yr(i,3,p) = t1r - t3i
        yi(i,3,p) = t1i + t3r
      enddo
    else
      !$omp simd private(t0r, t0i, t1r, t1i, t2r, t2i, t3r, t3i, ur, ui)
      do i = 1, ms
        t0r = xr(i,p,0) + xr(i,p,2)
        t0i = xi(i,p,0) + xi(i,p,2)
        t1r = xr(i,p,0) - xr(i,p,2)
        t1i = xi(i,p,0) - xi(i,p,2)
        t2r = xr(i,p,1) + xr(i,p,3)
        t2i = xi(i,p,1) + xi(i,p,3)
        t3r = xr(i,p,1) - xr(i,p,3)
        t3i = xi(i,p,1) - xi(i,p,3)
        yr(i,0,p) = t0r + t2r
        yi(i,0,p) = t0i + t2i
        ur = t1r + t3i
        ui = t1i - t3r
        yr(i,1,p) = ur * w1r - ui * w1i
        yi(i,1,p) = ur * w1i + ui * w1r
        ur = t0r - t2r
        ui = t0i - t2i
        yr(i,2,p) = ur * w2r - ui * w2i
        yi(i,2,p) = ur * w2i + ui * w2r
        ur = t1r - t3i
        ui = t1i + t3r
        yr(i,3,p) = ur * w3r - ui * w3i
        yi(i,3,p) = ur * w3i + ui * w3r
      enddo
    endif
  enddo
case (2)
  do p = 0, m - 1
    w1r = wr(1,p)
    w1i = wi(1,p)
    !$omp simd private(ur, ui)
    do i = 1, ms
      yr(i,0,p) = xr(i,p,0) + xr(i,p,1)
      yi(i,0,p) = xi(i,p,0) + xi(i,p,1)
      ur = xr(i,p,0) - xr(i,p,1)
      ui = xi(i,p,0) - xi(i,p,1)
      yr(i,1,p) = ur * w1r - ui * w1i
      yi(i,1,p) = ur * w1i + ui * w1r
    enddo
  enddo
case default
  do j = 0, r - 1
    cr(j) = real(cos(2 * pi * j / r), rp)
    ci(j) = real(-sin(2 * pi * j / r), rp)
  enddo
  do p = 0, m - 1
    do j = 0, r - 1
      yr(:,j,p) = xr(:,p,0)
      yi(:,j,p) = xi(:,p,0)
      do k = 1, r - 1
        q = mod(j * k, r)
        w1r = cr(q)
        w1i = ci(q)
      !$omp simd
        do i = 1, ms
          yr(i,j,p) = yr(i,j,p) + (xr(i,p,k) * w1r - xi(i,p,k) * w1i)
          yi(i,j,p) = yi(i,j,p) + (xr(i,p,k) * w1i + xi(i,p,k) * w1r)
        enddo
      enddo
      if (j == 0) cycle
      w1r = wr(j,p)
      w1i = wi(j,p)
    !$omp simd private(ur)
      do i = 1, ms
        ur = yr(i,j,p)
        yr(i,j,p) = ur * w1r - yi(i,j,p) * w1i
        yi(i,j,p) = ur * w1i + yi(i,j,p) * w1r
      enddo
    enddo
  enddo
end select

end subroutine pass

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine SOLVE (nx, ny, nz, mb, cnt, q, g, scale, fld)
!
! fld(1:3, x, y, z) = scale * field of the charge q * cnt. g: from GREEN, in this precision. mb = size of its first index.
!-

subroutine SOLVE (nx, ny, nz, mb, cnt, q, g, scale, fld)

integer, intent(in) :: nx, ny, nz, mb
integer(c_int64_t), intent(in) :: cnt(nx, ny, nz)
real(rp), intent(in) :: g(mb, 0:nz, 0:ny, 3)
real(dp), intent(in) :: q, scale
real(rp), intent(inout) :: fld(4, nx, ny, nz)
real(rp), allocatable, save :: wr(:,:,:), wi(:,:,:), vr(:,:,:,:), vi(:,:,:,:)
real(rp), allocatable :: a(:), b(:), c(:), d(:), hr(:), hi(:)
type (plan_struct), pointer :: px, py, pz
integer k, j, ic, mx

px => plan_for(2*nx)
py => plan_for(2*ny)
pz => plan_for(2*nz)
if (allocated(wr)) then
  if (any(shape(wr) /= [mb, 2*ny, nz])) deallocate (wr, wi, vr, vi)
endif
if (.not. allocated(wr)) allocate (wr(mb, 0:2*ny-1, nz), wi(mb, 0:2*ny-1, nz), vr(mb, 0:nz-1, 0:2*ny-1, 3), vi(mb, 0:nz-1, &
        0:2*ny-1, 3))
mx = mb * 2 * max(nx, ny, nz) + 2 * nx * ny
!$omp parallel private(a, b, c, d, hr, hi, ic)
allocate (a(mx), b(mx), c(mx), d(mx), hr(mb * 2 * nz), hi(mb * 2 * nz))
!$omp do schedule(dynamic)
do k = 1, nz
  call charge_plane (px, py, nx, ny, mb, cnt(:,:,k), real(q, rp), a, b, c, d, wr(:,:,k), wi(:,:,k))
enddo
!$omp do schedule(dynamic)
do j = 0, 2*ny - 1
  call z_lines (pz, j, ny, nz, mb, wr, wi, g, a, b, c, d, hr, hi, vr(:,:,j,:), vi(:,:,j,:))
enddo
!$omp do schedule(dynamic)
do k = 1, nz
  do ic = 1, 3
    call field_plane (px, py, nx, ny, nz, mb, k - 1, vr(:,:,:,ic), vi(:,:,:,ic), a, b, c, d, real(scale, rp), ic, fld(:,:,:,k))
  enddo
enddo
!$omp end parallel

end subroutine SOLVE

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine charge_plane (px, py, nx, ny, mb, cnt, q, a, b, c, d, wr, wi)
!
! x and y transforms of one plane of charge.
!-

subroutine charge_plane (px, py, nx, ny, mb, cnt, q, a, b, c, d, wr, wi)

type (plan_struct), intent(in) :: px, py
integer, intent(in) :: nx, ny, mb
integer(c_int64_t), intent(in) :: cnt(nx, ny)
real(rp), intent(in) :: q
real(rp), intent(inout) :: a(*), b(*), c(*), d(*)
real(rp), intent(out) :: wr(mb, 0:2*ny-1), wi(mb, 0:2*ny-1)
integer mp
logical in_x

mp = (ny + 1) / 2
call load (a, b)
call fft (px, mp, a, b, c, d, .true., .false., in_x)
if (in_x) then
  call split (a, b, c, d)
  call fft (py, mb, c, d, a, b, .true., .false., in_x)
  if (in_x) then
    call store (c, d)
  else
    call store (a, b)
  endif
else
  call split (c, d, a, b)
  call fft (py, mb, a, b, c, d, .true., .false., in_x)
  if (in_x) then
    call store (a, b)
  else
    call store (c, d)
  endif
endif

contains

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine load (ar, ai)
!
! Lines 2j-1 and 2j as real and imaginary part
!-

subroutine load (ar, ai)

real(rp) ar(mp, 0:2*nx-1), ai(mp, 0:2*nx-1)
integer i, j

do i = 1, nx
  do j = 1, mp
    ar(j,i-1) = real(cnt(i,2*j-1), rp) * q
    ai(j,i-1) = 0
    if (2*j <= ny) ai(j,i-1) = real(cnt(i,2*j), rp) * q
  enddo
enddo

end subroutine load

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine split (zr, zi, pr, pi)
!
! The transforms of the two, for kx = 0..nx
!-

subroutine split (zr, zi, pr, pi)

real(rp) zr(mp, 0:2*nx-1), zi(mp, 0:2*nx-1), pr(mb, 0:2*ny-1), pi(mb, 0:2*ny-1)
integer i, j, m

do j = 1, mp
  do i = 0, nx
    m = mod(2*nx - i, 2*nx)
    pr(i+1,2*j-2) = (zr(j,i) + zr(j,m)) / 2
    pi(i+1,2*j-2) = (zi(j,i) - zi(j,m)) / 2
    pr(i+1,2*j-1) = (zi(j,i) + zi(j,m)) / 2
    pi(i+1,2*j-1) = (zr(j,m) - zr(j,i)) / 2
  enddo
  pr(nx+2:,2*j-2:2*j-1) = 0
  pi(nx+2:,2*j-2:2*j-1) = 0
enddo

end subroutine split

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine store (pr, pi)
!
! Keep the transform of the plane.
!-

subroutine store (pr, pi)

real(rp) pr(mb, 0:2*ny-1), pi(mb, 0:2*ny-1)

wr = pr
wi = pi

end subroutine store

end subroutine charge_plane

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine z_lines (pz, ky, ny, nz, mb, wr, wi, g, a, b, c, d, hr, hi, vr, vi)
!
! For one ky: z transform, times the three Green functions, back.
!-

subroutine z_lines (pz, ky, ny, nz, mb, wr, wi, g, a, b, c, d, hr, hi, vr, vi)

type (plan_struct), intent(in) :: pz
integer, intent(in) :: ky, ny, nz, mb
real(rp), intent(in) :: wr(mb, 0:2*ny-1, 0:nz-1), wi(mb, 0:2*ny-1, 0:nz-1), g(mb, 0:nz, 0:ny, 3)
real(rp), intent(inout) :: a(mb, 0:2*nz-1), b(mb, 0:2*nz-1), c(mb, 0:2*nz-1), d(mb, 0:2*nz-1), hr(mb, 0:2*nz-1), hi(mb, 0:2*nz-1)
real(rp), intent(out) :: vr(mb, 0:nz-1, 3), vi(mb, 0:nz-1, 3)
real(rp) sg
integer k, ic, jj, kk, i
logical in_x

do k = 0, nz - 1
  a(:,k) = wr(:,ky,k)
  b(:,k) = wi(:,ky,k)
enddo
call fft (pz, mb, a, b, c, d, .true., .false., in_x)
if (in_x) then
  hr = a
  hi = b
else
  hr = c
  hi = d
endif
jj = min(ky, 2*ny - ky)
do ic = 1, 3
  do k = 0, 2*nz - 1
    kk = min(k, 2*nz - k)
    sg = 1
    if ((ic == 2 .and. ky > ny) .or. (ic == 3 .and. k > nz)) sg = -1
    !$omp simd
    do i = 1, mb
      a(i,k) = sg * g(i,kk,jj,ic) * hi(i,k)
      b(i,k) = -(sg * g(i,kk,jj,ic) * hr(i,k))
    enddo
  enddo
  call fft (pz, mb, b, a, d, c, .false., .true., in_x)
  if (in_x) then
    vr(:,:,ic) = a(:,0:nz-1)
    vi(:,:,ic) = b(:,0:nz-1)
  else
    vr(:,:,ic) = c(:,0:nz-1)
    vi(:,:,ic) = d(:,0:nz-1)
  endif
enddo

end subroutine z_lines

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine field_plane (px, py, nx, ny, nz, mb, k, vr, vi, a, b, c, d, scale, ic, fld)
!
! y and x transforms back for one plane of one field component.
!-

subroutine field_plane (px, py, nx, ny, nz, mb, k, vr, vi, a, b, c, d, scale, ic, fld)

type (plan_struct), intent(in) :: px, py
integer, intent(in) :: nx, ny, nz, mb, k, ic
real(rp), intent(in) :: vr(mb, 0:nz-1, 0:2*ny-1), vi(mb, 0:nz-1, 0:2*ny-1), scale
real(rp), intent(inout) :: a(*), b(*), c(*), d(*), fld(4, nx, ny)
integer mp
logical in_x

mp = (ny + 1) / 2
call load (a, b)
call fft (py, mb, b, a, d, c, .false., .true., in_x)
if (in_x) then
  call join (a, b, c, d)
  call fft (px, mp, d, c, b, a, .false., .true., in_x)
  if (in_x) then
    call store (c, d)
  else
    call store (a, b)
  endif
else
  call join (c, d, a, b)
  call fft (px, mp, b, a, d, c, .false., .true., in_x)
  if (in_x) then
    call store (a, b)
  else
    call store (c, d)
  endif
endif

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine load (pr, pi)
!
! The lines of plane k.
!-

subroutine load (pr, pi)

real(rp) pr(mb, 0:2*ny-1), pi(mb, 0:2*ny-1)
integer j

do j = 0, 2*ny - 1
  pr(:,j) = vr(:,k,j)
  pi(:,j) = vi(:,k,j)
enddo

end subroutine load

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine join (pr, pi, zr, zi)
!
! The spectrum of line 2j-1 plus i times that of line 2j
!-

subroutine join (pr, pi, zr, zi)

real(rp) pr(mb, 0:2*ny-1), pi(mb, 0:2*ny-1), zr(mp, 0:2*nx-1), zi(mp, 0:2*nx-1)
integer i, j, u, w

do j = 1, mp
  u = 2*j - 2
  w = 2*j - 1
  if (w >= ny) then
    pr(:,w) = 0
    pi(:,w) = 0
  endif
  do i = 0, nx
    zr(j,i) = pr(i+1,u) - pi(i+1,w)
    zi(j,i) = pi(i+1,u) + pr(i+1,w)
  enddo
  do i = 1, nx - 1
    zr(j,2*nx-i) = pr(i+1,u) + pi(i+1,w)
    zi(j,2*nx-i) = pr(i+1,w) - pi(i+1,u)
  enddo
enddo

end subroutine join

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine store (zr, zi)
!
! Put the lines into the field array.
!-

subroutine store (zr, zi)

real(rp) zr(mp, 0:2*nx-1), zi(mp, 0:2*nx-1)
integer i, j

do j = 1, mp
  do i = 1, nx
    fld(ic,i,2*j-1) = scale * zr(j,i-1)
  enddo
  if (2*j <= ny) then
    do i = 1, nx
      fld(ic,i,2*j) = scale * zi(j,i-1)
    enddo
  endif
enddo

end subroutine store

end subroutine field_plane

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine GREEN (nx, ny, nz, mb, delta, gamma, gs, gk)
!
! The integrated Green functions of Ex, Ey, Ez for the separations 0..n of the mesh points (zero at n, which no
! pair of points has):
! Bmad's osc_get_cgrn_freespace, with its three antiderivatives (xlafun2) reduced to terms they share:
!     x atan(yz/(rx)) - z log(r+y) - y log(r+z)    and its cyclic permutations.
! xlafun2 has y log((r-z)/(r+z))/2 for the last term, which differs by y log(x^2+y^2)/2 and drops out of the
! differences. The three arctangents add up to +-pi/2.  gs: the functions of the separation.  gk (if present): i
! times their transforms on the doubled mesh.
!-

subroutine GREEN (nx, ny, nz, mb, delta, gamma, gs, gk)

integer, intent(in) :: nx, ny, nz, mb
real(dp), intent(in) :: delta(3), gamma
real(rp), intent(out) :: gs(0:nx, 0:ny, 0:nz, 3)
real(rp), intent(inout), optional :: gk(mb, 0:nz, 0:ny, 3)
real(dp), allocatable :: f(:,:,:,:)
real(rp), allocatable :: t(:,:), u(:,:)
type (plan_struct), pointer :: px, py, pz
real(dp) h(3), x, y, z, r, lx, ly, lz, ax, ay, az, fac
integer i, j, k, ic

h = [delta(1), delta(2), delta(3) * gamma]
fac = 1 / product(h)
allocate (f(0:nx, 0:ny, 0:nz, 3))
px => plan_for(2*nx)
py => plan_for(2*ny)
pz => plan_for(2*nz)
!$omp parallel private(i, j, k, ic, x, y, z, r, lx, ly, lz, ax, ay, az, t, u)
!$omp do schedule(dynamic)
do k = 0, nz                             ! at the corners of the cells, from -1/2
  z = (k - 0.5_dp) * h(3)
  do j = 0, ny
    y = (j - 0.5_dp) * h(2)
    do i = 0, nx
      x = (i - 0.5_dp) * h(1)
      r = sqrt(x*x + y*y + z*z)
      lx = r + x
      if (i == 0) lx = (y*y + z*z) / (r - x)
      ly = r + y
      if (j == 0) ly = (x*x + z*z) / (r - y)
      lz = r + z
      if (k == 0) lz = (x*x + y*y) / (r - z)
      lx = log(lx)
      ly = log(ly)
      lz = log(lz)
      ax = atan(y*z / (r*x))
      ay = atan(x*z / (r*y))
      az = sign(pi/2, x*y*z) - ax - ay
      f(i,j,k,1) = x*ax - z*ly - y*lz
      f(i,j,k,2) = y*ay - x*lz - z*lx
      f(i,j,k,3) = z*az - y*lx - x*ly
    enddo
  enddo
enddo
!$omp do schedule(dynamic) collapse(2)
do ic = 1, 3
  do k = 0, nz
    gs(:,:,k,ic) = 0
    if (k == nz) cycle
    do j = 0, ny - 1
      do i = 0, nx - 1
        gs(i,j,k,ic) = real((((f(i+1,j+1,k+1,ic) - f(i,j+1,k+1,ic)) - (f(i+1,j,k+1,ic) - f(i,j,k+1,ic))) &
                - ((f(i+1,j+1,k,ic) - f(i,j+1,k,ic)) - (f(i+1,j,k,ic) - f(i,j,k,ic)))) * merge(fac, fac * gamma, ic == 3), rp)
      enddo
    enddo
  enddo
enddo
if (present(gk)) then
  !$omp do schedule(dynamic) collapse(2)
  do ic = 1, 3
    do k = 0, nz
      allocate (t(0:ny, 0:nx), u(0:nx, 0:ny))
      t = transpose(gs(:,:,k,ic))
      call symmetric (px, ny + 1, nx, t, ic == 1)
      u = transpose(t)
      call symmetric (py, nx + 1, ny, u, ic == 2)
      f(:,:,k,ic) = u
      deallocate (t, u)
    enddo
  enddo
  !$omp do schedule(dynamic) collapse(2)
  do ic = 1, 3
    do j = 0, ny
      allocate (t(0:nx, 0:nz))
      t = real(f(:,j,:,ic), rp)
      call symmetric (pz, nx + 1, nz, t, ic == 3)
      gk(1:nx+1,:,j,ic) = t
      gk(nx+2:,:,j,ic) = 0
      deallocate (t)
    enddo
  enddo
endif
!$omp end parallel

end subroutine GREEN

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine symmetric (p, nb, n, a, odd)
!
! Transforms of nb real functions on the circle of 2n points that are even, or odd, from their values at 0..n, in place. For
! odd functions i times the transform.  Two go through one complex transform.
!-

subroutine symmetric (p, nb, n, a, odd)

type (plan_struct), intent(in) :: p
integer, intent(in) :: nb, n
real(rp), intent(inout) :: a(nb, 0:n)
logical, intent(in) :: odd
real(rp) xr((nb+1)/2, 0:2*n-1), xi((nb+1)/2, 0:2*n-1), yr((nb+1)/2, 0:2*n-1), yi((nb+1)/2, 0:2*n-1), sg
integer h, i, k
logical in_x

h = (nb + 1) / 2
sg = 1
if (odd) sg = -1
xi(h,:) = 0
do k = 0, n
  xr(:,k) = a(1:h,k)
  xi(1:nb-h,k) = a(h+1:nb,k)
enddo
if (odd) then
  xr(:,0) = 0
  xi(:,0) = 0
  xr(:,n) = 0
  xi(:,n) = 0
endif
do k = 1, n - 1
  xr(:,2*n-k) = sg * xr(:,k)
  xi(:,2*n-k) = sg * xi(:,k)
enddo
call fft (p, h, xr, xi, yr, yi, .false., .false., in_x)
if (.not. in_x) then
  xr(:,0:n) = yr(:,0:n)
  xi(:,0:n) = yi(:,0:n)
endif
do k = 0, n
  if (odd) then
    a(1:h,k) = -xi(:,k)
    a(h+1:nb,k) = xr(1:nb-h,k)
  else
    a(1:h,k) = xr(:,k)
    a(h+1:nb,k) = xi(1:nb-h,k)
  endif
enddo

end subroutine symmetric
