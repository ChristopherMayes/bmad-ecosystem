! The body of an lcavity: one of the kernels of the bunch engine, see bunch_engine_kern.inc. It is in a file of its own because
! gfortran on an arm64 Mac vectorizes it only without a flag that the other kernels need: see bmad/CMakeLists.txt.
!
! This file is the inside of a module. The files bunch_engine_cav*.f90 define the kind RK and include it.
use, intrinsic :: iso_c_binding
implicit none
private
integer, parameter :: rp = RK
integer, parameter :: nc = 20

public :: cavity_blk

contains

#include "bunch_engine_fun.inc"

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine cavity_blk (m, x, px, y, py, z, pz, al, c, ns, a)
!
! The stair-step body of an lcavity (track_a_lcavity): ns times an energy kick, with the ponderomotive half
! kicks of a standing wave around it, and a drift. There may be a thousand steps, each changing the coordinates by a
! few units of the last place in single precision. So the changes of x, y, z and of the energy are gathered in sums that
! start from zero, the transverse momenta stay in units of the entrance p0c (the energy kick then does not touch
! them), and pz is made new in each step from the energy. A lost particle keeps its entrance coordinates.
!
! Per step: a(1) V, a(2) V cphi - dE_ref: kick amplitude, both / p0c_entrance;  a(3) w = p0c_entrance / p0c,
! a(4) E_tot / p0c, a(5) (mc^2/p0c)^2
! after the kick;  a(6) drift length;  a(7), a(8) ponderomotive coefficients before and after, / w.
!-

subroutine cavity_blk (m, x, px, y, py, z, pz, al, c, ns, a)

integer, intent(in) :: m, ns
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp), intent(in) :: a(8, ns)
real(rp) kz, cphi, sphi, w, e, mr, ds, v, dv, ca, cb, mr0, e0, wo
real(rp) u, q, d, g1, t, xx, yy, ax, ay, t2, sm, l
real(rp) p(m), g(m), ib(m), d0(m), dd(m), dx(m), dy(m), dz(m), qx(m), qy(m)
logical ok, live(m)
integer i, j

kz = c(1)
cphi = c(2)
sphi = c(3)
mr0 = c(5)
e0 = c(6)
wo = 1
e = e0
!$omp simd
do i = 1, m
  live(i) = al(i) > 0
  p(i) = 1 + pz(i)
  g(i) = mr0 / (p(i) * p(i))
  ib(i) = 1 + sqrt_one(g(i))
  d0(i) = pz(i) * (2 + pz(i)) / (p(i) * ib(i) + e0)
  dd(i) = 0
  dx(i) = 0
  dy(i) = 0
  dz(i) = 0
  qx(i) = px(i)
  qy(i) = py(i)
enddo
do j = 1, ns
  v = a(1,j)
  dv = a(2,j)
  w = a(3,j)
  e = a(4,j)
  mr = a(5,j)
  ds = a(6,j)
  ca = a(7,j)
  cb = a(8,j)
  if (ca /= 0) call pond (ca, wo)
  wo = w
  !$omp simd private(u, q, d, g1, t, ax, ay, t2, sm, l, ok)
  do i = 1, m
    t = z(i) + dz(i)
    d = -kz * t * ib(i)
    q = -d * d
    dd(i) = dd(i) + (v * (cphi * csm1(q) - sphi * (sn(q) * d)) + dv)
    q = (d0(i) + dd(i)) * w
    u = q * (2 * e + q)
    ok = live(i) .and. 1 + u > 0 .and. e + q > 0
    u = merge(u, 0._rp, ok)
    p(i) = 1 + sqrt_one(u)
    g1 = mr / (p(i) * p(i))
    dz(i) = dz(i) + t * sqrt_one((g(i) - g1) / (1 + g1))
    g(i) = g1
    ib(i) = 1 + sqrt_one(g1)
    live(i) = ok
  enddo
  if (cb /= 0) call pond (cb, w)
  if (ds == 0) cycle
  !$omp simd private(u, q, ax, ay, t2, sm, l, ok)
  do i = 1, m
    q = (d0(i) + dd(i)) * w
    u = q * (2 * e + q)
    ax = qx(i) * w / p(i)
    ay = qy(i) * w / p(i)
    t2 = ax * ax + ay * ay
    ok = live(i) .and. t2 < 1
    t2 = merge(t2, 0._rp, ok)
    u = merge(u, 0._rp, ok)
    sm = sqrt_one(-t2)
    l = ds / (1 + sm)
    dx(i) = dx(i) + l * ax
    dy(i) = dy(i) + l * ay
    dz(i) = dz(i) + ds * (sqrt_one(mr * u / (p(i) * p(i) + mr)) + sm / (1 + sm))
    live(i) = ok
  enddo
enddo
w = c(4)
!$omp simd private(q, u, ok)
do i = 1, m
  ok = live(i)
  q = (d0(i) + dd(i)) * w
  u = merge(q * (2 * e + q), 0._rp, ok)
  x(i) = merge(x(i) + dx(i), x(i), ok)
  y(i) = merge(y(i) + dy(i), y(i), ok)
  z(i) = merge(z(i) + dz(i), z(i), ok)
  px(i) = merge(qx(i) * w, px(i), ok)
  py(i) = merge(qy(i) * w, py(i), ok)
  pz(i) = merge(sqrt_one(u), pz(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

contains

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine pond (cp, wp)
!
! Wp = p0c_entrance / p0c here
!-

subroutine pond (cp, wp)

real(rp), intent(in) :: cp, wp
real(rp) co
integer i

!$omp simd private(co, xx, yy)
do i = 1, m
  co = cp / p(i)
  xx = x(i) + dx(i)
  yy = y(i) + dy(i)
  qx(i) = qx(i) - co * xx
  qy(i) = qy(i) - co * yy
  dz(i) = dz(i) - 0.5_rp * co * wp * (xx * xx + yy * yy) / p(i)
enddo

end subroutine pond

end subroutine cavity_blk
