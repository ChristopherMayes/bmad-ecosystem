! The kernels of the bunch engine: ONE source, compiled at two kinds (RK = c_double: the reference
! path; RK = c_float: the single-precision twin, the arithmetic a device runs). bunch_engine_dev_kern.h mirrors
! every expression in order, so with contraction off the twin and the device agree bit for bit.
!
! An element is expanded by the host (bunch_engine_compile_mod.f90) into a run of slices. Each slice is one kind below
! with its constants c(:) formed in FP64. Every kernel is in reference-plus-residual form.
!
!   kind          c(:)
!   1  drift      len, mr2                                   mr2 = (m c^2 / p0c)^2
!   2  quad       step, k1, mr2, quarterings                 one step of track_a_quadrupole's body
!   3  solenoid   len, kss0, mr2, quarterings                kss0 = ks / 2: solenoid_track_and_mat
!   4  bend       step, g_tot, dgr, cos_a, sin_a, cl, cc, lgr, mr2
!   5  bfringe    f, c_y2, c_x3, c_xy2, cb1, cb2, cb3        hwang_bend_edge_kick (basic_bend fringe)
!   17 cavity     kz, cphi, sphi, w_end, mr2, e0 (E_tot/p0c), all at the entrance; ib = steps;
!                 8 constants per step at aux(ia+1:): see bunch_engine_cav.inc
!   16 xfringe    entrance (1) or exit (0), g_tot, +-g_tot, 2 b fint hgap, sin e, cos e     exact_bend_edge_kick (full fringe)
!   6  hedge      c0, n, cn                                  hard_multipole_edge_kick for one order n (1 quad, 2 sextupole)
!   7  sedge      f1c, f2c                                   soft_quadrupole_edge_kick
!   8  bendk      len, g, dg, k1, kx, mr2, quarterings x, y  sbend_body_with_k1_map, one step (kx = k1 + g g_tot)
!   11 cfringe    kz, cphi, sphi, fz, mr2, smr               lcavity end fringe
!   13 rfkick     kz, cphi, sphi, vn, mr2, smr               one energy kick of track_a_rfcavity
!   14 solfringe c1                                         px += c1 y, py -= c1 x: apply_this_sol_fringe (Runge-Kutta only)
!   15 eref       r, r - 1                                   orbit_reference_energy_correction, r = p0c_old / p0c_new
!   60 rk         see rk_seg; field block at aux(ia+1:)      Runge-Kutta from edge to edge of the element,
!                 with stops at hard edges inside and wall tests
!   61 akick      sign, s; A block at aux(ia+1:)             vector potential kick at the edge of a field map
!   62 cavedge    cf, s, mr2, zshift; field block at aux(ia+1:)   edge kick of a cavity under Runge-Kutta
!   20 misalign   m11 m12 m21 m22, tx ty, d1 d2 d0, w(3,3) row major        offset_particle, straight elements
!   21 tilt       cos, sin
!   22 mult       b0 a0 b1 a1 ... b5 a5, g                   thin multipole kick, scale folded in; in a bend times (1 + g x)
!   23 patch      as misalign, then len, mr2, ct             track_a_patch: ds = d1 x + d2 y + d0 + len,
!                 ct = c t_offset beta0 + len (beta0 / beta0_end - 1)
!   24 multn      s, g; b0 a0 b1 a1 ... bn an at aux(ia+1:), ib = n      as 22 for any order, of s x and s y
!   25 k0l        kx, ky                                     dipole part of a thin multipole: the reference orbit bends with it
!   30 wiggler    len, k1x, k1y, kz2 entrance, fend, mr2, quarterings, kz2 exit, helical (1) or planar (0)
!                 track_a_wiggler, one step
!   40 rad        (aux(ia+1:ia+84): damp(6,6) row major, ref(6), xd(6), stoc(6,6));  ib = kick counter
!   41 aperture   x1 x2 y1 y2, shape, a11 a12 bx, a21 a22 by, 1/wx 1/wy
!                 shape 0: -x1 <= x <= x2, -y1 <= y <= y2.  1: the same on xa = a11 x + a12 y + bx, ya = a21 x + a22 y + by.
!                 2: ellipse (xa/wx)^2 + (ya/wy)^2 < 1.
!
! After a slice with lim > 0, the last of an element's body, a particle is also lost if Bmad's orbit_too_large would say so.
!
! al is > 0 for a live particle: its charge in units of a reference charge, 1 for all if the charges are equal,
! at most 64. A particle lost in slice k (counted along the whole line) gets al = -k and keeps the coordinates
! it had there; inside a Runge-Kutta element al = -(k + f), with f = 0.9 times the place in the element as a
! fraction of its length.
!
! In FP32 results too small for a normal number are set to zero while particles are tracked, as Metal does:
! the high powers of a small offset in a field map would otherwise make a CPU take some 100 cycles each.
!
! This file is the inside of a module. The files bunch_engine_kern*.f90 define the kind RK and the names of the
! entry points and include it. Calls to the OpenMP library need #ifdef _OPENMP here and not "!$": the file is compiled
! with -fopenmp-simd, with which gfortran takes the "!$" lines also in a build without OpenMP.
!
! The loops over the particles have schedule(runtime), which bunch_engine_track sets: see eng_loop_share.
!
! A short loop inside a particle loop has "!GCC$ unroll" with its number of passes. gfortran vectorizes the particle loop only
! when the short one is gone, and at -O2 it does not unroll that by itself.
!
! cavity_blk is in bunch_engine_cav.inc, a file of its own because it needs other compiler flags on a Mac: see bmad/CMakeLists.txt.
#ifndef RKTOL
#define RKTOL 8.0_rp
#endif
#ifndef RKABS
#define RKABS 8.0e-4_rp
#endif
#ifndef RKSTEP
#define RKSTEP 4000.0_rp
#endif
use, intrinsic :: iso_c_binding
use bunch_engine_struct, only: tslice
#ifdef _OPENMP
use omp_lib, only: omp_get_max_threads, omp_get_num_threads, omp_get_thread_num
#endif
implicit none
private
integer, parameter :: rp = RK
integer, parameter :: nc = 20, ngt = 1024

public :: TRK, TRKS, DEP, DEPT, MOM, DEP3
integer, parameter :: nblk = 512         ! particles tracked together
integer, parameter :: nl = 256           ! lanes of the moment sums
#ifndef FP32K
#define FP32K 0
#endif
#ifndef NVB
#define NVB 256
#endif
! particles in one Runge-Kutta step together: NVB bytes of each coordinate
integer, parameter :: nv = NVB * 8 / storage_size(1._rp)
integer(c_int64_t), allocatable, save :: hst(:,:)   ! DEP3: the mesh of each thread

contains

#include "bunch_engine_fun.inc"

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function dbeta_rel(pz, mr2) result (r)
!
! Beta/beta0 - 1
!-

pure elemental function dbeta_rel(pz, mr2) result (r)

real(rp), intent(in) :: pz, mr2
real(rp) r, p

p = 1 + pz
r = sqrt_one(mr2 * pz * (2 + pz) / (p * p + mr2))

end function dbeta_rel

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine cs_sn (w, nd, sc, c, s)
!
! c = cosh(sqrt(w)), s = sinh(sqrt(w)) / sqrt(w) (cos and sin(x)/x for w < 0). The series hold for |w| of
! order 1: the host asks for nd argument quarterings (sc = 4^-nd), undone here by the double-angle
! formulas in a form that keeps the relative accuracy of c - 1.
!-

pure elemental subroutine cs_sn (w, nd, sc, c, s)

real(rp), intent(in) :: w, sc
integer, intent(in) :: nd
real(rp), intent(out) :: c, s
real(rp) c1
integer j

c1 = csm1(w * sc)
s = sn(w * sc)
do j = 1, nd
  s = s * (1 + c1)
  c1 = 2 * c1 * (2 + c1)
enddo
c = 1 + c1

end subroutine cs_sn

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine cm_sn (w, nd, sc, c1, s)
!
! As cs_sn, returning c1 = c - 1.
!-

pure elemental subroutine cm_sn (w, nd, sc, c1, s)

real(rp), intent(in) :: w, sc
integer, intent(in) :: nd
real(rp), intent(out) :: c1, s
integer j

c1 = csm1(w * sc)
s = sn(w * sc)
do j = 1, nd
  s = s * (1 + c1)
  c1 = 2 * c1 * (2 + c1)
enddo

end subroutine cm_sn

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function dbeta_kick(pz, dk, mr2) result (d)
!
! update_beta_after_pz_kick: the relative change of beta (and of z) when pz changes by dk.
!-

pure elemental function dbeta_kick(pz, dk, mr2) result (d)

real(rp), intent(in) :: pz, dk, mr2
real(rp) d, p, eps, g, e2, s

p = 1 + pz
eps = dk / p
g = eps * (2 + eps)
e2 = p * p + mr2
s = sqrt(1 + g * (p * p) / e2)
d = g * (mr2 / e2) / (s * (1 + eps + s))

end function dbeta_kick

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function zpos(z, pz, mode, mr2, dct) result (q)
!
! The longitudinal position a host mesh uses: z (mode 0), z / beta (1), z - dct * beta (2).
!-

pure elemental function zpos(z, pz, mode, mr2, dct) result (q)

real(rp), intent(in) :: z, pz, mr2, dct
integer, intent(in) :: mode
real(rp) q, p, e

p = 1 + pz
e = sqrt(p * p + mr2)
q = z
if (mode == 1) q = z * (e / p)
if (mode == 2) q = z - dct * (p / e)

end function zpos

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function tri_overlap(u, h, b) result (ov)
!
! The part of a unit triangle of full width h centred at u that lies in the bin [b-1, b] (bin units).
!-

pure elemental function tri_overlap(u, h, b) result (ov)

real(rp), intent(in) :: u, h, b
real(rp) ov, u0, u1, a1, a2, ih2

u0 = u - h / 2
u1 = u + h / 2
ih2 = 2 / (h * h)
ov = 0
a1 = max(u0, b - 1)
a2 = min(u, b)
if (a2 > a1) ov = ((a2 - u0) * (a2 - u0) - (a1 - u0) * (a1 - u0)) * ih2
a1 = max(u, b - 1)
a2 = min(u1, b)
if (a2 > a1) ov = ov + ((a1 - u1) * (a1 - u1) - (a2 - u1) * (a2 - u1)) * ih2

end function tri_overlap

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function cs(w) result (r)
!
! Cosh(sqrt(w)), or cos(sqrt(-w))
!-

pure elemental function cs(w) result (r)

real(rp), intent(in) :: w
real(rp) r

r = 1 + csm1(w)

end function cs

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function exm1(w) result (r)
!
! Exp(w) - 1
!-

pure elemental function exm1(w) result (r)

real(rp), intent(in) :: w
real(rp) r

r = w*(1+w*(1._rp/2+w*(1._rp/6+w*(1._rp/24+w*(1._rp/120+w*(1._rp/720+w*(1._rp/5040+w*(1._rp/40320+w/362880))))))))

end function exm1

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function asn(q) result (r)
!
! Asin(s)/s, q = s^2
!-

pure elemental function asn(q) result (r)

real(rp), intent(in) :: q
real(rp) r

r = 1+q*(1._rp/6+q*(3._rp/40+q*(15._rp/336+q*(105._rp/3456+q*(945._rp/42240+q*(10395._rp/599040+q*(135135._rp/9676800)))))))

end function asn

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine drift_blk (m, x, px, y, py, z, pz, al, c)
!
! Exact drift of length c(1) for a block of m particles.
!-

subroutine drift_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) ip, a, b, t2, ps, l, len, mr2
logical ok
integer i

len = c(1)
mr2 = c(2)
!$omp simd private(ip, a, b, t2, ps, l, ok)
do i = 1, m
  ip = 1 / (1 + pz(i))
  a = px(i) * ip
  b = py(i) * ip
  t2 = a * a + b * b
  ok = t2 < 1 .and. al(i) > 0
  t2 = merge(t2, 0._rp, ok)
  ps = sqrt(1 - t2)
  l = len / ps
  x(i) = merge(x(i) + l * a, x(i), ok)
  y(i) = merge(y(i) + l * b, y(i), ok)
  z(i) = merge(z(i) + len * (dbeta_rel(pz(i), mr2) + sqrt_one(-t2) / ps), z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine drift_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine quad_blk (m, x, px, y, py, z, pz, al, c)
!
! One step of a quadrupole, as Bmad's track_a_quadrupole: the linear map at the particle's own momentum and
! the change of z.
!-

subroutine quad_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) p, ip, k, h, w, cx, sx, cy, sy, zx1, zx2, zx3, zy1, zy2, zy3, xx, pxx, yy, pyy, zz, x0, px0, y0, py0
real(rp) a, b, t2, ps, q, g, ds(3), k1l, step, mr2, sc, cxa(m), sxa(m), cya(m), sya(m)
logical ok, in
integer i, j, nd

step = c(1)
k1l = c(2)
mr2 = c(3)
h = step / 2
nd = nint(c(4))
sc = 0.25_rp**nd
ds = [step / 6, 2 * step / 3, step / 6]
! The transfer-matrix functions first, so that the usual case (no argument quartering) stays a SIMD loop.
if (nd == 0) then
  !$omp simd private(w)
  do i = 1, m
    w = k1l * (1 / (1 + pz(i))) * h * h
    cxa(i) = cs(-w)
    sxa(i) = sn(-w) * h
    cya(i) = cs(w)
    sya(i) = sn(w) * h
  enddo
else
  do i = 1, m
    w = k1l * (1 / (1 + pz(i))) * h * h
    call cs_sn (-w, nd, sc, cxa(i), sxa(i))
    sxa(i) = sxa(i) * h
    call cs_sn (w, nd, sc, cya(i), sya(i))
    sya(i) = sya(i) * h
  enddo
endif
!$omp simd private(p, ip, k, w, cx, sx, cy, sy, zx1, zx2, zx3, zy1, zy2, zy3, xx, pxx, yy, pyy, zz) &
!$omp&     private(x0, px0, y0, py0, a, b, t2, ps, q, g, ok, in, j)
do i = 1, m
  p = 1 + pz(i)
  ip = 1 / p
  k = k1l * ip
  w = k * h * h
  cx = cxa(i)
  sx = sxa(i)
  cy = cya(i)
  sy = sya(i)
  zx1 = -k * (h - cx * sx) / 4
  zx2 = k * sx * sx * ip / 2
  zx3 = -(cx * sx + h) * ip * ip / 4
  zy1 =  k * (h - cy * sy) / 4
  zy2 = -k * sy * sy * ip / 2
  zy3 = -(cy * sy + h) * ip * ip / 4
  xx = x(i)
  pxx = px(i)
  yy = y(i)
  pyy = py(i)
  zz = z(i)
  ok = .true.
  !GCC$ unroll 3
  do j = 1, 3
    a = pxx * ip
    b = pyy * ip
    t2 = a * a + b * b
    in = t2 < 1
    t2 = merge(t2, 0._rp, in)
    ok = ok .and. in
    ps = sqrt(1 - t2)
    q = 1 + ps
    g = t2 / (ps * q)
    xx = xx + ds(j) * a * g
    yy = yy + ds(j) * b * g
    zz = zz - ds(j) * t2 * t2 * (2 + ps) / (2 * ps * q * q)
    if (j == 3) exit
    x0 = xx
    px0 = pxx
    y0 = yy
    py0 = pyy
    zz = zz + zx1*x0*x0 + zx2*x0*px0 + zx3*px0*px0 + zy1*y0*y0 + zy2*y0*py0 + zy3*py0*py0
    xx = cx*x0 + sx*ip*px0
    pxx = -k*sx*p*x0 + cx*px0
    yy = cy*y0 + sy*ip*py0
    pyy =  k*sy*p*y0 + cy*py0
  enddo
  zz = zz + step * dbeta_rel(pz(i), mr2)
  ok = ok .and. al(i) > 0
  x(i) = merge(xx, x(i), ok)
  px(i) = merge(pxx, px(i), ok)
  y(i) = merge(yy, y(i), ok)
  py(i) = merge(pyy, py(i), ok)
  z(i) = merge(zz, z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine quad_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine sol_blk (m, x, px, y, py, z, pz, al, c)
!
! solenoid_track_and_mat in canonical coordinates. With c = cos(kl), s = sin(kl), kl = kss0 len / ps, the
! matrix is the identity plus terms that are small with the rotation angle: c^2 - 1 = -s^2 is used throughout.
!-

subroutine sol_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) len, kss0, mr2, sc, p, xp, yp, ff, ps, kl, cc, ss, sl, s2, cs2, x0, px0, y0, py0, zn, cw(m), sw(m)
logical ok
integer i, nd

len = c(1)
kss0 = c(2)
mr2 = c(3)
nd = nint(c(4))
sc = 0.25_rp**nd
if (nd == 0) then
  !$omp simd private(p, xp, yp, ff, kl)
  do i = 1, m
    p = 1 + pz(i)
    xp = px(i) + kss0 * y(i)
    yp = py(i) - kss0 * x(i)
    ff = p * p - xp * xp - yp * yp
    ff = merge(ff, 1._rp, ff > 0)
    kl = kss0 * len / sqrt(ff)
    cw(i) = cs(-(kl * kl))
    sw(i) = sn(-(kl * kl))
  enddo
else
  do i = 1, m
    p = 1 + pz(i)
    xp = px(i) + kss0 * y(i)
    yp = py(i) - kss0 * x(i)
    ff = p * p - xp * xp - yp * yp
    ff = merge(ff, 1._rp, ff > 0)
    kl = kss0 * len / sqrt(ff)
    call cs_sn (-(kl * kl), nd, sc, cw(i), sw(i))
  enddo
endif
!$omp simd private(p, xp, yp, ff, ps, kl, cc, ss, sl, s2, cs2, x0, px0, y0, py0, zn, ok)
do i = 1, m
  p = 1 + pz(i)
  xp = px(i) + kss0 * y(i)
  yp = py(i) - kss0 * x(i)
  ff = p * p - xp * xp - yp * yp
  ok = al(i) > 0 .and. ff > 0
  ff = merge(ff, 1._rp, ff > 0)
  ps = sqrt(ff)
  kl = kss0 * len / ps
  cc = cw(i)
  ss = sw(i) * kl
  sl = sw(i) * len / ps
  s2 = ss * ss
  cs2 = cc * ss
  x0 = x(i)
  px0 = px(i)
  y0 = y(i)
  py0 = py(i)
  zn = z(i) + len * (dbeta_rel(pz(i), mr2) - (xp * xp + yp * yp) / (ps * (ps + p)))
  x(i)  = merge(x0  + (cc * sl * px0 + cs2 * y0 + ss * sl * py0 - s2 * x0), x0, ok)
  px(i) = merge(px0 + (cs2 * py0 - kss0 * cs2 * x0 - kss0 * s2 * y0 - s2 * px0), px0, ok)
  y(i)  = merge(y0  + (cc * sl * py0 - cs2 * x0 - ss * sl * px0 - s2 * y0), y0, ok)
  py(i) = merge(py0 + (kss0 * s2 * x0 - cs2 * px0 - kss0 * cs2 * y0 - s2 * py0), py0, ok)
  z(i) = merge(zn, z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine sol_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine hedge_blk (m, x, px, y, py, z, pz, al, c)
!
! hard_multipole_edge_kick for one multipole order n. c0 holds the strength, the edge sign and 1 / (4 (n + 2)).
! With P = (x + i y)^(n+1), D = (n + 1) (x + i y)^n:  fx = cab Re[P (x - i cn y)],  fy = cab Re[P (y + i cn x)].
!-

subroutine hedge_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) c0, cn, ip, cab, pr1, pi1, t, pr, pim, dr, di, fx, fxx, fxy, fy, fyx, fyy, den, pxn, pyn
logical ok
integer i, j, nn

c0 = c(1)
nn = nint(c(2))
cn = c(3)
!$omp simd private(ip, cab, pr1, pi1, t, pr, pim, dr, di, fx, fxx, fxy, fy, fyx, fyy, den, pxn, pyn, ok, j)
do i = 1, m
  ok = al(i) > 0
  ip = 1 / (1 + pz(i))
  cab = c0 * ip
  pr1 = x(i)
  pi1 = y(i)
  do j = 2, nn
    t = pr1 * x(i) - pi1 * y(i)
    pi1 = pr1 * y(i) + pi1 * x(i)
    pr1 = t
  enddo
  pr = pr1 * x(i) - pi1 * y(i)
  pim = pr1 * y(i) + pi1 * x(i)
  dr = (nn + 1) * pr1
  di = (nn + 1) * pi1
  fx  = cab * (pr * x(i) + cn * pim * y(i))
  fxx = cab * (dr * x(i) + cn * di * y(i) + pr)
  fxy = cab * (cn * dr * y(i) - di * x(i) + cn * pim)
  fy  = cab * (pr * y(i) - cn * pim * x(i))
  fyx = cab * (dr * y(i) - cn * di * x(i) - cn * pim)
  fyy = cab * (pr - di * y(i) - cn * dr * x(i))
  den = (1 - fxx) * (1 - fyy) - fxy * fyx
  pxn = px(i) + (((1 - fyy) * fxx + fxy * fyx) * px(i) + fyx * py(i)) / den
  pyn = py(i) + (fxy * px(i) + ((1 - fxx) * fyy + fxy * fyx) * py(i)) / den
  x(i) = merge(x(i) - fx, x(i), ok)
  y(i) = merge(y(i) - fy, y(i), ok)
  z(i) = merge(z(i) + (pxn * fx + pyn * fy) * ip, z(i), ok)
  px(i) = merge(pxn, px(i), ok)
  py(i) = merge(pyn, py(i), ok)
enddo

end subroutine hedge_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine sedge_blk (m, x, px, y, py, z, pz, al, c)
!
! soft_quadrupole_edge_kick: f1 = f1c / (1 + pz), f2 = f2c / (1 + pz); exp(+-f1) as series of exp - 1.
!-

subroutine sedge_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) f1c, f2c, ip, f1, f2, ep, em, vx, vy, zn
logical ok
integer i

f1c = c(1)
f2c = c(2)
!$omp simd private(ip, f1, f2, ep, em, vx, vy, zn, ok)
do i = 1, m
  ok = al(i) > 0
  ip = 1 / (1 + pz(i))
  f1 = f1c * ip
  f2 = f2c * ip
  ep = exm1(f1)
  em = exm1(-f1)
  vx = px(i) * ip
  vy = py(i) * ip
  zn = z(i) - (f1 * x(i) + f2 * (1 + f1 / 2) * vx * (1 + em)) * vx + (f1 * y(i) + f2 * (1 - f1 / 2) * vy * (1 + ep)) * vy
  x(i) = merge(x(i) + (x(i) * ep + vx * f2), x(i), ok)
  px(i) = merge(px(i) + px(i) * em, px(i), ok)
  y(i) = merge(y(i) + (y(i) * em - vy * f2), y(i), ok)
  py(i) = merge(py(i) + py(i) * ep, py(i), ok)
  z(i) = merge(zn, z(i), ok)
enddo

end subroutine sedge_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rfkick_blk (m, x, px, y, py, z, pz, al, c)
!
! One energy kick of track_a_rfcavity. The phase is Phi + d with d = kz z / beta the particle's own angle, and
! sin(Phi + d) - sin(Phi) comes from the series (|d| < 1.5). vn = voltage / p0c for this kick.
!-

subroutine rfkick_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) kz, cphi, sphi, vn, mr2, smr, p, e, ib, d, q, dsn, de, a, pz1
logical ok
integer i

kz = c(1)
cphi = c(2)
sphi = c(3)
vn = c(4)
mr2 = c(5)
smr = c(6)
!$omp simd private(p, e, ib, d, q, dsn, de, a, pz1, ok)
do i = 1, m
  p = 1 + pz(i)
  e = sqrt(p * p + mr2)
  ib = e / p
  d = kz * z(i) * ib
  q = -d * d
  dsn = sphi * csm1(q) + cphi * (sn(q) * d)
  de = vn * (sphi + dsn)
  ok = al(i) > 0 .and. e + de > smr
  a = (2 * e * de + de * de) / (p * p)
  pz1 = pz(i) + p * sqrt_one(merge(a, 0._rp, ok))
  z(i) = merge(z(i) * ib * ((1 + pz1) / (e + de)), z(i), ok)
  pz(i) = merge(pz1, pz(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine rfkick_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bend_blk (m, x, px, y, py, z, pz, al, c)
!
! One step of the exact sector bend (general case of Bmad's track_a_bend), in residuals: no expression
! subtracts two numbers of the size of the bending radius to leave one of the size of the beam.
! With p = 1 + pz, pt^2 = p^2 - py^2, ps = sqrt(pt^2 - px^2), a the angle of the step:
!   dps = ps - 1, dd = dps - dgr - g_tot x                 the curvature residual
!   px2 = px cos(a) + dd sin(a)
!   ee  = (px - px2) / g_tot = px cc - dd cl               regular as the angle goes to zero
!   x2  = x cos(a) + ee (px + px2) / (ps + ps2) + (dps - dgr) cc + px cl
!   w   = (phi1 - phi2) / g_tot, from sin(phi1 - phi2) = (sf1 - sf2) kk
!   y2  = y + py (lgr + w),   z2 = z + step dbeta + lgr (dgr - pz) - p w
! with cl = sin(a) / g_tot, cc = (1 - cos(a)) / g_tot, lgr = step g / g_tot.
! The reference orbit (x = px = pz = 0, dgr = 0) gives zero in every term but the first.
!-

subroutine bend_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) p, pt2, e2, dps, dd, pxn, dps2, ee, ipt, sf1, sf2, cf1, cf2, kk, sh, w, xn, yn, zn
real(rp) g_tot, dgr, cos_a, sin_a, cl, cc, lgr, step, mr2
logical ok
integer i

step = c(1)
g_tot = c(2)
dgr = c(3)
cos_a = c(4)
sin_a = c(5)
cl = c(6)
cc = c(7)
lgr = c(8)
mr2 = c(9)
!$omp simd private(p, pt2, e2, dps, dd, pxn, dps2, ee, ipt, sf1, sf2, cf1, cf2, kk, sh, w, xn, yn, zn, ok)
do i = 1, m
  p = 1 + pz(i)
  pt2 = p * p - py(i) * py(i)
  e2 = pz(i) * (2 + pz(i)) - py(i) * py(i)
  ok = pt2 > 0 .and. px(i) * px(i) < pt2
  dps = sqrt_one(merge(e2 - px(i) * px(i), 0._rp, ok))
  dd = dps - dgr - g_tot * x(i)
  pxn = px(i) * cos_a + dd * sin_a
  ok = ok .and. pxn * pxn < pt2
  dps2 = sqrt_one(merge(e2 - pxn * pxn, 0._rp, ok))
  ee = px(i) * cc - dd * cl
  ipt = 1 / sqrt(merge(pt2, 1._rp, ok))
  sf1 = px(i) * ipt
  sf2 = pxn * ipt
  cf1 = (1 + dps) * ipt
  cf2 = (1 + dps2) * ipt
  kk = cf2 + sf2 * (sf1 + sf2) / (cf1 + cf2)
  sh = kk * (g_tot * ee * ipt)
  w = asn(sh * sh) * kk * ee * ipt
  xn = x(i) * cos_a + ee * (px(i) + pxn) / (2 + dps + dps2) + (dps - dgr) * cc + px(i) * cl
  yn = y(i) + py(i) * (lgr + w)
  zn = z(i) + step * dbeta_rel(pz(i), mr2) + lgr * (dgr - pz(i)) - p * w
  ok = ok .and. al(i) > 0
  x(i) = merge(xn, x(i), ok)
  px(i) = merge(pxn, px(i), ok)
  y(i) = merge(yn, y(i), ok)
  z(i) = merge(zn, z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine bend_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bendk_blk (m, x, px, y, py, z, pz, al, c)
!
! sbend_body_with_k1_map: the paraxial map of a bend with a gradient about the off-momentum orbit
! x_c = (g pz - dg) / kx, written as the identity plus terms in c - 1 and s.
!-

subroutine bendk_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) len, g, dg, k1, kx, mr2, scx, scy, p, ip, xc, c1x, cx, sx, c1y, cy, sy, r1, tx, ty, zn, xn, pxn, yn, pyn
real(rp) c1xa(m), sxa(m), c1ya(m), sya(m)
logical ok
integer i, ndx, ndy

len = c(1)
g = c(2)
dg = c(3)
k1 = c(4)
kx = c(5)
mr2 = c(6)
ndx = nint(c(7))
ndy = nint(c(8))
scx = 0.25_rp**ndx
scy = 0.25_rp**ndy
if (ndx == 0 .and. ndy == 0) then
  !$omp simd private(ip)
  do i = 1, m
    ip = 1 / (1 + pz(i))
    c1xa(i) = csm1(-(kx * ip * len * len))
    sxa(i) = sn(-(kx * ip * len * len)) * len
    c1ya(i) = csm1(k1 * ip * len * len)
    sya(i) = sn(k1 * ip * len * len) * len
  enddo
else
  do i = 1, m
    ip = 1 / (1 + pz(i))
    call cm_sn (-(kx * ip * len * len), ndx, scx, c1xa(i), sxa(i))
    sxa(i) = sxa(i) * len
    call cm_sn (k1 * ip * len * len, ndy, scy, c1ya(i), sya(i))
    sya(i) = sya(i) * len
  enddo
endif
!$omp simd private(p, ip, xc, c1x, cx, sx, c1y, cy, sy, r1, tx, ty, zn, xn, pxn, yn, pyn, ok)
do i = 1, m
  ok = al(i) > 0
  p = 1 + pz(i)
  ip = 1 / p
  xc = (g * pz(i) - dg) / kx
  c1x = c1xa(i)
  cx = 1 + c1x
  sx = sxa(i)
  c1y = c1ya(i)
  cy = 1 + c1y
  sy = sya(i)
  r1 = x(i) - xc
  tx = -(kx * ip)
  ty = k1 * ip
  zn = z(i) - g * xc * len - g * sx * r1 + g * c1x / kx * px(i) &
       + tx * (len - cx * sx) / 4 * r1 * r1 - tx * sx * sx * ip / 2 * r1 * px(i) - (len + cx * sx) * ip * ip / 4 * px(i) * px(i) &
       + ty * (len - cy * sy) / 4 * y(i) * y(i) - ty * sy * sy * ip / 2 * y(i) * py(i) - (len + &
               cy * sy) * ip * ip / 4 * py(i) * py(i)
  zn = zn + len * dbeta_rel(pz(i), mr2)
  xn = x(i) + (c1x * r1 + sx * px(i) * ip)
  pxn = px(i) + (c1x * px(i) - kx * sx * r1)
  yn = y(i) + (c1y * y(i) + sy * py(i) * ip)
  pyn = py(i) + (c1y * py(i) + k1 * sy * y(i))
  x(i) = merge(xn, x(i), ok)
  px(i) = merge(pxn, px(i), ok)
  y(i) = merge(yn, y(i), ok)
  py(i) = merge(pyn, py(i), ok)
  z(i) = merge(zn, z(i), ok)
enddo

end subroutine bendk_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine dip_fringe (x, px, y, py, z, ps, pp, b, kap2, ok, dp)
!
! bmad_fringe_dipoler: the hard edge dipole fringe at a pole face seen head on, with the momentum along the
! face normal ps. Without trigonometry: only the tangent of Bmad's fi0 = atan(t) - d enters. dp = change of ps.
!-

pure elemental subroutine dip_fringe (x, px, y, py, z, ps, pp, b, kap2, ok, dp)

real(rp), intent(inout) :: x, y, py, z
real(rp), intent(in) :: px, ps, pp, b, kap2
logical, intent(inout) :: ok
real(rp), intent(out) :: dp
real(rp) ips, xp, yp, fac2, t, e, q, d, td, tf, co2, co1, f1, f2, f3, sq, yn, pyn, w

ips = 1 / ps
xp = px * ips
yp = py * ips
fac2 = 1 + yp * yp
t = xp / fac2
e = 2 + yp * yp
q = 1 + xp * xp * e
d = kap2 * q * ps
td = d * d
td = d * (1 + td * (1._rp/3 + td * (2._rp/15 + td * (17._rp/315))))
tf = (t - td) / (1 + t * td)
co2 = b * (1 + tf * tf)
co1 = co2 / (1 + t * t)
f1 = co1 / fac2 - 2 * kap2 * co2 * xp * e * ps
f2 = -2 * co1 * xp * yp / (fac2 * fac2) - 2 * kap2 * co2 * xp * xp * yp * ps
f3 = -kap2 * co2 * q
sq = 1 - 2 * ((f1 * xp * yp + f2 * fac2) * ips - f3 * yp) * y
ok = ok .and. sq >= 0
sq = sqrt(merge(sq, 1._rp, ok))
yn = 2 * y / (1 + sq)
w = b * tf * yn
pyn = py - w
w = w * (py + pyn)
ok = ok .and. ps * ps + w > 0
dp = w / (ps + sqrt(merge(ps * ps + w, 1._rp, ok)))
w = 0.5_rp * yn * yn
x = x + w * ((f1 * (1 + xp * xp) + f2 * xp * yp) * ips - f3 * xp)
z = z + w * (pp * ips * ips * (f3 * ps - f1 * xp - f2 * yp))
y = yn
py = pyn

end subroutine dip_fringe

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine xfringe_blk (m, x, px, y, py, z, pz, al, c)
!
! exact_bend_edge_kick: turn to the pole face, fringe, turn back inside the field (at the exit the other way
! round). The two turns by the edge angle cancel in px, so px is only ever changed by small amounts:
! with (pxb, psb) the momentum turned but not bent, the bend in the wedge adds dl = g_tot x sin(e).
!-

subroutine xfringe_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) g, b, kap2, sa, ca, pp, e2, ps, xx, yy, pyy, zz, l, p1, dp, pxb, psb, dl, pxn, pt2, psn, tt, w, pf, sf
logical ok
integer i

g = c(2)
b = c(3)
kap2 = c(4)
sa = c(5)
ca = c(6)
if (c(1) > 0.5_rp) then
  !$omp simd private(pp, e2, ps, xx, yy, pyy, zz, l, p1, dp, pxb, psb, dl, pxn, pt2, psn, tt, w, sf, ok)
  do i = 1, m
    pp = 1 + pz(i)
    xx = x(i)
    yy = y(i)
    pyy = py(i)
    zz = z(i)
    e2 = pz(i) * (2 + pz(i)) - px(i) * px(i) - py(i) * py(i)
    ok = al(i) > 0 .and. 1 + e2 > 0
    ps = 1 + sqrt_one(merge(e2, 0._rp, ok))
    p1 = px(i) * ca + ps * sa
    sf = ps * ca - px(i) * sa
    ok = ok .and. sf > 0
    sf = merge(sf, 1._rp, ok)
    l = xx * sa / sf
    xx = xx * ps / sf
    yy = yy + pyy * l
    zz = zz - pp * l
    call dip_fringe (xx, p1, yy, pyy, zz, sf, pp, b, kap2, ok, dp)
    pxb = px(i) - dp * sa
    psb = ps + dp * ca
    dl = sa * g * xx
    pxn = pxb + dl
    pt2 = pxb * pxb + psb * psb
    psn = pt2 - pxn * pxn
    ok = ok .and. psn > 1e-10_rp .and. psb > 0
    psn = sqrt(merge(psn, 1._rp, ok))
    tt = (pxb + pxn) / (psn + psb)
    w = sa * xx * (psb + pxb * tt) / pt2
    l = -w * asn(g * w * (g * w))
    xx = xx * ca - sa * xx * tt
    yy = yy + pyy * l
    zz = zz - pp * l
    x(i) = merge(xx, x(i), ok)
    px(i) = merge(pxn, px(i), ok)
    y(i) = merge(yy, y(i), ok)
    py(i) = merge(pyy, py(i), ok)
    z(i) = merge(zz, z(i), ok)
    al(i) = merge(1._rp, 0._rp, ok)
  enddo
else
  !$omp simd private(pp, e2, ps, xx, yy, pyy, zz, l, dp, pxb, psb, dl, pxn, pt2, psn, tt, w, pf, sf, ok)
  do i = 1, m
    pp = 1 + pz(i)
    xx = x(i)
    yy = y(i)
    pyy = py(i)
    zz = z(i)
    e2 = pz(i) * (2 + pz(i)) - px(i) * px(i) - py(i) * py(i)
    ok = al(i) > 0 .and. 1 + e2 > 0
    ps = 1 + sqrt_one(merge(e2, 0._rp, ok))
    pxb = px(i) * ca - ps * sa
    psb = ps * ca + px(i) * sa
    dl = sa * g * xx
    pxn = pxb + dl
    pt2 = pxb * pxb + psb * psb
    psn = pt2 - pxn * pxn
    ok = ok .and. psn > 1e-10_rp .and. psb > 0
    psn = sqrt(merge(psn, 1._rp, ok))
    tt = (pxb + pxn) / (psn + psb)
    w = sa * xx * (psb + pxb * tt) / pt2
    l = -w * asn(g * w * (g * w))
    xx = xx * ca - sa * xx * tt
    yy = yy + pyy * l
    zz = zz - pp * l
    call dip_fringe (xx, pxn, yy, pyy, zz, psn, pp, b, kap2, ok, dp)
    pf = px(i) + (dl * ca + (dp - dl * tt) * sa)
    ps = psn + dp
    sf = ps * ca - pxn * sa
    ok = ok .and. sf > 0
    sf = merge(sf, 1._rp, ok)
    l = xx * sa / sf
    xx = xx * ps / sf
    yy = yy + pyy * l
    zz = zz - pp * l
    x(i) = merge(xx, x(i), ok)
    px(i) = merge(pf, px(i), ok)
    y(i) = merge(yy, y(i), ok)
    py(i) = merge(pyy, py(i), ok)
    z(i) = merge(zz, z(i), ok)
    al(i) = merge(1._rp, 0._rp, ok)
  enddo
endif

end subroutine xfringe_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine bfringe_blk (m, x, px, y, py, z, pz, al, c)
!
! The fringe kick of a bend, as Bmad's hwang_bend_edge_kick (fringe_type basic_bend or hard_edge_only): half
! kick, three flows, half kick. The constants come from emit_bend_edge. exp(-b x) of the third flow is a series:
! its argument is of the size of the beam over the bend radius.
!-

subroutine bfringe_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) f, cy2, cx3, cxy2, cb1, cb2, cb3
real(rp) ip, xx, pxx, yy, pyy, zz, q, qx, qy, b, u, w, ex, t
logical ok
integer i, j

f = c(1)
cy2 = c(2)
cx3 = c(3)
cxy2 = c(4)
cb1 = c(5)
cb2 = c(6)
cb3 = c(7)
!$omp simd private(ip, xx, pxx, yy, pyy, zz, q, qx, qy, b, u, w, ex, t, ok, j)
do i = 1, m
  ip = 1 / (1 + pz(i))
  xx = x(i)
  pxx = px(i)
  yy = y(i)
  pyy = py(i)
  zz = z(i)
  !GCC$ unroll 2
  do j = 1, 2
    q = cy2 * yy * yy + cx3 * xx * xx * xx + cxy2 * xx * yy * yy
    qx = 3 * cx3 * xx * xx + cxy2 * yy * yy
    qy = 2 * cy2 * yy + 2 * cxy2 * xx * yy
    pxx = pxx + 0.5_rp * (f * xx + qx * ip)
    pyy = pyy + 0.5_rp * (qy * ip - f * yy)
    zz = zz + 0.5_rp * q * ip * ip
    if (j == 2) exit
    b = cb1 * ip
    u = 1 + b * xx
    ok = al(i) > 0 .and. u > 0
    u = merge(u, 1._rp, ok)
    zz = zz + b * xx * xx * pxx * ip
    xx = xx / u
    pxx = pxx * u * u
    b = cb2 * ip
    xx = xx - b * yy * yy
    zz = zz + b * yy * yy * pxx * ip
    pyy = pyy + 2 * b * yy * pxx
    b = cb3 * ip
    w = -b * xx
    ex = 1 + w*(1+w*(1._rp/2+w*(1._rp/6+w*(1._rp/24+w*(1._rp/120+w*(1._rp/720+w*(1._rp/5040+w/40320)))))))
    zz = zz + b * xx * yy * pyy * ip
    pxx = pxx + b * yy * pyy
    yy = yy * ex
    pyy = pyy / ex
  enddo
  x(i) = merge(xx, x(i), ok)
  px(i) = merge(pxx, px(i), ok)
  y(i) = merge(yy, y(i), ok)
  py(i) = merge(pyy, py(i), ok)
  z(i) = merge(zz, z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine bfringe_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine cfringe_blk (m, x, px, y, py, z, pz, al, c)
!
! The fringe kick at an end of an lcavity, as fringe_kick in Bmad's track_a_lcavity: a transverse kick of
! strength fz cos(phase) and the energy change -fz kz sin(phase) (x^2 + y^2) / 2 that belongs to it.
! The phase is Phi + d with d = -kz z / beta the particle's own small angle: cos(Phi + d) - cos(Phi)
! comes from the series of cos(d) - 1 and sin(d), so no library function is needed (|d| < 1.5).
!-

subroutine cfringe_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) kz, cphi, sphi, fz, mr2, smr
real(rp) p, e, ib, d, q, cd, sd, cph, sph, de, d2, pz1
logical ok
integer i

kz = c(1)
cphi = c(2)
sphi = c(3)
fz = c(4)
mr2 = c(5)
smr = c(6)
!$omp simd private(p, e, ib, d, q, cd, sd, cph, sph, de, d2, pz1, ok)
do i = 1, m
  p = 1 + pz(i)
  e = sqrt(p * p + mr2)
  ib = e / p
  d = -kz * z(i) * ib
  q = -d * d
  cd = cs(q)
  sd = sn(q) * d
  cph = cphi * cd - sphi * sd
  sph = sphi * cd + cphi * sd
  de = -0.5_rp * fz * kz * sph * (x(i) * x(i) + y(i) * y(i))
  ok = al(i) > 0 .and. e + de > smr
  d2 = de * de + 2 * e * de
  pz1 = pz(i) + d2 / (sqrt(p * p + d2) + p)
  px(i) = merge(px(i) - fz * cph * x(i), px(i), ok)
  py(i) = merge(py(i) - fz * cph * y(i), py(i), ok)
  z(i) = merge(z(i) * ib * ((1 + pz1) / (e + de)), z(i), ok)
  pz(i) = merge(pz1, pz(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine cfringe_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine misalign_blk (m, x, px, y, py, z, pz, al, c)
!
! offset_particle for a straight element: to (set) or from (unset) the body frame, then the drift to the
! body's face. The drift length ds = d1 x + d2 y + d0 is itself a residual: d0 is formed by the host.
!-

subroutine misalign_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) x1, y1, ds, p, s2, ps, px1, py1, ip, a, b, t2, psr
logical ok
integer i

!$omp simd private(x1, y1, ds, p, s2, ps, px1, py1, ip, a, b, t2, psr, ok)
do i = 1, m
  x1 = c(1) * x(i) + c(2) * y(i) + c(5)
  y1 = c(3) * x(i) + c(4) * y(i) + c(6)
  ds = c(7) * x(i) + c(8) * y(i) + c(9)
  p = 1 + pz(i)
  s2 = pz(i) * (2 + pz(i)) - px(i) * px(i) - py(i) * py(i)
  ok = al(i) > 0 .and. s2 > -1
  ps = 1 + sqrt_one(merge(s2, 0._rp, ok))
  px1 = c(10) * px(i) + c(11) * py(i) + c(12) * ps
  py1 = c(13) * px(i) + c(14) * py(i) + c(15) * ps
  ip = 1 / p
  a = px1 * ip
  b = py1 * ip
  t2 = a * a + b * b
  ok = ok .and. t2 < 1
  psr = sqrt(1 - merge(t2, 0._rp, ok))
  x(i) = merge(x1 + ds * a / psr, x(i), ok)
  y(i) = merge(y1 + ds * b / psr, y(i), ok)
  px(i) = merge(px1, px(i), ok)
  py(i) = merge(py1, py(i), ok)
  z(i) = merge(z(i) - ds / psr, z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine misalign_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine patch_blk (m, x, px, y, py, z, pz, al, c)
!
! track_a_patch: the coordinate change of misalign_blk with a drift ds = dsr + len whose large part len
! cancels against the reference motion, so only the residual dsr enters z.
!-

subroutine patch_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) x1, y1, dsr, ds, p, s2, ps, px1, py1, ip, a, b, t2, psr, db
logical ok
integer i

!$omp simd private(x1, y1, dsr, ds, p, s2, ps, px1, py1, ip, a, b, t2, psr, db, ok)
do i = 1, m
  x1 = c(1) * x(i) + c(2) * y(i) + c(5)
  y1 = c(3) * x(i) + c(4) * y(i) + c(6)
  dsr = c(7) * x(i) + c(8) * y(i) + c(9)
  ds = dsr + c(16)
  p = 1 + pz(i)
  s2 = pz(i) * (2 + pz(i)) - px(i) * px(i) - py(i) * py(i)
  ok = al(i) > 0 .and. s2 > -1
  ps = 1 + sqrt_one(merge(s2, 0._rp, ok))
  px1 = c(10) * px(i) + c(11) * py(i) + c(12) * ps
  py1 = c(13) * px(i) + c(14) * py(i) + c(15) * ps
  ip = 1 / p
  a = px1 * ip
  b = py1 * ip
  t2 = a * a + b * b
  ok = ok .and. t2 < 1
  t2 = merge(t2, 0._rp, ok)
  psr = sqrt(1 - t2)
  db = dbeta_rel(pz(i), c(17))
  x(i) = merge(x1 + ds * a / psr, x(i), ok)
  y(i) = merge(y1 + ds * b / psr, y(i), ok)
  px(i) = merge(px1, px(i), ok)
  py(i) = merge(py1, py(i), ok)
  z(i) = merge(z(i) - dsr - ds * t2 / (psr * (1 + psr)) + c(16) * db + c(18) * (1 + db), z(i), ok)
  al(i) = merge(1._rp, 0._rp, ok)
enddo

end subroutine patch_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine tilt_blk (m, x, px, y, py, al, c)
!
! Rotation of (x, y) and (px, py) about the axis: c(1) the cosine and c(2) the sine of the angle.
!-

subroutine tilt_blk (m, x, px, y, py, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) x1, px1
logical ok
integer i

!$omp simd private(x1, px1, ok)
do i = 1, m
  ok = al(i) > 0
  x1 = c(1) * x(i) + c(2) * y(i)
  px1 = c(1) * px(i) + c(2) * py(i)
  y(i) = merge(c(1) * y(i) - c(2) * x(i), y(i), ok)
  py(i) = merge(c(1) * py(i) - c(2) * px(i), py(i), ok)
  x(i) = merge(x1, x(i), ok)
  px(i) = merge(px1, px(i), ok)
enddo

end subroutine tilt_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine mult_blk (m, x, px, y, py, al, c)
!
! K = sum (b_n + i a_n) (x + i y)^n by Horner;  px -= Re K,  py += Im K.
!-

subroutine mult_blk (m, x, px, y, py, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) kr, ki, t, f
logical ok
integer i, n

!$omp simd private(kr, ki, t, f, ok, n)
do i = 1, m
  ok = al(i) > 0
  kr = c(11)
  ki = c(12)
  !GCC$ unroll 5
  do n = 4, 0, -1
    t = kr * x(i) - ki * y(i) + c(2*n+1)
    ki = kr * y(i) + ki * x(i) + c(2*n+2)
    kr = t
  enddo
  f = 1 + c(13) * x(i)
  px(i) = merge(px(i) - kr * f, px(i), ok)
  py(i) = merge(py(i) + ki * f, py(i), ok)
enddo

end subroutine mult_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine multn_blk (m, x, px, y, py, al, c, n, a)
!
! As mult_blk for the orders 0 to n, with x and y in units of 1 / c(1).
!-

subroutine multn_blk (m, x, px, y, py, al, c, n, a)

integer, intent(in) :: m, n
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), al(m)
real(rp), intent(in) :: c(nc), a(2, 0:n)
real(rp) kr(m), ki(m), t, xs, ys, f
logical ok
integer i, k

kr(1:m) = a(1,n)
ki(1:m) = a(2,n)
do k = n - 1, 0, -1
  !$omp simd private(t, xs, ys)
  do i = 1, m
    xs = x(i) * c(1)
    ys = y(i) * c(1)
    t = kr(i) * xs - ki(i) * ys + a(1,k)
    ki(i) = kr(i) * ys + ki(i) * xs + a(2,k)
    kr(i) = t
  enddo
enddo
!$omp simd private(f, ok)
do i = 1, m
  ok = al(i) > 0
  f = 1 + c(2) * x(i)
  px(i) = merge(px(i) - kr(i) * f, px(i), ok)
  py(i) = merge(py(i) + ki(i) * f, py(i), ok)
enddo

end subroutine multn_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine k0l_blk (m, x, px, y, py, z, pz, al, c)
!
! multipole_kick for order 0 with ref_orb_offset: the reference particle gets the same kick.
!-

subroutine k0l_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
logical ok
integer i

!$omp simd private(ok)
do i = 1, m
  ok = al(i) > 0
  px(i) = merge(px(i) + c(1) * pz(i), px(i), ok)
  py(i) = merge(py(i) + c(2) * pz(i), py(i), ok)
  z(i) = merge(z(i) - (c(1) * x(i) + c(2) * y(i)), z(i), ok)
enddo

end subroutine k0l_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine wig_blk (m, x, px, y, py, z, pz, al, c)
!
! track_a_wiggler, one step: octupole-like half kick in y (and in x if helical), the two paraxial focusing
! maps, the second half kick, and the path-length term of the oscillation.
!-

subroutine wig_blk (m, x, px, y, py, z, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
real(rp) len, k1x, k1y, kz2, fend, mr2, hel
real(rp) p, ip, kx, ky, k3, h3, wx, wy, cx, sx, cy, sy, px0, py0, x1, px1, y1, py1, zz, sc, cxa(m), sxa(m), cya(m), &
        sya(m)
logical ok
integer i, nd

len = c(1)
k1x = c(2)
k1y = c(3)
kz2 = c(4)
fend = c(5)
mr2 = c(6)
nd = nint(c(7))
hel = c(8)
sc = 0.25_rp**nd
if (nd == 0) then
  !$omp simd private(ip, wx, wy)
  do i = 1, m
    ip = 1 / (1 + pz(i))
    wx = k1x * ip * ip * len * len
    wy = k1y * ip * ip * len * len
    cxa(i) = cs(wx)
    sxa(i) = sn(wx) * len
    cya(i) = cs(wy)
    sya(i) = sn(wy) * len
  enddo
else
  do i = 1, m
    ip = 1 / (1 + pz(i))
    wx = k1x * ip * ip * len * len
    wy = k1y * ip * ip * len * len
    call cs_sn (wx, nd, sc, cxa(i), sxa(i))
    sxa(i) = sxa(i) * len
    call cs_sn (wy, nd, sc, cya(i), sya(i))
    sya(i) = sya(i) * len
  enddo
endif
!$omp simd private(p, ip, kx, ky, k3, h3, wx, wy, cx, sx, cy, sy, px0, py0, x1, px1, y1, py1, zz, ok)
do i = 1, m
  ok = al(i) > 0
  p = 1 + pz(i)
  ip = 1 / p
  kx = k1x * ip * ip
  ky = k1y * ip * ip
  k3 = len * ky * p * kz2 / 3
  ! kx = ky if helical
  h3 = hel * k3
  px0 = px(i) + h3 * x(i) * x(i) * x(i)
  py0 = py(i) + k3 * y(i) * y(i) * y(i)
  wx = kx * len * len
  wy = ky * len * len
  cx = cxa(i)
  sx = sxa(i)
  cy = cya(i)
  sy = sya(i)
  zz = z(i) + kx * (len - cx * sx) / 4 * x(i) * x(i) - kx * sx * sx * ip / 2 * x(i) * px0   - (cx * sx + &
          len) * ip * ip / 4 * px0 * px0 &
            + ky * (len - cy * sy) / 4 * y(i) * y(i) - ky * sy * sy * ip / 2 * y(i) * py0   - (cy * sy + &
                    len) * ip * ip / 4 * py0 * py0
  x1 = cx * x(i) + sx * ip * px0
  px1 = kx * sx * p * x(i) + cx * px0
  y1 = cy * y(i) + sy * ip * py0
  py1 = ky * sy * p * y(i) + cy * py0
  zz = zz + len * dbeta_rel(pz(i), mr2)
  px1 = px1 + h3 * x1 * x1 * x1
  py1 = py1 + k3 * y1 * y1 * y1
  zz = zz + fend * (dbeta_rel(pz(i), mr2) + pz(i) * (2 + pz(i)) * ip * ip)
  x(i) = merge(x1, x(i), ok)
  px(i) = merge(px1, px(i), ok)
  y(i) = merge(y1, y(i), ok)
  py(i) = merge(py1, py(i), ok)
  z(i) = merge(zz, z(i), ok)
enddo

end subroutine wig_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine aper_blk (m, x, y, al, c)
!
! Aperture: particles outside are marked lost. c(5) is the shape.
!-

subroutine aper_blk (m, x, y, al, c)

integer, intent(in) :: m
real(rp), intent(in) :: x(m), y(m)
real(rp), intent(inout) :: al(m)
real(rp), intent(in) :: c(nc)
real(rp) xa, ya, r
integer i, shp

shp = nint(c(5))
if (shp == 0) then
  !$omp simd
  do i = 1, m
    al(i) = merge(al(i), 0._rp, x(i) >= -c(1) .and. x(i) <= c(2) .and. y(i) >= -c(3) .and. y(i) <= c(4))
  enddo
elseif (shp == 1) then
  !$omp simd private(xa, ya)
  do i = 1, m
    xa = c(6) * x(i) + c(7) * y(i) + c(8)
    ya = c(9) * x(i) + c(10) * y(i) + c(11)
    al(i) = merge(al(i), 0._rp, xa >= -c(1) .and. xa <= c(2) .and. ya >= -c(3) .and. ya <= c(4))
  enddo
else
  !$omp simd private(xa, ya, r)
  do i = 1, m
    xa = c(6) * x(i) + c(7) * y(i) + c(8)
    ya = c(9) * x(i) + c(10) * y(i) + c(11)
    r = (xa * c(12)) * (xa * c(12)) + (ya * c(13)) * (ya * c(13))
    al(i) = merge(al(i), 0._rp, r < 1)
  enddo
endif

end subroutine aper_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function mix32(x0) result (x)
!
! A 32-bit mixing hash on 64-bit integers (Fortran has no unsigned type): lowbias32.
!-

pure elemental function mix32(x0) result (x)

integer(c_int64_t), intent(in) :: x0
integer(c_int64_t) x
integer(c_int64_t), parameter :: mk = int(z'FFFFFFFF', c_int64_t)

x = iand(x0, mk)
! * 0x7feb352d
x = ieor(x, ishft(x, -16))
x = iand(x * 13613_c_int64_t + ishft(iand(x * 32747_c_int64_t, 65535_c_int64_t), 16), mk)
! * 0x846ca68b
x = ieor(x, ishft(x, -15))
x = iand(x * 42635_c_int64_t + ishft(iand(x * 33900_c_int64_t, 65535_c_int64_t), 16), mk)
x = ieor(x, ishft(x, -16))

end function mix32

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rad_blk (m, i0, x, px, y, py, z, pz, al, a, gt, kick_id, seed)
!
! Bmad's radiation map at an element end: vec += damp (vec - ref) + xd + stoc g, with g six unit
! Gaussians. Each g is a table look-up on a counter-based hash of (seed, particle, kick, component),
! so the stream does not depend on threads or on the device and the twin can be compared bit for bit.
!-

subroutine rad_blk (m, i0, x, px, y, py, z, pz, al, a, gt, kick_id, seed)

integer, intent(in) :: m, i0
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: a(84), gt(0:ngt)
integer(c_int), intent(in) :: kick_id, seed
real(rp) v(6), d(6), g(6), f
integer(c_int64_t) h, base
logical ok
integer i, j, k, ix

base = mix32(int(seed, c_int64_t) + mix32(int(kick_id, c_int64_t)))
do i = 1, m
  ok = al(i) > 0
  v = [x(i), px(i), y(i), py(i), z(i), pz(i)]
  do j = 1, 6
    h = mix32(ieor(mix32(int(i0 + i - 1, c_int64_t)), base) + int(j, c_int64_t))
    ix = int(ishft(h, -22))
    f = real(iand(h, 4194303_c_int64_t), rp) * (1._rp / 4194304._rp)
    g(j) = gt(ix) + f * (gt(ix+1) - gt(ix))
  enddo
  do j = 1, 6
    d(j) = a(42+j)
    do k = 1, 6
      d(j) = d(j) + a(6*(j-1)+k) * (v(k) - a(36+k))
    enddo
    do k = 1, 6
      d(j) = d(j) + a(48+6*(j-1)+k) * g(k)
    enddo
  enddo
  if (ok) then
    x(i) = v(1) + d(1)
    px(i) = v(2) + d(2)
    y(i) = v(3) + d(3)
    py(i) = v(4) + d(4)
    z(i) = v(5) + d(5)
    pz(i) = v(6) + d(6)
    if (pz(i) < -1) al(i) = 0
  endif
enddo

end subroutine rad_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine gg_eval (b, uni, x, y, z, v)
!
! Track every particle through slices s(1:ns). fused /= 0 takes each block of particles through the
! whole run of slices before the next block; otherwise slice by slice. aux holds the Gaussian table in
! aux(1:ngt+1) and the radiation maps after it. koff: the number of slices of the line before s(1).
! Runge-Kutta tracking: Bmad's odeint_bmad / rk_adaptive_step / rk_step1 / kick_vector_calc for one stretch
! of an element between two hard edges, forward tracking, no spin.
!
! Fields are normalized on the host: b = q c B / p0c and e = q E / (p0c beta0), both in 1/m.
! z is advanced in the residual form of Bmad's own update, z_new = z beta_new / beta + c beta_new (dt_ref - dt),
! which keeps the difference of the two times out of the arithmetic.
!
! The field block a(:) in aux: (b_n, a_n) n = 0..5 of By + i Bx = sum (b_n + i a_n)(x + i y)^n; a(13) = Bs;
! a(14) = number of generalized gradient maps; a(15:17) = uniform E; a(18), a(19) = mode and place of a bmad_standard cavity field
! (rf_field); a(20), a(21) = number and place of the grid maps (grid_field); a(22) = place of an aperture that is checked after
! every step (ap_out), 0 for none; a(23), a(24) = number and place of the edges at which a stretch stops without
! anything happening there, each as (s to go on from, next edge). The generalized gradient maps follow from
! a(25), each:
!   nterm, ng, iz0, iz1, dz, r0x, r0y, zs, type (0 B, 1 E), stride, block length, pmax;  1/j!, j = 0..25;
!   ng x (offset in a plane, degree);  nterm x (comp + 4 (p + 16 (q + 16 ig)), coef);  planes of derivatives.
!
! nv particles take each step together, in the vector lanes. Each has its own s and step length, and the arithmetic of one
! particle does not depend on the others, so the results are those of the device, which takes one particle per thread.
! uni: all lanes are at the same place along the map.
!-

pure subroutine gg_eval (b, uni, x, y, z, v)

real(rp), intent(in) :: b(*), x(nv), y(nv), z(nv)
logical, intent(in) :: uni
real(rp), intent(inout) :: v(nv, 6)
integer, parameter :: ngmax = 128
real(rp) g(nv, 0:ngmax-1), xp(nv, 0:12), yq(nv, 0:12), w(nv, 3), zr(nv), qz, r, t, bg
real(rp) cf(nv, merge(1, int(b(10)), uni))     ! the plane of each lane
integer op(nv), nt, ng, iz, iz0, iz1, og, ot, o0, o, n, j, ig, it, kk, cp, p, q, pmax, l, l1
logical in(nv)

nt = int(b(1))
ng = int(b(2))
iz0 = int(b(3))
iz1 = int(b(4))
pmax = int(b(12))
l1 = nv
if (uni) l1 = 1
og = 38
ot = og + 2 * ng
o0 = ot + 2 * nt
!$omp simd private(qz, iz)
do l = 1, nv
  qz = z(l) / b(5)
  iz = int(qz)
  iz = iz - merge(1, 0, real(iz, rp) > qz)
  iz = iz + merge(1, 0, iz < iz0)
  iz = iz - merge(1, 0, iz >= iz1)
  in(l) = iz >= iz0 .and. iz < iz1
  iz = merge(iz, iz0, in(l))
  zr(l) = z(l) - real(iz, rp) * b(5)
  op(l) = o0 + (iz - iz0) * int(b(10))
enddo
if (.not. any(in)) return
if (.not. uni) then
  do j = 1, int(b(10))
    !$omp simd
    do l = 1, nv
      cf(l,j) = b(op(l) + j)
    enddo
  enddo
endif
do ig = 0, ng - 1
  o = int(b(og + 2*ig + 1))
  n = int(b(og + 2*ig + 2))
  if (uni) then
    r = b(op(1) + o + n + 1) * b(13 + n)
    do j = n - 1, 0, -1
      r = r * zr(1) + b(op(1) + o + j + 1) * b(13 + j)
    enddo
    g(1,ig) = r
  else
    !$omp simd
    do l = 1, nv
      g(l,ig) = cf(l, o + n + 1) * b(13 + n)
    enddo
    do j = n - 1, 0, -1
      t = b(13 + j)
      !$omp simd
      do l = 1, nv
        g(l,ig) = g(l,ig) * zr(l) + cf(l, o + j + 1) * t
      enddo
    enddo
  endif
enddo
xp(:,0) = 1
yq(:,0) = 1
do j = 1, pmax
  !$omp simd
  do l = 1, nv
    xp(l,j) = xp(l,j-1) * x(l)
    yq(l,j) = yq(l,j-1) * y(l)
  enddo
enddo
w = 0
do it = 0, nt - 1
  kk = int(b(ot + 2*it + 1))
  cp = mod(kk, 4)
  kk = kk / 4
  p = mod(kk, 16)
  kk = kk / 16
  q = mod(kk, 16)
  ig = kk / 16
  t = b(ot + 2*it + 2)
  if (uni) then
    bg = t * g(1,ig)
    !$omp simd
    do l = 1, nv
      w(l,cp) = w(l,cp) + bg * xp(l,p) * yq(l,q)
    enddo
  else
    !$omp simd
    do l = 1, nv
      w(l,cp) = w(l,cp) + t * g(l,ig) * xp(l,p) * yq(l,q)
    enddo
  endif
enddo
o = 0
if (b(9) > 0.5_rp) o = 3
do cp = 1, 3
  !$omp simd
  do l = 1, nv
    v(l,o+cp) = v(l,o+cp) + merge(w(l,cp), 0._rp, in(l))
  enddo
enddo

end subroutine gg_eval

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine sincos (x, s, c)
!
! Sine and cosine at any argument of moderate size (|x| < 1e4 or so). The nearest multiple of pi/2 comes off
! in two parts, the first with 8 bits so that its product with n is exact, and the series does the rest.
!-

pure subroutine sincos (x, s, c)

real(rp), intent(in) :: x(nv)
real(rp), intent(out) :: s(nv), c(nv)
real(rp), parameter :: p1 = 1.5703125_rp, p2 = 4.838267948966192e-4_rp, tp = 0.6366197723675814_rp
real(rp) r, q, sr, cr
integer n, l

!$omp simd private(r, q, sr, cr, n)
do l = 1, nv
  n = int(x(l) * tp + sign(0.5_rp, x(l)))
  r = (x(l) - n * p1) - n * p2
  q = -(r * r)
#if FP32K
  sr = (1+q*(1._rp/6+q*(1._rp/120+q*(1._rp/5040+q/362880)))) * r      ! as many terms as FP32 can tell for |r| < pi/4
  cr = 1+q*(1._rp/2+q*(1._rp/24+q*(1._rp/720+q*(1._rp/40320+q/3628800))))
#else
  sr = sn(q) * r
  cr = cs(q)
#endif
  s(l) = merge(cr, sr, iand(n, 1) == 1)
  c(l) = merge(sr, cr, iand(n, 1) == 1)
  s(l) = merge(-s(l), s(l), iand(n, 2) == 2)
  c(l) = merge(-c(l), c(l), iand(n + 1, 2) == 2)
enddo

end subroutine sincos

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rf_field (p, mode, x, y, s, zb, v)
!
! em_field_calc for a cavity with the bmad_standard field, added to v. zb = z beta_ref / beta.
!   p = k, E scale, B scale, s offset of the active length, l_active, phase at s = 0, k / beta0 (the
!       reference time along s), k / beta_ref (the particle's time from z)
!   mode 1 traveling wave, 2 standing wave with longitudinal_mode 0, 3 with longitudinal_mode 1
! Bmad switches the field off outside the active length. Here the host does that per stretch between hard
! edges (the flag on of rk_field), since an FP32 s cannot tell which side of an edge it is on.
!-

pure subroutine rf_field (p, mode, x, y, s, zb, v)

real(rp), intent(in) :: p(*), x(nv), y(nv), s(nv), zb(nv)
integer, intent(in) :: mode
real(rp), intent(inout) :: v(nv, 6)
real(rp), dimension(nv) :: se, th, st, ct, sk, ck, ez, er, bp
integer l

!$omp simd
do l = 1, nv
  se(l) = s(l) + p(4)
  th(l) = (p(6) + p(7) * s(l)) - p(8) * zb(l)
enddo
if (mode == 1) then
  call sincos (th - p(1) * se, st, ct)
  !$omp simd
  do l = 1, nv
    ez(l) = ct(l)
    er(l) = -0.5_rp * p(1) * st(l)
    bp(l) = er(l)
  enddo
else
  call sincos (th, st, ct)
  call sincos (p(1) * se, sk, ck)
  if (mode == 2) then
    !$omp simd
    do l = 1, nv
      ez(l) = 2 * sk(l) * st(l)
      er(l) = -(p(1) * ck(l) * st(l))
      bp(l) = p(1) * sk(l) * ct(l)
    enddo
  else
    !$omp simd
    do l = 1, nv
      ez(l) = 2 * ck(l) * ct(l)
      er(l) = p(1) * sk(l) * ct(l)
      bp(l) = -(p(1) * ck(l) * st(l))
    enddo
  endif
endif
!$omp simd
do l = 1, nv
  v(l,1) = v(l,1) - p(3) * bp(l) * y(l)
  v(l,2) = v(l,2) + p(3) * bp(l) * x(l)
  v(l,4) = v(l,4) + p(2) * er(l) * x(l)
  v(l,5) = v(l,5) + p(2) * er(l) * y(l)
  v(l,6) = v(l,6) + p(2) * ez(l)
enddo

end subroutine rf_field

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine grid_field (g, x0, y0, s, zb, v, ok)
!
! Bmad's grid_field (grid_field_interpolate with linear interpolation) added to v. Block g:
!   geometry (1: rz, 2: xyz), block length, na, origin x, y and shift of s, 1/spacing (3), first and last index (3 x 2), phase at
!   s = 0, phase per s, phase per zb, 1 if RF, -, codes (12) of the na values kept per grid point, and from g(33) those values, by
!   grid index 1, 2, 3.  code = 2 m + (0: the cosine part, 1: the sine part), m = 0..5 for v(:,m+1).
! Along s the field falls to zero over one cell beyond the grid. Across, half a cell of extrapolation is allowed, and beyond that
! there is no field and ok becomes false.
!-

pure subroutine grid_field (g, x0, y0, s, zb, v, ok)

real(rp), intent(in) :: g(*), x0(nv), y0(nv), s(nv), zb(nv)
real(rp), intent(inout) :: v(nv, 6)
logical, intent(inout) :: ok(nv)
real(rp) th(nv), sn(nv), cs(nv), x, y, w, f, wa, wb, r, u, uy, fa, fb, fr, q, v1, v2, e, t(0:5), tr(0:5), ir, xr, yr
integer l, j, na, n1, n2, l1, h1, l2, h2, l3, h3, k, ka, kb, ia, ib, d1, d2, d3, p0, pa, pb, c, code, m
logical rz

rz = g(1) < 1.5_rp
na = int(g(3))
j = merge(1, 2, rz)
l1 = int(g(10))
h1 = int(g(11))
l2 = int(g(12))
h2 = int(g(13))
l3 = int(g(10+2*j))
h3 = int(g(11+2*j))
n1 = h1 - l1 + 1
n2 = h2 - l2 + 1
d1 = na
d2 = na * n1
d3 = merge(na * n1, na * n1 * n2, rz)
cs = 1
sn = 0
if (g(19) > 0.5_rp) then
  !$omp simd
  do l = 1, nv
    th(l) = (g(16) + g(17) * s(l)) - g(18) * zb(l)
  enddo
  call sincos (th, sn, cs)
endif
do l = 1, nv
  x = x0(l) - g(4)
  y = y0(l) - g(5)
  w = (s(l) + g(6)) * g(7+j)
  if (.not. (w > real(l3, rp) - 1 .and. w < real(h3, rp) + 1)) cycle
  k = int(w)
  if (real(k, rp) > w) k = k - 1
  f = w - real(k, rp)
  wa = 1 - f
  wb = f
  ka = k
  kb = k + 1
  if (k < l3) then
    ka = l3
    kb = l3
    wa = f
    wb = 0
  endif
  if (k >= h3) then
    ka = h3
    kb = h3
    wb = 0
  endif
  r = 0
  u = x
  if (rz) then
    r = sqrt(x * x + y * y)
    u = r
  endif
  u = u * g(7)
  if (.not. (u > real(l1, rp) - 0.5_rp .and. u < real(h1, rp) + 0.5_rp)) then
    ok(l) = .false.
    cycle
  endif
  ia = int(u)
  if (real(ia, rp) > u) ia = ia - 1
  ia = min(max(ia, l1), h1 - 1)
  fa = u - real(ia, rp)
  ib = l2
  fb = 0
  if (.not. rz) then
    uy = y * g(8)
    if (.not. (uy > real(l2, rp) - 0.5_rp .and. uy < real(h2, rp) + 0.5_rp)) then
      ok(l) = .false.
      cycle
    endif
    ib = int(uy)
    if (real(ib, rp) > uy) ib = ib - 1
    ib = min(max(ib, l2), h2 - 1)
    fb = uy - real(ib, rp)
  endif
  p0 = 32 + na * (ia - l1)
  if (.not. rz) p0 = p0 + d2 * (ib - l2)
  pa = p0 + d3 * (ka - l3)
  pb = p0 + d3 * (kb - l3)
  t = 0
  fr = (2 * real(ia, rp) * fa + fa * fa) / (2 * real(ia, rp) + 1)     ! Bmad takes the s components of an rz grid linear in r^2
  do c = 1, na
    code = int(g(20+c))
    m = code / 2
    q = fa
    if (rz .and. mod(m, 3) == 2) q = fr
    v1 = wa * g(pa+c) + wb * g(pb+c)
    v2 = wa * g(pa+d1+c) + wb * g(pb+d1+c)
    e = v1 + q * (v2 - v1)
    if (.not. rz) then
      v1 = wa * g(pa+d2+c) + wb * g(pb+d2+c)
      v2 = wa * g(pa+d2+d1+c) + wb * g(pb+d2+d1+c)
      e = e + fb * ((v1 + q * (v2 - v1)) - e)
    endif
    t(m) = t(m) + e * merge(cs(l), sn(l), mod(code, 2) == 0)
  enddo
  if (rz) then
    ir = 0
    if (r > 0) ir = 1 / r
    xr = x * ir
    yr = y * ir
    tr = t
    t(0) = xr * tr(0) - yr * tr(1)
    t(1) = yr * tr(0) + xr * tr(1)
    t(3) = xr * tr(3) - yr * tr(4)
    t(4) = yr * tr(3) + xr * tr(4)
  endif
  do c = 0, 5
    v(l,c+1) = v(l,c+1) + t(c)
  enddo
enddo

end subroutine grid_field

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function ap_out (p, x0, y0, s) result (out)
!
! Is (x0, y0) outside an aperture at s? (check_aperture_limit)  p(1) = how many, then each:
!   type, block length, affine map of (x0, y0) (6), and
!   1 rectangle: -x1, x2, -y1, y2 limits;  2 ellipse about the origin: 1 / half axes;
!   3 round wall: number of sections, then for each s, centre x, y and half axes x, y. Between sections the radius along the
!     particle's direction is linear in s (wall3d_d_radius), before the first and after the last it stays.
!-

pure function ap_out (p, x0, y0, s) result (out)

real(rp), intent(in) :: p(*), x0, y0, s
real(rp) x, y, f, dx, dy, r, ct, st, r1, r2
integer ia, a, o, q, k1, k2, k3
logical out

out = .true.
o = 1
do ia = 1, int(p(1))
  a = o
  o = o + int(p(a+2))
  x = p(a+3) * x0 + p(a+4) * y0 + p(a+5)
  y = p(a+6) * x0 + p(a+7) * y0 + p(a+8)
  if (p(a+1) < 1.5_rp) then
    if (x < -p(a+9) .or. x > p(a+10) .or. y < -p(a+11) .or. y > p(a+12)) return
  elseif (p(a+1) < 2.5_rp) then
    if (.not. ((x * p(a+9)) * (x * p(a+9)) + (y * p(a+10)) * (y * p(a+10)) < 1)) return
  else
    q = a + 9
    k1 = 0
    k3 = int(p(a+9)) - 1
    f = 0
    if (s <= p(q+1)) then
      k3 = 0
    elseif (s >= p(q+5*k3+1)) then
      k1 = k3
    else
      do while (k3 > k1 + 1)
        k2 = (k1 + k3) / 2
        if (s < p(q+5*k2+1)) then
          k3 = k2
        else
          k1 = k2
        endif
      enddo
      if (p(q+5*k3+1) > p(q+5*k1+1)) f = (s - p(q+5*k1+1)) / (p(q+5*k3+1) - p(q+5*k1+1))
    endif
    k1 = q + 5 * k1
    k3 = q + 5 * k3
    dx = x - (p(k1+2) + f * (p(k3+2) - p(k1+2)))
    dy = y - (p(k1+3) + f * (p(k3+3) - p(k1+3)))
    r = sqrt(dx * dx + dy * dy)
    ct = 1
    st = 0
    if (r > 0) then
      ct = dx / r
      st = dy / r
    endif
    r1 = wall_r(p(k1+4), p(k1+5))
    r2 = wall_r(p(k3+4), p(k3+5))
    if (r > r1 + f * (r2 - r1)) return
  endif
enddo
out = .false.

contains

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Function wall_r (rx, ry) result (rw)
!
! Radius of the ellipse with half axes rx, ry in the direction of the particle.
!-

pure function wall_r (rx, ry) result (rw)

real(rp), intent(in) :: rx, ry
real(rp) rw, a, b

rw = rx
if (rx == ry) return
a = ry * ct
b = rx * st
rw = rx * ry / sqrt(a * a + b * b)

end function wall_r

end function ap_out

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine wall_blk (m, x, y, al, c, p)
!
! An aperture that the slice constants cannot hold, at one place: c(1) = s.
!-

subroutine wall_blk (m, x, y, al, c, p)

integer, intent(in) :: m
real(rp), intent(in) :: x(m), y(m), c(nc), p(*)
real(rp), intent(inout) :: al(m)
integer i

do i = 1, m
  if (al(i) > 0) then
    if (ap_out(p, x(i), y(i), c(1))) al(i) = 0
  endif
enddo

end subroutine wall_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rk_field (a, uni, x, y, s, zb, on, v, ok)
!
! The field (v(:,1:3) E, v(:,4:6) B) of the generalized gradient map a at the points (x, y, s) of a block.
!-

pure subroutine rk_field (a, uni, x, y, s, zb, on, v, ok)

real(rp), intent(in) :: a(*), x(nv), y(nv), s(nv), zb(nv), on
logical, intent(in) :: uni
real(rp), intent(out) :: v(nv, 6)
logical, intent(inout) :: ok(nv)
real(rp) t, x1(nv), y1(nv), s1(nv)
integer n, n0, im, o, l

n0 = 5
! the leading terms that are zero
do while (n0 > 0 .and. a(2*n0+1) == 0 .and. a(2*n0+2) == 0)
  n0 = n0 - 1
enddo
v(:,2) = a(2*n0+1)
v(:,1) = a(2*n0+2)
do n = n0 - 1, 0, -1
  !$omp simd private(t)
  do l = 1, nv
    t = v(l,2) * x(l) - v(l,1) * y(l) + a(2*n+1)
    v(l,1) = v(l,2) * y(l) + v(l,1) * x(l) + a(2*n+2)
    v(l,2) = t
  enddo
enddo
v(:,3) = a(13)
v(:,4) = a(15)
v(:,5) = a(16)
v(:,6) = a(17)
o = 24
do im = 1, int(a(14))
  !$omp simd
  do l = 1, nv
    x1(l) = x(l) - a(o+6)
    y1(l) = y(l) - a(o+7)
    s1(l) = s(l) + a(o+8)
  enddo
  call gg_eval (a(o+1), uni, x1, y1, s1, v)
  o = o + int(a(o+11))
enddo
if (a(18) > 0.5_rp .and. on > 0.5_rp) call rf_field (a(int(a(19))+1), int(a(18)), x, y, s, zb, v)
o = int(a(21))
do im = 1, int(a(20))
  call grid_field (a(o+1), x, y, s, zb, v, ok)
  o = o + int(a(o+2))
enddo

end subroutine rk_field

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rk_kvec (a, c, uni, err, w, dbr, s, d, ok, steep)
!
! kick_vector_calc. In a bend the field block holds By - g, so that the bending force and the curvature term
! of px' cancel before any arithmetic. d = x', px', y', py', Bmad's z' (for the error estimate), pz', c beta0 t', and the z
! residual rate u = c beta0 (dt_ref - dt) for a reference running at beta0. dbr = dbeta_rel(pz). d(5) and d(7) if err.
! ok: left as it is, or false where there is no field and for a particle that has no forward direction. In the second case
! steep is set if ok was still true: Bmad's too_steep.
!-

pure subroutine rk_kvec (a, c, uni, err, w, dbr, s, d, ok, steep)

real(rp), intent(in) :: a(*), c(nc), w(nv, 6), dbr(nv), s(nv)
logical, intent(in) :: uni, err
real(rp), intent(out) :: d(nv, 8)
logical, intent(inout) :: ok(nv), steep(nv)
real(rp) v(nv, 6), zb(nv), ib(nv), f(nv), zr(nv), rel, ri, vx, vy, v2, vz, vi, dh, so
integer l

!$omp simd
do l = 1, nv
  ib(l) = 1 / (1 + dbr(l))
  zb(l) = w(l,5) * ib(l)
enddo
call rk_field (a, uni, w(:,1), w(:,3), s, zb, c(19), v, ok)
!$omp simd private(rel, ri, vx, vy, v2, vz, vi, dh, so)
do l = 1, nv
  rel = 1 + w(l,6)
  ri = 1 / rel
  vx = w(l,2) * ri
  vy = w(l,4) * ri
  v2 = vx * vx + vy * vy
  steep(l) = steep(l) .or. (ok(l) .and. v2 > 0.99999999_rp)
  ok(l) = ok(l) .and. .not. (v2 > 0.99999999_rp)
  vz = sqrt(1 - v2)
  vi = 1 / vz
  dh = w(l,1) * c(5)
  f(l) = (1 + dh) * vi
  so = -v2 / (1 + vz)
  zr(l) = dbr(l) + (so - dh) * vi
  d(l,1) = vx * f(l)
  d(l,2) = (v(l,4) * ib(l) + (vy * v(l,3) - vz * v(l,2))) * f(l) + c(5) * (w(l,6) + rel * so - dh)
  d(l,3) = vy * f(l)
  d(l,4) = (v(l,5) * ib(l) + (vz * v(l,1) - vx * v(l,3))) * f(l)
  d(l,6) = (v(l,4) * vx + v(l,5) * vy + v(l,6) * vz) * f(l) * ib(l)
  d(l,8) = zr(l) * ib(l)
enddo
if (.not. err) return
!$omp simd private(rel)
do l = 1, nv
  rel = 1 + w(l,6)
  d(l,5) = zr(l) + c(4) * d(l,6) / (rel * (rel * rel + c(4))) * w(l,5)
  d(l,7) = f(l) * ib(l)
enddo

end subroutine rk_kvec

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rk_xfer (c, w, e, ads, dbr0, ib0, t, dbrs)
!
! transfer_this_orbit: the state t after the increments e, which cover the length ads. dbrs = dbeta_rel there.
! ib0 = 1 / (1 + dbr0).
!-

pure subroutine rk_xfer (c, w, e, ads, dbr0, ib0, t, dbrs)

real(rp), intent(in) :: c(nc), w(nv, 6), e(nv, 8), ads(nv), dbr0(nv), ib0(nv)
real(rp), intent(out) :: t(nv, 6), dbrs(nv)
integer l

!$omp simd
do l = 1, nv
  t(l,1) = w(l,1) + e(l,1)
  t(l,2) = w(l,2) + e(l,2)
  t(l,3) = w(l,3) + e(l,3)
  t(l,4) = w(l,4) + e(l,4)
  t(l,6) = w(l,6) + e(l,6)
  dbrs(l) = dbeta_rel(t(l,6), c(4))
  t(l,5) = w(l,5) + w(l,5) * (dbrs(l) - dbr0(l)) * ib0(l) + (1 + dbrs(l)) * (e(l,8) + c(6) * ads(l))
enddo

end subroutine rk_xfer

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rk_xfer_c (c, w, lo, e, ads, dbr0, ib0, t, lon, dbrs)
!
! The same at the end of a step, with the rounding error of each sum kept in lo and added to the next step's
! increment. A beam that rides off axis has coordinates much larger than its size, and without this each
! step would round to the spacing of the coordinate.
!-

pure subroutine rk_xfer_c (c, w, lo, e, ads, dbr0, ib0, t, lon, dbrs)

real(rp), intent(in) :: c(nc), w(nv, 6), lo(nv, 6), e(nv, 8), ads(nv), dbr0(nv), ib0(nv)
real(rp), intent(out) :: t(nv, 6), lon(nv, 6), dbrs(nv)
real(rp) y, bb
integer k, l

do k = 1, 6
  if (k == 5) cycle
  !$omp simd private(y, bb)
  do l = 1, nv
    y = e(l,k) + lo(l,k)
    t(l,k) = w(l,k) + y
    bb = t(l,k) - w(l,k)
    lon(l,k) = (w(l,k) - (t(l,k) - bb)) + (y - bb)
  enddo
enddo
!$omp simd private(y, bb)
do l = 1, nv
  dbrs(l) = dbeta_rel(t(l,6), c(4))
  y = w(l,5) * (dbrs(l) - dbr0(l)) * ib0(l) + (1 + dbrs(l)) * (e(l,8) + c(6) * ads(l)) + lo(l,5)
  t(l,5) = w(l,5) + y
  bb = t(l,5) - w(l,5)
  lon(l,5) = (w(l,5) - (t(l,5) - bb)) + (y - bb)
enddo

end subroutine rk_xfer_c

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rk_step (a, c, uni, err, w, lo, dbr0, s, ds, wn, lon, dbn, er, sc, ok, steep)
!
! rk_step1: one Cash-Karp step from w to wn. dbr0, dbn: dbeta_rel of the two. With err, er is Bmad's r_err(1:7) and
! sc = |ds dr_ds1| for the error scale. steep: not ok because of the angle of the particle, and not for want of a field.
!-

pure subroutine rk_step (a, c, uni, err, w, lo, dbr0, s, ds, wn, lon, dbn, er, sc, ok, steep)

real(rp), intent(in) :: a(*), c(nc), w(nv, 6), lo(nv, 6), dbr0(nv), s(nv), ds(nv)
logical, intent(in) :: uni, err
real(rp), intent(out) :: wn(nv, 6), lon(nv, 6), dbn(nv), er(nv, 7), sc(nv, 7)
logical, intent(out) :: ok(nv), steep(nv)
real(rp), parameter :: a2 = 0.2_rp, a3 = 0.3_rp, a4 = 0.6_rp, a5 = 1.0_rp, a6 = 0.875_rp, b21 = 0.2_rp, &
    b31 = 3.0_rp/40.0_rp, b32 = 9.0_rp/40.0_rp, b41 = 0.3_rp, b42 = -0.9_rp, b43 = 1.2_rp, &
    b51 = -11.0_rp/54.0_rp, b52 = 2.5_rp, b53 = -70.0_rp/27.0_rp, b54 = 35.0_rp/27.0_rp, &
    b61 = 1631.0_rp/55296.0_rp, b62 = 175.0_rp/512.0_rp, b63 = 575.0_rp/13824.0_rp, b64 = 44275.0_rp/110592.0_rp, &
    b65 = 253.0_rp/4096.0_rp, c1 = 37.0_rp/378.0_rp, c3 = 250.0_rp/621.0_rp, c4 = 125.0_rp/594.0_rp, &
    c6 = 512.0_rp/1771.0_rp, dc1 = c1 - 2825.0_rp/27648.0_rp, dc3 = c3 - 18575.0_rp/48384.0_rp, &
    dc4 = c4 - 13525.0_rp/55296.0_rp, dc5 = -277.0_rp/14336.0_rp, dc6 = c6 - 0.25_rp
integer, parameter :: ke(6) = [1, 2, 3, 4, 6, 8]            ! the increments a transfer uses
real(rp) d1(nv,8), d2(nv,8), d3(nv,8), d4(nv,8), d5(nv,8), d6(nv,8), e(nv,8), t(nv,6), db(nv), ib0(nv)
integer j, k, l

ok = .true.
steep = .false.
ib0 = 1 / (1 + dbr0)
call rk_kvec (a, c, uni, err, w, dbr0, s, d1, ok, steep)
do j = 1, 6
  k = ke(j)
  do l = 1, nv
    e(l,k) = b21 * ds(l) * d1(l,k)
  enddo
enddo
call rk_xfer (c, w, e, a2 * ds, dbr0, ib0, t, db)
call rk_kvec (a, c, uni, .false., t, db, s + a2 * ds, d2, ok, steep)
do j = 1, 6
  k = ke(j)
  do l = 1, nv
    e(l,k) = ds(l) * (b31 * d1(l,k) + b32 * d2(l,k))
  enddo
enddo
call rk_xfer (c, w, e, a3 * ds, dbr0, ib0, t, db)
call rk_kvec (a, c, uni, err, t, db, s + a3 * ds, d3, ok, steep)
do j = 1, 6
  k = ke(j)
  do l = 1, nv
    e(l,k) = ds(l) * (b41 * d1(l,k) + b42 * d2(l,k) + b43 * d3(l,k))
  enddo
enddo
call rk_xfer (c, w, e, a4 * ds, dbr0, ib0, t, db)
call rk_kvec (a, c, uni, err, t, db, s + a4 * ds, d4, ok, steep)
do j = 1, 6
  k = ke(j)
  do l = 1, nv
    e(l,k) = ds(l) * (b51 * d1(l,k) + b52 * d2(l,k) + b53 * d3(l,k) + b54 * d4(l,k))
  enddo
enddo
call rk_xfer (c, w, e, a5 * ds, dbr0, ib0, t, db)
call rk_kvec (a, c, uni, err, t, db, s + a5 * ds, d5, ok, steep)
do j = 1, 6
  k = ke(j)
  do l = 1, nv
    e(l,k) = ds(l) * (b61 * d1(l,k) + b62 * d2(l,k) + b63 * d3(l,k) + b64 * d4(l,k) + b65 * d5(l,k))
  enddo
enddo
call rk_xfer (c, w, e, a6 * ds, dbr0, ib0, t, db)
call rk_kvec (a, c, uni, err, t, db, s + a6 * ds, d6, ok, steep)
do j = 1, 6
  k = ke(j)
  do l = 1, nv
    e(l,k) = ds(l) * (c1 * d1(l,k) + c3 * d3(l,k) + c4 * d4(l,k) + c6 * d6(l,k))
  enddo
enddo
call rk_xfer_c (c, w, lo, e, ds, dbr0, ib0, wn, lon, dbn)
if (.not. err) return
do k = 1, 7
  do l = 1, nv
    er(l,k) = ds(l) * (dc1 * d1(l,k) + dc3 * d3(l,k) + dc4 * d4(l,k) + dc5 * d5(l,k) + dc6 * d6(l,k))
    sc(l,k) = abs(ds(l) * d1(l,k))
  enddo
enddo

end subroutine rk_step

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function pow_m5 (x) result (y)
!
! X^(-1/5), 0 < x: Newton from x^(-3/16)
!-

pure elemental function pow_m5 (x) result (y)

real(rp), intent(in) :: x
real(rp) y, r8

r8 = sqrt(sqrt(sqrt(x)))
y = 1 / (r8 * sqrt(r8))
y = y * (6 - x * (y * y) * (y * y) * y) * 0.2_rp
y = y * (6 - x * (y * y) * (y * y) * y) * 0.2_rp
y = y * (6 - x * (y * y) * (y * y) * y) * 0.2_rp
y = y * (6 - x * (y * y) * (y * y) * y) * 0.2_rp
y = y * (6 - x * (y * y) * (y * y) * y) * 0.2_rp

end function pow_m5

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine rk_blk (m, x, px, y, py, z, pz, al, c, a)
!
! odeint_bmad for one stretch.
!   c = s0, ds0, s_edge, mr2, g, rb, s2, mode (0 fixed step, 1 adaptive), rel_tol, abs_tol, ds12, min_ds,
!       fatal_ds, max steps, ds_tiny, max aperture, 1e-9 c beta0, abs_tol c beta0, 1 if the cavity field is on here
! rb = beta_ref / beta0 - 1, beta0 the speed of the element's reference time.
! A lane that is done with its particle takes the next one. With fixed steps all lanes start together and stay together.
!-

subroutine rk_blk (m, x, px, y, py, z, pz, al, c, a)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc), a(*)
real(rp), parameter :: safety = 0.9_rp, err_con = 1.89e-4_rp, tiny = 1.0e-30_rp, tol_floor = RKTOL * epsilon(1.0_rp), &
                       abs_floor = RKABS * epsilon(1.0_rp)
real(rp), dimension(nv) :: s, ds, dsn, dsv, dst, dtry, em, dbr, dbn, se, so
real(rp) w(nv,6), wn(nv,6), lo(nv,6), lon(nv,6), er(nv,7), sc(nv,7), sq, rel, ab, q, rp1, wo(nv,6), ds_floor
integer id(nv), n(nv), it(nv), ist(nv), nmax, next, k, l, iap, nstop, istop
logical hard(nv), ok(nv), steep(nv), acc(nv), bad(nv), fixed

nmax = int(c(14))
fixed = c(8) < 0.5_rp
! The field is taken at s, which has a rounding error. Below some length a shorter step does not make the error smaller, and
! near a zero of px, py or pz it would never meet the tolerance: such a step is good as it is. In FP64 no step is that short.
! Not for angles above 45 degrees, where the particle may be turning around.
ds_floor = min(RKSTEP * epsilon(1.0_rp) * c(7), 5.0e-4_rp)
next = 1
id = 0
w = 0
lo = 0
s = c(1)
ds = c(2)
dbr = 0
em = 0
iap = int(a(22)) + 1
nstop = int(a(23))
istop = int(a(24))
se = c(3)
ist = 0
do
  if (.not. fixed .or. all(id == 0)) then
    do l = 1, nv
      if (id(l) == 0) call load (l)
    enddo
  endif
  if (all(id == 0)) exit
  ! idle lanes go along
  if (fixed) then
    k = maxloc(id, 1)
    s = s(k)
    ds = ds(k)
  endif
  call rk_step (a, c, fixed, .not. fixed, w, lo, dbr, s, ds, wn, lon, dbn, er, sc, ok, steep)
  if (fixed) then
    acc = ok
  else
    !$omp simd private(sq, rel, ab)
    do l = 1, nv
      sq = sqrt(abs(c(11) / ds(l)))
      rel = max(c(9), tol_floor) / sq
      ab = max(c(10), abs_floor) / sq
      em(l) = 0
      dst(l) = rel
      dsn(l) = ab
    enddo
    do k = 1, 6
      !$omp simd private(q)
      do l = 1, nv
        q = abs(er(l,k) / ((abs(w(l,k)) + sc(l,k) + tiny) * dst(l) + dsn(l)))
        em(l) = merge(em(l), q, em(l) > q)
      enddo
    enddo
    !$omp simd private(q, sq, rp1)
    do l = 1, nv
      sq = sqrt(abs(c(11) / ds(l)))
      rp1 = 1 + wn(l,6)
      q = abs(er(l,7) / ((c(17) + sc(l,7) + tiny) * dst(l) + max(c(18), 1.0e9_rp * abs_floor * c(17)) / sq))
      em(l) = merge(em(l), q, em(l) > q)
      acc(l) = ok(l) .and. (em(l) <= 1 .or. (abs(ds(l)) <= ds_floor .and. em(l) < 1.0e30_rp .and. &
                                              2 * (wn(l,2) * wn(l,2) + wn(l,4) * wn(l,4)) < rp1 * rp1))
      dst(l) = safety * ds(l) / sqrt(sqrt(em(l)))
      dsn(l) = merge(safety * ds(l) * pow_m5(em(l)), 5 * ds(l), em(l) > err_con .and. em(l) <= 1)
    enddo
  endif
  if (iap > 1) wo = w
  do k = 1, 6
    !$omp simd
    do l = 1, nv
      w(l,k) = merge(wn(l,k), w(l,k), acc(l))
      lo(l,k) = merge(lon(l,k), lo(l,k), acc(l))
    enddo
  enddo
  !$omp simd private(rp1)
  do l = 1, nv
    dbr(l) = merge(dbn(l), dbr(l), acc(l))
    rp1 = 1 + w(l,6)
    bad(l) = abs(w(l,1)) > c(16) .or. abs(w(l,3)) > c(16) .or. rp1 < 0 .or. w(l,2) * w(l,2) + w(l,4) * w(l,4) - rp1 * rp1 > 0
  enddo
  do l = 1, nv
    if (id(l) == 0) cycle
    if (.not. acc(l)) then                         ! again, with a shorter step
      if (.not. ok(l)) then
        if (ds(l) < merge(c(13), 1e-3_rp, steep(l)) .or. fixed) then
          call store (l, .false.)
          cycle
        endif
        dst(l) = ds(l) / 10
      endif
      ! written out: what happens to a NaN is as on the device
      q = 0.1_rp * abs(ds(l))
      if (abs(dst(l)) > q) q = abs(dst(l))
      if (ok(l) .and. abs(ds(l)) > ds_floor .and. q < ds_floor) q = ds_floor
      ds(l) = sign(q, ds(l))
      if (s(l) + ds(l) == s(l) .or. it(l) == 400) call store (l, .false.)
      it(l) = it(l) + 1
      cycle
    endif
#ifdef RKDEBUG
    print '(a,i5,3es24.16,l2,i5)', 'KSTEP', n(l), s(l), ds(l), em(l), hard(l), id(l)
#endif
    if (fixed) dsn(l) = c(2)
    so(l) = s(l)                                   ! where the step began, for at_wall: not s + ds - ds, which is rounded
    s(l) = s(l) + ds(l)
    if (iap > 1) then
      if (ap_out(a(iap), w(l,1), w(l,3), s(l))) then
        call at_wall (l)
        call store (l, .false.)
        cycle
      endif
    endif
    if (bad(l)) then
      call store (l, .false.)
      cycle
    endif
    if (hard(l) .and. abs(dsn(l)) >= abs(dtry(l))) dsn(l) = max(abs(dsv(l)), abs(dsn(l)))
    if (s(l) + dsn(l) - c(7) > 0) then
      dsn(l) = c(7) - s(l)
      hard(l) = .true.
    endif
    if (abs(dsn(l)) < c(12)) dsn(l) = c(12)
    if (.not. hard(l) .and. abs(dtry(l)) < c(13)) then
      call store (l, .false.)
      cycle
    endif
    n(l) = n(l) + 1
    call begin (l)
  enddo
enddo

contains

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine load (l)
!
! The next live particle into lane l, if there is one with a way to go.
!-

subroutine load (l)

integer, intent(in) :: l
integer i

do while (id(l) == 0 .and. next <= m)
  i = next
  next = next + 1
  if (.not. al(i) > 0) cycle
  id(l) = i
  w(l,1) = x(i)
  w(l,2) = px(i)
  w(l,3) = y(i)
  w(l,4) = py(i)
  w(l,5) = z(i)
  w(l,6) = pz(i)
  lo(l,:) = 0
  dbr(l) = dbeta_rel(w(l,6), c(4))
  s(l) = c(1)
  dsn(l) = c(2)
  dsv(l) = 0
  n(l) = 1
  se(l) = c(3)
  ist(l) = 0
  call begin (l)
enddo

end subroutine load

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine begin (l)
!
! The length of the step to try, or the end of the stretch.
!-

subroutine begin (l)

integer, intent(in) :: l

do while (.not. (s(l) - se(l) < -c(15)))              ! a loop: the next stretch may be shorter than the spacing of REAL
  if (ist(l) == nstop) then
    call store (l, .true.)
    return
  endif
  ! on to the next stretch
  s(l) = a(istop+2*ist(l)+1)
  se(l) = a(istop+2*ist(l)+2)
  ist(l) = ist(l) + 1
enddo
if (n(l) > nmax) then
  call store (l, .false.)
  return
endif
ds(l) = dsn(l)
hard(l) = .false.
if (s(l) + ds(l) - se(l) > 0) then
  hard(l) = .true.
  dsv(l) = ds(l)
  ds(l) = se(l) - s(l) - 0.5_rp * c(15)
endif
! odeint_bmad keeps the step it asked for; rk_adaptive_step may take a shorter one
dtry(l) = ds(l)
it(l) = 1

end subroutine begin

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Subroutine at_wall (l)
!
! Back to where the chord of the step meets the wall.
!-

subroutine at_wall (l)

integer, intent(in) :: l
real(rp) t0, t1, t
integer j
logical was_out

t0 = 0
t1 = 1
was_out = .false.
if (n(l) == 1) was_out = ap_out(a(iap), wo(l,1), wo(l,3), so(l))
if (.not. was_out) then
  do j = 1, 20
    t = 0.5_rp * (t0 + t1)
    if (ap_out(a(iap), wo(l,1) + t * (w(l,1) - wo(l,1)), wo(l,3) + t * (w(l,3) - wo(l,3)), so(l) + t * (s(l) - so(l)))) then
      t1 = t
    else
      t0 = t
    endif
  enddo
endif
do j = 1, 6
  w(l,j) = wo(l,j) + t1 * (w(l,j) - wo(l,j))
enddo
s(l) = so(l) + t1 * (s(l) - so(l))

end subroutine at_wall

!-----------------------------------------------------------------------------------------------------------------
! contains
!+
! Subroutine store (l, alive)
!
! Put particle l of the working block back into the bunch. If it is lost, record how far along the element it got.
!-

subroutine store (l, alive)

integer, intent(in) :: l
logical, intent(in) :: alive
real(rp) alost
integer i

i = id(l)
id(l) = 0
x(i) = w(l,1)
px(i) = w(l,2)
y(i) = w(l,3)
py(i) = w(l,4)
z(i) = w(l,5)
pz(i) = w(l,6)
if (alive) return
alost = -(0.9_rp * (s(l) / c(7)))          ! how far along the element it got
if (.not. alost > -0.9_rp) alost = -0.9_rp
if (alost > 0) alost = 0
al(i) = alost

end subroutine store

end subroutine rk_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine akick_blk (m, x, px, y, py, al, c, a)
!
! The potential kick at a hard edge of a field map (apply_element_edge_kick): p = p - sign q c A / p0c.
! The block holds the map's A terms in the place of B. c = sign, s.
!-

subroutine akick_blk (m, x, px, y, py, al, c, a)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), al(m)
real(rp), intent(in) :: c(nc), a(*)
real(rp) v(nv,6), x1(nv), y1(nv), s(nv), zb(nv)
logical ok(nv)
integer i, i0, k

s = c(2)
zb = 0
x1 = 0
y1 = 0
do i0 = 0, m - 1, nv
  k = min(nv, m - i0)
  x1(1:k) = x(i0+1:i0+k)
  y1(1:k) = y(i0+1:i0+k)
  call rk_field (a, .true., x1, y1, s, zb, 0._rp, v, ok)
  !$omp simd
  do i = 1, k
    px(i0+i) = merge(px(i0+i) - c(1) * v(i,1), px(i0+i), al(i0+i) > 0)
    py(i0+i) = merge(py(i0+i) - c(1) * v(i,2), py(i0+i), al(i0+i) > 0)
  enddo
enddo

end subroutine akick_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine cavedge_blk (m, x, px, y, py, z, pz, al, c, a)
!
! apply_element_edge_kick for a cavity: the kick from E_z just inside the active length, at the particle's
! own time. c = sign beta_ref / 2, s, mr2, and the shift of z beta_ref / beta that Bmad applies for a slave.
!-

subroutine cavedge_blk (m, x, px, y, py, z, pz, al, c, a)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m), al(m)
real(rp), intent(in) :: c(nc), a(*)
real(rp) v(nv,6), x1(nv), y1(nv), s(nv), zb(nv), ib
logical ok(nv)
integer i, i0, k

s = c(2)
zb = 0
x1 = 0
y1 = 0
do i0 = 0, m - 1, nv
  k = min(nv, m - i0)
  x1(1:k) = x(i0+1:i0+k)
  y1(1:k) = y(i0+1:i0+k)
  !$omp simd private(ib)
  do i = 1, k
    ib = 1 / (1 + dbeta_rel(pz(i0+i), c(3)))
    zb(i) = z(i0+i) * ib - c(4)
  enddo
  call rk_field (a, .true., x1, y1, s, zb, 1._rp, v, ok)
  !$omp simd
  do i = 1, k
    px(i0+i) = merge(px(i0+i) - c(1) * v(i,6) * x1(i), px(i0+i), al(i0+i) > 0)
    py(i0+i) = merge(py(i0+i) - c(1) * v(i,6) * y1(i), py(i0+i), al(i0+i) > 0)
  enddo
enddo

end subroutine cavedge_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine eref_blk (m, px, py, pz, al, c)
!
! orbit_reference_energy_correction: the same momentum in units of a new reference. c = r, r - 1.
!-

subroutine eref_blk (m, px, py, pz, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: px(m), py(m), pz(m), al(m)
real(rp), intent(in) :: c(nc)
logical ok
integer i

!$omp simd private(ok)
do i = 1, m
  ok = al(i) > 0
  px(i) = merge(px(i) * c(1), px(i), ok)
  py(i) = merge(py(i) * c(1), py(i), ok)
  pz(i) = merge(pz(i) * c(1) + c(2), pz(i), ok)
enddo

end subroutine eref_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine solf_blk (m, x, px, y, py, al, c)
!
! apply_this_sol_fringe.
!-

subroutine solf_blk (m, x, px, y, py, al, c)

integer, intent(in) :: m
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), al(m)
real(rp), intent(in) :: c(nc)
logical ok
integer i

!$omp simd private(ok)
do i = 1, m
  ok = al(i) > 0
  px(i) = merge(px(i) + c(1) * y(i), px(i), ok)
  py(i) = merge(py(i) - c(1) * x(i), py(i), ok)
enddo

end subroutine solf_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine TRK (fused, n, v, al, ns, s, naux, ax, seed, koff)
!
! Track n particles through the slices s(1:ns). This is the entry point the Fortran and C callers use.
!-

subroutine TRK (fused, n, v, al, ns, s, naux, ax, seed, koff) bind(c)

use, intrinsic :: ieee_arithmetic, only: ieee_get_underflow_mode, ieee_set_underflow_mode, ieee_support_underflow_control
integer(c_int), value :: fused, n, ns, naux, seed, koff
real(rp), intent(inout) :: v(n, 6), al(n)
type (tslice), intent(in) :: s(ns)
real(rp), intent(in) :: ax(naux)
integer ib, nb, k
logical fz, g0

nb = (n + nblk - 1) / nblk
fz = storage_size(1._rp) == 32 .and. ieee_support_underflow_control(1._rp)
if (fused /= 0) then
  !$omp parallel private(k, g0)
  if (fz) then
    call ieee_get_underflow_mode (g0)
    call ieee_set_underflow_mode (.false.)
  endif
  !$omp do schedule(runtime)
  do ib = 1, nb
    do k = 1, ns
      call one(ib, n, v, al, s(k), naux, ax, seed, koff + k)
    enddo
  enddo
  !$omp end do
  if (fz) call ieee_set_underflow_mode (g0)
  !$omp end parallel
else
  !$omp parallel private(k, g0)
  if (fz) then
    call ieee_get_underflow_mode (g0)
    call ieee_set_underflow_mode (.false.)
  endif
  do k = 1, ns
    !$omp do schedule(static)
    do ib = 1, nb
      call one(ib, n, v, al, s(k), naux, ax, seed, koff + k)
    enddo
  enddo
  if (fz) call ieee_set_underflow_mode (g0)
  !$omp end parallel
endif

end subroutine TRK

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine TRKS (n, v, al, nk, zmin, inv, tab, mr2k, mn3, inv3, nn3, dct3, g2i, fld, ns, s, naux, ax, seed,
! koff, nm, km, mr2, ref, out, mr2e, rng)
!
! Everything between two collective steps in one loop over the bunch, a piece at a time while it is in cache:
!   the kick left by the last step: pz += table at z, with linear weights between the nk points tab (the first at zmin,
!     inv points per meter), then Bmad's update_beta_after_pz_kick: z scales with the change of beta. None for nk = 0.
!     nk = -1: a 3D space-charge kick (kick3_blk) from the mesh field fld;
!   the slices s(1:ns);
!   out(:,i): the moment sums (sig_piece) after slice km(i), with mr2(i), about ref. km ascends from 0, 0 being
!   right after the kick;
!   rng: live particles and the smallest and largest z at the end, for the mesh of the next step, and for mr2e >= 0 the sum of
!     z / beta and that of pz, the same numbers as MOM gives in mode 1.
!-

subroutine TRKS (n, v, al, nk, zmin, inv, tab, mr2k, mn3, inv3, nn3, dct3, g2i, fld, ns, s, naux, ax, seed, koff, nm, km, mr2, &
        ref, out, mr2e, rng) bind(c)

use, intrinsic :: ieee_arithmetic, only: ieee_get_underflow_mode, ieee_set_underflow_mode, ieee_support_underflow_control
integer(c_int), value :: n, nk, ns, naux, seed, koff, nm
real(rp), intent(inout) :: v(n, 6), al(n)
real(c_double), value :: zmin, inv, mr2k, dct3, g2i, mr2e
real(c_double), intent(in) :: tab(*), mn3(3), inv3(3)
integer(c_int), intent(in) :: nn3(3)
real(rp), intent(in) :: fld(4, 0:*)
type (tslice), intent(in) :: s(ns)
real(rp), intent(in) :: ax(naux)
integer(c_int), intent(in) :: km(nm)
real(c_double), intent(in) :: mr2(nm), ref(8)
real(c_double), intent(out) :: out(45, nm), rng(5)
real(c_double), allocatable :: part(:,:,:)
real(rp) tb(max(nk,1)), zm, iv, m2, lo, hi, me
real(rp) zb(2, (n + nl - 1) / nl)
integer ig, ng, nr, ib, k, im, k0, k1, kb, i0, i1, na
logical fz, g0

fz = storage_size(1._rp) == 32 .and. ieee_support_underflow_control(1._rp)
nr = sig_rows(n)
kb = nl * nr / nblk
ng = (n + nl * nr - 1) / (nl * nr)
allocate (part(45, nm, ng))
if (nk > 0) tb = real(tab(1:nk), rp)
me = real(mr2e, rp)
zm = real(zmin, rp)
iv = real(inv, rp)
m2 = real(mr2k, rp)
na = 0
lo = huge(1._rp)
hi = -huge(1._rp)
!$omp parallel private(ib, k, im, k0, k1, i0, i1, g0) reduction(+:na) reduction(min:lo) reduction(max:hi)
if (fz) then
  call ieee_get_underflow_mode (g0)
  call ieee_set_underflow_mode (.false.)
endif
!$omp do schedule(runtime)
do ig = 1, ng
  k0 = 1
  do im = 1, nm + 1
    do ib = (ig - 1) * kb + 1, min(ig * kb, (n + nblk - 1) / nblk)
      i0 = (ib - 1) * nblk + 1
      i1 = min(ib * nblk, n)
      if (im == 1 .and. nk > 0) call kick_blk (i1 - i0 + 1, v(i0:i1,5), v(i0:i1,6), al(i0:i1), zm, iv, nk, tb, m2)
      if (im == 1 .and. nk < 0) call kick3_blk (i1 - i0 + 1, v(i0:i1,1), v(i0:i1,2), v(i0:i1,3), v(i0:i1,4), v(i0:i1,5), &
              v(i0:i1,6), al(i0:i1), &
                                                real(mn3, rp), real(inv3, rp), nn3, real(dct3, rp), m2, real(g2i, rp), fld)
      k1 = ns
      if (im <= nm) k1 = km(im)
      do k = k0, k1
        call one(ib, n, v, al, s(k), naux, ax, seed, koff + k)
      enddo
      if (im > nm) call range_blk (i1 - i0 + 1, v(i0:i1,5), al(i0:i1), na, lo, hi)
      if (im > nm .and. mr2e >= 0) then
        do k = i0, i1, nl
          call zb_piece (min(nl, i1 - k + 1), v(k:,5), v(k:,6), al(k:), me, zb(:, (k-1)/nl+1))
        enddo
      endif
    enddo
    if (im > nm) exit
    k0 = km(im) + 1
    call sig_piece (ig, nr, n, v, al, ref, mr2(im), part(:,im,ig))
  enddo
enddo
!$omp end do
if (fz) call ieee_set_underflow_mode (g0)
!$omp end parallel
do im = 1, nm
  call sig_add (ng, part(:,im,:), out(:,im))
enddo
rng = [real(na, c_double), real(lo, c_double), real(hi, c_double), 0._c_double, 0._c_double]
if (mr2e >= 0) then
  do k = 1, size(zb, 2)
    rng(4:5) = rng(4:5) + zb(:,k)
  enddo
endif

end subroutine TRKS

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine zb_piece (m, z, pz, a, m2, r)
!
! The sums of z / beta and of pz over up to 256 particles, pairwise as in MOM.
!-

subroutine zb_piece (m, z, pz, a, m2, r)

integer, intent(in) :: m
real(rp), intent(in) :: z(m), pz(m), a(m), m2
real(rp), intent(out) :: r(2)
real(rp) s(nl), q(nl)
integer h

s(m+1:) = 0
q(m+1:) = 0
!$omp simd
do h = 1, m
  s(h) = merge(zpos(z(h), pz(h), 1, m2, 0._rp), 0._rp, a(h) > 0)
  q(h) = merge(pz(h), 0._rp, a(h) > 0)
enddo
h = nl / 2
do while (h > 0)
  s(1:h) = s(1:h) + s(h+1:2*h)
  q(1:h) = q(1:h) + q(h+1:2*h)
  h = h / 2
enddo
r = [s(1), q(1)]

end subroutine zb_piece

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine kick3_blk (m, x, px, y, py, z, pz, a, mn, iv, nn, dc, m2, gi, fld)
!
! Bmad's apply_fft_3d_kicks: trilinear interpolation of the field of the mesh, then the kick.
! fld(1:3,:) is the field already multiplied by step / p0c, so its values are kicks at beta = 1;
! gi = 1 / gamma^2 scales the transverse part. The longitudinal position on the mesh is z - dc * beta.
!-

subroutine kick3_blk (m, x, px, y, py, z, pz, a, mn, iv, nn, dc, m2, gi, fld)

integer, intent(in) :: m, nn(3)
real(rp), intent(inout) :: x(m), px(m), y(m), py(m), z(m), pz(m)
real(rp), intent(in) :: a(m), mn(3), iv(3), dc, m2, gi, fld(4, 0:*)
real(rp) f1(m), f2(m), f3(m), e(4, m), g1, g2, g3, w1, w2, w3, w4, w5, w6, w7, w8, p, ib, pz0, ef, a2, dk
integer c0(m), ip, k, c, sx, sy

sx = nn(1)
sy = nn(1) * nn(2)
call mesh_blk (m, x, y, z, pz, a, mn, iv, nn, dc, m2, c0, f1, f2, f3)
do ip = 1, m
  g1 = 1 - f1(ip)
  g2 = 1 - f2(ip)
  g3 = 1 - f3(ip)
  c = c0(ip)
  w1 = g1*g2*g3
  w2 = f1(ip)*g2*g3
  w3 = g1*f2(ip)*g3
  w4 = f1(ip)*f2(ip)*g3
  w5 = g1*g2*f3(ip)
  w6 = f1(ip)*g2*f3(ip)
  w7 = g1*f2(ip)*f3(ip)
  w8 = f1(ip)*f2(ip)*f3(ip)
  !$omp simd
  do k = 1, 4
    e(k,ip) = fld(k,c)*w1 + fld(k,c+1)*w2 + fld(k,c+sx)*w3 + fld(k,c+sx+1)*w4 + fld(k,c+sy)*w5 + fld(k,c+sy+1)*w6 + &
            fld(k,c+sy+sx)*w7 + fld(k,c+sy+sx+1)*w8
  enddo
enddo
!$omp simd private(p, ib, pz0, ef, a2, dk)
do ip = 1, m
  p = 1 + pz(ip)
  ib = sqrt(p * p + m2) / p
  pz0 = 1 + sqrt_one(pz(ip) * (2 + pz(ip)) - px(ip) * px(ip) - py(ip) * py(ip))
  ef = e(3,ip) * ib
  a2 = ef * ef + 2 * ef * pz0
  dk = a2 / (sqrt(p * p + a2) + p)
  px(ip) = merge(px(ip) + e(1,ip) * gi * ib, px(ip), a(ip) > 0)
  py(ip) = merge(py(ip) + e(2,ip) * gi * ib, py(ip), a(ip) > 0)
  z(ip) = merge(z(ip) + z(ip) * dbeta_kick(pz(ip), dk, m2), z(ip), a(ip) > 0)
  pz(ip) = merge(pz(ip) + dk, pz(ip), a(ip) > 0)
enddo

end subroutine kick3_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine mesh_blk (m, x, y, z, pz, a, mn, iv, nn, dc, m2, c0, f1, f2, f3)
!
! The mesh cell c0 (its first corner) and the place in it of each particle. One outside is placed on the boundary.
!-

subroutine mesh_blk (m, x, y, z, pz, a, mn, iv, nn, dc, m2, c0, f1, f2, f3)

integer, intent(in) :: m, nn(3)
real(rp), intent(in) :: x(m), y(m), z(m), pz(m), a(m), mn(3), iv(3), dc, m2
integer, intent(out) :: c0(m)
real(rp), intent(out) :: f1(m), f2(m), f3(m)
real(rp) t1, t2, t3
integer ip, i1, i2, i3

!$omp simd private(t1, t2, t3, i1, i2, i3)
do ip = 1, m
  t1 = (x(ip) - mn(1)) * iv(1)
  t2 = (y(ip) - mn(2)) * iv(2)
  t3 = (zpos(z(ip), pz(ip), 2, m2, dc) - mn(3)) * iv(3)
  t1 = merge(t1, 0._rp, a(ip) > 0)
  t2 = merge(t2, 0._rp, a(ip) > 0)
  t3 = merge(t3, 0._rp, a(ip) > 0)
  i1 = max(0, min(int(t1), nn(1) - 2))
  i2 = max(0, min(int(t2), nn(2) - 2))
  i3 = max(0, min(int(t3), nn(3) - 2))
  f1(ip) = min(max(t1 - real(i1, rp), 0._rp), 1._rp)
  f2(ip) = min(max(t2 - real(i2, rp), 0._rp), 1._rp)
  f3(ip) = min(max(t3 - real(i3, rp), 0._rp), 1._rp)
  c0(ip) = i1 + nn(1) * (i2 + nn(2) * i3)
enddo

end subroutine mesh_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine kick_blk (m, z, pz, a, zm, iv, nb, tb, m2)
!
! Apply the longitudinal kick table tb (first bin at zm, 1/width iv) to a block, interpolating linearly in z.
!-

subroutine kick_blk (m, z, pz, a, zm, iv, nb, tb, m2)

integer, intent(in) :: m, nb
real(rp), intent(inout) :: z(m), pz(m)
real(rp), intent(in) :: a(m), zm, iv, tb(nb), m2
real(rp) t, top, dk, d
integer ip, i
logical ok

top = real(nb - 1, rp)
!$omp simd private(t, dk, d, i, ok)
do ip = 1, m
  t = (z(ip) - zm) * iv
  ok = a(ip) > 0 .and. t >= 0 .and. t < top
  t = merge(t, 0._rp, ok)
  i = int(t)
  dk = tb(i+1) + (t - real(i, rp)) * (tb(i+2) - tb(i+1))
  d = dbeta_kick(pz(ip), dk, m2)
  z(ip) = merge(z(ip) + z(ip) * d, z(ip), ok)
  pz(ip) = merge(pz(ip) + dk, pz(ip), ok)
enddo

end subroutine kick_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine range_blk (m, z, a, na, lo, hi)
!
! Add the number of live particles of a block to na, and widen lo..hi to their range of z.
!-

subroutine range_blk (m, z, a, na, lo, hi)

integer, intent(in) :: m
real(rp), intent(in) :: z(m), a(m)
integer, intent(inout) :: na
real(rp), intent(inout) :: lo, hi
integer ip

!$omp simd reduction(+:na) reduction(min:lo) reduction(max:hi)
do ip = 1, m
  na = na + merge(1, 0, a(ip) > 0)
  lo = min(lo, merge(z(ip), huge(1._rp), a(ip) > 0))
  hi = max(hi, merge(z(ip), -huge(1._rp), a(ip) > 0))
enddo

end subroutine range_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine large_blk (m, x, px, y, py, pz, al, a0, lim, code)
!
! Marks the particles lost in a slice (al = 0 or less) or, after it, by orbit_too_large, and gives the others
! their weight a0 back.
! The last test holds only for 1 + pz >= 0. A coordinate that is not a number fails the tests.
!-

subroutine large_blk (m, x, px, y, py, pz, al, a0, lim, code)

integer, intent(in) :: m
real(rp), intent(in) :: x(m), px(m), y(m), py(m), pz(m), a0(m), lim, code
real(rp), intent(inout) :: al(m)
real(rp) rel
logical ok
integer i

!$omp simd private(rel, ok)
do i = 1, m
  rel = 1 + pz(i)
  ok = al(i) > 0 .and. abs(x(i)) <= lim .and. abs(y(i)) <= lim .and. px(i) * px(i) + py(i) * py(i) <= rel * abs(rel)
  al(i) = merge(merge(a0(i), min(al(i), 0._rp) - code, ok), a0(i), a0(i) > 0)
enddo

end subroutine large_blk

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine one (ib, n, v, al, sk, naux, ax, seed, code)
!
! One slice for the particles of block ib. A particle lost here is marked with -(code + f), 0 <= f < 1 saying where inside.
!-

subroutine one (ib, n, v, al, sk, naux, ax, seed, code)

integer ib, n, naux, seed, code, i0, i1, m, j
real(rp), intent(inout) :: v(n, 6), al(n)
type (tslice), intent(in) :: sk
real(rp), intent(in) :: ax(naux)
real(rp) c(nc), a0(nblk)

i0 = (ib - 1) * nblk + 1
i1 = min(ib * nblk, n)
m = i1 - i0 + 1
c = real(sk%c, rp)
a0(1:m) = al(i0:i1)
associate (x => v(i0:i1,1), px => v(i0:i1,2), y => v(i0:i1,3), py => v(i0:i1,4), z => v(i0:i1,5), pz => v(i0:i1,6), &
        a => al(i0:i1))
  do j = 1, max(sk%n_step, 1)
    select case (sk%kind)
    case (1)
      call drift_blk (m, x, px, y, py, z, pz, a, c)
    case (2)
      call quad_blk (m, x, px, y, py, z, pz, a, c)
    case (3)
      call sol_blk (m, x, px, y, py, z, pz, a, c)
    case (4)
      call bend_blk (m, x, px, y, py, z, pz, a, c)
    case (6)
      call hedge_blk (m, x, px, y, py, z, pz, a, c)
    case (7)
      call sedge_blk (m, x, px, y, py, z, pz, a, c)
    case (13)
      call rfkick_blk (m, x, px, y, py, z, pz, a, c)
    case (5)
      call bfringe_blk (m, x, px, y, py, z, pz, a, c)
    case (8)
      call bendk_blk (m, x, px, y, py, z, pz, a, c)
    case (11)
      call cfringe_blk (m, x, px, y, py, z, pz, a, c)
    case (20)
      call misalign_blk (m, x, px, y, py, z, pz, a, c)
    case (21)
      call tilt_blk (m, x, px, y, py, a, c)
    case (22)
      call mult_blk (m, x, px, y, py, a, c)
    case (23)
      call patch_blk (m, x, px, y, py, z, pz, a, c)
    case (24)
      call multn_blk (m, x, px, y, py, a, c, sk%ib, ax(sk%ia+1))
    case (25)
      call k0l_blk (m, x, px, y, py, z, pz, a, c)
    case (30)
      call wig_blk (m, x, px, y, py, z, pz, a, c)
    case (40)
      call rad_blk (m, i0 - 1, x, px, y, py, z, pz, a, ax(sk%ia+1:sk%ia+84), ax(1:ngt+1), sk%ib, seed)
    case (41)
      call aper_blk (m, x, y, a, c)
    case (42)
      call wall_blk (m, x, y, a, c, ax(sk%ia+1))
    case (14)
      call solf_blk (m, x, px, y, py, a, c)
    case (60)
      call rk_blk (m, x, px, y, py, z, pz, a, c, ax(sk%ia+1))
    case (61)
      call akick_blk (m, x, px, y, py, a, c, ax(sk%ia+1))
    case (62)
      call cavedge_blk (m, x, px, y, py, z, pz, a, c, ax(sk%ia+1))
    case (17)
      call cavity_blk (m, x, px, y, py, z, pz, a, c, sk%ib, ax(sk%ia+1))
    case (16)
      call xfringe_blk (m, x, px, y, py, z, pz, a, c)
    case (15)
      call eref_blk (m, px, py, pz, a, c)
    end select
  enddo
  if (sk%lim > 0) then
    call large_blk (m, x, px, y, py, pz, a, a0, real(sk%lim, rp), real(code, rp))
  else
  ! the kernels leave 1 in place of a weight
  !$omp simd
    do j = 1, m
      a(j) = merge(a(j) - real(code, rp), a0(j), a0(j) > 0 .and. .not. a(j) > 0)
    enddo
  endif
end associate

end subroutine one

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine DEP (n, z, al, zmin, inv, nb, cnt)
!
! The longitudinal charge deposit in fixed point: linear weights in ticks of 2^-24 of a particle,
! summed as 64-bit integers, so the histogram is the same at any thread count and on any device.
!-

subroutine DEP (n, z, al, zmin, inv, nb, cnt) bind(c)

integer(c_int), value :: n, nb
real(rp), intent(in) :: z(n), al(n)
real(c_double), value :: zmin, inv
integer(c_int64_t), intent(out) :: cnt(nb)
real(rp) zm, iv, t, top, q
integer w(nblk), wt(nblk), ix(nblk), ip, i, i0, m

zm = real(zmin, rp)
iv = real(inv, rp)
top = real(nb - 1, rp)
cnt = 0
!$omp parallel do schedule(runtime) reduction(+:cnt) private(t, q, i, w, wt, ix, m, ip)
do i0 = 0, n - 1, nblk
  m = min(nblk, n - i0)
  !$omp simd private(t, q, i)
  do ip = 1, m
    t = (z(i0+ip) - zm) * iv
    ix(ip) = merge(1, 0, al(i0+ip) > 0 .and. t >= 0 .and. t < top)
    t = merge(t, 0._rp, ix(ip) > 0)
    i = int(t)
    ix(ip) = ix(ip) * (i + 1)
    q = max(al(i0+ip), 0._rp) * 16777216._rp
    w(ip) = int((t - real(i, rp)) * q + 0.5_rp)
    wt(ip) = int(q + 0.5_rp)
  enddo
  do ip = 1, m
    i = ix(ip)
    if (i > 0) then
      cnt(i) = cnt(i) + (wt(ip) - w(ip))
      cnt(i+1) = cnt(i+1) + w(ip)
    endif
  enddo
enddo

end subroutine DEP

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine DEPT (n, z, al, zmin, inv, pbs, nb, cnt)
!
! Bmad's CSR binning (csr_bin_particles): each particle is a triangle of full width pbs bins, and a bin
! receives the part of the triangle that overlaps it. Fixed point, ticks of 2^-24 of a particle.
! Bin ib (1-based) spans [ib-1, ib] in units of the bin width measured from zmin.
!-

subroutine DEPT (n, z, al, zmin, inv, pbs, nb, cnt) bind(c)

integer(c_int), value :: n, nb, pbs
real(rp), intent(in) :: z(n), al(n)
real(c_double), value :: zmin, inv
integer(c_int64_t), intent(out) :: cnt(nb)
real(rp) zm, iv, u(nblk), h, top, t
integer w(nblk, 0:pbs+1), ix(nblk), ip, i, j, i0, m

zm = real(zmin, rp)
iv = real(inv, rp)
h = real(pbs, rp)
top = real(nb - pbs, rp)
cnt = 0
!$omp parallel do schedule(runtime) reduction(+:cnt) private(u, t, w, ix, m, ip, i, j)
do i0 = 0, n - 1, nblk
  m = min(nblk, n - i0)
  !$omp simd private(t)
  do ip = 1, m
    u(ip) = (z(i0+ip) - zm) * iv
    t = u(ip) - h / 2 + 0.5_rp
    ix(ip) = merge(1, 0, al(i0+ip) > 0 .and. t >= 1 .and. t < top)
    ix(ip) = ix(ip) * int(merge(t, 0._rp, ix(ip) > 0))
  enddo
  do j = 0, pbs + 1
    !$omp simd
    do ip = 1, m
      w(ip,j) = int(tri_overlap(u(ip), h, real(ix(ip) + j, rp)) * (max(al(i0+ip), 0._rp) * 16777216._rp) + 0.5_rp)
    enddo
  enddo
  do ip = 1, m
    i = ix(ip)
    if (i == 0) cycle
    do j = 0, pbs + 1
      cnt(i+j) = cnt(i+j) + w(ip,j)
    enddo
  enddo
enddo

end subroutine DEPT

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine MOM (n, v, al, ref, mode, mr2, dct, out)
!
! The reductions a host needs to place its meshes: count, min, max and the first and second moments
! of each coordinate about a reference point (the host's last centroid).
! out = [n_alive, min(6), max(6), sum(6), sum of squares(6)], sums taken about ref.
! mode selects what stands in for z: 0: z;  1: z / beta;  2: z - dct * beta  (the last two are what
! Bmad's 3D space charge uses for the longitudinal position).
! Partial sums are taken in working precision over blocks of 256 particles by pairwise halving (element t
! takes element t + s for s = 128, 64, ..., 1), and the blocks are then added in FP64 in order: the device
! does exactly the same with one thread per particle, so the two agree bit for bit.
!-

subroutine MOM (n, v, al, ref, mode, mr2, dct, out) bind(c)

integer(c_int), value :: n, mode
real(rp), intent(in) :: v(n, 6), al(n)
real(c_double), intent(in) :: ref(6)
real(c_double), value :: mr2, dct
real(c_double), intent(out) :: out(25)
integer, parameter :: nblk = 256
real(rp), allocatable :: part(:,:)
real(rp) lo(nblk), hi(nblk), s1(nblk), s2(nblk), cn(nblk), d, rf(6), q, m2, dc
integer i, j, ib, nb, t, s
logical alive

nb = (n + nblk - 1) / nblk
allocate (part(25, nb))
rf = real(ref, rp)
m2 = real(mr2, rp)
dc = real(dct, rp)
!$omp parallel do schedule(static) private(lo, hi, s1, s2, cn, d, q, i, j, t, s, alive)
do ib = 1, nb
  do j = 1, 6
    do t = 1, nblk
      i = (ib - 1) * nblk + t
      alive = .false.
      if (i <= n) alive = al(i) > 0
      if (alive) then
        q = v(i,j)
        if (j == 5) q = zpos(v(i,5), v(i,6), mode, m2, dc)
        d = q - rf(j)
        lo(t) = q
        hi(t) = q
        s1(t) = d
        s2(t) = d * d
        cn(t) = 1
      else
        lo(t) = huge(1._rp)
        hi(t) = -huge(1._rp)
        s1(t) = 0
        s2(t) = 0
        cn(t) = 0
      endif
    enddo
    s = nblk / 2
    do while (s > 0)
      do t = 1, s
        lo(t) = min(lo(t), lo(t+s))
        hi(t) = max(hi(t), hi(t+s))
        s1(t) = s1(t) + s1(t+s)
        s2(t) = s2(t) + s2(t+s)
        cn(t) = cn(t) + cn(t+s)
      enddo
      s = s / 2
    enddo
    part(1+j, ib) = lo(1)
    part(7+j, ib) = hi(1)
    part(13+j, ib) = s1(1)
    part(19+j, ib) = s2(1)
    if (j == 1) part(1, ib) = cn(1)
  enddo
enddo
out(1) = 0
out(2:7) = huge(1._c_double)
out(8:13) = -huge(1._c_double)
out(14:25) = 0
do ib = 1, nb
  out(1) = out(1) + part(1, ib)
  do j = 1, 6
    out(1+j) = min(out(1+j), real(part(1+j, ib), c_double))
    out(7+j) = max(out(7+j), real(part(7+j, ib), c_double))
    out(13+j) = out(13+j) + part(13+j, ib)
    out(19+j) = out(19+j) + part(19+j, ib)
  enddo
enddo

end subroutine MOM

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine DEP3 (n, v, al, mn, inv, nn, dct, mr2, mode, lo0, hi0, cnt, rg)
!
! Cloud-in-cell deposit on a 3D mesh of nn nodes a side in fixed point (ticks of 2^-24 of a particle).
! The longitudinal position is z - dct * beta. A particle outside the mesh is placed on its boundary. cnt is
! (nn(1), nn(2), nn(3)), first index fastest.
! rg: the smallest and largest x, y and longitudinal position, as MOM gives them in mode 2.
! mode 1: the deposit. 2: the range. 3: both; the deposit stops, and cnt is of no use, once a particle is found outside lo0..hi0.
!-

subroutine DEP3 (n, v, al, mn, inv, nn, dct, mr2, mode, lo0, hi0, cnt, rg) bind(c)

integer(c_int), value :: n, mode
real(rp), intent(in) :: v(n, 6), al(n)
real(c_double), intent(in) :: mn(3), inv(3), lo0(3), hi0(3)
integer(c_int), intent(in) :: nn(3)
real(c_double), value :: dct, mr2
integer(c_int64_t), intent(out) :: cnt(0:*)
real(c_double), intent(out) :: rg(6)
real(rp) m(3), iv(3), dc, m2, lo(3), hi(3), zq(nblk), f1(nblk), f2(nblk), f3(nblk), g1, g2, g3, q
integer ip, i0, i1, k, na, mb, it, nt, sx, sy, c, c0(nblk), w(8, nblk)
logical go, stopped

m = real(mn, rp)
iv = real(inv, rp)
dc = real(dct, rp)
m2 = real(mr2, rp)
sx = nn(1)
sy = nn(1) * nn(2)
stopped = .false.
nt = 1
#ifdef _OPENMP
nt = omp_get_max_threads()
#endif
lo = huge(1._rp)
hi = -huge(1._rp)
if (mode /= 2) then
  if (allocated(hst)) then
    if (size(hst, 1) /= sy * nn(3) .or. size(hst, 2) < nt) deallocate (hst)
  endif
  if (.not. allocated(hst)) allocate (hst(0:sy*nn(3)-1, 0:nt-1))
endif
!$omp parallel private(ip, i1, k, na, mb, it, c, c0, w, zq, f1, f2, f3, g1, g2, g3, q, go) reduction(min:lo) reduction(max:hi)
it = 0
#ifdef _OPENMP
it = omp_get_thread_num()
#endif
if (mode /= 2) hst(:,it) = 0
!$omp do schedule(runtime)
do i0 = 1, n, nblk
  i1 = min(i0 + nblk - 1, n)
  mb = i1 - i0 + 1
  go = mode /= 2
  if (mode > 1) then
    !$omp simd
    do ip = 1, mb
      zq(ip) = zpos(v(i0+ip-1,5), v(i0+ip-1,6), 2, m2, dc)
    enddo
    na = 0
    call range_blk (mb, v(i0:i1,1), al(i0:i1), na, lo(1), hi(1))
    call range_blk (mb, v(i0:i1,3), al(i0:i1), na, lo(2), hi(2))
    call range_blk (mb, zq, al(i0:i1), na, lo(3), hi(3))
    if (mode == 3) then
      if (na > 0 .and. (any(real(lo, c_double) < lo0) .or. any(real(hi, c_double) > hi0))) then
        !$omp atomic write
        stopped = .true.
      endif
      !$omp atomic read
      go = stopped
      go = .not. go
    endif
  endif
  if (.not. go) cycle
  call mesh_blk (mb, v(i0:i1,1), v(i0:i1,3), v(i0:i1,5), v(i0:i1,6), al(i0:i1), m, iv, nn, dc, m2, c0, f1, f2, f3)
  !$omp simd private(g1, g2, g3, q)
  do ip = 1, mb
    g1 = 1 - f1(ip)
    g2 = 1 - f2(ip)
    g3 = 1 - f3(ip)
    q = max(al(i0+ip-1), 0._rp) * 16777216._rp
    w(1,ip) = int(g1 * g2 * g3 * q + 0.5_rp)
    w(2,ip) = int(f1(ip) * g2 * g3 * q + 0.5_rp)
    w(3,ip) = int(g1 * f2(ip) * g3 * q + 0.5_rp)
    w(4,ip) = int(f1(ip) * f2(ip) * g3 * q + 0.5_rp)
    w(5,ip) = int(g1 * g2 * f3(ip) * q + 0.5_rp)
    w(6,ip) = int(f1(ip) * g2 * f3(ip) * q + 0.5_rp)
    w(7,ip) = int(g1 * f2(ip) * f3(ip) * q + 0.5_rp)
    w(8,ip) = int(f1(ip) * f2(ip) * f3(ip) * q + 0.5_rp)
  enddo
  do ip = 1, mb
    if (.not. al(i0+ip-1) > 0) cycle
    c = c0(ip)
    hst(c,it) = hst(c,it) + w(1,ip)
    hst(c+1,it) = hst(c+1,it) + w(2,ip)
    hst(c+sx,it) = hst(c+sx,it) + w(3,ip)
    hst(c+sx+1,it) = hst(c+sx+1,it) + w(4,ip)
    hst(c+sy,it) = hst(c+sy,it) + w(5,ip)
    hst(c+sy+1,it) = hst(c+sy+1,it) + w(6,ip)
    hst(c+sy+sx,it) = hst(c+sy+sx,it) + w(7,ip)
    hst(c+sy+sx+1,it) = hst(c+sy+sx+1,it) + w(8,ip)
  enddo
enddo
if (mode /= 2 .and. .not. stopped) then
  !$omp do schedule(static)
  do k = 0, nn(3) - 1
    cnt(k*sy:(k+1)*sy-1) = hst(k*sy:(k+1)*sy-1, 0)
    na = 1
#ifdef _OPENMP
    na = omp_get_num_threads()
#endif
    do c = 1, na - 1
      cnt(k*sy:(k+1)*sy-1) = cnt(k*sy:(k+1)*sy-1) + hst(k*sy:(k+1)*sy-1, c)
    enddo
  enddo
endif
!$omp end parallel
rg = [real(lo, c_double), real(hi, c_double)]

end subroutine DEP3

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function sig_rows (n)
!
! Beam moments for the bunch parameters, always summed in double precision about the point ref:
!   out(1) the sum of the weights al, (45) the number of live particles; the other sums are weighted;
!   (2:7) sums of d = v - ref; (8:28) sums of d_i d_j, j >= i, row by row;
!   (29:30) sums of w and w^2 with w = z beta_ref / beta - ref(7) (the arrival time); (31:37) minima and (38:44) maxima of
!   the six coordinates and of z beta_ref / beta. ref(8): the bunch's z is this times beta more than the kernels' (eng_z_off).
!   Pieces of 512 to 4096 particles are summed in 256 lanes and the lanes pairwise,
!   as on the device.
! Rows of 256 particles in a piece: 2 to 16, for some 200 pieces or more. The device uses the same number.
!-

pure integer function sig_rows (n)

integer, intent(in) :: n

sig_rows = 2 * min(8, max(1, n / 102400))

end function sig_rows

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine sig_piece (ib, nr, n, v, al, ref, mr2, part)
!
! The moment sums of piece ib of the particles (nr blocks), relative to ref, in double precision.
! One loop over the lanes for each sum: as one loop with all sums inside, it is not vectorized. A particle that
! is not alive adds 0.
!-

subroutine sig_piece (ib, nr, n, v, al, ref, mr2, part)

integer ib, nr, n
real(rp), intent(in) :: v(n, 6), al(n)
integer, parameter :: dp = c_double
real(dp), intent(in) :: ref(8), mr2
real(dp), intent(out) :: part(45)
real(dp) s(nl, 31), lo(nl, 7), hi(nl, 7), d(nl, 7), q(nl, 7), w(nl), wd(nl), on(nl), b2, p, z, big
integer r, t, i0, j, k, m, h

b2 = 1 / (1 + mr2)
big = huge(1._dp)
s = 0
lo = big
hi = -big
do r = 0, nr - 1
  i0 = ((ib - 1) * nr + r) * nl
  m = min(nl, n - i0)
  if (m <= 0) exit
  !$omp simd
  do t = 1, m
    on(t) = merge(1._dp, 0._dp, al(i0+t) > 0)
    w(t) = merge(real(al(i0+t), dp), 0._dp, al(i0+t) > 0)
  enddo
  do j = 1, 6
    !$omp simd
    do t = 1, m
      q(t,j) = merge(real(v(i0+t,j), dp), 0._dp, on(t) > 0)
    enddo
  enddo
  !$omp simd private(p, z)
  do t = 1, m
    p = 1 + q(t,6)
    z = q(t,5)
    q(t,7) = z * sqrt((p * p + mr2) * b2) / p
    if (ref(8) /= 0) q(t,5) = z + ref(8) * (p / sqrt(p * p + mr2))
  enddo
  do j = 1, 7
    !$omp simd
    do t = 1, m
      d(t,j) = q(t,j) - ref(j)
      lo(t,j) = min(lo(t,j), merge(q(t,j), big, on(t) > 0))
      hi(t,j) = max(hi(t,j), merge(q(t,j), -big, on(t) > 0))
    enddo
  enddo
  !$omp simd
  do t = 1, m
    s(t,1) = s(t,1) + w(t)
    s(t,31) = s(t,31) + on(t)
  enddo
  h = 7
  do j = 1, 6
    !$omp simd
    do t = 1, m
      wd(t) = w(t) * d(t,j)
      s(t,1+j) = s(t,1+j) + wd(t)
    enddo
    do k = j, 6
      h = h + 1
      !$omp simd
      do t = 1, m
        s(t,h) = s(t,h) + wd(t) * d(t,k)
      enddo
    enddo
  enddo
  !$omp simd
  do t = 1, m
    wd(t) = w(t) * d(t,7)
    s(t,29) = s(t,29) + wd(t)
    s(t,30) = s(t,30) + wd(t) * d(t,7)
  enddo
enddo
h = nl / 2
do while (h > 0)
  do j = 1, 31
    s(1:h,j) = s(1:h,j) + s(h+1:2*h,j)
  enddo
  h = h / 2
enddo
part(1:30) = s(1,1:30)
part(45) = s(1,31)
do j = 1, 7
  part(30+j) = minval(lo(:,j))
  part(37+j) = maxval(hi(:,j))
enddo

end subroutine sig_piece

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine sig_add (nb, part, out)
!
! Add up the moment sums of the pieces.
!-

subroutine sig_add (nb, part, out)

integer nb, ib
real(c_double), intent(in) :: part(45, nb)
real(c_double), intent(out) :: out(45)

out(1:30) = 0
out(45) = 0
out(31:37) = huge(1._c_double)
out(38:44) = -huge(1._c_double)
do ib = 1, nb
  out(1:30) = out(1:30) + part(1:30, ib)
  out(45) = out(45) + part(45, ib)
  out(31:37) = min(out(31:37), part(31:37, ib))
  out(38:44) = max(out(38:44), part(38:44, ib))
enddo

end subroutine sig_add
