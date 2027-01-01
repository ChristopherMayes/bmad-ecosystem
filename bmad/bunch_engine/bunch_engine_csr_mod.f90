!+
! The 1D CSR kick table of Bmad's csr_bin_kicks (no image charges), with a faster search for the source points.
!
! Bmad finds the source point of each bin by root finding. Each trial point needs the length of the orbit between it and the kick
! point, less the distance. The part for the whole elements in between is in sums that csr_kick_ele_setup makes once per
! kicked element (dL_sum, L_cos_sum, L_sin_sum). Here the element that holds the source is found faster as well: the separation
! grows steadily as the source moves upstream (at the rate 1 - beta cos(angle to the line of sight)), so it is found by
! bisection and not by walking, and the root in it from the roots of the last bins. The orbit can have any shape in space.
! Everything else is Bmad's formulas.
!
!   call csr_fast_prep (csr)                 once per kicked element, after csr_kick_ele_setup
!   call csr_fast_kicks (csr, kick, ok, why) fills kick(1:n_bin), as csr%slice%kick_csr
!
! "Grows steadily" holds on an orbit that goes forward without a jump. It is not taken on trust: csr_fast_kicks looks at
! the separation at every element boundary between the kick and the source furthest upstream. And for the first table
! of each kicked element it compares the source point that is furthest upstream with the one Bmad's s_source_calc
! finds (for every table that would cost more than the search). ok = F, with the reason in why (csr_fall_name),
! if either fails or the case is not one for this module. The caller then uses csr_bin_kicks.
!-
module bunch_engine_csr_mod
use bmad
use csr_and_space_charge_mod
use super_recipes_mod
use fft_interface_mod, only: fft_n_thread
use, intrinsic :: iso_c_binding
!$ use omp_lib
implicit none
private
public :: csr_fast_prep, csr_fast_kicks

! Why csr_fast_kicks gave a kick table back to Bmad's csr_bin_kicks
integer, parameter, public :: csr_fall_stop$ = 1, csr_fall_angle$ = 2, csr_fall_root$ = 3, csr_fall_order$ = 4
integer, parameter, public :: csr_fall_differ$ = 5
character(48), parameter, public :: csr_fall_name(5) = [character(48) :: &
    'source at a floor_shift or a step backwards', 'turn of more than 90 degrees in range', &
    'root not found', 'separation does not rise steadily upstream', 'source point differs from s_source_calc']

type geom_struct                         ! one element as a source
  real(rp) :: len = 0                    ! chord
  real(rp) :: o(3) = 0, w(3,3) = 0       ! floor position of its start, without the orbit jumps up to the kick; axes of the chord frame
  real(rp) :: cx(3) = 0, cy(3) = 0       ! coefficients of the splines
  ! Bmad's sums over the elements from here to the kick, and the sine of the largest angle of a chord among them
  real(rp) :: a = 0, b = 0, c(2) = 0, sin_max = 0
  real(rp) :: dz0 = 0                    ! separation of a source at the start of the element, worked out for solve n_sep
  integer :: n_sep = 0
  logical :: far = .false.               ! dz0 is out of reach of this routine
end type
type src_struct                          ! source point
  integer :: ie = 0
  real(rp) :: s = 0, L = 0, dL = 0       ! place along the chord, distance to the kick point, length of the orbit less that
  real(rp) :: sl2 = 0, sl_lk = 0         ! the angles, as from csr_angle_calc
  ! The last source points tried in element ie_h: position and separation. The next bin starts from them.
  integer :: ie_h = -1, nh = 0
  real(rp) :: hs(3) = 0, hz(3) = 0
end type

type (geom_struct), allocatable, save :: g(:)
integer, save :: n_solve = 0
integer, save :: k = 0, i_stop = 0       ! kicked element; last element (upstream) that is not for this routine
integer, save :: i_first = 0             ! no source is upstream of this element
integer, parameter :: n_block = 64       ! bins that one thread takes at a time: see csr_fast_kicks
logical, save :: compared = .false.      ! a source point of this kicked element has been compared with Bmad's
real(rp), save :: path0 = 0              ! orbit length from the start of the lattice to the kicked element
! The kick point and the search in progress (for the callback of the root finder)
integer, save :: ie_now = 0
real(rp), save :: s1, x1, y1, dls1, rk(3), dir_k(3), t_k(3), slip, dz_now    ! t_k: dir_k in the chord frame
logical, save :: bad
integer, save :: fall = 0                ! why the search stopped (csr_fall_stop$, ...)
!$omp threadprivate (ie_now, dz_now, bad, fall)

real(rp), parameter :: gl_x(4) = [-0.8611363115940526_rp, -0.3399810435848563_rp, 0.3399810435848563_rp, 0.8611363115940526_rp]
real(rp), parameter :: gl_w(4) = [ 0.3478548451374538_rp,  0.6521451548625461_rp, 0.6521451548625461_rp, 0.3478548451374538_rp]

contains

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine csr_fast_prep (csr)
!
! The geometry of the elements upstream of the kicked element csr%ix_ele_kick. Call once per kicked element,
! after csr_kick_ele_setup.
!
! Input:
!   csr  -- csr_struct: As set up by Bmad's CSR tracking.
!-

subroutine csr_fast_prep (csr)

type (csr_struct), target :: csr
integer i

k = csr%ix_ele_kick
if (allocated(g)) then
  if (ubound(g, 1) < k) deallocate (g)
endif
if (.not. allocated(g)) allocate (g(0:ubound(csr%eleinfo, 1)))
compared = .false.
i_stop = -1
path0 = 0
do i = k, 1, -1
  associate (e => csr%eleinfo(i), q => g(i))
    if (e%ele%key == floor_shift$ .or. e%L_chord < 0) then
      i_stop = i
      exit
    endif
    q%len = e%L_chord
    q%o = e%floor0%r + e%dr_shift
    q%w = e%w_chord
    q%cx = e%spline_x%coef(1:3)
    q%cy = e%spline_y%coef(1:3)
    q%a = e%dL_sum
    q%b = e%L_cos_sum
    q%c = e%L_sin_sum
    q%sin_max = sin(e%dtheta_max)
    if (i < k) path0 = path0 + e%dL_s + e%L_chord
  end associate
enddo

end subroutine csr_fast_prep

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function dsp (a, b, q) result (d)
!
! Dspline_len without a reference direction
!-

pure function dsp (a, b, q) result (d)

real(rp), intent(in) :: a, b
type (geom_struct), intent(in) :: q
real(rp) d, h, m, s, xp2
integer i

m = (a + b) / 2
h = (b - a) / 2
d = 0
do i = 1, 4
  s = m + gl_x(i) * h
  xp2 = ((3 * q%cx(3) * s + 2 * q%cx(2)) * s + q%cx(1))**2 + ((3 * q%cy(3) * s + 2 * q%cy(2)) * s + q%cy(1))**2
  d = d + gl_w(i) * xp2 / (1 + sqrt(1 + xp2))
enddo
d = d * h

end function dsp

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function val3 (c, s) result (v), function der3 (c, s) result (v)
!
! A spline that starts from zero, and its slope
!-

pure function val3 (c, s) result (v)

real(rp), intent(in) :: c(3), s
real(rp) v

v = ((c(3) * s + c(2)) * s + c(1)) * s

end function val3

!-----------------------------------------------------------------------------------------------------------------

pure function der3 (c, s) result (v)

real(rp), intent(in) :: c(3), s
real(rp) v

v = (3 * c(3) * s + 2 * c(2)) * s + c(1)

end function der3

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function unit (v) result (u)
!-

pure function unit (v) result (u)

real(rp), intent(in) :: v(3)
real(rp) u(3)

u = v / sqrt(v(1)**2 + v(2)**2 + v(3)**2)

end function unit

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine angles (L_hat, ts, tk, src)
!
! csr_angle_calc
!-

pure subroutine angles (L_hat, ts, tk, src)

real(rp), intent(in) :: L_hat(3), ts(3), tk(3)
type (src_struct), intent(inout) :: src
real(rp) as(3), ak(3)

as = angle_vec(ts)
ak = angle_vec(tk)
src%sl2 = dot_product(as, as)
src%sl_lk = -dot_product(as, ak)

contains

!-----------------------------------------------------------------------------------------------------------------
! contains

pure function angle_vec (t) result (a)

real(rp), intent(in) :: t(3)
real(rp) a(3), u(3), d(3), d2, a_len

u = L_hat
if (dot_product(u, t) < 0) u = -u
d = t - u
d2 = dot_product(d, d)
a = d + u * d2 / 2
a_len = sqrt(dot_product(a, a))
if (a_len /= 0) a = a * (2 * asin(min(1.0_rp, sqrt(d2)/2)) / a_len)

end function angle_vec

end subroutine angles

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function ddz (s0, src) result (r)
!
! ddz_calc_csr: separation of a source at s0 in element ie minus the wanted one.
!-

function ddz (s0, src) result (r)

real(rp), intent(in) :: s0
type (src_struct), intent(inout), optional :: src
real(rp) r, x, y, L, dL, ds, lv(3), u(3), v(3)

associate (q => g(ie_now), qk => g(k))
  x = val3(q%cx, s0)
  y = val3(q%cy, s0)
  if (ie_now == k) then
    ds = s1 - s0
    ! The direction from the slopes of the secants, which are good for ds -> 0
    u(1) = q%cx(1) + q%cx(2) * (2*s0 + ds) + q%cx(3) * (3*s0**2 + 3*s0*ds + ds**2)
    u(2) = q%cy(1) + q%cy(2) * (2*s0 + ds) + q%cy(3) * (3*s0**2 + 3*s0*ds + ds**2)
    L = sqrt(1 + u(1)**2 + u(2)**2)
    u = [u(1), u(2), 1.0_rp] / L
    L = abs(ds) * L
    dL = dsp(s0, s1, q) + ds * (u(1)**2 + u(2)**2) / (1 + u(3)) - u(1) * (x1 - x) - u(2) * (y1 - y)
    if (ds < 0) dL = dL - 2 * L
    if (present(src)) call angles (u, unit([der3(q%cx, s0), der3(q%cy, s0), 1.0_rp]), t_k, src)
  else
    lv = rk - (q%o + q%w(:,1) * x + q%w(:,2) * y + q%w(:,3) * s0)
    L = sqrt(lv(1)**2 + lv(2)**2 + lv(3)**2)
    if (L == 0) then
      lv = dir_k
    else
      lv = lv / L
    endif
    ! From the source to the end of its element. The splines are zero at the ends.
    v = [dot_product(lv, q%w(:,1)), dot_product(lv, q%w(:,2)), dot_product(lv, q%w(:,3))]
    if (v(3) < 0) v = -v
    dL = dsp(s0, q%len, q) + (q%len - s0) * (v(1)**2 + v(2)**2) / (1 + v(3)) + v(1) * x + v(2) * y
    ! The elements in between, and up to the kick point. The sums hold while no chord is more than 90 degrees from the line.
    u = [dot_product(lv, qk%w(:,1)), dot_product(lv, qk%w(:,2)), dot_product(lv, qk%w(:,3))]
    if (u(3) < 0) u = -u
    if (u(3) <= q%sin_max) bad = .true.
    dL = dL + q%a + dls1 + (q%b + s1) * (u(1)**2 + u(2)**2) / (1 + u(3)) - u(1) * (q%c(1) + x1) - u(2) * (q%c(2) + y1)
    if (present(src)) call angles (lv, matmul(q%w, unit([der3(q%cx, s0), der3(q%cy, s0), 1.0_rp])), dir_k, src)
  endif
end associate
if (present(src)) then
  src%s = s0
  src%L = L
  src%dL = dL
endif
r = L * slip + dL - dz_now

end function ddz

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function ddz_cb (x, status) result (r)
!
! ddz in the form super_brent wants.
!-

function ddz_cb (x, status) result (r)

real(rp), intent(in) :: x
integer status
real(rp) r

status = 0
r = ddz(x)

end function ddz_cb

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine follow (dz, src, ok)
!
! The source point from those of the last bins, by inverse interpolation. Bmad's tolerance is 1e-8 m; here the next
! correction is below 1e-9 m. ok = F: no start in this element, or no convergence.
!-

subroutine follow (dz, src, ok)

real(rp) dz, s, s_next
type (src_struct) src
logical ok
integer it

ok = .false.
if (src%ie_h /= ie_now .or. src%nh == 0) return
s = guess()
if (src%nh == 1) s = min(s + 1e-3_rp * g(ie_now)%len, (s + g(ie_now)%len) / 2)
do it = 1, 8
  if (.not. (s >= 0 .and. s <= g(ie_now)%len)) return
  src%hs(2:3) = src%hs(1:2)
  src%hz(2:3) = src%hz(1:2)
  src%nh = min(3, src%nh + 1)
  src%hs(1) = s
  src%hz(1) = ddz(s, src) + dz
  if (bad) return
  s_next = guess()
  if (abs(s_next - s) < 1e-9_rp) then
    ok = .true.
    return
  endif
  s = s_next
enddo

contains

!-----------------------------------------------------------------------------------------------------------------
! contains

!+
! Function guess ()
!
! S at separation dz through the points kept (Neville)
!-

real(rp) function guess ()

real(rp) a, b

associate (x => src%hz, y => src%hs)
  guess = y(1)
  if (src%nh == 1) return
  if (x(1) == x(2)) return
  a = y(1) + (dz - x(1)) * (y(2) - y(1)) / (x(2) - x(1))
  guess = a
  if (src%nh == 2 .or. x(3) == x(2) .or. x(3) == x(1)) return
  b = y(2) + (dz - x(2)) * (y(3) - y(2)) / (x(3) - x(2))
  guess = a + (dz - x(1)) * (b - a) / (x(3) - x(1))
end associate

end function guess

end subroutine follow

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function upstream (i, dz) result (up)
!
! Is the source with separation dz in element i or upstream of it?
!-

logical function upstream (i, dz) result (up)

integer i
real(rp) dz

up = (i > k)
if (up) then
  up = .false.
  return
endif
if (i <= max(i_stop, 0)) then
  up = .true.
  return
endif
associate (q => g(i))
  if (q%n_sep /= n_solve) then
    ie_now = i
    dz_now = 0
    q%dz0 = ddz(0.0_rp)
    q%far = bad
    bad = .false.
    q%n_sep = n_solve
  endif
  up = q%far .or. q%dz0 >= dz
end associate

end function upstream

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine find_source (csr, dz, src, ahead, ok)
!
! Bmad's s_source_calc. The search starts from element src%ie. ahead: the source would be ahead of the kick point (no kick).
!-

subroutine find_source (csr, dz, src, ahead, ok)

type (csr_struct), target :: csr
real(rp) dz, d0, d1, s, path, a, b, c, ds, r0(3), dr(3)
type (src_struct) src
logical ahead, ok
integer status, lo, hi, m, step

ahead = .false.
ok = .false.
! The source is in the last element for which upstream is F one element further on: lo < hi, upstream(lo), not upstream(hi).
step = 1
if (upstream(src%ie + 1, dz)) then
  lo = src%ie + 1
  hi = lo + 1
  do while (upstream(hi, dz))
    lo = hi
    step = 2 * step
    hi = min(hi + step, k + 1)
  enddo
else
  hi = src%ie + 1
  lo = src%ie
  do while (.not. upstream(lo, dz))
    hi = lo
    step = 2 * step
    lo = max(lo - step, i_first)
  enddo
endif
do while (hi - lo > 1)
  m = (lo + hi) / 2
  if (upstream(m, dz)) then
    lo = m
  else
    hi = m
  endif
enddo
fall = csr_fall_stop$
if (lo > k .or. lo <= i_stop) return
src%ie = lo
ie_now = lo
dz_now = dz
if (ie_now == 0) then                    ! a straight line up to the start of the lattice
  associate (e => csr%eleinfo(0))
    r0 = e%floor1%r + e%dr_shift
    dr = rk - r0
    path = dls1 + s1 + path0
    a = 1 / csr%gamma2
    b = 2 * (path - dz - csr%beta**2 * dot_product(dr, e%dir1))
    c = (path - dz)**2 - csr%beta**2 * dot_product(dr, dr)
    ds = -(-b + sqrt(b**2 - 4 * a * c)) / (2 * a)
    src%s = e%ele%s + ds
    dr = rk - (r0 + ds * e%dir1)
    src%L = norm2(dr)
    src%dL = path - ds - src%L
    call angles (dr / src%L, e%dir1, dir_k, src)
  end associate
  ok = .true.
  return
endif
fall = csr_fall_angle$
if (g(lo)%far) return
d0 = g(lo)%dz0 - dz
if (lo == k) then
  d1 = ddz(g(k)%len)
  if (d1 > 0) then
    ahead = .true.
    ok = .true.
    return
  endif
else
  d1 = g(lo+1)%dz0 - dz                  ! the end of this element is the start of the next
endif
call follow (dz, src, ok)
if (ok .or. bad) return
s = super_zbrent (ddz_cb, 0.0_rp, g(lo)%len, 1e-12_rp, 1e-8_rp, status, [d0, d1])
if (bad) return
fall = csr_fall_root$
if (status /= 0) return
src%ie_h = lo
src%nh = 1
src%hs(1) = s
src%hz(1) = ddz(s, src) + dz
ok = .true.

end subroutine find_source

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Function i_point (csr, src, dz) result (r)
!
! I_csr_point
!-

function i_point (csr, src, dz) result (r)

type (csr_struct) csr
type (src_struct) src
real(rp) dz, r

r = -csr%kick_factor * 2 * (src%dL / dz + csr%gamma2 * src%sl_lk / (1 + csr%gamma2 * src%sl2)) / src%L

end function i_point

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine csr_fast_kicks (csr, kick, ok, why)
!
! The CSR kick of every bin, as Bmad's csr_bin_kicks leaves it in csr%slice%kick_csr.
!
! Input:
!   csr      -- csr_struct: As set up by Bmad's CSR tracking, after csr_fast_prep.
!
! Output:
!   kick(:)  -- real(rp): Kick per bin.
!   ok       -- logical: False if this routine cannot do the case. The caller then uses csr_bin_kicks.
!   why      -- integer: If not ok, the reason: an index of csr_fall_name.
!   csr      -- csr_struct:
!     %kick1(n_bin)   -- The source point (%ix_ele_source, %s_chord_source), if ok: csr_plate_calc wants it.
!-

subroutine csr_fast_kicks (csr, kick, ok, why)

type (csr_struct), target :: csr
type (csr_kick1_struct), target :: kick1
type (src_struct) src, s2, src_1, src_last
real(rp), parameter :: dz_tol = 1e-12_rp, source_tol = 1e-7_rp
real(rp) s_bmad
integer why, ib, nb, nt, i_fail
logical err, ahead_bmad, last_ahead, up, found
real(rp) kick(:), dz, coef, z1, zz, L, dL, x, y, u, u0, u1, du, g2_bend, Ls, sk, r1(3), r2(3), v(3), log_f
real(rp), allocatable :: w(:), q(:), val(:)
logical, allocatable :: is_ahead(:)
integer n, i, j, ik, m
logical ok, ahead

ok = .false.
bad = .false.
why = csr_fall_stop$
if (csr%y_source /= 0 .or. csr%ix_ele_kick /= k) return
n = size(kick)
n_solve = n_solve + 1
associate (q => g(k))
  s1 = csr%s_chord_kick
  x1 = val3(q%cx, s1)
  y1 = val3(q%cy, s1)
  dls1 = csr%dL_s_kick
  t_k = unit([der3(q%cx, s1), der3(q%cy, s1), 1.0_rp])
end associate
rk = csr%floor_k%r
dir_k = csr%dir_k
slip = 1 / (csr%gamma2 * (1 + csr%beta))

allocate (w(n), q(n), val(0:n), is_ahead(n))

! The last bin first: its source is the one furthest upstream. Then the separation at the start of every element from there down
! to the kicked one. The search takes it to rise steadily upstream. Where it does not there can be more than one source point for
! a bin, and Bmad's walk and this search need not come to the same one. The start of the lattice (element 0) has none.
! After this the threads below only read g.

i_first = 0
src_last%ie = k
call find_source (csr, n * csr%dz_slice, src_last, last_ahead, ok)
if (.not. ok) then
  why = merge(csr_fall_angle$, fall, bad)
  return
endif
ok = .false.
i_first = src_last%ie

! Bmad warns of an element that turns too much for its spline when the search comes to it.

do i = i_first, k
  if (.not. csr%eleinfo(i)%large_angle) cycle
  call csr_large_angle_warn (csr%eleinfo(i))
  csr%eleinfo(i)%large_angle = .false.
enddo

do i = max(i_first, 1), k
  up = upstream(i, 0.0_rp)                 ! works out g(i)%dz0
  if (g(i)%far) then
    why = csr_fall_angle$
    return
  endif
  if (i == max(i_first, 1)) cycle
  if (g(i)%dz0 > g(i-1)%dz0 + dz_tol) then
    why = csr_fall_order$
    return
  endif
enddo

! The source points, in blocks of bins. A bin starts from the bins before it in its block, and the first one from nothing, so the
! result does not depend on the number of threads.

val(0) = 0
nb = (n + n_block - 1) / n_block
i_fail = nb + 1
nt = 1
!$ nt = min(nb, omp_get_max_threads())
!$omp parallel do schedule(dynamic) num_threads(nt) if (nt > 1) private(i, src, ahead, found, dz)
do ib = 1, nb
  bad = .false.
  src = src_struct()
  src%ie = k
  do i = (ib - 1) * n_block + 1, min(n, ib * n_block)
    dz = i * csr%dz_slice
    call find_source (csr, dz, src, ahead, found)
    if (.not. found) then
      !$omp critical (csr_fast_fail)
      if (ib < i_fail) then
        i_fail = ib
        why = merge(csr_fall_angle$, fall, bad)
      endif
      !$omp end critical (csr_fast_fail)
      exit
    endif
    is_ahead(i) = ahead
    val(i) = 0
    if (.not. ahead) val(i) = i_point(csr, src, dz)
    if (i == 1) src_1 = src
    if (i == n) src_last = src
  enddo
  bad = .false.
enddo
!$omp end parallel do
if (i_fail <= nb) return

w(1) = 0
do i = 2, n
  w(i) = 0
  if (.not. is_ahead(i)) w(i) = (val(i) + val(i-1)) * csr%dz_slice / 2
enddo

! The first bin: the steady state part next to the kick point in closed form, the rest by quadrature.

ik = 0
if (.not. is_ahead(1)) then
  dz = csr%dz_slice
  ik = k
  sk = s1
  do
    if (sk /= 0) exit
    ik = ik - 1
    if (ik <= i_stop) then
      why = csr_fall_stop$
      return
    endif
    if (ik == 0) exit
    sk = g(ik)%len
  enddo
endif
if (ik /= 0) then                       ! 0: No source, or only the start of the lattice
  associate (q => g(ik))
    x = val3(q%cx, sk)
    y = val3(q%cy, sk)
    ! The square of the curvature
    r1 = [der3(q%cx, sk), der3(q%cy, sk), 1.0_rp]
    r2 = [6 * q%cx(3) * sk + 2 * q%cx(2), 6 * q%cy(3) * sk + 2 * q%cy(2), 0.0_rp]
    u = dot_product(r1, r1)
    r2 = (r2 - r1 * dot_product(r1, r2) / u) / u
    g2_bend = dot_product(r2, r2)
    ! The separation of a source at the start of the element
    L = sqrt(x**2 + y**2 + sk**2)
    v = [x, y, sk] / L
    dL = dsp(0.0_rp, sk, q) + sk * (v(1)**2 + v(2)**2) / (1 + v(3)) - v(1) * x - v(2) * y
  end associate
  log_f = csr%gamma2 * (1 + csr%beta)
  zz = L * slip + dL
  if (src_1%ie == ik .or. dz <= zz) then
    Ls = src_1%L + src_1%dL
    w(1) = -csr%kick_factor * (g2_bend * (Ls/2)**2 - log(log_f * dz / Ls) / csr%gamma2)
  else
    if (zz > 0) then
      Ls = L + dL
      w(1) = -csr%kick_factor * (g2_bend * (Ls/2)**2 - log(log_f * zz / Ls) / csr%gamma2)
    else
      zz = 0
    endif
    u0 = zz**(1.0_rp/3)
    u1 = dz**(1.0_rp/3)
    du = (u1 - u0) / 2
    s2%ie = k
    do m = 1, 2
      do j = 1, 4
        u = u0 + (m - 0.5_rp + gl_x(j) / 2) * du
        z1 = u**3
        call find_source (csr, z1, s2, ahead, ok)
        if (.not. ok) then
          why = merge(csr_fall_angle$, fall, bad)
          return
        endif
        if (ahead) then
          s2%ie = k
          cycle
        endif
        w(1) = w(1) + gl_w(j) * (du / 2) * 3 * u**2 * i_point(csr, s2, z1)
      enddo
    enddo
  endif
endif

! And the source point of the last bin, the one furthest upstream and with the most elements in its sums,
! against Bmad's. Bmad finds it to 1e-8 m. Once per kicked element: one search of Bmad's takes longer than
! this routine does for all bins.

ok = .false.
if (.not. is_ahead(n) .and. .not. compared) then
  kick1%dz_particles = n * csr%dz_slice
  kick1%ix_ele_source = src_last%ie
  err = .false.
  s_bmad = s_source_calc (kick1, csr, err, ahead_bmad)
  why = csr_fall_differ$
  if (err .or. ahead_bmad .or. kick1%ix_ele_source /= src_last%ie) return
  if (abs(kick1%L - src_last%L) > source_tol .or. abs(kick1%dL - src_last%dL) > source_tol) return
  compared = .true.
endif

csr%kick1(n)%ix_ele_source = src_last%ie
csr%kick1(n)%s_chord_source = merge(0.0_rp, src_last%s, is_ahead(n))

! kick(i) = coef sum_j w(j) dlambda/dz(i+1-j)
coef = csr%actual_track_step * classical_radius(csr%species) / (e_charge * abs(charge_of(csr%species)) * csr%gamma)
q = csr%slice(1:n)%edge_dcharge_density_dz
if (n <= 300) then
  kick = 0
  do j = 1, n
    kick(j:n) = kick(j:n) + (coef * w(j)) * q(1:n+1-j)
  enddo
else
  call fold (w, q, kick)
  kick = coef * kick
endif
ok = .true.
why = 0

end subroutine csr_fast_kicks

!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!-----------------------------------------------------------------------------------------------------------------
!+
! Subroutine fold (w, q, r)
!
! r(i) = sum_j w(j) q(i+1-j), by FFT. The plans are kept for the next call. They are made for one thread: with several a transform
! of this size takes much longer. Not for use by several threads at once.
!-

subroutine fold (w, q, r)

include 'fftw3.f03'

real(rp) w(:), q(:), r(:)
type (c_ptr), save :: p_real, p_freq, p_there, p_back
real(c_double), pointer, save :: a(:)
complex(c_double_complex), pointer, save :: b(:)
complex(c_double_complex), allocatable, save :: fw(:)
integer, save :: m = 0
integer n, m_want

!

n = size(w)
m_want = 1
do while (m_want < 2 * n)
  m_want = 2 * m_want
enddo

if (m_want /= m) then
  if (m /= 0) then
    call fftw_destroy_plan (p_there)
    call fftw_destroy_plan (p_back)
    call fftw_free (p_real)
    call fftw_free (p_freq)
    deallocate (fw)
  endif
  m = m_want
  p_real = fftw_alloc_real(int(m, c_size_t))
  p_freq = fftw_alloc_complex(int(m/2 + 1, c_size_t))
  call c_f_pointer (p_real, a, [m])
  call c_f_pointer (p_freq, b, [m/2 + 1])
  allocate (fw(m/2 + 1))
  !$ call fftw_plan_with_nthreads (1)
  p_there = fftw_plan_dft_r2c_1d (m, a, b, FFTW_ESTIMATE)
  p_back = fftw_plan_dft_c2r_1d (m, b, a, FFTW_ESTIMATE)
  !$ call fftw_plan_with_nthreads (fft_n_thread)
endif

a(1:n) = w
a(n+1:m) = 0
call fftw_execute_dft_r2c (p_there, a, b)
fw = b
a(1:n) = q
a(n+1:m) = 0
call fftw_execute_dft_r2c (p_there, a, b)
b = b * fw
call fftw_execute_dft_c2r (p_back, b, a)
r = a(1:n) / m

end subroutine fold

end module
