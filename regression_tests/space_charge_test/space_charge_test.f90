program cathode_sc_test

use bmad
use space_charge_mod
use beam_utils, only: init_beam_distribution
use beam_mod, only: track1_bunch
use open_spacecharge_mod, only: osc_freespace_solver2, osc_get_cgrn_freespace

implicit none

type (lat_struct) :: lat
type (ele_struct), pointer :: ele
type (beam_struct), target :: beam
type (bunch_struct), pointer :: bunch
type (coord_struct), pointer :: p
type (coord_struct) :: p0, delp
type (beam_init_struct) beam_init
type (coord_struct), allocatable :: centroid(:)

real(rp) sigma(2), nk(2), dnk(2,2)
logical err
integer i

integer, parameter :: nx = 10, ny = 10, nz = 14
real(rp) rho(nx,ny,nz), e_fft(nx,ny,nz,3), phi_fft(nx,ny,nz), e_sum(nx,ny,nz), delta(3), offset(3), diff(0:3)
complex(rp) cgrn(2*nx,2*ny,2*nz)
integer j, k, ir, jr, kr, ic, it
character(40) name

integer, parameter :: ng = 32
real(rp) rho_g(ng,ng,ng), e_g(ng,ng,ng,3), gamma, sig(3), r(3), e_exact(3), sum_ee(3), sum_e2(3), ratio(3,2)

!

open (1, file = 'output.now')

! Disable lazy mesh resizing so regression results match the original tight-fit behavior.
space_charge_com%mesh_growth_factor = 0
space_charge_com%mesh_shrink_factor = 0

! bbi_kick test

sigma = [10.0_rp, 10.0_rp]
call bbi_kick(0.01_rp, 0.02_rp, sigma, nk, dnk)
write (1, '(a, 2es20.10)') '"bbi_kick1-rnd-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick1-rnd-dnk"  ABS 1e-10', dnk

sigma = [10.0_rp, 10.1_rp]
call bbi_kick(0.01_rp, 0.02_rp, sigma, nk, dnk, .false.)
write (1, '(a, 2es20.10)') '"bbi_kick1-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick1-dnk"  ABS 1e-10', dnk


sigma = [10.0_rp, 10.1_rp]
call bbi_kick(20.0_rp, 40.0_rp, sigma, nk, dnk, .false.)
write (1, '(a, 2es20.10)') '"bbi_kick2-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick2-dnk"  ABS 1e-10', dnk

sigma = [10.0_rp, 10.0_rp]
call bbi_kick(20.0_rp, 40.0_rp, sigma, nk, dnk)
write (1, '(a, 2es20.10)') '"bbi_kick2-rnd-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick2-rnd-dnk"  ABS 1e-10', dnk


sigma = [10.0_rp, 10.1_rp]
call bbi_kick(200.0_rp, 400.0_rp, sigma, nk, dnk, .false.)
write (1, '(a, 2es20.10)') '"bbi_kick3-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick3-dnk"  ABS 1e-10', dnk

sigma = [10.0_rp, 10.0_rp]
call bbi_kick(200.0_rp, 400.0_rp, sigma, nk, dnk)
write (1, '(a, 2es20.10)') '"bbi_kick3-rnd-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick3-rnd-dnk"  ABS 1e-10', dnk


sigma = [20.0_rp, 10.0_rp]
call bbi_kick(0.01_rp, 0.04_rp, sigma, nk, dnk)
write (1, '(a, 2es20.10)') '"bbi_kick4-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick4-dnk"  ABS 1e-10', dnk

sigma = [20.0_rp, 10.1_rp]
call bbi_kick(0.01_rp, 0.04_rp, sigma, nk, dnk, .true.)
write (1, '(a, 2es20.10)') '"bbi_kick4-lin-nk"   ABS 1e-10', nk
write (1, '(a, 4es20.10)') '"bbi_kick4-lin-dnk"  ABS 1e-10', dnk

!sigma = [2.0_rp, 1.0_rp]
!call bbi_kick(1.0_rp, 5.0_rp, sigma, nk, dnk)
!write (1, '(a, 2es20.10)') '"bbi_kick-nk"   ABS 1e-10', nk
!write (1, '(a, 4es20.10)') '"bbi_kick-dnk"  ABS 1e-10', dnk

!sigma = [2.0_rp, 1.0_rp]
!call bbi_kick(1.0_rp, 0.5_rp, sigma, nk, dnk, .true.)
!write (1, '(a, 2es20.10)') '"bbi_kick-nk"   ABS 1e-10', nk
!write (1, '(a, 4es20.10)') '"bbi_kick-dnk"  ABS 1e-10', dnk

! Gun test

call bmad_parser('gun.bmad', lat)
call hdf5_read_beam('initial_particles.h5', beam, err, lat%ele(0))
bunch => beam%bunch(1)

do i = 1, lat%n_ele_track
  ele => lat%ele(i)
  call track1_bunch_space_charge(bunch, ele, err)
enddo
  
p => bunch%particle(1)
write (1, '(a, es20.10)') '"cathode_sc:vec(1)" ABS  2e-07', p%vec(1)
write (1, '(a, es20.10)') '"cathode_sc:vec(2)" ABS  2e-07', p%vec(2)
write (1, '(a, es20.10)') '"cathode_sc:vec(3)" ABS  2e-07', p%vec(3)
write (1, '(a, es20.10)') '"cathode_sc:vec(4)" ABS  4e-07', p%vec(4)
write (1, '(a, es20.10)') '"cathode_sc:vec(5)" ABS  5e-07', p%vec(5)
write (1, '(a, es20.10)') '"cathode_sc:vec(6)" ABS  5e-06', p%vec(6)
write (1, '(a, es20.10)') '"cathode_sc:s"      ABS  1e-10', p%s
write (1, '(a, es20.10)') '"cathode_sc:t"      ABS  1e-10', p%t

! Grid test

call bmad_parser('grid.bmad', lat)

call twiss_and_track(lat, centroid, orb_start = lat%particle_start)

space_charge_com%n_bin = 6
space_charge_com%ds_track_step = 0.1
space_charge_com%space_charge_mesh_size = [32, 32, 32]

beam_init%position_file = 'particles_grid.h5'
beam_init%n_particle = 100
call init_beam_distribution(lat%ele(0), lat%param, beam_init, beam)

p0 = bunch%particle(10)
p => bunch%particle(10)
call track1_bunch(bunch, lat%ele(1), err, centroid)
delp%vec = p%vec - p0%vec

write (1, '(a, es20.10)') '"grid:vec(1)" ABS  2e-12', delp%vec(1)
write (1, '(a, es20.10)') '"grid:vec(2)" ABS  2e-12', delp%vec(2)
write (1, '(a, es20.10)') '"grid:vec(3)" ABS  2e-12', delp%vec(3)
write (1, '(a, es20.10)') '"grid:vec(4)" ABS  2e-12', delp%vec(4)
write (1, '(a, es20.10)') '"grid:vec(5)" ABS  3e-12', delp%vec(5)
write (1, '(a, es20.10)') '"grid:vec(6)" ABS  3e-12', delp%vec(6)
write (1, '(a, es20.10)') '"grid:s"      ABS  1e-10', p%s
write (1, '(a, es20.10)') '"grid:t"      ABS  1e-17', p%t

! The FFT convolution of the free space solver against the direct sum over the mesh with the same Green function,
! for the potential and for the field components computed with their own Green functions.
! Normalize each error by the peak of the direct sum. The offset case models the image charge.

do k = 1, nz
  do j = 1, ny
    do i = 1, nx
      rho(i,j,k) = 1e-12_rp * (1 + sin(1.3_rp*i + 2.1_rp*j + 0.7_rp*k))
    enddo
  enddo
enddo

delta = [1.0e-4_rp, 1.2e-4_rp, 2.0e-5_rp]

do it = 1, 2
  offset = 0
  if (it == 2) offset(3) = 40 * nz * delta(3)
  call osc_freespace_solver2 (rho, 1.002_rp, delta, efield = e_fft, phi = phi_fft, offset = offset, direct_field_calc = .true.)

  do ic = 0, 3
    call osc_get_cgrn_freespace (cgrn, delta, 1.002_rp, ic, offset = offset)
    do k = 1, nz
      do j = 1, ny
        do i = 1, nx
          e_sum(i,j,k) = 0
          do kr = 1, nz
            do jr = 1, ny
              do ir = 1, nx
                e_sum(i,j,k) = e_sum(i,j,k) + rho(ir,jr,kr) * real(cgrn(i-ir+nx, j-jr+ny, k-kr+nz), rp)
              enddo
            enddo
          enddo
        enddo
      enddo
    enddo
    e_sum = e_sum / (fourpi * eps_0_vac)
    if (ic == 0) then
      diff(ic) = maxval(abs(phi_fft - e_sum)) / maxval(abs(e_sum))
    else
      diff(ic) = maxval(abs(e_fft(:,:,:,ic) - e_sum)) / maxval(abs(e_sum))
    endif
  enddo

  name = '"fft_vs_sum"'
  if (it == 2) name = '"fft_vs_sum:offset"'
  write (1, '(2a, 4es12.2)') trim(name), ' ABS  1e-11', diff
enddo

! The field of a Gaussian bunch on the mesh against the exact field: Ex and Ez of the solver over the exact ones
! (least squares over the mesh points, weighted with the charge), with the field from the potential, which is the
! default, and with the field computed directly. The first bunch has mesh cells that are long in its rest frame
! compared with its width, the second one is a pancake with cells that are wide compared with its length.
! The direct calculation is low for the field component along the long side of the cells.

do it = 1, 2
  if (it == 1) then
    gamma = 100;     sig = [0.28e-3_rp, 0.28e-3_rp, 0.8e-3_rp]
  else
    gamma = 1.2_rp;  sig = [1e-3_rp, 1e-3_rp, 2e-5_rp]
  endif

  delta = 2 * 4.6_rp * sig / (ng - 1)
  do k = 1, ng;  do j = 1, ng;  do i = 1, ng
    r = ([i, j, k] - 0.5_rp * (ng + 1)) * delta
    rho_g(i,j,k) = exp(-0.5_rp * sum((r/sig)**2))
  enddo;  enddo;  enddo
  rho_g = rho_g * 1e-10_rp / sum(rho_g)

  do ic = 1, 2
    call osc_freespace_solver2 (rho_g, gamma, delta, efield = e_g, direct_field_calc = (ic == 2))
    sum_ee = 0;  sum_e2 = 0
    do k = 1, ng;  do j = 1, ng;  do i = 1, ng
      if (rho_g(i,j,k) < 1e-4_rp * maxval(rho_g)) cycle
      r = ([i, j, k] - 0.5_rp * (ng + 1)) * delta
      call gaussian_field (r, sig, gamma, 1e-10_rp, e_exact)
      sum_ee = sum_ee + rho_g(i,j,k) * e_exact * e_g(i,j,k,:)
      sum_e2 = sum_e2 + rho_g(i,j,k) * e_exact**2
    enddo;  enddo;  enddo
    ratio(:,ic) = sum_ee / sum_e2
  enddo

  name = '"gaussian_long:ex_ez'
  if (it == 2) name = '"gaussian_pancake:ex_ez'
  write (1, '(2a, 2f12.6)') trim(name), '"         ABS  1e-6', ratio(1,1), ratio(3,1)
  write (1, '(2a, 2f12.6)') trim(name), ':direct"  ABS  1e-6', ratio(1,2), ratio(3,2)
enddo

!------------------------------------------------------------------------
contains

! Field in the lab frame at r of a Gaussian bunch with sizes sig and the given charge, moving with gamma along z.
! The potential in the rest frame, where the bunch is gamma times longer, is
!   phi = Q/(4 pi eps_0) (2/sqrt(pi)) Integral_0^inf dt exp(-sum_i x_i^2 t^2/(1 + 2 sig_i^2 t^2)) / prod_i sqrt(1 + 2 sig_i^2 t^2)
! Ez is the same in both frames and the transverse field is gamma times larger in the lab frame.

subroutine gaussian_field (r, sig, gamma, charge, field)

real(rp) r(3), sig(3), gamma, charge, field(3), x(3), s(3), a(3), t, u0, du, f
integer it
integer, parameter :: nt = 1200

x = r * [1.0_rp, 1.0_rp, gamma]
s = sig * [1.0_rp, 1.0_rp, gamma]
u0 = log(1e-3_rp / maxval(s));  du = (log(1e4_rp / minval(s)) - u0) / (nt - 1)

field = 0
do it = 1, nt
  t = exp(u0 + (it-1)*du)
  a = 1 + 2 * s**2 * t**2
  f = exp(-sum(x**2 * t**2 / a)) / sqrt(product(a)) * t * du
  field = field + 2 * x * t**2 / a * f
enddo

field = field * [gamma, gamma, 1.0_rp] * 2 / sqrt(pi) * charge / (fourpi * eps_0_vac)

end subroutine gaussian_field

end program
