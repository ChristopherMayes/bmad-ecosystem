# Writes rf_maps.bmad: a three-cell 1.3 GHz standing-wave cavity as an rz grid_field and as an xyz grid_field, and a
# round wall3d with irises. The field is a Fourier sum of exact solutions of Maxwell's equations.
# Needs numpy. Run it only to change the maps: the file it writes is in the repository.
import numpy as np, os
from numpy import pi
here = os.path.dirname(os.path.abspath(__file__))
c = 299792458.0
k0 = 2 * pi * 1.3e9 / c
box, n = 2.4, 60
z = np.linspace(-box / 2, box / 2, 4096, endpoint=False)
ez = np.cos(k0 * z) * 0.25 * (1 + np.tanh((z + 0.27) / 0.03)) * (1 - np.tanh((z - 0.27) / 0.03))
a = np.fft.rfft(np.fft.ifftshift(ez)).real[:n] / len(z) * 2
a[0] /= 2
k = 2 * pi * np.arange(n) / box

def bessel(x2):                                   # I0(sqrt x2), I1(sqrt x2)/sqrt x2 for either sign of x2
    t0 = np.ones_like(x2)
    t1 = np.full_like(x2, 0.5)
    s0, s1 = t0.copy(), t1.copy()
    for j in range(1, 25):
        t0 = t0 * x2 / 4 / j**2
        t1 = t1 * x2 / 4 / (j * (j + 1))
        s0 += t0
        s1 += t1
    return s0, s1

def field(r, zz):                                 # Er, Ez (in phase) and the imaginary part of Bphi
    i0, i1 = bessel((k**2 - k0**2) * r**2)
    return (a * k * i1 * r * np.sin(k * zz)).sum(), (a * i0 * np.cos(k * zz)).sum(), -(k0**2 / (k0 * c) * a * i1 * r * np.cos(k * zz)).sum()

g = lambda v: '%.9g' % (v if abs(v) > 1e-25 else 0)
head = '''%s: lcavity, l = 0.78, rf_frequency = 1.3e9, voltage = 6e6, n_cell = 3, field_calc = fieldmap, tracking_method = runge_kutta,
  mat6_calc_method = tracking,%s
  grid_field = {
  geometry = %s, field_type = mixed, harmonic = 1, ele_anchor_pt = center, master_parameter = voltage,
  dr = (%s), r0 = (%s),
'''
zs = np.arange(-0.39, 0.3901, 0.01)
rad = 0.024 - 0.007 * np.cos(2 * pi * zs / 0.115)**8
sec = ['  section = {s = %.3f, v(1) = {0, 0, %.6f}}' % (s, r) for s, r in zip(zs, rad)]
sec[20] = '  section = {s = %.3f, v(1) = {0, 0, 0.021, %.6f}}' % (zs[20], rad[20])
sec[40] = '  section = {s = %.3f, r0 = (1e-3, -5e-4), v(1) = {0, 0, %.6f}}' % (zs[40], rad[40])
wall = '\n  aperture_at = continuous, aperture_type = wall3d,\n  wall = {ele_anchor_pt = center,\n' + ',\n'.join(sec) + '},'

dr, dz, nr, nz = 0.004, 0.01, 9, 41
rz = []
for i in range(nr):
    for j in range(-nz, nz + 1):
        er, ezz, bp = field(i * dr, j * dz)
        rz.append('  pt(%d,%d) = ((%s, 0), 0, (%s, 0), 0, (0, %s), 0)' % (i, j, g(er), g(ezz), g(bp)))
rz = head % ('cav_rz', wall, 'rotationally_symmetric_rz', '%g, %g' % (dr, dz), '0, 0, 0') + ',\n'.join(rz) + '}'

dx, dz, nx, nz = 0.007, 0.02, 3, 20
xyz = []
for i in range(-nx, nx + 1):
    for j in range(-nx, nx + 1):
        for m in range(-nz, nz + 1):
            x, y = i * dx, j * dx
            r = np.hypot(x, y)
            er, ezz, bp = field(r, m * dz)
            u, v = (x / r, y / r) if r > 0 else (0, 0)
            xyz.append('  pt(%d,%d,%d) = ((%s, 0), (%s, 0), (%s, 0), (0, %s), (0, %s), 0)' % (i, j, m, g(er * u), g(er * v), g(ezz), g(-bp * v), g(bp * u)))
xyz = head % ('cav_xyz', '', 'xyz', '%g, %g, %g' % (dx, dx, dz), '1e-3, 0, 0.002') + ',\n'.join(xyz) + '}'
open(os.path.join(here, 'rf_maps.bmad'), 'w').write('! Written by make_grid.py.\n' + rz + '\n' + xyz + '\n')
