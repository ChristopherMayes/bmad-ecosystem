# Writes gg_em.bmad (the map of ../tracking_method_test/gg.bmad, with the field scale left as a lattice variable),
# gg_el.bmad (electric maps) and gg.bmad (quadrupole and curved-frame bend maps with tanh-shaped fringes).
# Needs numpy. Run it only to change the maps: the files it writes are in the repository.
import numpy as np, re, os
from numpy.polynomial import polynomial as P
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, '../tracking_method_test/gg.bmad')).read()
for m in re.finditer(r'kind = (\w+),\s*n = (\d+),\s*derivs = \{(.*?)\}', src, re.S):
    v = [abs(float(l.split(':')[1].split()[0])) for l in m.group(3).strip().split('\n') if ':' in l]
    print(m.group(1), m.group(2), 'peak %.3g' % max(v), 'planes', len(v), end='; ')
print()
assert 'field_scale   = 1e-6' in src
open(os.path.join(here, 'gg_em.bmad'), 'w').write(src.replace('field_scale   = 1e-6', 'field_scale   = FSCALE'))

def tanh_derivs(mmax):                      # d^k/du^k tanh(u) as polynomials in t = tanh(u)
    polys = [np.array([0., 1.])]
    for k in range(mmax):
        polys.append(P.polymul(P.polyder(polys[-1]), np.array([1., 0., -1.])))
    return polys
def profile(z, half, a, amp, mmax):         # amp/2 (tanh((z+half)/a) - tanh((z-half)/a)) and its z derivatives
    polys = tanh_derivs(mmax)
    return [amp / 2 * (P.polyval(np.tanh((z + half) / a), polys[k]) - P.polyval(np.tanh((z - half) / a), polys[k])) / a**k for k in range(mmax + 1)]
def curve(kind, n, zs, half, a, amp, mmax):
    rows = ['        %.4f: ' % z + ' '.join('%.15g' % x for x in profile(z, half, a, amp, mmax)) for z in zs]
    return '    curve = {\n      kind = %s,\n      n = %d,\n      derivs = {\n' % (kind, n) + ',\n'.join(rows) + ' }}'
def gg(g_ref, curves, field = 'magnetic'):
    return '''  gen_gradients = {
    field_type = %s,
    ele_anchor_pt = center,
    field_scale = 1,
    r0 = (0, 0, 0),
    dz = 0.01,
    g_ref = %g,
''' % (field, g_ref) + ',\n'.join(curves) + ' }'

brho = 1e9 / 299792458.0
zs = np.round(np.arange(-0.40, 0.4001, 0.01), 4)
quad = gg(0, [curve('b', 2, zs, 0.2, 0.03, 1.4 * brho, 4), curve('a', 2, zs, 0.2, 0.04, 0.05 * brho, 4), curve('b', 3, zs, 0.2, 0.03, 8 * brho, 3)])
g = 0.25
zb = np.round(np.arange(-0.55, 0.5501, 0.01), 4)
bend = gg(g, [curve('b', 1, zb, 0.5, 0.015, -1.1 * g * brho, 4), curve('b', 2, zb, 0.5, 0.015, 0.3 * brho, 3)])   # electrons; field integral = g l
open(os.path.join(here, 'gg.bmad'), 'w').write('''! Runge-Kutta through generalized gradient maps: an em_field, quadrupoles with the fringe fields in the map,
! a bend in the curved frame, and elements cut by markers. Written by make_gg.py.
! The em_field map is piecewise in s with few derivatives, so adaptive steps through it are not reproducible
! beyond about 1e-5 of the beam size even in Bmad itself; that case is in gg_rough.bmad.
no_digested
parameter[geometry] = open
parameter[particle] = electron
parameter[p0c] = 1e9
beginning[beta_a] = 10
beginning[beta_b] = 10
FSCALE = 2e-3

d: drift, l = 0.3
e1: em_field, l = 1.4, tracking_method = fixed_step_runge_kutta, ds_step = 0.01, call::gg_em.bmad
e2: em_field, l = 1.4, tracking_method = fixed_step_runge_kutta, ds_step = 0.02, x_offset = 1e-4, y_pitch = 5e-5, call::gg_em.bmad
qg: quadrupole, l = 0.8, field_calc = fieldmap, tracking_method = runge_kutta,
''' + quad + '''
qf: quadrupole, l = 0.8, field_calc = fieldmap, tracking_method = fixed_step_runge_kutta, ds_step = 0.01, x_offset = 2e-4, tilt = 0.05,
''' + quad + '''
bg: sbend, l = 1.1, g = %g, field_calc = fieldmap, tracking_method = runge_kutta,
''' % g + bend + '''
m1: marker, superimpose, ref = e1, offset = 0.1
m2: marker, superimpose, ref = qg, offset = -0.2
m3: marker, superimpose, ref = bg, offset = 0.05

gg_line: line = (d, e1, d, e2, d, qg, d, qf, d, bg, d)
use, gg_line
''')

esep = gg(0, [curve('b', 1, zs, 0.2, 0.03, 1e5, 4), curve('b', 2, zs, 0.2, 0.03, 4e6, 4), curve('a', 3, zs, 0.2, 0.04, 2e8, 3)], 'electric')
bsol = gg(0, [curve('bs', 0, zs, 0.2, 0.05, 0.05, 4)])
open(os.path.join(here, 'gg_el.bmad'), 'w').write('''! Runge-Kutta through electric generalized gradient maps: whole, with a magnetic map on top, cut by a marker, and
! in an element shorter than the map, whose edges are inside the field. Written by make_gg.py.
no_digested
parameter[geometry] = open
parameter[particle] = electron
parameter[p0c] = 2e7
beginning[beta_a] = 10
beginning[beta_b] = 10

d: drift, l = 0.2
w: em_field, field_calc = fieldmap, l = 0.8, tracking_method = fixed_step_runge_kutta, ds_step = 0.01,
''' + esep + '''
c: em_field, field_calc = fieldmap, l = 0.8, tracking_method = fixed_step_runge_kutta, ds_step = 0.01, x_offset = 1e-4, tilt = 1.5708,
''' + esep + ',\n' + bsol + '''
e: em_field, field_calc = fieldmap, l = 0.3, tracking_method = fixed_step_runge_kutta, ds_step = 0.01,
''' + esep + '''
a: em_field, field_calc = fieldmap, l = 0.8, tracking_method = runge_kutta,
''' + esep + '''
m1: marker, superimpose, ref = c, offset = 0.1

el_line: line = (d, w, d, c, d, e, d, a, d)
use, el_line
''')
