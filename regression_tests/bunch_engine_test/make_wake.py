# Writes the short-range wake tables in linac_wake.bmad and s2e.bmad: every "w = { ... }" block of the two files.
# The wake has the form that is used for the longitudinal short-range wake of a 1.3 GHz cavity,
#   W(z) = 3.44e14 exp(-sqrt(-z / 1.74 mm)) V/C/m for z <= 0,
# on a table of equal steps from -z_max to 0. The numbers are for the test and not for a real machine.
# Run it only to change the tables: the files it writes are in the repository.
import math, os, re
here = os.path.dirname(os.path.abspath(__file__))

def table(z_max, n):
    rows = ['      %.6e %.6e,' % (-z_max + i * z_max / n + 0.0, 3.44e14 * math.exp(-math.sqrt((z_max - i * z_max / n) / 1.74e-3)))
            for i in range(n + 1)]
    return '    w = {\n' + '\n'.join(rows) + '\n    }'

for name, z_max, n in [('linac_wake.bmad', 5e-3, 250), ('s2e.bmad', 12e-3, 300)]:
    path = os.path.join(here, name)
    text = open(path).read()
    new, count = re.subn(r'    w = \{\n.*?\n    \}', lambda m: table(z_max, n), text, flags = re.S)
    open(path, 'w').write(new)
    print(name, count, 'tables')
