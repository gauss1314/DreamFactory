"""s16: placeholder until its lane writes it (see CONTRACT.md)."""
from shots._stub import StubShot


class Shot(StubShot):
    n = 240
    cast = ('otter', 'gull')
    M = {'ground': 1060, 'x0': 1460, 'x1': 1460, 'scale': 420, 'gull_scale': 300, 'rail_top': [(300, 790), (1900, 760)], 'light': {'dir': (0.6, -0.8), 'color': '#ffc46b', 'amt': 0.8}}
