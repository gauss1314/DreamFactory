"""s10: placeholder until its lane writes it (see CONTRACT.md)."""
from shots._stub import StubShot


class Shot(StubShot):
    n = 192
    cast = ('otter', 'gull')
    M = {'ground': 1010, 'x0': 1560, 'x1': 1560, 'scale': 430, 'gull_scale': 230, 'rail_top': [(300, 660), (1900, 600)], 'light': {'dir': (0.6, -0.8), 'color': '#ffc46b', 'amt': 0.8}}
