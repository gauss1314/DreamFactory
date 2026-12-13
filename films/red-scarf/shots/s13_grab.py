"""s13: placeholder until its lane writes it (see CONTRACT.md)."""
from shots._stub import StubShot


class Shot(StubShot):
    n = 120
    cast = ('gull', 'otter')
    M = {'ground': 1010, 'x0': 980, 'x1': 1520, 'scale': 450, 'gull_scale': 240, 'grab': (840, 690), 'rail_top': [(300, 680), (1900, 620)], 'light': {'dir': (0.6, -0.8), 'color': '#ffc46b', 'amt': 0.8}}
