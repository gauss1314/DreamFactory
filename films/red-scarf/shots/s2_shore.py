"""s2 海岸.  The shore below the tower at dusk, snow falling: a low side view along the beach, the snowy rocks and the
pebble strand, the surf turning white far out.  The otter (red scarf, snow on its back) carries the lantern in its
right paw from right to left; its feet leave a line of prints that stay.  At `cry` (4.5 s) a faint cry: it stops and
turns its head down to the left -- toward the big rock at the left of the frame, whose crevice hides the gull.
The lighthouse is behind us: its two beams sweep far out over the sea."""
import numpy as np
from lp import FPS
from lp.cam import Camera3D
import shore
import world

KEY = 's2'
DEPTH = 2.4                                   # the otter walks this far in front of the lens (shore metres)
FOCAL, CX = 1800., 1024.
GROUND_Y = 930.
EYE_Z = .55
CY = GROUND_Y - FOCAL * EYE_Z / DEPTH         # the horizon: the walk line falls on GROUND_Y
WALK_Y = shore.LAMP_ROCK[1] - .35             # just in front of the flat stone where the lantern will stand in s4
CREV_X = 500.                                 # the crevice sits here on screen, low left
EYE = (shore.CREVICE[0] - (CREV_X - CX) * (shore.CREVICE[1] - (WALK_Y - DEPTH)) / FOCAL, WALK_Y - DEPTH, EYE_Z)


def _cam():
    E = np.array(EYE, float)
    return Camera3D(E, E + (0, 100, 0), focal=FOCAL, cx=CX, cy=CY)


def _marks():
    cam = _cam()
    px_m = FOCAL / DEPTH
    nest = cam.project(shore.CREVICE)[0]
    return dict(ground=GROUND_Y, x0=980., x1=1560., scale=round(.40 * px_m, 1),
                light=dict(dir=(.8, -.3), color='#ffc46b', amt=.8),           # the lantern in its right paw, in front, low
                fill=dict(dir=(-.6, -.8), color='#8a86c0', amt=.35),          # the dusk sky, cool, from the upper left
                wind=world.WIND[KEY], horizon=round(CY, 1),
                crevice=(round(float(nest[0]), 1), round(float(nest[1]), 1)))   # where it looks at the cry


class Shot(shore.ShoreShot):
    n = 192
    key = KEY
    VER = 'v10'
    SEED = 20
    EYE, FOCAL, CX, CY = EYE, FOCAL, CX, CY
    CAST = ('otter',)
    SLAB = 0.
    DABS = .05
    TEX = .025
    CAP_SIZES = (7., 3.5)
    ROCK_SIZES = (10, 5, 2.4)
    SUN_X = -250.
    LAMP_R = 1.2
    LAMP_ABOVE = 1.7
    LAMP_BELOW = 2.2
    M = _marks()

    def after_rocks(self, cam, R):
        return shore.crevice_dark(cam, R)

    def footfalls(self):
        """the prints: every foot the otter reports planted, from the frame it first came down"""
        import otteract
        seen, out = [], []
        for f in range(self.n):
            for a in otteract.actors(self.key, f, self.M):
                if a.get('name') != '水獭': continue
                for side in ('footL', 'footR'):
                    p = a.get('points', {}).get(side)
                    if p is None: continue
                    if any(abs(p[0] - q[0]) < 10 and q[3] == side for q in seen): continue
                    # the two feet are a hand's width apart across the line of the walk: the near (left) foot
                    # prints a little lower on screen, the far one a little higher
                    dy = (.022 if side == 'footL' else -.018) * float(self.M['scale'])
                    q = (float(p[0]), float(p[1]) + dy, f, side, -1)
                    seen.append(q); out.append(q)
        return out
