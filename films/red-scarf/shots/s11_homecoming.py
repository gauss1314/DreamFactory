"""s11 归港.  The far view: a bright afternoon over open water.  The island and the lighthouse (lamp out, lens parked)
stand at the left; the sun is high on the left and lays a broad field of glitter across the sea toward us.  Far out on
the right the fishing boat of The Lighthouse Keeper comes home, right to left, toward the island, with the grown gulls
wheeling over its wake.  At 3.0 s, far off, the horn (one small white puff of steam from the wheelhouse).  The camera
holds."""
import numpy as np
from lp import W, H, comp
import seascape as SS
import gallery as G
import world
import flock

KEY = 's11'
FOCAL, HZ = 1150., 640.
EYE = np.array([-31.5, 35.7, 11.0])
TOWER_BEARING = float(np.degrees(np.arctan2(SS.ISLE_AT[1] - EYE[1], SS.ISLE_AT[0] - EYE[0])))
LOOK = TOWER_BEARING - 27.0                 # the tower well left of the centre of the picture
V = SS.IslandView(KEY, 'a', 'day', EYE, LOOK, FOCAL, HZ, sun_off=14., ver='v4',
                  banks=((1350, 520, 1300, 150, 111, dict(tiers=2, levels=3, n=6)), (260, 470, 700, 110, 112, dict(tiers=2, levels=2, n=5)),
                         (1700, 190, 820, 190, 113), (330, 150, 440, 110, 114), (1150, 330, 420, 80, 115, dict(tiers=1, levels=2, n=4))),
                  sky_seed=111, caps=.6, tower_pal=G.TPAL['day'], glints=16000, glitter=1.4)
N = 120


def _course():
    y = np.radians(LOOK)
    fwd = np.array([np.cos(y), np.sin(y)]); right = np.array([np.sin(y), -np.cos(y)])
    p0 = EYE[:2] + fwd * 107. + right * 4.
    p1 = EYE[:2] + fwd * 103. - right * 22.       # ~ 4 m/s, a slow boat coming home
    return p0, p1


P0, P1 = _course()
BOAT = SS.BoatRun(V.cam, P0, P1, N / 24., 'day', horns=[world.ev(KEY, 'horn')], seed=11, swell=.10)
C = (1100., 640.)
BOAT_UNIT = 330.                  # boat_px's third value is a relative size: 0.6 = a boat 200 px long (flock.py's estimate)


def drift(f):
    """the camera holds (a locked-off far view; the boat and the gulls carry the movement)"""
    return 0.0


class Shot:
    n = N
    finish = dict(hal_amt=.24, vig=.10)
    M = dict(ground=860., wind=world.WIND[KEY], light=dict(dir=(-.8, -.6), color='#fff4e0', amt=.75),
             fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.3), order=())

    def setup(self):
        import cv2
        cv2.setNumThreads(2)
        V.build()
        self.key = KEY

    def marks(self, f):
        dx = drift(f)
        M = dict(self.M)
        sh = lambda p: (float(p[0] + dx), float(p[1]))
        M['tower_top'] = sh(V.top)
        M['tower_foot'] = sh(V.foot)
        M['horizon'] = float(HZ)
        M['sun'] = sh(V.sun)
        M['boat_px'] = lambda ff, _dx=dx: (lambda p: (p[0] + _dx, p[1], p[2] / BOAT_UNIT))(BOAT.px(ff))
        return M

    def frame(self, f):
        import cv2
        img = V.frame(f, 1.0, C)
        img = BOAT.draw(img, f)
        dx = drift(f)
        if dx > 1e-3:
            Mx = np.float32([[1, 0, dx], [0, 1, 0]])
            img = cv2.warpAffine(img, Mx, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        M = self.marks(f)
        img = flock.draw(img, KEY, f, M)
        return img

    def actors(self, f):
        M = self.marks(f)
        x, y, s = M['boat_px'](f)
        return [dict(name='渔船', prop=True, x=float(x), y=float(y), s=1.0, points=dict(stern=[float(x), float(y)]))]
