"""s17 跟着船走.  The widest picture of the film: the sea at sunset, the sun a hand above the water at the left, its path
of broken gold running toward us; the island and the lighthouse (lamp out, lens parked) on the right.  The fishing boat
of The Lighthouse Keeper comes in from the right and crosses the picture right to left in front of the island with the
grown gulls following its stern; the young gull circles the lighthouse once and joins them.  At 4.0 and 4.6 s the boat
sounds its horn twice (two small puffs of white steam from the wheelhouse).  The camera eases back a little."""
import numpy as np
from lp import W, H, comp
import seascape as SS
import gallery as G
import world
import flock

KEY = 's17'
FOCAL, HZ = 1000., 700.
EYE = np.array([-6.0, 20.0, 4.0])
TOWER_BEARING = float(np.degrees(np.arctan2(SS.ISLE_AT[1] - EYE[1], SS.ISLE_AT[0] - EYE[0])))
LOOK = TOWER_BEARING + 30.0                 # the tower ~ 30 deg right of the centre of the picture
V = SS.IslandView(KEY, 'a', 'sunset', EYE, LOOK, FOCAL, HZ, sun_off=40., ver='v4',
                  banks=((1250, 560, 1500, 120, 71, dict(tiers=2, levels=2, n=6)), (330, 520, 900, 90, 72, dict(tiers=2, levels=2, n=5)),
                         (1750, 250, 700, 150, 73), (700, 160, 520, 110, 74)),
                  sky_seed=17, caps=.6, tower_pal=G.TPAL['sunset'])
N = 264


def _course():
    y = np.radians(LOOK)
    fwd = np.array([np.cos(y), np.sin(y)]); right = np.array([np.sin(y), -np.cos(y)])
    p0 = EYE[:2] + fwd * 46. + right * 34.
    p1 = EYE[:2] + fwd * 44. - right * 22.
    return p0, p1


P0, P1 = _course()
BOAT = SS.BoatRun(V.cam, P0, P1, N / 24., 'sunset', horns=world.EVENTS[KEY]['horn'], seed=17, swell=.10)
C = (1500., 640.)
BOAT_UNIT = 330.                  # boat_px's third value is a relative size: 0.6 = a boat 200 px long (flock.py's estimate)


def zoom(f):
    u = f / (N - 1.)
    u = u * u * (3 - 2 * u)
    return 1.035 - .035 * u


class Shot:
    n = N
    finish = dict(hal_amt=.30, vig=.12)
    M = dict(ground=860., gull_scale=50., wind=world.WIND[KEY],
             light=dict(dir=(-1.0, -.05), color='#ffd8a0', amt=.8), rim=dict(color='#ffd8a0', amt=1.0), backlit=True, order=('gull',))

    def setup(self):
        import cv2
        cv2.setNumThreads(2)
        V.build()
        self.key = KEY

    def marks(self, f):
        z = zoom(f)
        M = dict(self.M)
        M['tower_top'] = V.xf(V.top, z, C)
        M['tower_foot'] = V.xf(V.foot, z, C)
        M['tower_clip'] = V.tower_clip(z, C)
        M['horizon'] = V.xf((0, HZ), z, C)[1]
        M['sun'] = V.xf(V.sun, z, C)
        M['boat_px'] = lambda ff, _z=z: (lambda p: (V.xf(p[:2], _z, C)[0], V.xf(p[:2], _z, C)[1], p[2] * _z / BOAT_UNIT))(BOAT.px(ff))
        return M

    def frame(self, f):
        z = zoom(f)
        img = V.frame(f, z, C, zf=1 + (z - 1) * .5)
        img = self._boat(img, f, z)
        M = self.marks(f)
        img = flock.draw(img, KEY, f, M)
        import gullact
        img = gullact.draw(img, KEY, f, M)
        return img

    def _boat(self, img, f, z):
        """the boat is drawn at the plate's scale into a window, then carried through the push"""
        if abs(z - 1) < 1e-4:
            return BOAT.draw(img, f)
        layer = np.zeros((H, W, 4), np.float32)
        tmp = img.copy()
        tmp = BOAT.draw(tmp, f)
        d = np.abs(tmp - img).sum(-1) > 1e-4
        layer[..., :3] = tmp; layer[..., 3] = d
        import cv2
        layer[..., 3] = cv2.GaussianBlur(layer[..., 3], (0, 0), .6)
        L = V.warp(layer, z, C)
        a = np.clip(L[..., 3:4], 0, 1)
        return img * (1 - a) + L[..., :3] * a

    def actors(self, f):
        import gullact, boat
        M = self.marks(f)
        out = [dict(a) for a in gullact.actors(KEY, f, M)]
        x, y, s = M['boat_px'](f)
        out.append(dict(name='渔船', prop=True, x=float(x), y=float(y), s=1.0, points=dict(stern=[float(x), float(y)])))
        return out
