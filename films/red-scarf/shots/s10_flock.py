"""s10 鸥群.  A windy afternoon on the gallery.  We stand on the walkway with our backs to the lantern, at an otter's eye
height, and look out through the railing at the sea and the sky: the young gull, the scarf loose round its neck, stands
on the top rail in the middle of the picture; the otter stands on the walkway at the right, close to us, looking up at
it.  At 1.0 s a flock of grown gulls crosses overhead from right to left, calling; at 3.0 s the young gull calls back.
The camera eases in very slowly (the near layer a little faster than the sea and sky)."""
import numpy as np
from lp import W, H, comp
import gallery as G
import world
import flock

KEY = 's10'
SET = G.GallerySet(KEY, 'a', dict(yaw=5., eh=.52, er=1.2, focal=900., hz=576.), 'day', sun_off=60., ver='v5',
                   banks=((1500, 540, 1000, 280, 3), (300, 560, 640, 170, 4), (1950, 260, 460, 130, 5), (820, 200, 380, 90, 6)))
GULL_AZ = 0.0
OTTER_AZ, OTTER_R = -13.0, 2.4


def _marks():
    S = SET
    M = dict(S.marks0)
    gx, gy, gs = S.gull_on_rail(GULL_AZ)
    ox, oy, os_ = S.otter_at(OTTER_AZ, OTTER_R)
    sx, sy = S.sun
    sd = np.array([sx - ox, sy - (oy - os_ * .6)]); sd /= np.linalg.norm(sd)
    M.update(ground=oy, x0=ox, x1=ox, scale=os_, gull_scale=gs, gull=(gx, gy), facing='left',
             light=dict(dir=(float(sd[0]), float(sd[1])), color='#fff4e0', amt=.75),
             fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.35), rim=dict(color='#fff4e0', amt=.6),
             order=('gull', 'otter'))
    return M


class Shot(G.GalleryShot):
    n = 192
    SET = SET
    M = _marks()
    CX, CY = 1300., 640.

    def move(self, f):
        e = float(np.clip(f / (self.n - 1), 0, 1))
        e = e * e * (3 - 2 * e)
        return (1 + .035 * e, -10 * e, 0.), (1 + .012 * e, -4 * e, 0.)

    def sky_life(self, img, f, M):
        return flock.draw(img, KEY, f, M)
