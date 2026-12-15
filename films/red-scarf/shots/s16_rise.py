"""s16 飞起来.  The climax.  The gallery from low down, looking out and up against the light: the sun hangs low on the
left over a sea gone to gold, the railing crosses the picture, the otter runs to the rail at the right with the empty
scarf in its fist and puts its paws on the low bar.  At 1.0 s the young gull comes up from below beyond the rail, wings
wide open, clears the top rail and climbs into the gold; the camera tilts up after it (a pan of the whole picture: the
sky plate runs PAD rows above the frame so the top edge is always painted).  At 4.0 s the long cry."""
import numpy as np
from lp import W, H, comp
import gallery as G
import world

KEY = 's16'
PAD = 460
SET = G.GallerySet(KEY, 'a', dict(yaw=8., eh=.30, er=1.2, focal=950., hz=930.), 'golden', sun_off=38., ver='v5', pad=PAD,
                   banks=((1450, 760, 1100, 330, 7), (380, 520, 620, 170, 8), (1750, -60, 760, 240, 9), (700, -300, 560, 150, 10), (120, 900, 500, 120, 11)),
                   sky_seed=21)
OTTER_AZ, OTTER_R = -8.5, 2.66
PAN = 420.0                       # px the picture tilts up after `rise`


def _marks():
    S = SET
    M = dict(S.marks0)
    ox, oy, os_ = S.otter_at(OTTER_AZ, OTTER_R)
    gx, gy, gs = S.gull_on_rail(5.0)
    sx, sy = S.sun
    sd = np.array([sx - ox, sy - (oy - os_ * .6)]); sd /= np.linalg.norm(sd)
    M.update(ground=oy, x0=ox, x1=ox, scale=os_, gull_scale=gs,
             light=dict(dir=(float(sd[0]), float(sd[1])), color='#f2c890', amt=.85),
             fill=dict(dir=(0., -1.), color='#d8c2a8', amt=.3), rim=dict(color='#fff0c8', amt=1.0),
             order=('gull', 'otter'), backlit=True)
    return M


def pan(f):
    """picture rows the whole frame has moved down by (the tilt up) at frame f"""
    t = f / 24.
    u = float(np.clip((t - world.ev(KEY, 'rise')) / 4.5, 0, 1))
    return PAN * (u * u * (3 - 2 * u))


class Shot(G.GalleryShot):
    n = 240
    finish = dict(hal_amt=.30, vig=.10)
    SET = SET
    M = _marks()
    CX, CY = 1100., 700.

    def move(self, f):
        dy = pan(f)
        return (1., 0., dy), (1., 0., dy)

    def marks(self, f):
        M = super().marks(f)
        M['pan'] = pan(f)
        return M

    def setup(self):
        super().setup()
        if not getattr(self.S, 'glared', False):
            # the sun low on the left eats into the iron near it (the near plate is frame-sized and moves with the
            # tilt, so the set's sun position is the one to use)
            self.S.rail, self.S.glared = G.glare_rail(self.S.rail, self.S.sun, '#f0b884', r=560., amt=.45, thin=.25), True

    def before_gull(self, img, f, M):
        self._pre = img.copy()          # this frame only: the sky behind the gull, to find the gull's pixels after
        return img

    def after_gull(self, img, f, M):
        """the low sun right behind the bird: its body goes down to a deep warm silhouette, only the feather edges keep
        the light (a thin burning gold line on the sun's side).  Found as what the gull's draw changed."""
        import cv2
        pre = self._pre; self._pre = None
        d = np.abs(img - pre).sum(-1)
        m = np.clip(d / .06, 0, 1).astype(np.float32)
        ys, xs = np.nonzero(m > .5)
        if len(ys) < 30: return img
        y0, y1, x0, x1 = max(0, ys.min() - 24), min(H, ys.max() + 25), max(0, xs.min() - 24), min(W, xs.max() + 25)
        mm = m[y0:y1, x0:x1]
        r = float(np.clip(np.sqrt((mm > .5).sum()) / 14., 1.5, 5.))          # edge band ~ size of the bird
        inner = cv2.GaussianBlur(cv2.erode(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * r) | 1,) * 2)), (0, 0), r * .7)
        sub = img[y0:y1, x0:x1]
        dark = np.float32([.50, .40, .40])                     # multiply toward a deep warm brown-violet
        k = (inner * .22)[..., None]                          # round 3: only a touch; at .70 it read as a hawk
        sub = sub * (1 - k) + sub * dark * k
        # the edge facing the sun catches it: the band (mask minus core), weighted to the sun's side
        band = np.clip(mm - inner, 0, 1)
        sx, sy = M['sun']
        gy, gx = np.gradient(cv2.GaussianBlur(mm, (0, 0), r))
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        tx, ty = sx - xx, sy - yy; tn = np.sqrt(tx * tx + ty * ty) + 1e-3
        facing = np.clip(-(gx * tx + gy * ty) / tn / (np.sqrt(gx * gx + gy * gy) + 1e-4), 0, 1)
        g = (band * (.25 + .75 * facing) * .85)[..., None]
        sub = comp.screen(sub, g * np.float32([1.0, .84, .56]))
        img[y0:y1, x0:x1] = sub
        return img

    def extra_near(self, img, f, M):
        # the low sun behind everything: a warm veil of glare over the left of the picture, strongest at the sun
        sx, sy = M['sun']
        yy, xx = np.mgrid[0:H:4, 0:W:4].astype(np.float32)
        d = np.sqrt((xx - sx) ** 2 + ((yy - sy) * 1.3) ** 2)
        g = np.exp(-(d / 520.) ** 1.5) * .16
        import cv2
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
        return comp.screen(img, g * np.float32([1.0, .80, .50]))
