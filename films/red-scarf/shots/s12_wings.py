"""s12 张开翅膀.  The same gallery as s10, the camera turned a little further left along the rail (the gull's way).
The young gull, the scarf loose round its neck, edges left along the top rail toward the open sky, turns square into
the wind and opens its wings, hesitates, opens them again; the otter, on the walkway at the right, takes a step, puts a
paw out to stop it and stops halfway.  At 4.5 s the gust (world.gust): the gull is lifted and flipped back over the
rail and out; the otter flinches.  The camera eases in slowly before the gust and takes the gust as a short buffet."""
import math
import numpy as np
from lp import W, H, comp
import gallery as G
import world

KEY = 's12'
SET = G.GallerySet(KEY, 'a', dict(yaw=12., eh=.52, er=1.2, focal=950., hz=560.), 'day', sun_off=60., ver='v1',
                   banks=((1250, 520, 1150, 300, 121), (260, 540, 700, 160, 122), (1900, 250, 520, 140, 123), (700, 180, 420, 100, 124)),
                   sky_seed=12)
OTTER_AZ, OTTER_R = -4.5, 2.45
GULL_AZ = 12.0


def _marks():
    S = SET
    M = dict(S.marks0)
    gx, gy, gs = S.gull_on_rail(GULL_AZ)
    ox, oy, os_ = S.otter_at(OTTER_AZ, OTTER_R)
    sx, sy = S.sun
    sd = np.array([sx - ox, sy - (oy - os_ * .6)]); sd /= np.linalg.norm(sd)
    M.update(ground=oy, x0=ox, x1=ox, scale=os_, gull_scale=gs, gull=(gx, gy), facing='left',
             light=dict(dir=(float(sd[0]), float(sd[1])), color='#fff2dc', amt=.75),
             fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.35), rim=dict(color='#fff2dc', amt=.6),
             order=('gull', 'otter'))
    return M


def _ruffle(S):
    """the cat's-paw: short dark ripples and a few torn white flecks over the sea, densest where the wind bites"""
    from lp.paint import Canvas, arcs, rgb, fbm
    r = np.random.default_rng(1212)
    hz = int(S.hz) + 2
    cv = Canvas(H, W, layer=True, color='#2e4c78')
    n = 2600
    y = hz + 22 + (H - hz - 22) * r.uniform(0, 1, n) ** 1.2
    x = r.uniform(-40, W + 40, n)
    iy, ix = np.clip(y.astype(int), 0, H - 1), np.clip(x.astype(int), 0, W - 1)
    patch = fbm(H, W, (420, 160), (1, .5), 77)
    keep = (S.seamask[iy, ix] > .5) & (r.random(n) < np.clip(.5 + patch[iy, ix] * 1.2, .05, 1))
    x, y = x[keep], y[keep]
    dd = (y - hz) / max(H - hz, 1)
    L = (10 + 70 * dd) * r.uniform(.5, 1.4, len(x))
    th = (.7 + 2.4 * dd) * r.uniform(.5, 1.2, len(x))
    col = np.where((r.random(len(x)) < .12)[:, None], rgb('#e8f0fa'), rgb('#2a4672') * r.uniform(.85, 1.1, len(x))[:, None])
    cv.strokes(arcs(x, y, r.normal(0, .03, len(x)), L, r.normal(0, .1, len(x)), K=4), th, np.clip(col, 0, 1).astype(np.float32),
               op=r.uniform(.25, .6, len(x)), dry=.35, seed=12, shape='leaf', bristle=.05)
    return np.dstack([cv.img, cv.a]).astype(np.float32)


def _ss(a, b, t):
    u = float(np.clip((t - a) / (b - a), 0, 1))
    return u * u * (3 - 2 * u)


class Shot(G.GalleryShot):
    n = 168
    SET = SET
    M = _marks()
    CX, CY = 1150., 600.

    def move(self, f):
        t = f / 24.
        gst = world.ev(KEY, 'gust')
        push = .03 * _ss(0, gst, t)
        # the gust hits the camera too: a short shove left and a shiver on ones, dying out
        g = world.gust(KEY, f)
        sx = sy = 0.
        if t >= gst:
            tg = t - gst
            sx = 14. * g + 4. * math.sin(tg * 47.) * g
            sy = 3. * math.sin(tg * 61. + 1.) * g
        zn = 1.012 + push
        zf = 1.012 + push * .4
        return (zn, sx, sy), (zf, sx * .6, sy * .6)

    def setup(self):
        super().setup()
        self.ruffle = _ruffle(self.S)

    def extra_far(self, img, f):
        """the gust running over the water ahead of itself: a dark cat's-paw ruffle sweeps in from the right just before
        it reaches the gallery, a breath of broken white behind its front, and fades as the gust dies"""
        t = (f // 2) * 2 / 24.
        gst = world.ev(KEY, 'gust')
        a = t - (gst - .7)
        if a < 0 or a > 3.5: return img
        front = W + 300 - 2000. * a                    # px: the leading edge, right to left
        x = np.arange(W, dtype=np.float32)[None]
        m = np.clip((x - front) / 260., 0, 1) * float(np.exp(-max(a - .9, 0) / 1.1))
        R = self.ruffle
        al = R[..., 3] * m
        return img * (1 - al[..., None]) + R[..., :3] * al[..., None]
