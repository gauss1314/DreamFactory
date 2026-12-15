"""s3 礁缝里.  Close on the crevice at the foot of the big rock: the gull huddled in the dark gap between the two slabs,
its left wing drooping, snow on its back, shivering.  The lantern's warm light comes in from the right, out of frame,
and sways on the stone (the otter is holding it, standing just off to the right).  At `hiss` (2.0 s) it gapes and
hisses, the good wing half raised.  The camera is low, at the gull's eye."""
import math
import cv2
import numpy as np
from lp import FPS, W, H
from lp.cam import Camera3D
import shore
import snow
import world
from lp.paint import rgb, repaint

KEY = 's3'
FOCAL, CX = 1800., 1024.
GULL_X, GULL_Y, GULL_S = 900., 860., 420.     # the gull's feet on screen and its standing height (CONTRACT marks)
EYE_Z = .17
DEPTH = FOCAL * .28 / GULL_S                  # the gull stands 0.28 m: how far the lens is from the crevice
CY = GULL_Y - FOCAL * EYE_Z / DEPTH
EYE = (shore.CREVICE[0] - (GULL_X - CX) * DEPTH / FOCAL, shore.CREVICE[1] - DEPTH - .06, EYE_Z)


def _cam():
    E = np.array(EYE, float)
    return Camera3D(E, E + (0, 100, 0), focal=FOCAL, cx=CX, cy=CY)


def _marks():
    return dict(gull=(GULL_X, GULL_Y), ground=GULL_Y, gull_scale=GULL_S, scale=round(GULL_S / .7, 1), x0=GULL_X, x1=GULL_X,
                light=dict(dir=(1.0, -.25), color='#ffc46b', amt=.85),         # the lantern, low, out of frame right
                fill=dict(dir=(-.2, -1.0), color='#8a86c0', amt=.35),          # the dusk sky, cool, from above
                wind=world.WIND[KEY], crevice=(GULL_X, GULL_Y - .2 * GULL_S))


class Shot(shore.ShoreShot):
    n = 144
    key = KEY
    VER = 'v16'
    SEED = 30
    EYE, FOCAL, CX, CY = EYE, FOCAL, CX, CY
    CAST = ('gull',)
    SLAB = 0.
    DABS = 0.
    DRIFT = .3
    LAMP_AIR = .03
    TEX = .03
    CAP_SIZES = (12., 6.)
    ROCK_SIZES = (16, 8, 3.2)
    SUN_X = -300.
    LAMP_R = .85
    LAMP_ALBEDO = 1.2       # the lantern lies mostly on stone here, not on snow
    LAMP_AMT = .9
    NEAR_OP = .55
    finish = dict(hal_amt=.14, vig=.16)
    M = _marks()

    def extra_plate(self, cam, img):
        """the snow right by the lens is out of focus and in the gap's shadow: soften and cool the bottom of the frame"""
        y = np.arange(H, dtype=np.float32)[:, None, None]
        k = np.clip((y - 960) / 190, 0, 1)
        img = img * (1 - k) + cv2.GaussianBlur(img, (0, 0), 9) * k
        return img + (k * .35) * (rgb('#55588e') - img)

    def setup(self):
        super().setup()
        # what stands in front of the gull: the two jaws of rock and the snow banked at their feet (not the gap's
        # back wall).  gullact reads it as M['gull_clip'] and covers the bird with it, so the gull sits in the gap
        F = shore.cached(f'rs_s3_front_{self.VER}.npy', lambda: self._front()[..., None])[..., 0]
        def clip(ox, oy, w, h):
            ox, oy, w, h = int(ox), int(oy), int(w), int(h)
            out = np.ones((h, w), np.float32)
            x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + w, W), min(oy + h, H)
            if x1 > x0 and y1 > y0:
                out[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = 1 - F[y0:y1, x0:x1]
            return out
        self.M = dict(self.M, gull_clip=clip)

    def _front(self):
        _, A = self._crevice(want_front=True)
        return A

    def after_rocks(self, cam, R):
        return self._crevice(R=R)

    def after_bank(self, cam, img):
        # the shore's snow banks are heaped against the far 3-D rocks behind this painted crevice; drawn after the
        # rocks they came through it as square slabs (flat tops, cut sides) in the gap's mouth.  The crevice is the
        # nearest thing here, so it goes back over them; only the open floor in front keeps its banks
        X = self._crevice()
        return img * (1 - X[..., 3:4]) + X[..., :3]

    def _crevice(self, R=None, want_front=False):
        """close round the gull the crevice itself, painted for this close shot: the dark back of the gap, two jaws of
        rock leaning in over it from both sides (the gap narrows above its head), snow banked at their feet"""
        cr = lambda poly, sd, **k: shore.crag(H, W, poly, sd, **k)
        back = cr([(640, -60), (1110, -60), (1160, 852), (620, 852)], 301, tone=-2.3, cells=10, ledges=.4, sizes=(14, 7, 3))
        jl = cr([(-90, 885), (-90, -90), (880, -90), (858, 110), (812, 330), (768, 520), (726, 700), (700, 868), (660, 885)], 302, tone=1.6, cells=26)
        jr = cr([(990, -90), (1640, -90), (1760, 160), (1900, 330), (W + 90, 420), (W + 90, 880), (1180, 875), (1140, 760),
                 (1118, 560), (1076, 330), (1030, 120)], 303, tone=1.4, cells=24)
        if want_front:
            front = 1 - (1 - jl[..., 3]) * (1 - jr[..., 3])
        L = back
        for X in (jl, jr):
            L = X + L * (1 - X[..., 3:4])
        if R is not None:
            L = L + R * (1 - L[..., 3:4])
        # nothing of the rock shows below the jaws' feet: there the floor's snow lies
        y = np.arange(H, dtype=np.float32)[:, None, None]
        xg = np.arange(W, dtype=np.float32)[None, :, None]
        # in the gap's mouth the floor comes up to its feet: a soft U with a lumpy edge, not a step with square sides
        u_ = np.clip(np.minimum(xg - 640, 1200 - xg) / 130, 0, 1)
        cut = 905 - 52 * u_ * u_ * (3 - 2 * u_) + 5 * np.sin(xg * .031) + 3 * np.sin(xg * .083 + 1.3)
        L = L * np.clip((cut - y) / 14, 0, 1)
        # snow banked at the jaws' feet: a soft cushion with a lumpy top, lit on top, its foot melting into the floor
        r = np.random.default_rng(304)
        pal = [rgb(c) for c in snow.PAL]
        A = np.zeros((H, W), np.float32); C = np.zeros((H, W, 3), np.float32)
        yy = np.arange(H, dtype=np.float32)[:, None]
        for (xa, xb, ya, yb, hmax) in ((-60, 790, 905, 872, 60), (1070, W + 60, 868, 900, 70)):
            xs = np.arange(max(0, xa), min(W, xb))
            base = np.interp(xs, [xa, xb], [ya, yb])
            hump = np.zeros(xs.size)
            for k in range(9):
                c, wd = r.uniform(xa, xb), r.uniform(60, 220)
                hump += r.uniform(.3, 1.0) * np.exp(-((xs - c) / wd) ** 2)
            hump = hmax * (.25 + hump / max(hump.max(), 1e-6) * .75)
            ends = np.clip(np.minimum(xs - xa, xb - xs) / 150, 0, 1) ** .7    # the cushions taper into the mouth
            top = base - hump * ends
            t = (yy - top[None]) / np.maximum(base + 30 - top, 1)[None]           # 0 at the top, 1 at the foot
            a = np.clip((yy - top[None]) * 1.5, 0, 1) * np.clip((base[None] + 30 - yy) / 26, 0, 1) * np.clip(ends * 1.6, 0, 1)[None]
            col = (pal[3][None, None] * np.clip(1 - t * 2.5, 0, 1)[..., None] + pal[2][None, None] * np.clip(t * 2.5, 0, 1)[..., None])   # in the gap's shade
            sub = A[:, xs]; A[:, xs] = np.maximum(sub, a); C[:, xs] = np.where((a > sub)[..., None], col, C[:, xs])
        C = repaint(C, (12, 6, 3), seed=305, angle=np.full((H, W), 0.0, np.float32), mask=A, thr=(0, .006, .01), aspect=3.5, jit=(.004, .012, .015), op=.8, dry=.3, curve=.5)
        B = np.dstack([C * A[..., None], A])
        if want_front:
            cutA = np.clip((cut - y) / 14, 0, 1)[..., 0]
            return None, (1 - (1 - front * cutA) * (1 - A)).astype(np.float32)
        return B + L * (1 - B[..., 3:4])

    def lantern(self, f, acts):
        """the lantern in the otter's paw, out of frame right and low: it sways a little as the otter breathes and
        shifts its weight, so the warm light moves on the stone (a slow, smooth sway; nothing jumps)"""
        t = f / FPS
        x = W + 90 + 40 * math.sin(t * 1.3 + .4) + 18 * math.sin(t * 3.1)
        y = GULL_Y - .35 * GULL_S + 30 * math.sin(t * 1.3 + 1.9) + 10 * math.sin(t * 2.6 + .3)
        return (x, y), 1.0
