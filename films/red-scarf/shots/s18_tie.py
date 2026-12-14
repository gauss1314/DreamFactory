"""s18 系回围巾.  Sunset on the gallery, against the light.  The sun sits on the sea at the left, its broken gold path
running in toward the rail; the otter stands at the railing a little right of centre, a dark shape with a warm rim.
It holds the red scarf up over its head in one paw; at 1.0 s it starts to wave it, the whole length flying out in the
wind; far out on the gold water the fishing boat and its gulls are only specks now, going away.  At 5.0 s it brings the
scarf down and ties it slowly round its neck.  The camera eases in, very slowly.

The set is the shared gallery (gallery.GallerySet) at sunset; the boat is seascape.BoatRun at a kilometre (it draws
itself as a red-and-white dab at that size); the gulls with it are a handful of painted ticks, too far to be birds."""
import math
import numpy as np, cv2
from lp import W, H, comp
from lp.paint import Canvas, arcs, rgb, mix
import gallery as G
import seascape as SS
import world

KEY = 's18'
SET = G.GallerySet(KEY, 'a', dict(yaw=-20., eh=.35, er=1.2, focal=1590., hz=600.), 'sunset', sun_off=22., ver='v5',
                   banks=((1300, 520, 1400, 150, 181), (380, 560, 900, 90, 182), (1650, 250, 780, 170, 183), (700, 170, 560, 110, 184),
                          (150, 300, 420, 80, 185)),
                   sky_seed=18, caps=.6, post_shadows=False, snow=False)
OTTER_AZ, OTTER_R = -18.0, 2.50


def _boat_course():
    y = math.radians(SET.yaw + 17.)                       # out on the sun's path, a little right of the sun
    fwd = np.array([math.cos(y), math.sin(y)]); right = np.array([math.sin(y), -math.cos(y)])
    e = SET.cam.eye[:2]
    return e + fwd * 1150. + right * 25., e + fwd * 1240. - right * 30.


P0, P1 = _boat_course()
BOAT = SS.BoatRun(SET.cam, P0, P1, 8.0, 'sunset', seed=18, swell=.05)


def _marks():
    S = SET
    M = dict(S.marks0)
    ox, oy, os_ = S.otter_at(OTTER_AZ, OTTER_R)
    sx, sy = S.sun
    sd = np.array([sx - ox, sy - (oy - os_ * .6)]); sd /= np.linalg.norm(sd)
    M.update(ground=oy, x0=ox, x1=ox, scale=os_,
             light=dict(dir=(float(sd[0]), float(sd[1])), color=world.SUN[KEY]['col'], amt=.85),
             fill=dict(dir=(0., -1.), color='#a86e98', amt=.35), rim=dict(color='#ffd8a0', amt=1.0),
             order=('otter',), backlit=True)
    return M


class Shot(G.GalleryShot):
    n = 192
    SET = SET
    M = _marks()
    CAST = ('otter',)
    CX, CY = 1400., 700.

    def move(self, f):
        e = float(np.clip(f / (self.n - 1), 0, 1))
        e = e * e * (3 - 2 * e)
        return (1 + .03 * e, -6 * e, -4 * e), (1 + .01 * e, -2 * e, -1 * e)

    def setup(self):
        super().setup()
        # the sun's road: a wider sheen than the set's own sea life gives a sun on the water, broken gold flicks
        # running in from under the sun toward the rail
        P = dict(SS.PAL['sunset'], sheen_sh=.16, sheen_sv=.60)
        self.road = SS.SeaFX(SET.cam, P, SET.sd, world.WIND[KEY], seed=1881, caps=0, glints=26000)
        # we stand in the lantern's shadow: the near floor, lower left, goes into one soft violet wash (the flag that
        # the set shades alone there would read as a hole otherwise); the walkway by the rail stays in the sun
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        q = np.clip((yy - 880) / 120., 0, 1) * np.clip((900 - xx) / 300., 0, 1)
        q = cv2.GaussianBlur((q * q * (3 - 2 * q)).astype(np.float32), (0, 0), 40)
        fl = self.S.floor.copy()
        a = fl[..., 3:4]
        col = fl[..., :3] / np.maximum(a, 1e-4)
        c8 = (np.clip(col, 0, 1) * 255).astype(np.uint8)
        lum = col @ np.array([.3, .59, .11], np.float32)
        hole = ((lum < .42) & (yy > 940) & (xx < 700) & (a[..., 0] > .5)).astype(np.uint8)
        hole = cv2.dilate(hole, np.ones((9, 9), np.uint8))
        col = cv2.inpaint(c8, hole, 25, cv2.INPAINT_TELEA).astype(np.float32) / 255.
        fl[..., :3] = col * a
        sh = (q[..., None] * a)
        flat = rgb('#9a7a9a') * a                       # in the shadow the flags go to one value: the stone, not its stains
        fl[..., :3] = fl[..., :3] * (1 - .6 * sh) + flat * .6 * sh
        fl[..., :3] = fl[..., :3] * (1 - .45 * sh) + fl[..., :3] * rgb('#6a5a9a') * .45 * sh * 1.2
        fl = self._deblotch(fl)
        if not getattr(self.S, 'washed', False):
            self.S.floor, self.S.washed = fl, True
            self.S.rail = self._glare_rail(self.S.rail)

    @staticmethod
    def _deblotch(fl):
        """this close and this low the flags' stains and the wide joints read as dark blots: let the stone close over
        anything darker than its surroundings and soften the rest into broad strokes of one warm stone"""
        a = fl[..., 3]
        on = (a > .02).astype(np.float32)
        col = fl[..., :3] / np.maximum(a[..., None], 1e-4)
        def mblur(c, s):
            return cv2.GaussianBlur(c * on[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(on, (0, 0), s)[..., None], 1e-4)
        wide = mblur(col, 22)
        lum, lw = col @ np.float32([.3, .59, .11]), wide @ np.float32([.3, .59, .11])
        spot = np.clip((lw - lum - .025) / .06, 0, 1)
        spot = cv2.GaussianBlur(cv2.dilate(spot, np.ones((5, 5), np.uint8)), (0, 0), 3)
        k = np.clip(.30 + .70 * spot, 0, 1)[..., None]
        col = col * (1 - k) + mblur(col, 6) * k * .6 + wide * k * .4
        return np.dstack([col * a[..., None], a])

    def _glare_rail(self, rail):
        """the low sun eats into the iron: near it the bars go pale and thin in the glare, the far ones stay dark"""
        sx, sy = self.S.sun
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        g = np.exp(-(np.sqrt((xx - sx) ** 2 + ((yy - sy) * 1.25) ** 2) / 620.) ** 1.3)
        a = rail[..., 3]
        col = rail[..., :3] / np.maximum(a[..., None], 1e-4)
        col = col + (g * .50)[..., None] * (rgb('#d88a86') - col)
        col = col + .10 * (rgb('#8a6a98') - col)                      # a breath of the evening air over all the iron
        a2 = a * (1 - .28 * g)
        return np.dstack([col * a2[..., None], a2])

    def extra_far(self, img, f):
        img = self.road._glitter(img, f, amt=1.3, mask=self.S.seamask)
        # far out on the gold: the boat going away, and its gulls -- specks wheeling over its stern (on twos)
        img = BOAT.draw(img, f)
        bx, by, bs = BOAT.px(f)
        d = (f // 2) * 2; t = d / 24.
        r = np.random.default_rng(1818)
        n = 9
        ph = r.uniform(0, 2 * math.pi, n); rad = r.uniform(6, 26, n); hgt = r.uniform(6, 30, n); sp = r.uniform(.5, 1.1, n)
        x = bx + 10 + rad * np.cos(ph + t * sp) + r.uniform(-6, 18, n)
        y = by - hgt - 3 * np.sin(ph * 2 + t * sp * 1.7)
        flap = ((d // 2 + (ph * 4).astype(int)) % 3) == 0         # some wings up, some flat
        wing = r.uniform(2.2, 3.6, n)
        col = mix(rgb('#3a2e50'), rgb(SS.PAL['sunset']['haze']), .35)
        cv = Canvas(H, W, layer=True, color='#3a2e50')
        a = np.where(flap, .6, .15)                               # wing lift (rad)
        for sg in (-1, 1):                                        # each bird: two little wing ticks from the body
            dx, dy = sg * np.cos(a), -np.sin(a)
            cv.strokes(arcs(x + dx * wing * .5, y + dy * wing * .5, np.arctan2(dy, dx), wing, -sg * .5, K=3), .9,
                       np.repeat(col[None], n, 0).astype(np.float32), op=.85, dry=.1, seed=181 + d + sg)
        return comp.over(img, cv.layer())
