"""s15 空.  A close three-quarter of the otter on the gallery, the scarf crushed to its chest, eyes wide, not blinking.
Behind it only the afternoon: a long telephoto out over the rail, the sky and the far sea out of focus, the low rail a
soft dark bar across the bottom.  Nothing moves but the whiskers, the scarf's fringe and the glitter on the far water.
At 3.5 s a bird's shadow crosses its face, fast, from below and to the right up and out of the top of the picture
(the gull, climbing past the gallery between the otter and the sun) and it looks up.  The camera does not move.

The background is the shared gallery set (gallery.GallerySet) seen through a long lens from close to the rail,
then thrown out of focus; the shadow falls only on the otter and the railing (never on the sky)."""
import math
import numpy as np, cv2
from lp import W, H, comp
from lp.paint import rgb, mix, f32
import gallery as G
import world

KEY = 's15'
SET = G.GallerySet(KEY, 'a', dict(yaw=-6.5, eh=.30, er=2.40, focal=1500., hz=905.), 'day', sun_off=62., ver='v2',
                   banks=((1500, 760, 1300, 300, 151), (260, 820, 820, 190, 152), (1800, 300, 600, 160, 153), (620, 240, 480, 110, 154)),
                   sky_seed=15, caps=.7, snow=False)
FOCUS = dict(far=7.0, rail=14.0)      # gaussian sigma (px) of the out-of-focus layers


def _gull_shape(w):
    """a soft gull silhouette from below, wings spread and a little swept: (h, w) float 0..1, centred"""
    h = int(w * .55)
    m = np.zeros((h * 4, w * 4), np.uint8)
    cx, cy, s = w * 2, h * 2, w * 4 / 2.2
    # body: a fat spindle along the heading (up the picture)
    cv2.ellipse(m, (cx, cy), (int(.12 * s), int(.42 * s)), 0, 0, 360, 255, -1)
    # wings: each a curved blade from the shoulder out and a little back, the hand narrower
    for sg in (-1, 1):
        pts = [(0, -.05), (.35, -.16), (.70, -.18), (1.0, -.05), (.92, .02), (.62, -.02), (.30, .06), (0, .10)]
        P = np.array([[cx + sg * px * s, cy + py * s] for px, py in pts], np.int32)
        cv2.fillPoly(m, [P], 255, cv2.LINE_AA)
    # tail
    cv2.fillPoly(m, [np.array([[cx - .1 * s, cy + .3 * s], [cx + .1 * s, cy + .3 * s], [cx + .07 * s, cy + .55 * s], [cx - .07 * s, cy + .55 * s]], np.int32)], 255, cv2.LINE_AA)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(f32) / 255.
    return m


def _marks():
    sx, sy = SET.sun
    ox, gy, sc = 1180., 1720., 1500.          # the close-up: feet far below the frame, the head in the upper middle
    sd = np.array([sx - ox, sy - (gy - sc * .7)]); sd /= np.linalg.norm(sd)
    return dict(ground=gy, x0=ox, x1=ox, scale=sc, wind=world.WIND[KEY], sun=SET.sun, horizon=float(SET.hz),
                light=dict(dir=(float(sd[0]), float(sd[1])), color=world.SUN[KEY]['col'], amt=.75),
                fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.4), rim=dict(color='#fff4e0', amt=.7), order=('otter',))


class Shot:
    n = 120
    finish = dict(hal_amt=.18, vig=.14)
    M = _marks()

    def setup(self):
        cv2.setNumThreads(2)
        self.S = SET
        self.S.build()
        S = self.S
        # out of focus: the far plate once (its sea life is added per frame, then blurred lightly with it)
        self.rail = cv2.GaussianBlur(S.rail, (0, 0), FOCUS['rail'])
        self.floor = cv2.GaussianBlur(S.floor, (0, 0), FOCUS['rail'])
        # a dark thing out of focus against a bright sky is lifted by the sky's light spilling into it
        for L in (self.rail, self.floor):
            L[..., :3] = L[..., :3] + .22 * L[..., 3:4] * (rgb('#b8cce2') - L[..., :3] / np.maximum(L[..., 3:4], 1e-4))
        self.near_a = np.clip(self.rail[..., 3] + self.floor[..., 3], 0, 1)
        self.gull = _gull_shape(1500)
        self.t_sh = float(self.scene['events']['shadow'])
        # the sun is off to the left: its light fills that side of the out-of-focus air (a broad warm bloom)
        sx, sy = S.sun
        yy, xx = np.mgrid[0:H, 0:W].astype(f32)
        u = np.array([sx - W / 2, sy - H / 2]); u /= np.linalg.norm(u)
        q = np.clip(((xx - W / 2) * u[0] + (yy - H / 2) * u[1]) / W + .15, 0, 1)
        self.bloom = (q ** 1.5 * .30)[..., None] * rgb('#fff0d8')
        # the defocus disc of the lens (a slightly soft-edged round, as the paint would dab it)
        r = 11
        k = np.zeros((2 * r + 3, 2 * r + 3), f32)
        cv2.circle(k, (r + 1, r + 1), r, 1., -1, cv2.LINE_AA)
        k = cv2.GaussianBlur(k, (0, 0), .8); self.disc = k / k.sum() * 9.
        self.seamask_s = cv2.resize(S.seamask[S.pad:] if S.pad else S.seamask, (W // 2, H // 2), interpolation=cv2.INTER_AREA)

    def _shadow(self, f):
        """the bird's shadow: 0..1 over the picture at frame f (on ones: it is fast); zero away from the event"""
        t = f / 24.
        u = (t - (self.t_sh - .30)) / .70                 # crosses the frame in ~0.7 s, over the face at the event
        if u <= 0 or u >= 1: return None
        # from below right, up and out of the top left; growing a little as the bird climbs toward the sun
        x = 1560 - 900 * u; y = 1350 - 1700 * u
        k = .85 + .3 * u
        g = cv2.resize(self.gull, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR)
        ang = math.degrees(math.atan2(-1700, -900)) + 90      # heading up-left
        R = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), -ang, 1.0)
        R[0, 2] += x - g.shape[1] / 2; R[1, 2] += y - g.shape[0] / 2
        sh = cv2.warpAffine(g, R, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        sh = cv2.GaussianBlur(sh, (0, 0), 8)              # a soft shadow: the bird is a metre or two away
        # it moves fast: smear along the way it goes (a one-frame motion blur, as the paint would drag it)
        M2 = np.float32([[1, 0, 900 * .03], [0, 1, 1700 * .03]])
        sh = np.maximum(sh, .7 * cv2.warpAffine(sh, M2, (W, H)))
        return np.clip(sh, 0, 1)

    def frame(self, f):
        S = self.S
        img = S.far.copy()
        img = S.fx.draw(img, f, mask=S.seamask)
        # the glitter on the far water, thrown out of focus: each spark opens into a soft disc that comes and goes
        lum = img @ np.float32([.3, .59, .11])
        top = lum - cv2.GaussianBlur(lum, (0, 0), 6)            # only the sparks, not the bright haze on the horizon
        spark = cv2.resize(np.clip((top - .07) / .10, 0, 1), (W // 2, H // 2), interpolation=cv2.INTER_AREA) * 4 * self.seamask_s
        bok = cv2.resize(cv2.filter2D(spark, -1, self.disc), (W, H), interpolation=cv2.INTER_LINEAR)
        img = cv2.GaussianBlur(img, (0, 0), FOCUS['far'])
        img = comp.screen(img, np.clip(bok, 0, .55)[..., None] * rgb('#fff6e4'))
        img = comp.screen(img, self.bloom)
        img = comp.over(img, self.floor)
        img = comp.over(img, self.rail)
        import otteract
        before = img.copy()
        img = otteract.draw(img, KEY, f, self.M)
        sh = self._shadow(f)
        if sh is not None:
            # only what can take a shadow: the otter (what it changed) and the railing; never the sky or the sea
            who = np.clip(np.abs(img - before).max(-1) * 40., 0, 1)
            who = cv2.dilate(who, np.ones((5, 5), np.uint8))
            # the railing is out of focus: so is the shadow on it
            a = (.80 * sh * who + .5 * cv2.GaussianBlur(sh, (0, 0), FOCUS['rail']) * self.near_a * (1 - who))[..., None]
            img = img * (1 - a) + img * mix(rgb('#5a5a9a'), rgb('#8a86c0'), .3) * a * 1.1
        return img

    def actors(self, f):
        import otteract
        return [dict(a) for a in otteract.actors(KEY, f, self.M)]
