"""The Red Scarf: the lighthouse gallery in the afternoon and at sunset (s10, s12, s13, s15, s16, s18).  Owned by the
tower lane.

The gallery is The Lighthouse Keeper's (s1, s8, s9): the same tower at gallery_lk.AT_LK, the narrow walkway of hand-cut
flagstones round the lantern, the one railing of lighthouse.R_RAIL with the four rails of lighthouse.Z_RAIL; floor,
railing and post shadows come from the shared world/gallery_lk.py, only the palette is this film's.  The camera stands
on the walkway with its back to the lantern wall, at an otter's eye height, and looks out through the railing: the
characters in front of the rail, the sea and the sky beyond it (the gull's world).  A shifted lens keeps the posts
upright.

  G = GallerySet(key, cam_spec, tod, sun_az_off, ver)       # plates, cached (rs_ names)
  class Shot(GalleryShot): ...                                 # see GalleryShot for the per-shot hooks
"""
import math, os
import numpy as np, cv2
from lp import W, H, comp, cache_path
from lp.paint import f32, rgb, mix, smooth, fbm, Canvas, arcs, jit_color
from lp.ink import Cel
from lp.cam import Camera3D
import lighthouse as lh
import gallery_lk as GL
import world
import seascape as SS

FPS = 24
AT = GL.AT_LK                     # the tower stands where The Lighthouse Keeper put it
ZD = AT[2] + lh.Z_DECK            # the walkway floor (m above the sea)
Z_TOP = AT[2] + lh.Z_RAIL[-1]     # the top rail's centre line
TOP_SURF = Z_TOP + GL.TOP_W * .5  # what a gull's feet stand on

# the tower in this film's light (a lighthouse.PAL-shaped dict per time of day; colour script, CONTRACT.md)
TPAL = {
    'day': dict(stone=['#646880', '#787a92', '#7e7e98', '#9894a6', '#b2acb2', '#cec6c0', '#e8e2d8'],
                red=['#4e2a40', '#6a3044', '#86384a', '#a8404a', '#c05a5a', '#d87a70'],
                copper=['#2e4a5e', '#3c5e6c', '#4e7678', '#62908a', '#80aa9c', '#a4c4b0', '#cce0cc'],
                iron='#3e4660', iron_hi='#8c94b0', glass='#4a5a7c', sky='#a8c4e0', mortar='#787c9e',
                roof=['#3e4660', '#4e5670', '#626a84', '#7a829c', '#a0a8bc'], warm='#ffc46b', door='#4e4a62',
                grime='#7a8494', rust='#8a5a5a', bloom=.15, see=.5),
    'golden': dict(stone=['#6e6280', '#867890', '#9a8694', '#b89c9c', '#d4b4a4', '#ecd0b0', '#f8e6c8'],
                   red=['#4a2638', '#642c3e', '#823646', '#a0404a', '#ba5a56', '#d27a68'],
                   copper=['#34465a', '#425a66', '#547072', '#688a80', '#84a490', '#a4bca0', '#ccd4b4'],
                   iron='#3e3c58', iron_hi='#c8a890', glass='#5a5470', sky='#eec694', mortar='#786a86',
                   roof=['#3e3c58', '#4e4a64', '#645e76', '#7e768a', '#a49aa8'], warm='#ffc46b', door='#4e4058',
                   grime='#7a7484', rust='#8a5a5a', bloom=.15, see=.5),
    'sunset': dict(stone=['#5c4a6a', '#765e7e', '#8a6a88', '#a87e8e', '#c8988e', '#e2b498', '#f4d0aa'],
                   red=['#4a2238', '#62283e', '#7e3044', '#9a3c48', '#b45452', '#cc6e5e'],
                   copper=['#34405a', '#425468', '#526a72', '#64807a', '#7e9886', '#9cb092', '#c4c8a8'],
                   iron='#3a2e50', iron_hi='#c49890', glass='#5a4a72', sky='#e08a78', mortar='#6a5276',
                   roof=['#3a2e50', '#4a3c5e', '#5e4e70', '#7a6884', '#a08ca2'], warm='#ffc46b', door='#4a3a56',
                   grime='#6a5a7a', rust='#8a5060', bloom=.15, see=.5),
}
RAIL_HI = dict(day='#dfe8f4', golden='#ffe2b8', sunset='#ffc8a0')     # the sky's light along the top of the iron
SNOW = '#e4e8f4'                                                       # the last powder of snow in the shady joints


def ring(az, r, z):
    return GL.ring(AT, az, r, z)


GVER = 'g4'                    # bump when the set itself (palettes, floor, railing) changes: every plate is rebuilt


def make_cam(yaw, eh=.38, er=1.62, eaz=0., focal=760., hz=683., h=H, w=W, pitch=0.):
    """the eye on the walkway (azimuth eaz, radius er, eh above the floor), looking level along world heading yaw (deg);
    the lens shifted so the horizon sits at screen y=hz (posts stay upright); a small real pitch is allowed"""
    e = ring(eaz, er, ZD + eh)[0]
    y, p = math.radians(yaw), math.radians(pitch)
    fwd = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])
    return Camera3D(e, e + fwd, focal=focal, w=w, h=h, cy=hz)


def _rail_poly(cam, z, az0=-180, az1=180, step=1.):
    """the visible run of a rail ring at height z as a screen polyline, sorted left to right (x increasing)"""
    az = np.arange(az0, az1 + 1e-6, step)
    P = ring(az, lh.R_RAIL, z)
    S, zc = cam.project(P)
    ok = (zc > .2) & (S[:, 0] > -400) & (S[:, 0] < cam.w + 400) & (S[:, 1] > -400) & (S[:, 1] < cam.h + 400)
    S, az = S[ok], az[ok]
    o = np.argsort(S[:, 0], kind='stable')
    return S[o], az[o]


def y_on(poly, x):
    """y of a screen polyline at x (the segment that spans x; nearest end if none)"""
    P = np.asarray(poly, float)
    if len(P) == 0: return None
    o = np.argsort(P[:, 0]); P = P[o]
    return float(np.interp(x, P[:, 0], P[:, 1]))


class GallerySet:
    """one camera on the gallery and one time of day: the far plate (sky, sea), the near plate (floor, railing), their
    masks, and the sea's per-frame life.  pad: extra plate rows above the frame (for a tilt up)."""

    def __init__(self, key, name, cam_kw, tod, sun_off=48., sun_alt=None, ver='v1', banks=(), pad=0, sky_seed=1,
                 caps=1.0, snow=True, post_shadows=True):
        self.key, self.name, self.tod, self.ver, self.pad = key, name, tod, ver, pad
        self.cam = make_cam(**cam_kw)
        self.cam_kw = cam_kw
        self.yaw = cam_kw['yaw']
        alt = world.SUN[key]['alt'] if sun_alt is None else sun_alt
        self.sd = SS.sun_dir(self.yaw + sun_off, alt)
        (sx, sy), _ = self.cam.project(self.cam.eye + self.sd * 1e4)
        self.sun = (float(sx), float(sy))
        self.hz = SS.horizon_y(self.cam)
        self.light = self.sd * np.array([1, 1, .6]) + np.array([0, 0, .35])
        self.banks, self.sky_seed, self.caps, self.snow = banks, sky_seed, caps, snow
        self.post_shadows = post_shadows       # False: no post shadows (a long lens close to a low sun makes the near ones fat)
        self.tp = TPAL[tod]
        self.marks0 = self.base_marks()

    def _cached(self, name, fn):
        p = cache_path(f'rs_{self.key}_{self.name}_{name}_{self.ver}{GVER}.npy')
        if os.path.exists(p): return np.load(p).astype(f32)
        a = fn(); np.save(p + '.tmp.npy', a.astype(np.float16)); os.replace(p + '.tmp.npy', p)
        return np.load(p).astype(f32)

    def build(self):
        cam, pad = self.cam, self.pad
        def far():
            sky = SS.sky_plate(H + pad, W, self.hz + pad, (self.sun[0], self.sun[1] + pad), self.tod, seed=self.sky_seed,
                               banks=[(x, b + pad, w_, h_, s) for (x, b, w_, h_, s) in self.banks])
            sea, info = SS.sea_plate(cam, self.tod, self.sd, seed=self.sky_seed + 6, sky=sky[pad:])
            out = sky.copy(); out[pad:] = sea
            m = np.zeros((H + pad, W), f32); m[pad:] = info['ok']
            return np.dstack([out, m])
        F = self._cached('far', far)
        self.far, self.seamask = F[..., :3].copy(), F[..., 3].copy()
        del F
        def near():
            fl = GL.floor(cam, self.light, AT, seed=5, palette=self.tp)
            sh = cv2.GaussianBlur(GL.post_shadows(cam, self.sd, AT), (0, 0), 2.2) if self.post_shadows else np.zeros((H, W), f32)
            fl = np.dstack([fl[..., :3] * (1 - sh[..., None] * (1 - mix(rgb(self.tp['stone'][1]), rgb('#8a80b8'), .4)) * .30), fl[..., 3:]])
            fl = self._floor_paint(fl)
            if self.snow: fl = self._snow(fl)
            rail = GL.railing(cam, self.light, 'front', AT, None, palette=self.tp, hi_col=RAIL_HI[self.tod])
            rail = self._rail_light(rail)
            return np.dstack([fl, rail])
        N = self._cached('near', near)
        self.floor, self.rail = N[..., :4].copy(), N[..., 4:8].copy()
        del N
        self.fx = SS.SeaFX(cam, self.tod, self.sd, world.WIND[self.key], seed=self.sky_seed + 11, cap_k=self.caps, oy=pad)

    def _floor_paint(self, fl):
        """a second, smaller gouache pass over the flags (close to the lens they need more brush than gallery_lk lays),
        laid along the walkway's curve so the marks follow the stone"""
        from lp.paint import repaint, mottle
        a = fl[..., 3]
        if a.max() <= 0: return fl
        col = fl[..., :3] / np.maximum(a[..., None], 1e-4)
        col = self._grout(col, a)
        ang = fbm(H, W, (160, 50), (1, .5), 17) * .25
        # each flag is its own label (the joints are the edges between them), so no stroke crosses a joint
        L8 = (np.clip(cv2.GaussianBlur(col, (0, 0), 1.2), 0, 1) * 255).astype(np.uint8)
        e = cv2.Canny(L8, 10, 28)
        e = cv2.dilate(e, np.ones((2, 2), np.uint8))
        _, lab = cv2.connectedComponents(((e == 0) & (a > .5)).astype(np.uint8), connectivity=4)
        g = repaint(col, (9, 4.5), seed=19, angle=ang, lab=lab.astype(np.int32), mask=((a > .5) & (e == 0)).astype(f32), thr=(0, .006),
                    density=1.0, aspect=3.2, jit=(.004, .014, .02), op=.55, dry=.3, curve=.2, bristle=.06)
        g = mottle(g, .02, 23, .004, scales=(60, 20, 7))
        col = np.where((a > .02)[..., None], g, col)
        return np.dstack([col * a[..., None], a])

    def _grout(self, col, a):
        """gallery_lk's joints are cut for a far view; this close they open into violet trenches.  Let the flags grow
        back over them until only a narrow line of grout is left down the middle of each joint (about 3-6 px), and
        take out the confetti of yellow lichen while at it (the walkway is scrubbed by the wind up here)."""
        lum = col @ np.array([.3, .55, .15], f32)
        hsv = cv2.cvtColor(np.clip(col, 0, 1).astype(f32), cv2.COLOR_RGB2HSV)
        on = a > .5
        ref = np.median(lum[on]) if on.any() else .5
        joint = (on & (lum < ref - .10)).astype(np.uint8)
        joint = cv2.morphologyEx(joint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        d = cv2.distanceTransform(joint, cv2.DIST_L2, 3)
        hw = cv2.dilate(d, np.ones((41, 41), np.uint8))
        keep = (d >= np.maximum(hw - np.clip(hw * .25, 1.5, 3.0), .5)) & (joint > 0)
        lichen = on & (hsv[..., 0] > 30) & (hsv[..., 0] < 75) & (hsv[..., 1] > .28)
        lichen = cv2.dilate(lichen.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        fill = (((joint > 0) & ~keep) | lichen) & on
        if not fill.any(): return col
        base = np.where(on[..., None], col, np.median(col[on & (joint == 0)], axis=0)[None, None])
        c8 = (np.clip(base, 0, 1) * 255).astype(np.uint8)
        small = cv2.resize(c8, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
        m2 = cv2.resize(fill.astype(np.uint8) * 255, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
        ip = cv2.inpaint(small, m2, 6, cv2.INPAINT_TELEA)
        ip = cv2.resize(ip, (W, H), interpolation=cv2.INTER_LINEAR).astype(f32) / 255.
        # the grout that is left: a little lighter and greyer than the trench was
        out = np.where(fill[..., None], ip, col)
        g = keep[..., None]
        out = np.where(g, mix(col, ip * .78, .45), out)
        return out

    def _rail_light(self, rail):
        """the iron against a bright sky: a cool sky-light along the upper edges, a touch of warm bounce below"""
        a = rail[..., 3]
        if a.max() <= 0: return rail
        col = rail[..., :3] / np.maximum(a[..., None], 1e-4)
        up = np.clip(a - np.roll(a, 2, 0), 0, 1)                   # top edges
        col = col + (cv2.GaussianBlur(up, (0, 0), .8) * .35)[..., None] * (rgb(RAIL_HI[self.tod]) - col)
        dn = np.clip(a - np.roll(a, -3, 0), 0, 1)                  # undersides: a shade
        col = col * (1 - (cv2.GaussianBlur(dn, (0, 0), 1.0) * .18)[..., None])
        col = col * (1 + .07 * fbm(H, W, (140, 40), (1, .5), 29)[..., None])     # weathered paint, never one flat tone
        col = col + (.08 * np.clip(fbm(H, W, (30, 9), (1, .5), 31), 0, 1))[..., None] * (rgb(self.tp['rust']) - col)
        return np.dstack([col * a[..., None], a])

    def _snow(self, fl):
        """the last snow: a little powder left in the shady joints by the rail foot (world: s10 on, only in shade)"""
        r = np.random.default_rng(41)
        cam = self.cam
        cv = Canvas(H, W, img=fl[..., :3] / np.maximum(fl[..., 3:], 1e-4), layer=True); cv.a = fl[..., 3].copy()
        m = 420
        az = r.uniform(-180, 180, m)
        rr = lh.R_RAIL - .02 - r.uniform(.0, .10, m) ** 1.5
        Q = np.c_[AT[0] + rr * np.cos(np.radians(az)), AT[1] + rr * np.sin(np.radians(az)), np.full(m, ZD + .004)]
        S, z = cam.project(Q)
        ok = (z > .3) & (S[:, 0] > 0) & (S[:, 0] < W) & (S[:, 1] > 0) & (S[:, 1] < H)
        S, z = S[ok], z[ok]
        if len(S):
            iy, ix = S[:, 1].astype(int), S[:, 0].astype(int)
            keep = fl[iy, ix, 3] > .5
            S, z = S[keep], z[keep]
            n = len(S)
            s = cam.f / z
            cols = jit_color(np.repeat(rgb(SNOW)[None], n, 0) * r.uniform(.9, 1.02, n)[:, None], r, .01, .02, .03)
            # clumps: a few grains each, the biggest only a finger long
            big = r.random(n) < .3
            L = np.clip(s * np.where(big, r.uniform(.03, .07, n), r.uniform(.008, .025, n)), 1, 22)
            cv.strokes(arcs(S[:, 0], S[:, 1], r.normal(0, .25, n), L, r.normal(0, .6, n)),
                       np.clip(L * r.uniform(.25, .5, n), .6, 5), np.clip(cols, 0, 1), r.uniform(.2, .6, n), .5, seed=42, shape='round')
        return np.dstack([cv.img * cv.a[..., None], cv.a])

    # ---------------------------------------------------------------- marks in plate pixels
    def otter_at(self, az, r=2.55):
        P = ring(az, r, ZD)[0]
        (x, y), _ = self.cam.project(P)
        return float(x), float(y), float(.40 * self.cam.scale(P))

    def gull_on_rail(self, az):
        P = ring(az, lh.R_RAIL, TOP_SURF)[0]
        (x, y), _ = self.cam.project(P)
        return float(x), float(y), float(.28 * self.cam.scale(P))

    def base_marks(self):
        cam = self.cam
        rails = []
        for z in lh.Z_RAIL:
            S, _ = _rail_poly(cam, AT[2] + z, step=2.)
            rails.append([(float(a), float(b)) for a, b in S])
        top, _ = _rail_poly(cam, TOP_SURF, step=1.)
        posts = []
        for az in GL.post_az():
            b, zb = cam.project(ring(az, lh.R_RAIL, ZD)[0]); t, zt = cam.project(ring(az, lh.R_RAIL, Z_TOP)[0])
            if zb > .3 and zt > .3 and -200 < b[0] < W + 200:
                posts.append(((float(b[0]), float(b[1])), (float(t[0]), float(t[1]))))
        edge, _ = _rail_poly(cam, ZD, step=2.)
        sx, sy = self.sun
        return dict(rail_top=[(float(a), float(b)) for a, b in top], rails=rails, posts=posts,
                    rail_lean=rails[1], rail_mid=rails[2], rail_h=float(lh.Z_RAIL[-1] - lh.Z_DECK),
                    rail_w=float(GL.TOP_W * cam.scale(ring(self.yaw, lh.R_RAIL, Z_TOP)[0])),
                    horizon=float(self.hz), sun=(sx, sy), wind=world.WIND[self.key])


class GalleryShot:
    """per-shot hooks: SET (a GallerySet), n, OTTER (az, r) or None, GULL_AZ, move(f) -> (zoom, dx, dy) for the near
    and far layers, extra_far(img, f), extra_near(img, f)"""
    finish = dict(hal_amt=.20, vig=.10)
    SET = None
    OTTER = None
    GULL_AZ = None
    CAST = ('gull', 'otter')
    BETWEEN = False
    CX, CY = W / 2, H / 2

    def setup(self):
        cv2.setNumThreads(2)
        self.ev = self.scene.get('events', {})
        self.S = self.SET
        self.S.build()
        self.key = self.scene['id']

    # the camera move: plate px -> picture px.  near and far may differ (a dolly's parallax); a pan is the same for both
    def move(self, f):
        return (1., 0., 0.), (1., 0., 0.)

    def _xf(self, x, y, f, near=True):
        (zn, dxn, dyn), (zf, dxf, dyf) = self.move(f)
        z, dx, dy = (zn, dxn, dyn) if near else (zf, dxf, dyf)
        return self.CX + (x - self.CX) * z + dx, self.CY + (y - self.CY) * z + dy

    def _warp(self, img, z, dx, dy, oy=0, interp=cv2.INTER_LINEAR):
        """plate (whose row 0 is picture row -oy) -> picture"""
        M = np.float32([[1 / z, 0, self.CX - (self.CX + dx) / z], [0, 1 / z, self.CY - (self.CY + dy) / z + oy]])
        return cv2.warpAffine(img, M, (W, H), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def marks(self, f):
        """Shot.M carried through this frame's camera move (picture px)"""
        (zn, _, _), _ = self.move(f)
        M0 = self.M
        M = dict(M0)
        P = lambda q: tuple(float(v) for v in self._xf(q[0], q[1], f))
        for k in ('ground',):
            if k in M0: M[k] = self._xf(0, M0[k], f)[1]
        for k in ('x0', 'x1'):
            if k in M0: M[k] = self._xf(M0[k], 0, f)[0]
        for k in ('scale', 'gull_scale', 'rail_w'):
            if k in M0: M[k] = M0[k] * zn
        for k in ('rail_top',):
            M[k] = [P(q) for q in M0[k]]
        M['rails'] = [[P(q) for q in r] for r in M0['rails']]
        M['rail_lean'], M['rail_mid'] = M['rails'][1], M['rails'][2]
        M['posts'] = [(P(b), P(t)) for b, t in M0['posts']]
        for k in ('gull', 'grab', 'sun'):
            if k in M0 and M0[k] is not None: M[k] = P(M0[k])
        M['horizon'] = self._xf(0, M0['horizon'], f, near=False)[1]
        M['rail_y'] = lambda x, _r=M['rail_top']: y_on(_r, x)
        return M

    # ---------------------------------------------------------------- per frame
    def far_frame(self, f):
        S = self.S
        img = S.far.copy()
        img = S.fx.draw(img, f, mask=S.seamask)
        img = self.extra_far(img, f)
        _, (zf, dxf, dyf) = self.move(f)
        return self._warp(img, zf, dxf, dyf, oy=S.pad)

    def extra_far(self, img, f):
        return img

    def near_layers(self, f):
        (zn, dxn, dyn), _ = self.move(f)
        fl = self._warp(self.S.floor, zn, dxn, dyn)
        rl = self._warp(self.S.rail, zn, dxn, dyn)
        return fl, rl

    def frame(self, f):
        """far (sky, sea) -> the flock -> the gull (always beyond or on the railing, so the floor's edge hides it when it
        drops below the gallery) -> the floor -> the railing -> the otter (on the walkway, in front of the railing)"""
        img = self.far_frame(f)
        M = self.marks(f)
        img = self.sky_life(img, f, M)
        fl, rl = self.near_layers(f)
        import gullact, otteract
        if 'gull' in self.CAST:
            img = self.before_gull(img, f, M)
            img = gullact.draw(img, self.key, f, M)
            img = self.after_gull(img, f, M)
        img = comp.over(img, fl)
        img = self.shadows(img, f, M)
        drawn = {'rail': False}
        if self.BETWEEN:
            # only where part of the otter goes beyond the railing: the rail is laid over what it has drawn so far
            def between(im, _f=None):
                drawn['rail'] = True
                return comp.over(im, rl)
            M['between'] = between
        else:
            img = comp.over(img, rl); drawn['rail'] = True
        if 'otter' in self.CAST:
            img = otteract.draw(img, self.key, f, M)
        if not drawn['rail']:
            img = comp.over(img, rl)
        img = self.extra_near(img, f, M)
        return img

    def sky_life(self, img, f, M):
        """what lives in the sky beyond everything (the adult flock): picture px"""
        return img

    def before_gull(self, img, f, M):
        return img

    def after_gull(self, img, f, M):
        return img

    def extra_near(self, img, f, M):
        return img

    def shadows(self, img, f, M):
        """the otter's shadow on the flagstones: a soft violet pool at its feet, cast away from the sun (toward us)"""
        if 'otter' not in self.CAST: return img
        import otteract
        for a in otteract.actors(self.key, f, M):
            x, y, s = a['x'], a['y'], a.get('s', 1.) * otteract.STAND_H
            air = a.get('air', 0) or 0
            k = float(np.clip(1 - air / max(s, 1), 0, 1))
            if k <= 0: continue
            sx, sy = self.S.sun
            ddx = np.clip((x - sx) / 2000., -.5, .5)
            img = _shadow(img, x + ddx * s * .25, y + s * .03, s * .34, s * .07, .38 * k, mix(rgb(self.S.tp['stone'][1]), rgb('#6a5a9a'), .5))
        return img

    def rail_top_at(self, M, x):
        return y_on(M['rail_top'], x)

    def actors(self, f):
        import gullact, otteract
        M = self.marks(f)
        out = []
        if 'otter' in self.CAST: out += [dict(a) for a in otteract.actors(self.key, f, M)]
        if 'gull' in self.CAST:
            g = [dict(a) for a in gullact.actors(self.key, f, M)]
            out += g
            for a in g:
                ft = a.get('points', {}).get('feet')
                if ft is not None:
                    y = self.rail_top_at(M, ft[0])
                    if y is not None:
                        out.append(dict(name='栏杆', prop=True, x=float(ft[0]), y=float(y), s=1.0, points=dict(top=[float(ft[0]), float(y)])))
        return out


def glare_rail(rail, sun, col, r=620., amt=.50, thin=.28, air=None):
    """a low sun eats into the iron near it: the bars go pale (toward col) and thin in the glare; air=(colour, amount)
    lays a breath of the evening air over all of it.  rail: premultiplied rgba -> the same"""
    sx, sy = sun
    yy, xx = np.mgrid[0:rail.shape[0], 0:rail.shape[1]].astype(f32)
    g = np.exp(-(np.sqrt((xx - sx) ** 2 + ((yy - sy) * 1.25) ** 2) / r) ** 1.3)
    a = rail[..., 3]
    c = rail[..., :3] / np.maximum(a[..., None], 1e-4)
    c = c + (g * amt)[..., None] * (rgb(col) - c)
    if air: c = c + air[1] * (rgb(air[0]) - c)
    a2 = a * (1 - thin * g)
    return np.dstack([c * a2[..., None], a2]).astype(f32)


def _shadow(img, x, y, rx, ry, amt, col):
    x0, x1, y0, y1 = int(max(0, x - rx * 2)), int(min(W, x + rx * 2)), int(max(0, y - ry * 3)), int(min(H, y + ry * 3))
    if x1 <= x0 or y1 <= y0: return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    q = ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2
    a = (np.exp(-q * 1.6) * amt)[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + img[y0:y1, x0:x1] * col * a * 1.25
    return img
