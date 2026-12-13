"""s9 黎明.  A still dawn after the storm, high on the tower.  The camera hangs in the air just off the gallery at
the lantern's height, level (a shifted lens, so the posts stand straight), and looks along the tower: the lantern
with its turning lens at the upper left, the narrow gallery (the lantern wall, the walkway, the one railing of
lighthouse.paint_tower) and below it the cornice and the shaft dropping out of the frame; the otter stands on the
walkway and leans on the railing at its outer edge, facing the sea and the sun on the right.  Far below, the calm
sea breaks into gold; the fishing boat comes in from the right and passes under the tower, sounding its horn twice
(3.0 s, 3.6 s), a V of wake opening behind it; a slow wave washes the islet at the tower's foot (6.0 s); the lamp,
its night's work done, goes out (9.0 s) and the lens runs down over 1.5 s.  The camera dollies in: the tower grows
faster than the sea (two-layer parallax).  The driver fades out the last 2 s."""
import numpy as np, cv2, math, os
from lp import W, H, comp, clouds, cache_path
from lp.paint import f32, rgb, mix, ramp, smooth, fbm, grid, repaint, mottle, Canvas, arcs, jit_color, lum
from lp.ink import Cel, spl
from lp.cam import Camera3D
import lighthouse as lh
import lamproom
import island
import otteract
import gallery_lk as GL
from gallery_lk import NPOST, POST_W, RAIL_W, TOP_W, post_az, over4 as _over4, wall_light as _wall_light
try:
    import boat
except Exception:                       # the sea lane's boat; a stand-in is drawn if it is missing
    boat = None

VER = 'v9'
AT = (0., 0., 5.6)
ZD = AT[2] + lh.Z_DECK
EAZ, ER, EH = -137., 4.2, 1.05          # camera: azimuth round the tower (deg), distance from the axis, height above the deck (m)
YAW, PITCH, FOCAL, CY0 = 23., 4., 950., 375.     # view heading (deg, world), a slight look down, a lens shifted up
OAZ = -118.5                             # the otter's place on the walkway (deg): midway between two posts (-125, -115)
R_OTTER = 2.68                           # just inside the railing (lh.R_RAIL 2.85)
LENS_STOP = 1.5                          # s after the lamp goes out for the lens to run down


def _cam():
    eye = np.array([ER * math.cos(math.radians(EAZ)), ER * math.sin(math.radians(EAZ)), ZD + EH])
    y, p = math.radians(YAW), math.radians(PITCH)
    fwd = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), -math.sin(p)])
    return Camera3D(eye, eye + fwd, focal=FOCAL, cy=CY0)


CAM = _cam()
HZ = float(CAM.project(CAM.eye + np.r_[CAM.R[2][:2] / np.linalg.norm(CAM.R[2][:2]), 0] * 1e6)[0][1])
SUN = (1590., HZ - 66.)
SR = 44.
PHC = math.atan2(CAM.eye[1] - AT[1], CAM.eye[0] - AT[0])        # the camera's azimuth seen from the tower axis


def sun_dir(cam=CAM):
    d = np.array([(SUN[0] - cam.cx) / cam.f, (SUN[1] - cam.cy) / cam.f, 1.]) @ cam.R
    return d / np.linalg.norm(d)


def _ring(az_deg, r, z):
    return GL.ring(AT, az_deg, r, z)


# the gallery (floor, railing, post shadows) lives in the shared world/gallery_lk.py, painted for this tower and otter
def gallery(cam, light, seed=5):
    return GL.floor(cam, light, AT, seed=seed)


def railing(cam, light, part='front'):
    return GL.railing(cam, light, part, AT, OAZ)


def post_shadows(cam, sd):
    return GL.post_shadows(cam, sd, AT)


def _marks():
    """marks for the otter: it stands on the walkway, leaning on the low rail, facing the sea and the sun"""
    feet = _ring(OAZ, R_OTTER, ZD)[0]
    (fx, fy), _ = CAM.project(feet)
    sc = float(CAM.scale(feet))
    side = _ring([OAZ - 3.5, OAZ + 3.5], R_OTTER, ZD)
    S, _ = CAM.project(side)
    lean = CAM.project(_ring(np.linspace(OAZ - 9, OAZ + 9, 7), lh.R_RAIL, AT[2] + lh.Z_RAIL[1]))[0]
    top = CAM.project(_ring(np.linspace(OAZ - 9, OAZ + 9, 7), lh.R_RAIL, AT[2] + lh.Z_RAIL[-1]))[0]
    posts = []
    for az in post_az():
        if abs(((az - OAZ + 180) % 360) - 180) < 16:
            b = CAM.project(_ring(az, lh.R_RAIL, ZD))[0][0]; t = CAM.project(_ring(az, lh.R_RAIL, AT[2] + lh.Z_RAIL[-1]))[0][0]
            posts.append(((float(b[0]), float(b[1])), (float(t[0]), float(t[1]))))
    sd = np.array(SUN) - np.array([fx, fy - .3 * .4 * sc]); sd /= np.linalg.norm(sd)
    lx, ly = lh.lamp_px(CAM, AT)
    return dict(ground=float(fy), x0=float(min(S[:, 0])), x1=float(max(S[:, 0])), scale=float(.40 * sc),
                light=dict(dir=(float(sd[0]), float(sd[1])), color='#ffe7b8', amt=.85),
                rail=[(float(x), float(y)) for x, y in lean], rail_h=float(lh.Z_RAIL[1] - lh.Z_DECK),
                rail_top=[(float(x), float(y)) for x, y in top], rail_w=float(RAIL_W * CAM.scale(_ring(OAZ, lh.R_RAIL, ZD)[0])),
                posts=posts, facing='right',
                lamp=(lx, ly), lamp_off=9.0, sun=SUN, back_light=dict(color='#ffc46b', at=(lx, ly), amt=.45, off=9.0))


B_FROM, B_TO = (YAW - 39., 92.), (YAW - 16., 32.)        # the boat's track: (bearing from the camera, distance) at 0 s and 13 s


def _boat_path(t):
    """world position: in from the right, about 3.5 m/s, toward the islet under the tower"""
    q = t / 13.
    a = math.radians(B_FROM[0] + (B_TO[0] - B_FROM[0]) * q); d = B_FROM[1] + (B_TO[1] - B_FROM[1]) * q
    return CAM.eye[0] + d * math.cos(a), CAM.eye[1] + d * math.sin(a)


def _boat_heading():
    (x0, y0), (x1, y1) = _boat_path(0.), _boat_path(13.)
    return math.atan2(y1 - y0, x1 - x0)


class Shot:
    n = 312
    finish = dict(hal_amt=.24, vig=.10)
    M = _marks()
    CX, CY = .8 * (M['x0'] + M['x1']) * .5 + .2 * M['lamp'][0], .55 * (M['ground'] - .5 * M['scale']) + .45 * M['lamp'][1]   # the dolly closes on the otter, the lamp stays in

    # ---------------------------------------------------------------- setup
    def setup(self):
        cv2.setNumThreads(2)
        ev = self.scene.get('events', {})
        self.t_horn = list(ev.get('horn', [3.0, 3.6]))
        self.t_wave = float(ev.get('wave', 6.0))
        self.t_off = float(ev.get('lampoff', 9.0))
        cam = CAM
        sd = self.sd = sun_dir()
        light = sd * np.array([1, 1, .6]) + np.array([0, 0, .35])
        self.light = light
        def cached(name, fn):
            p = cache_path(f's9_{name}_{VER}.npy')
            if os.path.exists(p): return np.load(p).astype(f32)
            a = fn(); np.save(p + '.tmp.npy', a.astype(np.float16)); os.replace(p + '.tmp.npy', p)
            return a.astype(f32)
        self.sky = cached('sky', sky_plate)
        sea = cached('sea', lambda: np.dstack(sea_plate(cam, sd)))
        self.sea, self.Y, self.sheen = sea[..., :3].copy(), np.nan_to_num(sea[..., 3], nan=1e4, posinf=1e4, neginf=1e4), sea[..., 4].copy()
        del sea
        def isle():
            # the islet at the tower's foot, far below: the same rock as s1, painted from up here
            L, info = island.paint_island(cam, 'dawn', AT, light=light, seed=3, slab=.5)
            from shots.s1_island import _foam
            return np.dstack([L, _foam(info['foam'], 110.)])
        R = cached('isle', isle)
        self.isle, self.foam = R[..., :4].copy(), R[..., 4].copy()
        del R
        def fore():
            # the whole tower (shaft, cornice, deck) at the shaft's detail, then the lantern, glass and dome again
            # at the lantern's detail; the lens is left out of both and turned per frame
            A = lh.paint_tower(cam, 'dawn', 1.0, AT, light=light, house=True, rail='none', seed=7, lens=False)
            on, m = lh.paint_tower(cam, 'dawn', 1.0, AT, light=light, house=False, masks=True, seed=7, top_only=True, lens=False)
            off = lh.paint_tower(cam, 'dawn', 0.0, AT, light=light, house=False, seed=7, top_only=True, lens=False)
            g = cv2.GaussianBlur(cv2.dilate(m['glass'], np.ones((5, 5), np.uint8)), (0, 0), 1.2)
            clear = m['glass'] * np.clip(1 - cv2.GaussianBlur(cv2.dilate(m['ink'], np.ones((3, 3), np.uint8)), (0, 0), .8) * 1.4, 0, 1)
            on, off = _wall_light(on, g), _wall_light(off, g)
            deck = gallery(cam, light)
            sh = post_shadows(cam, sd)
            deck = np.dstack([deck[..., :3] * (1 - sh[..., None] * (1 - rgb('#c4a8c8')) * .5), deck[..., 3:]])
            under = _over4(railing(cam, light, 'back'), _over4(deck, A))
            rail = railing(cam, light, 'front'); lean = railing(cam, light, 'lean')
            return np.dstack([under, on, off, g, clear, rail, lean])
        F = cached('fore', fore)
        self.under, self.on, self.off = F[..., 0:4].copy(), F[..., 4:8].copy(), F[..., 8:12].copy()
        self.glass, self.clear = F[..., 12].copy(), F[..., 13].copy()
        self.rail, self.lean = F[..., 14:18].copy(), F[..., 18:22].copy()
        del F
        self.gl = glitter_set(cam, sd)
        self.hdg = _boat_heading()
        # warm lamp light lying on the walkway by the lantern wall
        x, y = grid()
        b = _ring(OAZ + 14, 1.95, ZD)[0]
        (bx, by), _ = cam.project(b)
        self.spill = (np.exp(-(((x - bx) / 420.) ** 2 + ((y - by) / 160.) ** 2)) * (self.under[..., 3] > .5)).astype(f32)

    # ---------------------------------------------------------------- per frame
    def lens_az(self, f):
        """world azimuth of bull's-eye panel 1: the film's one optic (lamproom.lens_rot, a turn every
        lighthouse.BEAM_PERIOD s, counter-clockwise from above like lighthouse.beam_az); after the lamp goes out the
        clockwork runs down over LENS_STOP s, decelerating evenly to rest"""
        t = f / 24.
        if t <= self.t_off:
            return lamproom.lens_rot('s9', f)
        w = 2 * math.pi / lh.BEAM_PERIOD
        a = min(t - self.t_off, LENS_STOP)
        return lamproom.lens_rot('s9', self.t_off * 24.) + w * (a - a * a / (2 * LENS_STOP))

    def lampk(self, f):
        """1 lit .. 0 out: the flame shrinks over half a second from the declared moment"""
        q = np.clip((f / 24. - self.t_off) / .55, 0, 1)
        return float(1 - q ** .7) if q < 1 else 0.

    def cams(self, f):
        """the dolly: (zoom, dx) of the near layer and of the far layer"""
        e = comp.ease(f / (self.n - 1.))
        return (1 + .07 * e, -40 * e), (1 + .02 * e, -18 * e)

    def _warp(self, img, z, dx, interp=cv2.INTER_LINEAR):
        M = np.float32([[1 / z, 0, self.CX - (self.CX + dx) / z], [0, 1 / z, self.CY - self.CY / z]])
        return cv2.warpAffine(img, M, (W, H), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)

    def frame(self, f):
        t = f / 24.
        # far layer: sky, sea, the islet far below, boat
        sea = self.sea.copy()
        y0 = int(HZ) - 2
        Y = self.Y[y0:]
        sw = np.sin(2 * np.pi * (Y / 22. + t / 6.)) + .4 * np.sin(2 * np.pi * (Y / 9. + t / 3.7) + 1.3)
        sea[y0:] *= (1 + .035 * sw * np.clip(40. / (Y + 1e-3), .2, 1))[..., None]
        sea = self._glitter(sea, f)
        sea = self._wake(sea, f)
        seam = smooth(HZ - .5, HZ + 1., np.arange(H, dtype=f32))[:, None, None]
        far = self.sky * (1 - seam) + sea * seam
        far = comp.over(far, self.isle)
        far = self._wave(far, f)
        far = self._boat(far, f)
        (zn, dn), (zf, df) = self.cams(f)
        img = self._warp(far, zf, df)
        # near layer through its own dolly: the tower, the walkway and the far railing, the lantern (lit until the
        # declared moment) with the lens turning inside its glass
        k = self.lampk(f)
        g = self.glass[..., None] * (1 - k)
        top = self.on * (1 - g) + self.off * g
        L, (lx0, ly0) = lh.paint_lens(CAM, 'dawn', k, AT, self.lens_az(f), light=self.light)
        h_, w_ = L.shape[:2]
        if h_ > 1:
            cl = self.clear[ly0:ly0 + h_, lx0:lx0 + w_, None]
            Lc = L * cl
            Lc[..., :3] = Lc[..., :3] * .88 + Lc[..., 3:] * rgb(lh.PAL['dawn']['sky']) * .12      # seen through the near glass
            top[ly0:ly0 + h_, lx0:lx0 + w_] = _over4(Lc, top[ly0:ly0 + h_, lx0:lx0 + w_])
        near = _over4(top, self.under)
        near = self._warp(near, zn, dn)
        img = comp.over(img, near)
        lx, ly = self._xf(*self.M['lamp'], f)
        if k > 0:
            fl = k * (1 + .03 * math.sin(f * .9) * (f % 2 == 0))
            img = _glow(img, lx, ly, lh.lamp_radius_px(CAM, AT) * zn, .30 * fl, '#ffc46b')
            img = img + (self._warp(self.glass, zn, dn) * .10 * fl)[..., None] * rgb('#ffb458')
            img = img + (self._warp(self.spill, zn, dn) * .07 * fl)[..., None] * rgb('#ffb458')
        # the low rail it leans on goes between its body and its forearms: the otter draws its body,
        # hands the picture back for the rail, then draws the forearms resting on it
        M = self.marks(f)
        M['between'] = lambda im, _f: comp.over(im, self._warp(self.lean, zn, dn))
        img = otteract.draw(img, 's9', f, M)
        img = comp.over(img, self._warp(self.rail, zn, dn))
        return img

    def marks(self, f):
        """Shot.M carried through the dolly of the near layer: where the otter is in this frame's picture"""
        (zn, dn), _ = self.cams(f)
        M = dict(self.M)
        P = lambda q: tuple(float(v) for v in self._xf(q[0], q[1], f))
        M['ground'] = self._xf(0, self.M['ground'], f)[1]
        M['x0'] = self._xf(self.M['x0'], 0, f)[0]; M['x1'] = self._xf(self.M['x1'], 0, f)[0]
        M['scale'] = self.M['scale'] * zn
        M['rail'] = [P(q) for q in self.M['rail']]; M['rail_top'] = [P(q) for q in self.M['rail_top']]
        M['rail_w'] = self.M['rail_w'] * zn
        M['posts'] = [(P(b), P(t)) for b, t in self.M['posts']]
        M['lamp'] = P(self.M['lamp'])
        M['back_light'] = dict(self.M['back_light'], at=M['lamp'])
        return M

    def _glitter(self, sea, f):
        g = self.gl
        d = (f // 2) * 2
        t = d / 24.
        tw = np.clip(np.sin(2 * np.pi * (g['ph'] + t * g['rate'])), 0, 1) ** 2.5
        b = g['b'] * tw
        on = b > .05
        if not on.any(): return sea
        xy, L, w = g['xy'][on], g['L'][on], g['w'][on]
        x0, y0 = int(max(0, xy[:, 0].min() - 60)), int(max(0, xy[:, 1].min() - 6))
        x1, y1 = int(min(W, xy[:, 0].max() + 60)), int(min(H, xy[:, 1].max() + 6))
        cv = Canvas(y1 - y0, x1 - x0, layer=True, color='#fff1cc')
        P = arcs(xy[:, 0] - x0, xy[:, 1] - y0, np.zeros(len(L)), L, 0., K=3)
        cv.strokes(P, w, rgb('#fff1cc'), op=np.clip(b[on], 0, 1), seed=d, shape='round', bristle=.02)
        sea[y0:y1, x0:x1] = comp.over(sea[y0:y1, x0:x1], cv.layer())
        return sea

    # boat ---------------------------------------------------------------
    def _pose(self, t):
        X, Y = _boat_path(t)
        hf = lambda xs, ys: .06 * np.sin(.35 * np.asarray(xs) + .5 * np.asarray(ys) + t * 1.3)
        if boat is not None:
            return boat.place(CAM, X, Y, self.hdg, hf)
        (x, y), _ = CAM.project(np.array([X, Y, 0.]))
        return dict(x=float(x), y=float(y), scale=float(CAM.scale(np.array([X, Y, 0.])) * 9), pitch=0., roll=0., facing=-1, fore=1.)

    def _wake(self, sea, f):
        """Kelvin wake: two arms opening from the stern at ~19 degrees, each a train of short feathered crests that
        widen, soften and fade with age and catch the light as the swell lifts them; a churned trail down the middle"""
        d = (f // 2) * 2
        t = d / 24.
        dx, dy = math.cos(self.hdg), math.sin(self.hdg); px, py = -dy, dx
        v = 2.6
        r = np.random.default_rng(77)
        ages = np.linspace(.15, 9., 90)
        jit = r.normal(0, 1, (3, len(ages)))
        P = []; WD = []; OP = []
        for si, s in enumerate((-1, 1)):
            for i, a in enumerate(ages):
                X, Y = _boat_path(t - a)
                X -= dx * 4.2; Y -= dy * 4.2
                off = s * (.8 + a * v * .42)
                cx, cy = X + px * off, Y + py * off
                # a crest: short, slanted back from the arm, longer and fainter with age
                L = .9 + a * .35
                ang = self.hdg + math.pi + s * math.radians(55 + 8 * jit[si, i])
                q = np.array([[cx - math.cos(ang) * L * .5, cy - math.sin(ang) * L * .5, 0], [cx, cy, 0], [cx + math.cos(ang) * L * .5, cy + math.sin(ang) * L * .5, 0]])
                S, z = CAM.project(q)
                if (z < 2).any() or (S[:, 1] < HZ + 2).any(): continue
                lift = .55 + .45 * math.sin(2 * math.pi * (t * .7 - a * .55) + jit[2, i])
                P.append(np.vstack([S[0], (S[0] + S[1]) / 2, S[1], (S[1] + S[2]) / 2, S[2]]))
                WD.append(max(.8, float(CAM.f / z[1]) * (.14 + .03 * a)))
                OP.append(float(np.exp(-a / 4.2) * .9 * lift))
        # the churned trail
        for i, a in enumerate(ages[:40]):
            X, Y = _boat_path(t - a); X -= dx * 4.6; Y -= dy * 4.6
            w = .6 + a * .25
            q = np.array([[X + px * w * jit[0, i] * .4 - dx * .8, Y + py * w * jit[0, i] * .4 - dy * .8, 0], [X + px * w * jit[1, i] * .4, Y + py * w * jit[1, i] * .4, 0], [X + dx * .8, Y + dy * .8, 0]])
            S, z = CAM.project(q)
            if (z < 2).any() or (S[:, 1] < HZ + 2).any(): continue
            P.append(np.vstack([S[0], (S[0] + S[1]) / 2, S[1], (S[1] + S[2]) / 2, S[2]]))
            WD.append(max(.6, float(CAM.f / z[1]) * (.25 + .05 * a)))
            OP.append(float(np.exp(-a / 1.6) * .7))
        if not P: return sea
        P = np.array(P, f32)
        x0, y0 = int(max(0, P[..., 0].min() - 10)), int(max(0, P[..., 1].min() - 10))
        x1, y1 = int(min(W, P[..., 0].max() + 10)), int(min(H, P[..., 1].max() + 10))
        if x1 <= x0 or y1 <= y0: return sea
        cv = Canvas(y1 - y0, x1 - x0, layer=True, color='#fff6ea')
        cv.strokes(P - np.array([x0, y0], f32), np.array(WD), rgb('#fff6ea'), op=np.clip(np.array(OP), 0, 1), dry=.3, seed=7, shape='round', bristle=.05)
        sea[y0:y1, x0:x1] = comp.over(sea[y0:y1, x0:x1], cv.layer())
        return sea

    def _boat(self, img, f):
        d = (f // 2) * 2
        t = d / 24.
        p = self._pose(t)
        if boat is not None:
            p2 = self._pose(t - 2 / 24.)
            swing = .25 * math.sin(t * 2.1) - 2. * (p['pitch'] - p2['pitch'])
            X, Y = _boat_path(t)
            dep = math.atan2(CAM.eye[2], math.hypot(X - CAM.eye[0], Y - CAM.eye[1]))     # seen from high above: the deck shows
            img = boat.draw(img, p['x'], p['y'], p['scale'], p['pitch'], min(.95, .35 + dep) + p['roll'], lantern_swing=swing, palette='dawn', facing=p['facing'], f=d,
                            fore=p['fore'], lamp=0.0, wet=0.0, cut=True)
        else:
            c = Cel(W, H)
            x, y, s = p['x'], p['y'], p['scale']
            c.fill([[x - s / 2, y - s * .08], [x + s / 2, y - s * .1], [x + s * .4, y + s * .05], [x - s * .45, y + s * .05]], '#a4463e')
            img = comp.over(img, c.layer())
        # horn: a puff of steam from the funnel for each declared blast
        fx, fy = p['x'] - p['facing'] * p['scale'] * .18 * p['fore'], p['y'] - p['scale'] * .36
        for th in self.t_horn:
            a = t - th
            if 0 <= a < 2.2:
                img = _puff(img, fx, fy, p['scale'], a, int(th * 10))
        return img

    def _wave(self, img, f):
        """foam at the reef: a slow breathing lace, and the declared wave that runs in and washes over it"""
        t = f / 24.
        a = t - self.t_wave
        br = .35 + .15 * math.sin(t * 2 * math.pi / 5.)
        if -1.2 < a < 3.5:
            br += .8 * smooth(-1.2, 0, a) * math.exp(-max(0, a) / 1.1)
        return img + (self.foam * np.clip(br, 0, 1.2))[..., None] * (rgb('#fff6ea') - img) * .85

    def _xf(self, x, y, f, near=True):
        """plate px -> picture px through the dolly of the near (or far) layer"""
        (zn, dn), (zf, df) = self.cams(f)
        z, d = (zn, dn) if near else (zf, df)
        return self.CX + (x - self.CX) * z + d, self.CY + (y - self.CY) * z

    def actors(self, f):
        M = self.marks(f)
        out = [dict(a) for a in otteract.actors('s9', f, M)]
        elbow = next((a['points']['elbow'] for a in out if a.get('points', {}).get('elbow')), None)
        if elbow is not None:
            # nearest point on the rail polyline to the elbow, for the contact check
            best, ex, ey = None, elbow[0], elbow[1]
            for (x0, y0), (x1, y1) in zip(M['rail'], M['rail'][1:]):
                dx, dy = x1 - x0, y1 - y0
                u = max(0.0, min(1.0, ((ex - x0) * dx + (ey - y0) * dy) / (dx * dx + dy * dy + 1e-9)))
                q = (x0 + u * dx, y0 + u * dy)
                if best is None or (q[0] - ex) ** 2 + (q[1] - ey) ** 2 < (best[0] - ex) ** 2 + (best[1] - ey) ** 2:
                    best = q
            out.append(dict(name='栏杆', prop=True, x=float(best[0]), y=float(best[1]), s=1.0, points=dict(near=[float(best[0]), float(best[1])])))
        if boat is not None:
            p = self._pose((f // 2) * 2 / 24.)
            b = boat.actor(p)
            b['x'], b['y'] = self._xf(b['x'], b['y'], f, False)
            out.append(b)
        return out


def _glow(img, x, y, r, amt, col):
    R = int(r * 7) + 4
    x0, x1, y0, y1 = max(0, int(x - R)), min(W, int(x + R)), max(0, int(y - R)), min(H, int(y + R))
    if x1 <= x0 or y1 <= y0: return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    q = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / r
    g = (.55 * np.exp(-(q / 1.1) ** 2) + .3 * np.exp(-(q / 2.4) ** 2)) * amt
    img[y0:y1, x0:x1] = comp.screen(img[y0:y1, x0:x1], g[..., None] * rgb(col))
    return img


def _puff(img, x, y, s, a, seed):
    """a white steam puff rising and thinning: drawn as a few round gouache dabs"""
    r = np.random.default_rng(seed)
    R = s * .05 * (1 + a * 1.4)
    op = smooth(0, .12, a) * math.exp(-a / .9)
    n = 7
    cx = x + r.normal(0, .3, n) * R - a * s * .05
    cy = y - a * s * .12 - r.uniform(0, 1, n) * R
    x0, y0, x1, y1 = int(max(0, cx.min() - R * 2)), int(max(0, cy.min() - R * 2)), int(min(W, cx.max() + R * 2)), int(min(H, cy.max() + R * 2))
    if x1 <= x0 or y1 <= y0: return img
    cv = Canvas(y1 - y0, x1 - x0, layer=True, color='#fffaf2')
    P = arcs(cx - x0, cy - y0, r.uniform(0, 3, n), R * 1.2, .8, K=4)
    cv.strokes(P, R * r.uniform(.5, .8, n), rgb('#fffaf2'), op=op * r.uniform(.5, .9, n), seed=seed, shape='round', bristle=.03)
    img[y0:y1, x0:x1] = comp.over(img[y0:y1, x0:x1], cv.layer())
    return img


# ================================================================= plates
def sky_plate():
    x, y = grid()
    t = np.clip(y / HZ, 0, 1)
    base = ramp(t, [(0, '#8fb6d9'), (.28, '#b3bfd9'), (.55, '#e9c6c8'), (.80, '#f7d9a8'), (1, '#ffe7b8')])
    d = np.sqrt((x - SUN[0]) ** 2 + ((y - SUN[1]) * 1.6) ** 2)
    base = base + (np.exp(-(d / 700.) ** 1.4) * .22)[..., None] * (rgb('#fff0c8') - base)
    base = base + (np.exp(-(d / 160.) ** 2) * .16)[..., None] * (rgb('#fff6e0') - base)
    ang = fbm(H, W, (260, 90), (1, .4), 3) * .06
    out = repaint(base, (50, 22), seed=6, angle=ang, thr=(0, .004), density=.9, aspect=6.5, jit=(.001, .004, .006), op=.5, dry=.18, curve=.12, bristle=.02)
    out = mottle(out, .006, 5, .002)
    # sun disc
    c = Cel(W, H, 0, 0, ss=2)
    tt = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    c.fill(np.c_[SUN[0] + SR * np.cos(tt), SUN[1] + SR * np.sin(tt)], '#fff3d6')
    out = comp.over(out, c.layer())
    out = comp.glow(out, SUN[0], SUN[1], 240, '#ffd8a0', .22, 2.2)
    # clouds: low pink banks with gold rims toward the sun, long high strata
    S = clouds.Sky(H, W, out, light=(.75, -.35, .5), seed=31)
    Tp = clouds.tones('#fff0d8', '#f2c8bc', '#d8aab8', '#b898b4')
    Tf = clouds.tones('#f6dcc8', '#e8c0bc', '#cfa8b8', '#b49cb8')
    for (x, b, w, h, sd) in ((900, HZ + 2, 420, 30, 1), (1250, HZ + 1, 260, 18, 2), (1820, HZ + 2, 360, 26, 3), (2040, HZ + 2, 300, 40, 4)):
        S.bank(x, b, w, h, Tf, '#e8c4c0', seed=sd, tiers=2, levels=2, n=6, pool=.5, lit=.25, soft=1.0, detail=.7)
    S.bank(1180, HZ - 150, 620, 70, Tp, '#e0bcc4', seed=11, profile=clouds.peak(.4, .25, .35, .7, .5, .2), n=7, levels=2, pool=.3, lit=.3, soft=1.4, detail=.6)
    S.bank(1820, HZ - 225, 520, 56, Tp * .98, '#d8b8c4', seed=12, n=6, levels=2, pool=.3, lit=.28, soft=1.4, detail=.6)
    S.strata(HZ - 40, HZ - 8, 18, ['#ffe6c4', '#f6cdb8', '#ffefd6'], seed=13, x=(700, 2048), w=(.05, .2), th=(1.5, 3.5), op=(.35, .7))
    S.strata(30, HZ - 60, 22, ['#f4d0c8', '#e9c6c8', '#fbe0cc'], seed=14, x=(600, 2048), w=(.08, .3), th=(1.5, 4.5), op=(.25, .55), power=1.0)
    return S.paint(5)


def sea_plate(cam, sd):
    fh = cam.R[2][:2] / np.linalg.norm(cam.R[2][:2])
    u, v, t = cam.uv((0, 0, 0), (fh[1], -fh[0], 0), (fh[0], fh[1], 0))
    Y = np.where((t > 0) & np.isfinite(v), np.clip(v, -1e4, 1e4), 1e4).astype(f32)
    x, y = grid()
    q = np.clip((y - HZ) / (H - HZ), 0, 1)
    base = ramp(q, [(0, '#e6c8c6'), (.04, '#c7b6c4'), (.25, '#aeb0c8'), (.6, '#9aa8c8'), (1, '#8a9ac0')])
    d = cam.rays(); d /= np.linalg.norm(d, axis=-1, keepdims=True)
    rf = d * np.array([1, 1, -1], f32)
    sheen = _refl(rf, sd, .07, .3) * (y > HZ)
    base = base + sheen[..., None] * (rgb('#ffe2a8') - base) * .55
    r = np.random.default_rng(7)
    cv = Canvas(img=base)
    n = 4200
    fh = cam.R[2][:2] / np.linalg.norm(cam.R[2][:2]); rh = np.array([fh[1], -fh[0]])
    Yw = 20 + 1200 * r.uniform(0, 1, n) ** 2.6; Xw = r.uniform(-.9, 1.1, n) * (Yw * .95 + 10)
    P = np.zeros((n, 5, 2), f32); WD = np.zeros(n, f32); C = np.zeros((n, 3), f32); OP = np.zeros(n, f32); keep = np.zeros(n, bool)
    for i in range(n):
        Lw = r.uniform(2, 7) * (1 + Yw[i] / 200)
        lat = Xw[i] + np.linspace(-.5, .5, 5) * Lw
        dep = Yw[i] + np.sin(np.linspace(0, 3, 5) + i) * .2 * (1 + Yw[i] / 150)
        Q = cam.eye[:2] + fh[None] * dep[:, None] + rh[None] * lat[:, None]
        pts, z = cam.project(np.c_[Q, np.zeros(5)])
        if (z < 1).any(): continue
        P[i] = pts
        WD[i] = max(.5, cam.f / z[2] * .1 * r.uniform(.6, 1.3))
        cy, cx = int(np.clip(pts[2, 1], 0, H - 1)), int(np.clip(pts[2, 0], 0, W - 1))
        crest = r.random() < .5
        bc = base[cy, cx]
        C[i] = mix(bc * 1.06, rgb('#ffeccc'), .25 + .5 * sheen[cy, cx]) if crest else bc * mix(np.ones(3, f32), rgb('#b6a8d0') * 1.1, .35) * .95
        OP[i] = r.uniform(.3, .65)
        keep[i] = (-20 <= pts[2, 0] < W + 20) and HZ < pts[2, 1] < H + 20
    cv.strokes(P[keep], WD[keep], np.clip(C[keep], 0, 1), op=OP[keep], dry=.2, seed=9, shape='round', bristle=.05)
    out = mottle(cv.img, .008, 8, .003)
    return out, Y, sheen.astype(f32)


def _refl(rf, md, sh, sv):
    az = np.arctan2(rf[..., 0], rf[..., 1]) - math.atan2(md[0], md[1])
    el = np.arctan2(rf[..., 2], np.hypot(rf[..., 0], rf[..., 1])) - math.atan2(md[2], math.hypot(md[0], md[1]))
    return np.exp(-(az / sh) ** 2 - (el / sv) ** 2).astype(f32)


def glitter_set(cam, sd):
    r = np.random.default_rng(21)
    m = 14000
    fh = cam.R[2][:2] / np.linalg.norm(cam.R[2][:2]); rh = np.array([fh[1], -fh[0]])
    sh = sd[:2] / np.linalg.norm(sd[:2])
    a0 = math.atan2(sh @ rh, sh @ fh)
    Yw = 25 + 1600 * r.uniform(0, 1, m) ** 2.4
    Xw = Yw * math.tan(a0) + r.normal(0, 1, m) * (1 + Yw * .09)
    Q = cam.eye[:2] + fh[None] * Yw[:, None] + rh[None] * Xw[:, None]
    P3 = np.c_[Q, np.zeros(m)]
    d = P3 - cam.eye; d /= np.linalg.norm(d, axis=-1, keepdims=True)
    pr = _refl(d * np.array([1, 1, -1]), sd, .06, .26)
    keep = r.random(m) < pr
    P3 = P3[keep]
    xy, z = cam.project(P3)
    ok = (xy[:, 1] > HZ + 1) & (xy[:, 0] > -20) & (xy[:, 0] < W + 20) & (z > 1)
    P3, xy, z = P3[ok], xy[ok], z[ok]
    n = len(xy)
    s = cam.f / z
    return dict(xy=xy.astype(f32), L=np.clip(s * r.uniform(.6, 2.2, n), 2, 46).astype(f32), w=np.clip(s * r.uniform(.06, .14, n), .45, 3.5).astype(f32),
                ph=r.uniform(0, 1, n).astype(f32), rate=r.uniform(.3, .8, n).astype(f32), b=r.uniform(.55, 1., n).astype(f32))
