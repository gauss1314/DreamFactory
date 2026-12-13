"""The lighthouse of 守灯人: a stone tower, white with two red bands, a glazed lantern, a verdigris dome, an outer gallery
with an iron railing, and the keeper's cottage at its foot.  Laid out in metres and painted through any lp.cam.Camera3D,
stone by stone (every block its own polygon and pigment), then gone over with small gouache strokes inside each block.
Owned by the island lane.

USAGE (other lanes: s4, s8 read this)

    import lighthouse as lh
    from lp.cam import Camera3D
    cam = Camera3D(eye, target, focal)                       # +X right, +Y forward, +Z up, metres
    L = lh.paint_tower(cam, palette='night', lamp=1.0, at=(0, 60, 0))      # (H, W, 4) premultiplied RGBA
    L, m = lh.paint_tower(cam, 'storm', lamp=0.0, at=(0, 60, 0), masks=True)
        # m['glass']  (H, W) 0..1 the lantern panes (brighten them per frame for a flash / relight)
        # m['lamp']   (x, y) lamp centre px, m['r'] lantern glass radius px, m['box'] (x0, y0, x1, y1) of the painting
    x, y = lh.lamp_px(cam, at)          # lamp centre on screen (px)
    r = lh.lamp_radius_px(cam, at)      # lantern glass radius on screen (px)
    lh.lamp_world(at) -> np.array([x, y, z])   lh.top_world(at), lh.HEIGHT (21.4 m to the rod tip)
    az = lh.beam_az(t, az0=0.)          # world azimuth (rad, 0 = +X, pi/2 = +Y) of beam 1 at t seconds; beam 2 = az + pi
    I, d = lh.beam_field(cam, az, at)   # (H, W) volumetric beam intensity (0..~3, brightest looking down the beam) and
                                        #  the depth along the view ray (use d > tower depth to hide it behind the tower)
    img = lh.lamp_glow(img, cam, at, amt=1.0, col='#ffc46b')   # painted glow of the lantern in the air
    L, m = lh.paint_tower(cam, 'dawn', 1.0, at, masks=True, lens=False)      # the lantern with no lens in it, and
    Lz, (x0, y0) = lh.paint_lens(cam, 'dawn', 1.0, at, az=lamproom.lens_rot(shot, f))   # the turning optic alone (two
        # bull's-eye panels; az = world azimuth of panel 1, counter-clockwise from above like beam_az), a small
        # premultiplied layer at (x0, y0) to lay where m['glass'] * (1 - m['ink']) (glass not covered by the frame)

  paint_tower(cam, palette='night'|'storm'|'dawn', lamp=0..1, at=(x, y, z_ground), light=None, seed=7,
              house=True, rail='all'|'back'|'none', masks=False, gouache=True)
    light: world unit vector toward the key light (moon / sky / sun); None = upper left, a little behind the camera.
    house: the keeper's cottage (whitewashed stone, slate roof, a warm window when lamp>0 at night) sits at
           at + (4.2, -2.6) with its long wall facing -Y.  rail='back' leaves out the near half of the railing
           (s9 paints its own foreground railing).
    Cost: 2-6 s per call (paint once in setup and cache).  Deterministic for a given seed.

  Tower dimensions (metres above `at`): plinth 0-0.9 (r 3.25), shaft 0.9-15.0 (r 2.85 -> 2.05), red bands 5.2-7.0 and
  10.6-12.4, corbelled cornice 15.0-15.6, gallery deck 15.6-15.85 (r 2.95), railing r 2.85 up to 16.85, lantern wall
  15.85-16.6, glass 16.6-18.4 (r 1.5, 10 sides), lamp centre 17.5, dome 18.4-19.95, ball and rod to 21.4.
"""
import numpy as np, cv2, math
from lp import W, H
from lp.paint import f32, rgb, mix, smooth, fbm, jit_color, repaint, mottle, Canvas, arcs, scatter_mask
from lp.ink import Cel, spl, ribbon
from lp import plants

# ------------------------------------------------------------------ dimensions (m)
Z_PLINTH = .9
Z_SHAFT = 15.0
Z_CORN = 15.6
Z_DECK = 15.85
R_DECK = 2.95
R_RAIL = 2.85
Z_RAIL = (15.95, 16.11, 16.47, 16.85)          # bottom, lean (0.26 m above the deck: an otter's chest), mid, top
Z_LWALL = 16.6
Z_GLASS = 18.4
R_GLASS = 1.5
Z_LAMP = 17.5
Z_DOME = 18.4
Z_TOP = 19.95
HEIGHT = 21.4
BANDS = ((5.2, 7.0), (10.6, 12.4))
NSIDE = 10
BEAM_PERIOD = 8.0
HOUSE_AT = (4.2, -2.6)


def R_shaft(z):
    return float(np.interp(z, [Z_PLINTH, Z_SHAFT], [2.85, 2.05]))


def R_dome(z):
    t = np.clip((z - Z_DOME) / (Z_TOP - Z_DOME), 0, 1)
    return float(1.66 * (1 - t ** 1.9) ** .62 + .26 * t)


PAL = {
    'night': dict(stone=['#262b55', '#343a66', '#464c80', '#5c6394', '#7a80b2', '#9aa0c8', '#c3c9e8'],
                  red=['#2c1a34', '#40213a', '#5a2a3c', '#723240', '#8e3a44', '#a85862'],
                  copper=['#1c2c4c', '#2b4a63', '#36606f', '#3f6f7d', '#5a8c90', '#78a8a4', '#a9cdc8'],
                  iron='#171a36', iron_hi='#5c6394', glass='#1c2350', sky='#3a4a85', mortar='#262b55',
                  roof=['#1c1f40', '#262a52', '#323866', '#454c7e', '#6a70a2'], warm='#ffc46b', door='#2a2440',
                  grime='#2c3a5c', rust='#4a2a3c'),
    'storm': dict(stone=['#23283a', '#2e3346', '#3c4256', '#4d5266', '#626678', '#7c8092', '#a2a6b4'],
                  red=['#22202c', '#33232e', '#46283a', '#5a3040', '#6e3a46', '#84505a'],
                  copper=['#1c2830', '#263a44', '#30505a', '#3d6068', '#517a7e', '#6a9294', '#92b2b2'],
                  iron='#161a24', iron_hi='#5a5e70', glass='#1e2632', sky='#454a5c', mortar='#23283a',
                  roof=['#1a1e28', '#232834', '#2e3442', '#3e4454', '#5a5e70'], warm='#ffc070', door='#24242e',
                  grime='#2a3a3e', rust='#3e2a30'),
    'dawn': dict(stone=['#6a5a7e', '#8d7a98', '#a48c9e', '#b89a9c', '#d0b2aa', '#e6d0b8', '#f7e7d0'],
                 red=['#5a3044', '#723a4a', '#8a4450', '#a45056', '#bc6460', '#d27e70'],
                 copper=['#3e5a6e', '#4c6e7c', '#5e8488', '#709a96', '#88b0a4', '#a8c8b6', '#d0e4cc'],
                 iron='#4a4058', iron_hi='#a08ca0', glass='#4c4a72', sky='#e9c6c8', mortar='#8d7a98',
                 roof=['#4e4460', '#5e5270', '#706280', '#8a7a94', '#b0a0b2'], warm='#ffb458', door='#5a4458',
                 grime='#7a7a8e', rust='#8a5a5a', bloom=.15, see=.35),
}


def lamp_world(at=(0, 0, 0)):
    return np.asarray(at, float) + (0, 0, Z_LAMP)


def top_world(at=(0, 0, 0)):
    return np.asarray(at, float) + (0, 0, HEIGHT)


def lamp_px(cam, at=(0, 0, 0)):
    p, _ = cam.project(lamp_world(at))
    return float(p[0]), float(p[1])


def lamp_radius_px(cam, at=(0, 0, 0)):
    return float(cam.scale(lamp_world(at)) * R_GLASS)


def beam_az(t, az0=0.):
    return az0 + 2 * math.pi * t / BEAM_PERIOD


def beam_field(cam, az, at=(0, 0, 0), spread=.055, r0=.55, fade=180., dip=.05, step=4, cap=3.0):
    """volumetric beam: per pixel, a gaussian across the beam at the closest approach of the view ray, times the chord
    the ray cuts through the cone (so the beam flares when it looks at us).  Computed on a coarse grid, upsampled."""
    h, w = cam.h, cam.w
    ys, xs = np.mgrid[step / 2:h:step, step / 2:w:step].astype(f32)
    d = np.stack([(xs - cam.cx) / cam.f, (ys - cam.cy) / cam.f, np.ones_like(xs)], -1) @ cam.R.astype(f32)
    u = d / np.linalg.norm(d, axis=-1, keepdims=True)
    O = lamp_world(at)
    D = np.array([math.cos(az), math.sin(az), -dip]); D /= np.linalg.norm(D)
    w0 = (cam.eye - O).astype(f32)
    b = u @ D.astype(f32); dd = u @ w0; e = float(D @ w0)
    den = np.maximum(1 - b * b, 1e-5)
    t = (b * e - dd) / den
    s = (e - b * dd) / den
    s = np.maximum(s, 0)                       # behind the lamp: measure to the lamp itself
    Q = O.astype(f32) + D.astype(f32)[None, None] * s[..., None]
    t = np.maximum(((Q - cam.eye.astype(f32)) * u).sum(-1), 0)
    P = cam.eye.astype(f32) + u * t[..., None]
    dist = np.linalg.norm(P - Q, axis=-1)
    wd = r0 + s * math.tan(spread)
    chord = np.minimum(cap, 1 / np.sqrt(den))
    I = np.exp(-(dist / wd) ** 2) * chord * np.exp(-s / fade)
    I = cv2.resize(I.astype(f32), (w, h), interpolation=cv2.INTER_LINEAR)
    T = cv2.resize(np.where(t > 0, t, 0).astype(f32), (w, h), interpolation=cv2.INTER_LINEAR)
    return I, T


def lamp_glow(img, cam, at=(0, 0, 0), amt=1.0, col='#ffc46b', size=1.0):
    x, y = lamp_px(cam, at); r = lamp_radius_px(cam, at)
    R = int(r * 26 * size) + 4
    x0, x1, y0, y1 = max(0, int(x - R)), min(img.shape[1], int(x + R)), max(0, int(y - R)), min(img.shape[0], int(y + R))
    if x1 <= x0 or y1 <= y0: return img
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    q = np.sqrt((xx - x) ** 2 + (yy - y) ** 2) / (r * size)
    g = (.55 * np.exp(-(q / 1.1) ** 2) + .30 * np.exp(-(q / 3.2) ** 2) + .12 * np.exp(-(q / 8.) ** 2)) * amt
    c = rgb(col) if isinstance(col, str) else np.asarray(col, f32)
    img[y0:y1, x0:x1] = 1 - (1 - img[y0:y1, x0:x1]) * (1 - np.clip(g[..., None] * c, 0, .98))
    return img


# ------------------------------------------------------------------ painter
class _P:
    def __init__(self, cam, at, pal, light, seed, box):
        self.cam, self.A, self.pal = cam, np.asarray(at, float), pal
        self.r = np.random.default_rng(seed)
        self.L = np.asarray(light, float) / np.linalg.norm(light)
        x0, y0, x1, y1 = box
        self.x0, self.y0, self.w, self.h = x0, y0, x1 - x0, y1 - y0
        self.c = Cel(self.w, self.h, x0, y0, ss=2)
        self.lab = np.zeros((self.h, self.w), np.int32); self.k = 0
        self.glass = np.zeros((self.h, self.w), f32)
        self.ink = np.zeros((self.h, self.w), f32)
        self.domem = np.zeros((self.h, self.w), f32)
        self.panes = np.zeros((self.h, self.w), f32)
        e = cam.eye - self.A
        self.phc = math.atan2(e[1], e[0])                 # world azimuth of the camera seen from the axis
        self.dh = math.hypot(e[0], e[1])
        self.ez = e[2]
        self.pxm = float(cam.scale(self.A + (0, 0, 8)))   # px per metre at the tower
        self.top_only = False

    # geometry
    def W(self, th, z, r, ax=(0, 0)):
        """tower-local (theta from the camera direction, z, radius) -> world"""
        th, z, r = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float), np.asarray(r, float))
        a = self.phc + th
        return np.stack([self.A[0] + ax[0] + r * np.cos(a), self.A[1] + ax[1] + r * np.sin(a), self.A[2] + z], -1)

    def S(self, P):
        return self.cam.project(P)[0]

    def T(self, th, z, r):
        """screen point; a point behind the camera (a camera standing on the gallery) is slid round the drum toward the
        camera's view direction until it is just in front of the lens, so fills stay whole at the frame edge"""
        th, z, r = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float), np.asarray(r, float))
        P = self.W(th, z, r)
        zc = self.cam.cam(P)[..., 2]
        bad = zc < .12
        if np.any(bad):
            fx, fy = self.cam.R[2][0], self.cam.R[2][1]
            tb = math.atan2(fy, fx) - self.phc
            tb = (tb + math.pi) % (2 * math.pi) - math.pi
            t0 = np.where(bad, th, 0.); t1 = np.full_like(t0, tb)
            for _ in range(22):
                tm = (t0 + t1) / 2
                ok = self.cam.cam(self.W(tm, z, r))[..., 2] >= .12
                t1 = np.where(ok, tm, t1); t0 = np.where(ok, t0, tm)
            P = np.where(bad[..., None], self.W(t1, z, r), P)
        return self.S(P)

    def vis(self, r):
        return math.acos(min(.999, r / max(self.dh, r + 1e-3)))

    def shade(self, n, amb=.26, k=.62, sky=.08):
        n = np.asarray(n, float)
        lam = max(0., float(n @ self.L))
        return amb + k * lam ** .85 + sky * max(0., n[2])

    def ncyl(self, th):
        a = self.phc + th
        return np.array([math.cos(a), math.sin(a), 0.])

    def col(self, pal, v, j=.03):
        v = float(np.clip(v + self.r.normal(0, j), 0, 1))
        c = plants.pick(pal, np.array([v]))
        L = float(c.mean())
        return jit_color(c, self.r, .002 + .008 * L * L, .012, .014)[0]

    def fill(self, P, col, a=1.0, lab=True):
        polys = [np.asarray(q, float) for q in P] if isinstance(P, list) else [np.asarray(P, float)]
        self.c.fill(polys if len(polys) > 1 else polys[0], col, a, evenodd=len(polys) > 1)
        if lab:
            self.k += 1
            q = [np.round((g - (self.x0, self.y0)) * 8).astype(np.int32) for g in polys]
            cv2.fillPoly(self.lab, q, self.k, cv2.LINE_8, 3)

    def line(self, P, w, col, a=1.0, taper=(.2, .2), seed=None, ink=False):
        """ink=True: forged iron, a steady line kept out of the gouache pass"""
        P = np.asarray(P, float)
        sd = self.k if seed is None else seed
        if ink:
            self.c.line(P, w, col, taper, .06, seed=sd, tremor=.08, alpha=a)
            R = ribbon(P, w + 1.5, taper, .06, sd, .08)
            if R is not None:
                cv2.fillPoly(self.ink, [np.round((R - (self.x0, self.y0)) * 8).astype(np.int32)], 1.0, cv2.LINE_AA, 3)
        else:
            self.c.line(P, w, col, taper, .3, seed=sd, alpha=a)

    # --- cylindrical masonry
    def courses(self, R, z0, z1, pal, hrow=(.42, .6), wr=(1.4, 2.6), vadd=lambda th, z: 0., gap=.02, jit=.035, skip=None, edge=True):
        r = self.r
        z = z0
        while z < z1 - .05:
            h = min(r.uniform(*hrow), z1 - z)
            if z1 - (z + h) < hrow[0] * .5: h = z1 - z
            rr = R(z + h / 2)
            lim = self.vis(rr) + .02
            th = -lim - r.uniform(0, .3)
            rowv = r.normal(0, .02)
            while th < lim:
                dth = h * r.uniform(*wr) / rr
                a, b = max(th, -lim), min(th + dth, lim)
                th += dth
                if b - a < .01: continue
                if skip is not None and skip((a + b) / 2, z + h / 2): continue
                ga = gap / rr
                g = gap
                m1, m2 = a + (b - a) * r.uniform(.3, .45), a + (b - a) * r.uniform(.55, .7)
                wv = lambda zz: zz + r.normal(0, .012)
                q = [(a + ga, wv(z + g)), (m1, wv(z + g)), (m2, wv(z + g)), (b - ga, wv(z + g)), (b - ga, wv(z + h * .5)),
                     (b - ga, wv(z + h - g)), (m2, wv(z + h - g)), (m1, wv(z + h - g)), (a + ga, wv(z + h - g)), (a + ga, wv(z + h * .5))]
                P = np.array([self.T(t, zz, R(zz)) for t, zz in q])
                mth = (a + b) / 2
                sh0 = self.shade(self.ncyl(mth), amb=.16, k=.80)
                v = sh0 + vadd(mth, z + h / 2) + rowv + r.normal(0, jit * 1.5)
                if r.random() < .08: v += r.choice([-.09, .08])
                c = self.col(pal, v, .008)
                u = r.random()
                if u < .10: c = c * np.array([1.04, .99, .965], f32)          # a stone from another quarry
                elif u < .20: c = c * np.array([.965, 1.0, 1.03], f32)
                lit = float(np.clip((sh0 - .3) / .5, -1, 1))
                c = c * (np.array([1.035, 1.0, .955], f32) if lit > 0 else np.array([1.0, .975, 1.04], f32)) ** abs(lit)   # warm in the light, violet in the shade
                self.fill(spl(P, closed=True, corners=(0, 3, 5, 8), n=3), np.clip(c, 0, 1))
                if self.pxm > 9 and r.random() < .55:          # the lower joint in shadow: the stone stands proud of its mortar
                    e = np.array([self.T(a + ga, z + g * 1.5, R(z)), self.T(m1, z + g * 1.3, R(z)), self.T(b - ga, z + g * 1.6, R(z))])
                    self.line(e, max(.5, self.pxm * .03), self.col(pal, max(0, v - .3), .02), r.uniform(.35, .7))
                lv = self.shade(self.ncyl(mth)) - .26
                if edge and lv > .12 and r.random() < .7:     # worn lit arris on the upper edge
                    e = np.array([self.T(a + ga * 2, z + h - g * 2, R(z + h)), self.T(m1, z + h - g * 1.5, R(z + h)), self.T(m2, z + h - g * 1.8, R(z + h))])
                    self.line(e, r.uniform(.5, 1.0) * max(.6, self.pxm / 22), self.col(pal, min(1, v + .12), .02), r.uniform(.35, .7))
            z += h

    def shell(self, R, z0, z1, pal, v=.0, nth=36, nz=12, vadd=lambda th, z: 0.):
        lim = self.vis(R((z0 + z1) / 2)) + .02
        ths = np.linspace(-lim, lim, nth); zs = np.linspace(z0, z1, nz)
        for a, b in zip(ths[:-1], ths[1:]):
            for u, w_ in zip(zs[:-1], zs[1:]):
                q = np.array([self.T(a - .004, u, R(u)), self.T(b + .004, u, R(u)), self.T(b + .004, w_ + .02, R(w_)), self.T(a - .004, w_ + .02, R(w_))])
                vv = self.shade(self.ncyl((a + b) / 2)) + v + vadd((a + b) / 2, (u + w_) / 2)
                self.c.fill(q, self.col(pal, vv, .005))

    def ring(self, z, r, n=48, lim=None):
        lim = self.vis(r) if lim is None else lim
        return np.array([self.T(t, z, r) for t in np.linspace(-lim, lim, n)])

    def disc_ring(self, z, r0, r1, n=72):
        """annulus on a horizontal plane (all around), as an even-odd polygon pair"""
        t = np.linspace(-math.pi, math.pi, n, endpoint=False)
        return [self.T(t, z, r1), self.T(t, z, r0)]


def _box(cam, at, house):
    pts = []
    A = np.asarray(at, float)
    for z in (-1.0, 8, HEIGHT + .3):
        for a in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            pts.append(A + (3.4 * math.cos(a), 3.4 * math.sin(a), z))
    if house:
        for dx in (-3.2, 3.2):
            for dy in (-2.2, 2.2):
                for z in (-.5, 5.2):
                    pts.append(A + (HOUSE_AT[0] + dx, HOUSE_AT[1] + dy, z))
    P, z = cam.project(np.array(pts))
    P = P[z > .1]
    if len(P) == 0: return None
    x0, y0 = np.floor(P.min(0)).astype(int) - 24; x1, y1 = np.ceil(P.max(0)).astype(int) + 24
    x0, y0 = max(x0, -64), max(y0, -64); x1, y1 = min(x1, cam.w + 64), min(y1, cam.h + 64)
    if x1 - x0 < 8 or y1 - y0 < 8: return None
    return x0, y0, x1, y1


def paint_tower(cam, palette='night', lamp=1.0, at=(0, 0, 0), light=None, seed=7, house=True, rail='all', masks=False, gouache=True, top_only=False, lens=True,
                snow=0.0):
    pal = PAL[palette] if isinstance(palette, str) else palette
    if light is None:
        light = -cam.R[0] * .55 + (-cam.R[1]) * .55 - cam.R[2] * .25
        light = light + np.array([0, 0, .25])
    box = _box(cam, at, house)
    out = np.zeros((cam.h, cam.w, 4), f32)
    if box is None:
        return (out, dict(glass=np.zeros((cam.h, cam.w), f32), lamp=lamp_px(cam, at), r=lamp_radius_px(cam, at), box=None)) if masks else out
    p = _P(cam, at, pal, light, seed, box)
    p.top_only = top_only
    p.lens_on = lens
    p.snow = float(snow)
    if snow > 0:
        p.rs = np.random.default_rng(seed + 977)       # snow draws its own dice: the stones stay the same with or without it
    if top_only: p.pxm = float(cam.scale(p.A + (0, 0, Z_LAMP)))
    hp = np.asarray(at, float) + (HOUSE_AT[0], HOUSE_AT[1], 0)
    house_front = house and np.linalg.norm(cam.eye[:2] - hp[:2]) < np.linalg.norm(cam.eye[:2] - p.A[:2])
    if house and not house_front: _house(p, lamp)
    _tower(p, lamp, rail)
    if house and house_front: _house(p, lamp)
    rgba = p.c.rgba()
    a = rgba[..., 3]
    col = rgba[..., :3] / np.maximum(a[..., None], 1e-4)
    if gouache and p.pxm > 6:
        hw = max(1.2, min(4.5, p.pxm * .09))
        g = repaint(col, (hw * 1.6, hw * .8), seed=seed + 3, lab=p.lab, mask=((a > .5) & (p.glass < .05) & (p.ink < .05)).astype(f32), thr=(0, .012), density=.9, aspect=2.6,
                    jit=(.004, .012, .014), op=.55, dry=.2, curve=.25, bristle=.05)
        g = mottle(g, .012, seed + 5, .003, scales=(40, 14, 5))
        keep = np.clip(1 - cv2.GaussianBlur(np.maximum(p.glass, p.ink), (0, 0), 1.0) * 1.5, 0, 1)[..., None]
        col = np.where((a > .02)[..., None], g * keep + col * (1 - keep), col)
    if p.pxm > 30:
        col = _close_finish(p, col, a)
    rgba = np.dstack([col * a[..., None], a])
    x0, y0 = p.x0, p.y0
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(cam.w, x0 + p.w), min(cam.h, y0 + p.h)
    out[Y0:Y1, X0:X1] = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if not masks: return out
    gm = np.zeros((cam.h, cam.w), f32)
    gm[Y0:Y1, X0:X1] = p.glass[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    im = np.zeros((cam.h, cam.w), f32)
    im[Y0:Y1, X0:X1] = p.ink[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    return out, dict(glass=gm, ink=im, lamp=lamp_px(cam, at), r=lamp_radius_px(cam, at), box=(X0, Y0, X1, Y1))


# ------------------------------------------------------------------ the tower
def _tower(p, lamp, rail):
    if p.top_only:
        _top(p, lamp)
        return
    r = p.r; pal = p.pal; c = p.c
    st, red = pal['stone'], pal['red']
    px = p.pxm

    def grime(th, z):          # salt and weather: darker toward the base and under the gallery
        return -.10 * smooth(2.6, 0.4, z) - .13 * smooth(13.6, 14.9, z) + .03 * math.sin(th * 3 + z * .7) * 0

    win = [(-.35, 3.2), (.42, 8.6), (-.15, 13.2)]        # stair windows (theta, z0); h 1.0, w .55
    door_th = math.atan2(HOUSE_AT[1], HOUSE_AT[0]) - p.phc
    door_th = (door_th + math.pi) % (2 * math.pi) - math.pi

    # plinth: big rough blocks
    Rp = lambda z: 3.25 - .08 * z
    p.shell(Rp, -.6, Z_PLINTH + .02, st, -.24)
    p.courses(Rp, -.6, Z_PLINTH, st, hrow=(.42, .55), wr=(1.6, 2.8), vadd=lambda t, z: -.22, gap=.035, jit=.05)
    # plinth top lip
    lim = p.vis(3.2)
    top = np.vstack([p.ring(Z_PLINTH + .06, 3.22), p.ring(Z_PLINTH - .08, 3.2)[::-1]])
    p.fill(top, p.col(st, p.shade(np.array([0, 0, 1.])) - .05, .01))
    if p.snow: _snow_ring(p, Z_PLINTH + .06, 3.22, .16)
    # shaft
    def band_of(z):
        return any(a - .02 <= z <= b + .02 for a, b in BANDS)
    p.shell(R_shaft, Z_PLINTH, Z_SHAFT, st, -.07, vadd=grime)
    for a, b in BANDS:
        p.shell(R_shaft, a, b, red, -.05)
    zs = [Z_PLINTH] + sorted([q for ab in BANDS for q in ab]) + [Z_SHAFT]
    for k, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
        isred = k % 2 == 1
        p.courses(R_shaft, z0, z1, red if isred else st, hrow=(.44, .6), wr=(1.5, 2.7), vadd=grime, gap=.016 if not isred else .02, jit=.03)
    _weather(p, win)
    # rust streaks running down from the gallery, salt bloom near the base
    for _ in range(int(26 * min(1, px / 12) + 8)):
        th = r.uniform(-p.vis(2.2) * .95, p.vis(2.2) * .95); L = r.uniform(.8, 4.5); z1 = Z_SHAFT - r.uniform(0, .3)
        q = np.array([p.T(th + r.normal(0, .002) * k, z1 - L * k / 4, R_shaft(z1 - L * k / 4) + .01) for k in range(5)])
        p.line(q, max(.6, px * r.uniform(.03, .08)), rgb(pal['rust']), r.uniform(.10, .26), (.05, .8))
    for _ in range(int(30 * min(1, px / 12) + 6)):
        th = r.uniform(-p.vis(2.8) * .95, p.vis(2.8) * .95); z0 = Z_PLINTH + r.uniform(0, .5); L = r.uniform(.5, 2.4)
        q = np.array([p.T(th, z0 + L * k / 4, R_shaft(z0 + L * k / 4) + .01) for k in range(5)])
        p.line(q, max(.6, px * r.uniform(.05, .12)), rgb(pal['grime']), r.uniform(.08, .2), (.6, .05))
    # stair windows and the door
    for th, z0 in win:
        _opening(p, th, z0, .55, 1.0, lamp=0)
    if abs(door_th) < p.vis(2.85) * .85:
        _opening(p, door_th, Z_PLINTH, .95, 2.05, lamp=0, door=True)
    # limb rim on the key-light side
    for s in (-1, 1):
        th = s * p.vis(R_shaft(8)) * .985
        if p.shade(p.ncyl(th)) - .26 > .25:
            z = Z_PLINTH
            while z < Z_SHAFT - .2:
                hh = r.uniform(.5, 1.8); zz = np.linspace(z, min(Z_SHAFT, z + hh), 4)
                if r.random() < .8:
                    q = np.array([p.T(th, u, R_shaft(u)) for u in zz])
                    vv = p.shade(p.ncyl(th)) + .15
                    p.line(q, max(.8, px * .06) * r.uniform(.7, 1.2), p.col(red if band_of(z + hh / 2) else st, min(1, vv), .02), r.uniform(.6, .95))
                z += hh + r.uniform(.05, .2)
    # cornice: corbels under the gallery
    lim = p.vis(2.1)
    shadow = np.vstack([p.ring(Z_SHAFT + .02, R_shaft(Z_SHAFT)), p.ring(Z_SHAFT - .55, R_shaft(Z_SHAFT - .55))[::-1]])
    c.fill(shadow, rgb(pal['stone'][0]), .45)
    p.fill(np.vstack([p.ring(Z_CORN, 2.25), p.ring(Z_SHAFT - .02, R_shaft(Z_SHAFT))[::-1]]), p.col(st, p.shade(np.array([0, 0, -1.])) + .02, .01))
    nC = 22
    for k in range(nC):
        th = -math.pi + 2 * math.pi * (k + .5) / nC
        th = (th + math.pi) % (2 * math.pi) - math.pi
        if abs(th) > p.vis(2.6) * .98: continue
        w = .26 / 2.4
        face = np.array([p.T(th - w, Z_CORN, 2.78), p.T(th + w, Z_CORN, 2.78), p.T(th + w, Z_CORN - .22, 2.7), p.T(th + w * .9, Z_SHAFT + .02, 2.12),
                         p.T(th - w * .9, Z_SHAFT + .02, 2.12), p.T(th - w, Z_CORN - .22, 2.7)])
        v = p.shade(p.ncyl(th) * .7 + np.array([0, 0, -.7])) + .04
        p.fill(spl(face, closed=True, corners=(0, 1, 3, 4), n=3), p.col(st, v, .03))
        side = 1 if float(p.ncyl(th + .3) @ p.L) < float(p.ncyl(th - .3) @ p.L) else -1
        e = face[[1, 2, 3]] if side > 0 else face[[0, 5, 4]]
        p.line(e, max(.7, px * .05), p.col(st, max(0, v - .2), .02), .6)
    # gallery deck: underside, top (when seen from above), edge
    if p.ez < Z_CORN:
        p.fill(p.disc_ring(Z_CORN, 2.2, R_DECK), p.col(st, .2, .01))
        for k in range(nC):           # the corbel ends against the soffit
            pass
    edge_lit = lambda th: p.shade(p.ncyl(th))
    if p.ez > Z_DECK:
        t = np.linspace(-math.pi, math.pi, 90, endpoint=False)
        p.fill(p.T(t, Z_DECK, R_DECK), p.col(st, p.shade(np.array([0, 0, 1.])) - .02, .01))
        # flagstones on the deck
        nf = 28
        for k in range(nf):
            a0 = -math.pi + 2 * math.pi * k / nf + r.normal(0, .02); a1 = a0 + 2 * math.pi / nf
            for (r0, r1) in ((1.55, 2.2), (2.2, R_DECK - .03)):
                q = np.array([p.T(a0 + .006, Z_DECK + .003, r0 + .02), p.T(a1 - .006, Z_DECK + .003, r0 + .02), p.T(a1 - .006, Z_DECK + .003, r1 - .02), p.T(a0 + .006, Z_DECK + .003, r1 - .02)])
                p.fill(q, p.col(st, p.shade(np.array([0, 0, 1.])) - .04 + r.normal(0, .04), .01))
    ths = np.linspace(-p.vis(R_DECK), p.vis(R_DECK), 60)
    for a, b in zip(ths[:-1:2], ths[2::2]):
        q = np.array([p.T(a, Z_CORN, R_DECK), p.T(b, Z_CORN, R_DECK), p.T(b, Z_DECK, R_DECK), p.T(a, Z_DECK, R_DECK)])
        p.fill(q, p.col(st, edge_lit((a + b) / 2) + .04, .02))
    p.line(p.ring(Z_DECK, R_DECK + .01), max(.8, px * .05), p.col(st, .95, .01), .7)
    if p.snow: _snow_ring(p, Z_DECK, R_DECK + .02, .20, top=p.ez > Z_DECK)
    # railing, far half
    if rail != 'none':
        _railing(p, back=True)
    _top(p, lamp)
    if rail == 'all':
        _railing(p, back=False)


def _close_finish(p, col, a):
    """seen close: the glass gets layered reflections (dry diagonal sweeps of sky, a few bright glints), and the
    copper gets verdigris strokes running down the gores, pale where rain has washed it, dark in the seams"""
    r = np.random.default_rng(57); pal = p.pal
    h, w = col.shape[:2]
    cv = Canvas(img=col, h=h, w=w)
    g = (p.panes > .6).astype(f32) * (p.glass > .6) * (p.ink < .05)
    rg = p.ring(Z_LWALL + .03, R_GLASS, 60) - (p.x0, p.y0)
    o = np.argsort(rg[:, 0])
    ylim = np.interp(np.arange(w), rg[o, 0], rg[o, 1], left=-1, right=-1)
    g = g * (np.arange(h)[:, None] < ylim[None]) * (ylim[None] > 0)
    g = cv2.erode(g, np.ones((9, 9), np.uint8))
    calm = getattr(p, 'top_only', False)      # seen close in clear weather: fewer, broader, softer sweeps (never rain)
    n = int(g.sum() / (12000 if calm else 3200))
    if n > 5:
        x, y = scatter_mask(g, n, r)
        sky = rgb(pal['sky']); hi = mix(sky, rgb('#ffffff'), .45)
        c = np.where((r.random((n, 1)) < .25), hi, mix(sky, rgb(pal['glass']), r.uniform(0, .5, (n, 1)).astype(f32)))
        an = np.full(n, -1.05) + r.normal(0, .08, n)
        L = p.pxm * r.uniform(.15, .55, n)
        if calm:
            cv.strokes(arcs(x, y, an + .35, L * .7, r.normal(0, .1, n)), p.pxm * r.uniform(.06, .12, n), np.clip(c, 0, 1), op=r.uniform(.03, .07, n), dry=r.uniform(.3, .7, n), seed=5, shape='flat', bristle=.04)
        else:
            cv.strokes(arcs(x, y, an, L * 1.6, r.normal(0, .1, n)), p.pxm * r.uniform(.02, .06, n), np.clip(c, 0, 1), op=r.uniform(.04, .13, n), dry=r.uniform(.6, 1.3, n), seed=5, shape='flat', bristle=.06)
    d = (p.domem > .6).astype(f32) * (p.ink < .05)
    n = int(d.sum() / 160)
    if n > 5 and hasattr(p, 'dome_top'):
        x, y = scatter_mask(d, n, r)
        tx, ty = p.dome_top[0] - p.x0, p.dome_top[1] - p.y0
        an = np.arctan2(y - ty, x - tx) + r.normal(0, .05, n)
        base = col[np.clip(y.astype(int), 0, h - 1), np.clip(x.astype(int), 0, w - 1)]
        k = r.random((n, 1))
        verd = np.where(k < .3, mix(rgb(pal['copper'][5]), rgb('#d8ecd8'), .2), np.where(k < .45, rgb(pal['copper'][1]), base * (1 + r.normal(0, .05, (n, 1)))))
        cv.strokes(arcs(x, y, an, p.pxm * r.uniform(.08, .35, n), r.normal(0, .1, n)), p.pxm * r.uniform(.01, .03, n), np.clip(mix(base, verd, .55), 0, 1),
                   op=r.uniform(.25, .6, n), dry=r.uniform(.2, .9, n), seed=9, shape='flat', bristle=.07)
    return cv.img


def _top(p, lamp):
    """lantern wall, glass lantern with its lens, dome"""
    r = p.r; pal = p.pal; c = p.c
    st = pal['stone']; px = p.pxm
    # lantern wall (low drum, iron plates with a little door)
    Rl = lambda z: 1.6
    plate = [pal['iron'], mix(rgb(pal['iron']), rgb(st[2]), .5), pal['iron_hi'], st[3]]
    p.shell(Rl, Z_DECK, Z_LWALL, plate, -.1)
    nP = 10
    for k in range(nP):
        a0 = -math.pi + 2 * math.pi * k / nP + .1; a1 = a0 + 2 * math.pi / nP
        a0, a1 = max(a0, -p.vis(1.6)), min(a1, p.vis(1.6))
        if a1 - a0 < .02: continue
        v = p.shade(p.ncyl((a0 + a1) / 2)) - .1
        q = np.array([p.T(a0 + .012, Z_DECK + .04, 1.61), p.T(a1 - .012, Z_DECK + .04, 1.61), p.T(a1 - .012, Z_LWALL - .04, 1.61), p.T(a0 + .012, Z_LWALL - .04, 1.61)])
        p.fill(q, p.col(plate, v * .8, .02))
        if p.pxm > 60:
            for zz in (Z_DECK + .1, Z_LWALL - .1):
                for u in np.linspace(a0 + .05, a1 - .05, 5):
                    x, y = p.T(u, zz, 1.62); rr = max(.8, p.pxm * .01)
                    tt = np.linspace(0, 2 * math.pi, 10)
                    c.fill(np.c_[x + rr * np.cos(tt), y + rr * np.sin(tt)], p.col(plate, min(1, v * .8 + .2), .02), .8)
        p.line(np.array([p.T(a0 + .006, Z_DECK + .03, 1.615), p.T(a0 + .006, Z_LWALL - .03, 1.615)]), max(.6, p.pxm * .012), rgb(pal['iron']), .8, (0, 0), ink=True)
    dth = math.radians(150) - p.phc        # a low iron door to the gallery
    dth = (dth + math.pi) % (2 * math.pi) - math.pi
    if abs(dth) < p.vis(1.6) * .8:
        q = np.array([p.T(dth - .17, Z_DECK + .02, 1.62), p.T(dth + .17, Z_DECK + .02, 1.62), p.T(dth + .17, Z_LWALL + .25, 1.62), p.T(dth - .17, Z_LWALL + .25, 1.62)])
        p.fill(q, p.col(plate, .2, .01))
        p.line(q[[0, 3, 2, 1]], max(.6, p.pxm * .015), rgb(pal['iron']), .9, (0, 0), ink=True)
    p.line(p.ring(Z_LWALL - .02, 1.63), max(.8, p.pxm * .03), p.col(plate, .7, .02), .8, (0, 0), ink=True)
    # lantern glass
    _lantern(p, lamp)
    # dome
    _dome(p)
    if getattr(p, 'snow', 0): _snow_dome(p)


def _weather(p, win):
    """moss in the damp places (the foot, the lips of the bands, under the windows), and water stains below the sills"""
    r = np.random.default_rng(91); pal = p.pal
    moss = [mix(rgb(pal['grime']), rgb(pal['stone'][1]), .4), rgb(pal['grime']), mix(rgb(pal['grime']), rgb('#6a8a5a'), .25)]
    sites = [(Z_PLINTH + .1, .9, 70), (BANDS[0][0] - .05, .25, 30), (BANDS[1][0] - .05, .25, 30)]
    for th0, z0 in win: sites.append(('w', th0, z0))
    for s_ in sites:
        if s_[0] == 'w':
            _, th0, z0 = s_
            n = 26; th = th0 + r.normal(0, .07, n); zz = z0 - np.abs(r.normal(0, .7, n))
        else:
            z0, spread, n = s_
            lim = p.vis(R_shaft(z0)) * .97
            th = r.uniform(-lim, lim, n); zz = z0 + np.abs(r.normal(0, spread, n))
        for t, z in zip(th, zz):
            if abs(t) > p.vis(R_shaft(z)) * .97: continue
            x, y = p.T(t, z, R_shaft(z) + .01)
            sz = max(.8, p.pxm * r.uniform(.08, .22))
            P = arcs(np.array([x]), np.array([y]), np.array([r.uniform(0, 3.1)]), sz * 1.6, .6, K=3)[0]
            c = moss[r.integers(3)] * (1 + r.normal(0, .06))
            p.c.fill(np.vstack([P + [0, -sz * .35], P[::-1] + [0, sz * .35]]), np.clip(c, 0, 1), r.uniform(.35, .75))
    # water stains: long pale-dark streaks from the windows and the gallery drip
    for th0, z0 in win:
        for _ in range(4):
            t = th0 + r.normal(0, .05); L = r.uniform(1.2, 3.2)
            q = np.array([p.T(t + r.normal(0, .003) * k, z0 - .15 - L * k / 4, R_shaft(z0 - L * k / 4) + .01) for k in range(5)])
            p.line(q, max(.6, p.pxm * r.uniform(.04, .09)), rgb(pal['grime']), r.uniform(.15, .3), (.05, .8))


def _opening(p, th, z0, w, h, lamp=0., door=False):
    r = p.r; pal = p.pal; st = pal['stone']
    R = R_shaft(z0 + h / 2)
    def arch(dr, grow=0.):
        pts = []
        a = w / 2 + grow
        hs = h - w / 2
        pts += [(-a, -grow), (-a, hs)]
        for t in np.linspace(math.pi, 0, 9)[1:-1]:
            pts.append((a * math.cos(t), hs + (w / 2 + grow) * math.sin(t)))
        pts += [(a, hs), (a, -grow)]
        return np.array([p.T(th + u / R, z0 + v, R + dr) for u, v in pts])
    lv = p.shade(p.ncyl(th))
    # trim stones
    hs = h - w / 2
    for j in range(7):
        t0, t1 = math.pi * j / 7, math.pi * (j + 1) / 7
        q = []
        for t, e in ((t0, 0), (t1, 0), (t1, .22), (t0, .22)):
            q.append(((w / 2 + e) * math.cos(t), hs + (w / 2 + e) * math.sin(t)))
        P = np.array([p.T(th + u / R, z0 + v, R + .02) for u, v in q])
        p.fill(P, p.col(st, lv + .08, .03))
    o = arch(0.0); i = arch(-.3, -.04)
    p.fill(o, p.col(st, .12 + .1 * lv, .01))
    p.fill(i, rgb(pal['door']) if door else rgb(pal['glass']))
    if door:
        for k in range(1, 4):
            u = -w / 2 + w * k / 4
            P = np.array([p.T(th + u / R, z0 + .05, R - .29), p.T(th + u / R, z0 + h - .3, R - .29)])
            p.line(P, max(.6, p.pxm * .03), mix(rgb(pal['door']), rgb('#000000'), .35), .6)
    else:
        P = np.array([p.T(th, z0 + .05, R - .29), p.T(th, z0 + h - .1, R - .29)])
        p.line(P, max(.6, p.pxm * .03), rgb(pal['iron']), .8)
    sill = np.array([p.T(th + u / R, z0 + v, R + .1) for u, v in ((-w / 2 - .12, 0), (w / 2 + .12, 0), (w / 2 + .1, -.14), (-w / 2 - .1, -.14))])
    p.fill(sill, p.col(st, lv + .12, .02))


def _lantern(p, lamp):
    r = p.r; pal = p.pal; c = p.c
    warm = rgb(pal['warm'])
    lim = p.vis(R_GLASS)
    # interior seen through the glass: sky through the far panes, darker toward the floor
    sil = np.vstack([p.ring(Z_LWALL, R_GLASS, 40), p.ring(Z_GLASS, R_GLASS, 40)[::-1]])
    p.fill(sil, rgb(pal['glass']))
    gl = np.zeros((p.h * 2, p.w * 2), np.uint8)
    cv2.fillPoly(gl, [np.round((sil - (p.x0, p.y0)) * 2 * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    p.glass = np.maximum(p.glass, cv2.resize(gl.astype(f32) / 255, (p.w, p.h), interpolation=cv2.INTER_AREA))
    c.clip(sil)
    # far panes: sky tint varying pane to pane
    for k in range(NSIDE):
        a0 = -math.pi + 2 * math.pi * k / NSIDE + .5 * 2 * math.pi / NSIDE; a1 = a0 + 2 * math.pi / NSIDE
        q = np.array([p.T(a0, Z_LWALL, R_GLASS), p.T(a1, Z_LWALL, R_GLASS), p.T(a1, Z_GLASS, R_GLASS), p.T(a0, Z_GLASS, R_GLASS)])
        cc = mix(rgb(pal['glass']), rgb(pal['sky']), r.uniform(.15, .55) * pal.get('see', 1.))
        c.fill(q, cc, .5)
    # lamp light inside: a soft warm bloom in the room
    if lamp > 0:
        cx, cy = p.S(lamp_world(p.A)); rp = R_GLASS * p.pxm
        t = np.linspace(0, 2 * math.pi, 48)
        for gg in np.linspace(1, 0, 14):
            rr = rp * (.3 + 1.6 * (1 - gg))
            c.fill(np.c_[cx + rr * np.cos(t), cy + rr * .95 * np.sin(t)], mix(warm, rgb('#fff0c8'), gg ** 2), (.07 + .07 * gg) * lamp * pal.get('bloom', 1.) ** (1 - gg * .5))
    if getattr(p, 'lens_on', True): _lens(p, lamp)
    c.unclip()
    # near panes: reflections, mullions, glazing bar
    for k in range(NSIDE):
        a0 = -math.pi + 2 * math.pi * k / NSIDE; a1 = a0 + 2 * math.pi / NSIDE
        a0c, a1c = max(a0, -lim), min(a1, lim)
        if a1c - a0c < .02: continue
        q = np.array([p.T(a0c, Z_LWALL, R_GLASS), p.T(a1c, Z_LWALL, R_GLASS), p.T(a1c, Z_GLASS, R_GLASS), p.T(a0c, Z_GLASS, R_GLASS)])
        cv2.fillPoly(p.panes, [np.round((q - (p.x0, p.y0)) * 8).astype(np.int32)], 1.0, cv2.LINE_AA, 3)
        refl = max(0., float(p.ncyl((a0c + a1c) / 2) @ p.L))
        c.fill(q, rgb(pal['sky']) * 1.15, (.06 + .18 * refl * r.uniform(.5, 1.3)) * (1 - .6 * lamp))
        zr = Z_GLASS - (Z_GLASS - Z_LWALL) * r.uniform(.3, .5)     # the sky mirrored in the upper glass
        qr = np.array([p.T(a0c, zr + .12, R_GLASS), p.T(a1c, zr, R_GLASS), p.T(a1c, Z_GLASS, R_GLASS), p.T(a0c, Z_GLASS, R_GLASS)])
        c.fill(qr, mix(rgb(pal['sky']), rgb('#ffffff'), .15), (.10 + .22 * refl) * (1 - .4 * lamp) * pal.get('see', 1.) ** -.5 * .6)
        if r.random() < .5:      # a diagonal glint
            u = r.uniform(.2, .6)
            g0 = p.T(a0c + (a1c - a0c) * u, Z_LWALL + .2, R_GLASS + .01); g1 = p.T(a0c + (a1c - a0c) * (u + .25), Z_GLASS - .3, R_GLASS + .01)
            p.line([g0, g1], max(.6, p.pxm * .05), mix(rgb(pal['sky']), rgb('#ffffff'), .4), (.14 + .2 * refl) * (.35 if p.top_only else 1.))
    for k in range(NSIDE):
        a = -math.pi + 2 * math.pi * k / NSIDE
        if abs(a) > lim: continue
        P = np.array([p.T(a, Z_LWALL, R_GLASS + .02), p.T(a, Z_GLASS, R_GLASS + .02)])
        v = p.shade(p.ncyl(a))
        p.line(P, max(.9, p.pxm * .055), rgb(pal['iron']), 1.0, (.0, .0), ink=True)
        if v > .45: p.line(P + [[-max(.6, p.pxm * .02), 0]], max(.5, p.pxm * .018), rgb(pal['iron_hi']), .7, (.1, .1), ink=True)
    p.line(p.ring((Z_LWALL + Z_GLASS) / 2 + .1, R_GLASS + .02, 40), max(.7, p.pxm * .04), rgb(pal['iron']), .9, (0, 0), ink=True)
    p.line(p.ring(Z_LWALL + .02, R_GLASS + .03, 40), max(1.0, p.pxm * .07), rgb(pal['iron']), 1.0, (0, 0), ink=True)
    p.line(p.ring(Z_GLASS - .02, R_GLASS + .03, 40), max(1.0, p.pxm * .07), rgb(pal['iron']), 1.0, (0, 0), ink=True)
    if lamp > 0:          # warm rim the lamp throws on the iron glazing frame
        p.line(p.ring(Z_LWALL + .08, R_GLASS + .04, 40), max(.5, p.pxm * .02), warm, .35 * lamp, (0, 0), ink=True)


def _lens(p, lamp):
    """the Fresnel lens: a drum of bull's-eye panels round the lamp, with stepped rings of glass prisms above and below,
    all held in a brass frame.  Lit, the glass carries the flame's amber; out, the same prisms carry the sky: cool on the
    shade side, warm where the sun or the lamp catches them."""
    r = np.random.default_rng(311); pal = p.pal; c = p.c
    warm = rgb(pal['warm']); brass = rgb('#b08440'); brass_d = rgb('#6a4a2c'); glass = rgb(pal['glass']); sky = rgb(pal['sky'])
    cool = mix(sky, rgb('#bcd0ec'), .5); core = rgb('#fff6e0')
    k = float(lamp)
    belt = (Z_LAMP - .24, Z_LAMP + .24)
    up = [(.58, .10), (.54, .10), (.49, .10), (.43, .09), (.36, .09), (.28, .08)]
    dn = [(.57, .10), (.52, .10), (.45, .09), (.37, .08)]
    rings = []
    z = belt[1]
    for R_, h in up:
        rings.append((z, z + h, R_, 1)); z += h
    ztop = z
    z = belt[0]
    for R_, h in dn:
        rings.append((z - h, z, R_, -1)); z -= h
    zbot = z
    edges = np.linspace(-math.pi, math.pi, 9) + .2
    def side(m):
        """-1 shade side .. +1 lit side of the drum, by the key light"""
        return float(p.ncyl(m) @ p.L)
    def body(m, dzn):
        """glass colour of a panel at angle m, dzn 0 at the lamp .. 1 at the ends"""
        s_ = side(m)
        out_ = mix(glass * .85, cool, .25 + .25 * max(0., -s_)) if s_ < 0 else mix(glass * .9, mix(sky, warm, .35), .2 + .35 * s_)
        lit = mix(mix(rgb('#c8803c'), warm, .6), core, (1 - dzn) ** 2 * .7)
        return mix(out_, lit, k * (1 - .35 * dzn))
    # prism rings: body, a bright upper lip (sky or flame), a dark lower lip
    for (z0, z1, R_, s_dir) in sorted(rings, key=lambda q: -abs((q[0] + q[1]) / 2 - Z_LAMP)):
        lim = p.vis(R_)
        dzn = min(1., abs((z0 + z1) / 2 - Z_LAMP) / (ztop - Z_LAMP))
        for i in range(8):
            a, b = max(edges[i], -lim), min(edges[i + 1], lim)
            if b - a < .02: continue
            m = (a + b) / 2
            q = np.array([p.T(a, z0, R_), p.T(b, z0, R_), p.T(b, z1, R_), p.T(a, z1, R_)])
            cb = body(m, dzn) * (1 + r.normal(0, .025))
            c.fill(q, np.clip(cb, 0, 1.2), .97)
            hl = mix(cool, rgb('#ffffff'), .3) if side(m) < .1 else mix(warm, rgb('#fff2dc'), .5)
            hl = mix(hl, core, k * .6)
            zt = z1 - (z1 - z0) * .28 if s_dir > 0 else z0 + (z1 - z0) * .28
            lip = np.array([p.T(a, zt, R_), p.T(b, zt, R_), p.T(b, z1 if s_dir > 0 else z0, R_), p.T(a, z1 if s_dir > 0 else z0, R_)])
            c.fill(lip, np.clip(hl, 0, 1.2), .55 + .25 * abs(side(m)))
            e = np.array([p.T(a, z0 if s_dir > 0 else z1, R_), p.T(m, z0 if s_dir > 0 else z1, R_), p.T(b, z0 if s_dir > 0 else z1, R_)])
            p.line(e, max(.5, p.pxm * .008), mix(cb, brass_d, .6), .7, (0, 0), ink=True)
        # the step: a thin brass ring at the ring's foot
        zz = z0 if s_dir > 0 else z1
        p.line(p.ring(zz, R_ + .005, 24, lim), max(.6, p.pxm * .012), brass * (.75 + .35 * k), .9, (0, 0), ink=True)
    # the belt: bull's-eye panels
    R_ = .6; lim = p.vis(R_)
    for i in range(8):
        a, b = max(edges[i], -lim), min(edges[i + 1], lim)
        if b - a < .03: continue
        m = (a + b) / 2
        q = np.array([p.T(a, belt[0], R_), p.T(b, belt[0], R_), p.T(b, belt[1], R_), p.T(a, belt[1], R_)])
        c.fill(q, np.clip(body(m, .25), 0, 1.2), .97)
        cx, cy = p.T(m, Z_LAMP, R_ + .01)
        wpx = abs(p.T(b, Z_LAMP, R_)[0] - p.T(a, Z_LAMP, R_)[0]) * .46
        hpx = abs(p.T(m, belt[1], R_)[1] - p.T(m, belt[0], R_)[1]) * .46
        tt = np.linspace(0, 2 * math.pi, 32)
        for j, qq in enumerate((.95, .78, .6, .42)):
            col = mix(body(m, .25 + .15 * j), cool if side(m) < .1 else mix(warm, rgb('#fff2dc'), .4), .35 if j % 2 == 0 else 0.)
            c.fill(np.c_[cx + wpx * qq * np.cos(tt), cy + hpx * qq * np.sin(tt)], np.clip(col * (1.05 if j % 2 else .92), 0, 1.2), .9)
            p.line(np.c_[cx + wpx * qq * np.cos(tt), cy + hpx * qq * np.sin(tt)][:24], max(.5, p.pxm * .007), mix(cool, rgb('#ffffff'), .4) if k < .5 else core, .55, (0, 0), ink=True)
        ctr = core if k > 0 else mix(cool, rgb('#ffffff'), .35) if side(m) < .1 else mix(warm, rgb('#ffffff'), .4)
        c.fill(np.c_[cx + wpx * .22 * np.cos(tt), cy + hpx * .22 * np.sin(tt)], ctr, .85 if k > 0 else .6)
    # brass frame: vertical bars, the belt rims, the crown and the foot
    for e_ in edges:
        if abs(e_) > p.vis(.6): continue
        P = np.array([p.T(e_, z, .6 if belt[0] <= z <= belt[1] else max(.3, .6 - .55 * abs(z - Z_LAMP) / (ztop - Z_LAMP)) + .01) for z in np.linspace(zbot, ztop, 9)])
        p.line(P, max(.6, p.pxm * .02), brass * (.8 + .4 * k), .95, (0, 0), ink=True)
    for z in belt:
        p.line(p.ring(z, .61, 24, p.vis(.61)), max(.7, p.pxm * .026), brass * (.8 + .4 * k), .95, (0, 0), ink=True)
    cap = np.vstack([p.ring(ztop, .28, 16, p.vis(.28)), p.ring(ztop + .1, .12, 16, p.vis(.12))[::-1]])
    c.fill(cap, brass * (.7 + .3 * k), .95)
    q = np.vstack([p.ring(zbot, .3, 12, p.vis(.3)), p.ring(zbot - .1, .12, 12, p.vis(.12)), p.ring(Z_LWALL - .1, .12, 12, p.vis(.12))[::-1]])
    c.fill(q, brass * (.6 + .3 * k), .95)


# ------------------------------------------------------------------ the turning optic (seen close)
def _lens_profile():
    """the lens drum, bottom to top: [(z0, z1, radius)], the belt (bull's-eye) in the middle"""
    belt = (Z_LAMP - .24, Z_LAMP + .24)
    up = [(.58, .10), (.54, .10), (.49, .10), (.43, .09), (.36, .09), (.28, .08)]
    dn = [(.57, .10), (.52, .10), (.45, .09), (.37, .08)]
    out = [(belt[0], belt[1], .6)]
    z = belt[1]
    for R_, h in up:
        out.append((z, z + h, R_)); z += h
    z = belt[0]
    for R_, h in dn:
        out.insert(0, (z - h, z, R_)); z -= h
    return out


def paint_lens(cam, palette='dawn', lamp=1.0, at=(0, 0, 0), az=0.0, light=None, seed=311):
    """the Fresnel optic alone, turned to world azimuth `az` (rad; beam 1 = the axis of bull's-eye panel 1, beam 2 =
    az + pi), for a shot that sees the lantern close and turns the lens every frame.  Two bull's-eye panels, each half
    the drum, concentric prism rings round their centres; the rings and the brass frame turn with them.
    -> (RGBA premultiplied, (x0, y0)) a small layer clipped to the lantern glass, to lay inside the glass of a
    paint_tower(..., lens=False) plate (masks['glass'] minus masks['ink'] is where it shows)."""
    pal = PAL[palette] if isinstance(palette, str) else palette
    if light is None:
        light = -cam.R[0] * .55 + (-cam.R[1]) * .55 - cam.R[2] * .25 + np.array([0, 0, .25])
    A = np.asarray(at, float)
    pts = [A + (R_GLASS * math.cos(a), R_GLASS * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False) for z in (Z_LWALL, Z_GLASS)]
    P, z = cam.project(np.array(pts))
    if (z < .2).any(): return np.zeros((1, 1, 4), f32), (0, 0)
    x0, y0 = np.floor(P.min(0)).astype(int) - 4; x1, y1 = np.ceil(P.max(0)).astype(int) + 4
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, cam.w), min(y1, cam.h)
    if x1 - x0 < 4 or y1 - y0 < 4: return np.zeros((1, 1, 4), f32), (0, 0)
    p = _P(cam, at, pal, light, seed, (x0, y0, x1, y1))
    p.pxm = float(cam.scale(A + (0, 0, Z_LAMP)))
    sil = np.vstack([p.ring(Z_LWALL, R_GLASS, 40), p.ring(Z_GLASS, R_GLASS, 40)[::-1]])
    p.c.clip(sil)
    _lens2(p, lamp, az)
    p.c.unclip()
    return p.c.rgba(), (x0, y0)


def _lens2(p, lamp, az):
    r = np.random.default_rng(311); pal = p.pal; c = p.c
    warm = rgb(pal['warm']); brass = rgb('#b08440'); brass_d = rgb('#6a4a2c'); glass = rgb(pal['glass']); sky = rgb(pal['sky'])
    cool = mix(sky, rgb('#bcd0ec'), .5); core = rgb('#fff6e0')
    k = float(lamp)
    prof = _lens_profile()
    zbot, ztop = prof[0][0], prof[-1][1]
    Rz = lambda z: next((R_ for (a, b, R_) in prof if a - 1e-6 <= z <= b + 1e-6), prof[0][2] if z < zbot else prof[-1][2])
    wrap = lambda t: (t + math.pi) % (2 * math.pi) - math.pi
    th_c = [wrap(az + j * math.pi - p.phc) for j in (0, 1)]          # the two panel axes, from the camera direction

    def side(m):
        return float(p.ncyl(m) @ p.L)

    def facing(m):
        """1 where a panel's axis looks straight at us .. 0 side-on: a lit panel flashes as it turns to us"""
        return max(0., math.cos(min(abs(wrap(m - t)) for t in th_c)))

    def body(m, dzn):
        s_ = side(m)
        out_ = mix(glass * .85, cool, .25 + .25 * max(0., -s_)) if s_ < 0 else mix(glass * .9, mix(sky, warm, .35), .2 + .35 * s_)
        lit = mix(mix(rgb('#b0602a'), warm, .45), core, (1 - dzn) ** 2 * (.12 + .6 * facing(m) ** 4))
        return mix(out_, lit, k * (1 - .35 * dzn))

    # the drum: each step of the profile in narrow slices, a bright lip (sky or flame) and a dark foot on each step
    for (z0, z1, R_) in sorted(prof, key=lambda q: -abs((q[0] + q[1]) / 2 - Z_LAMP)):
        lim = p.vis(R_)
        dzn = min(1., abs((z0 + z1) / 2 - Z_LAMP) / (ztop - Z_LAMP))
        ths = np.linspace(-lim, lim, 15)
        belt = R_ == .6
        for a, b in zip(ths[:-1], ths[1:]):
            m = (a + b) / 2
            q = np.array([p.T(a - .003, z0, R_), p.T(b + .003, z0, R_), p.T(b + .003, z1, R_), p.T(a - .003, z1, R_)])
            cb = body(m, .25 if belt else dzn)
            c.fill(q, np.clip(cb, 0, 1.2), .97)
            if not belt:
                hl = mix(cool, rgb('#ffffff'), .3) if side(m) < .1 else mix(warm, rgb('#fff2dc'), .5)
                hl = mix(hl, core, k * .6)
                up_ = (z0 + z1) / 2 > Z_LAMP
                zt = z1 - (z1 - z0) * .28 if up_ else z0 + (z1 - z0) * .28
                ze = z1 if up_ else z0
                c.fill(np.array([p.T(a, zt, R_), p.T(b, zt, R_), p.T(b, ze, R_), p.T(a, ze, R_)]), np.clip(hl, 0, 1.2), .45 + .25 * abs(side(m)))
        if not belt:
            zz = z0 if (z0 + z1) / 2 > Z_LAMP else z1
            p.line(p.ring(zz, R_ + .005, 24, lim), max(.6, p.pxm * .012), brass * (.75 + .35 * k), .9, (0, 0), ink=True)
    # the bull's-eyes: concentric rings round each panel's axis, running on over the prism steps above and below
    for j, tc in enumerate(th_c):
        for i, rho in enumerate((.05, .11, .18, .26, .35, .45, .56, .68, .80)):
            ph = np.linspace(0, 2 * math.pi, 97)
            zz = Z_LAMP + rho * np.sin(ph)
            ok = (zz > zbot + .01) & (zz < ztop - .01)
            RR = np.array([Rz(z_) for z_ in zz])
            th = tc + rho * np.cos(ph) / .6
            ok &= np.abs(wrap(th - tc)) < math.pi / 2 - .02
            ok &= np.abs(wrap(th)) < np.array([p.vis(R_) for R_ in RR]) - .01
            if ok.sum() < 3: continue
            idx = np.nonzero(ok)[0]
            runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
            if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == len(ph) - 1:
                runs = [np.r_[runs[-1], runs[0]]] + runs[1:-1]
            for run in runs:
                if len(run) < 3: continue
                Pp = np.array([p.T(wrap(th[q]), zz[q], RR[q] + .004) for q in run])
                m = wrap(th[run[len(run) // 2]])
                hi = mix(cool, rgb('#ffffff'), .45) if side(m) < .1 else mix(warm, rgb('#fff2dc'), .45)
                hi = mix(hi, core, k * (.5 + .5 * facing(m)))
                lo = mix(body(m, .3), rgb('#4a2a16'), .6)
                p.line(Pp, max(.6, p.pxm * .014), np.clip(lo, 0, 1.2), .75, (0, 0), ink=True)
                p.line(Pp + [0, -max(.7, p.pxm * .011)], max(.5, p.pxm * .008), np.clip(hi, 0, 1.2), .45 + .2 * (i % 2), (0, 0), ink=True)
        # the eye itself
        if abs(tc) < p.vis(.6) * .92:
            ph = np.linspace(0, 2 * math.pi, 24, endpoint=False)
            Pp = np.array([p.T(tc + .05 * math.cos(u) / .6, Z_LAMP + .05 * math.sin(u), .605) for u in ph])
            fc = facing(tc)
            ctr = mix(core, rgb('#ffffff'), .3 * fc) if k > 0 else (mix(cool, rgb('#ffffff'), .45) if side(tc) < .1 else mix(warm, rgb('#ffffff'), .45))
            c.fill(Pp, np.clip(ctr, 0, 1.2), (.8 + .2 * fc) if k > 0 else .65)
    # brass frame: the seams between the two panels, and the bars holding the prism rings, all turning with the lens
    for j, tc in enumerate(th_c):
        for d_ in np.arange(-90, 90, 30.):
            tb = wrap(tc + math.radians(d_))
            seam = d_ == -90.
            for (z0, z1, R_) in prof:
                if R_ == .6 and not seam: continue
                if abs(tb) > p.vis(R_) - .01: continue
                Pp = np.array([p.T(tb, z0, R_ + .006), p.T(tb, z1, R_ + .006)])
                p.line(Pp, max(.6, p.pxm * (.022 if seam else .012)), brass * (.8 + .4 * k) * (1.0 if side(tb) > 0 else .8), .95 if seam else .8, (0, 0), ink=True)
    for z in (Z_LAMP - .24, Z_LAMP + .24):
        p.line(p.ring(z, .61, 24, p.vis(.61)), max(.7, p.pxm * .026), brass * (.8 + .4 * k), .95, (0, 0), ink=True)
    cap = np.vstack([p.ring(ztop, .28, 16, p.vis(.28)), p.ring(ztop + .1, .12, 16, p.vis(.12))[::-1]])
    c.fill(cap, brass * (.7 + .3 * k), .95)
    q = np.vstack([p.ring(zbot, .3, 12, p.vis(.3)), p.ring(zbot - .1, .12, 12, p.vis(.12)), p.ring(Z_LWALL - .1, .12, 12, p.vis(.12))[::-1]])
    c.fill(q, brass * (.6 + .3 * k), .95)


def _dome(p):
    r = p.r; pal = p.pal; c = p.c
    cu = pal['copper']
    zs = np.linspace(Z_DOME, Z_TOP, 8)
    # eave ring
    p.fill(np.vstack([p.ring(Z_DOME - .14, 1.72), p.ring(Z_DOME + .05, 1.72)[::-1]]), p.col(cu, .25, .02))
    lim = p.vis(1.7)
    def dn(th, z):
        dr = (R_dome(z + .05) - R_dome(z - .05)) / .1
        nh = 1 / math.hypot(1, dr); nz = -dr / math.hypot(1, dr)
        return p.ncyl(th) * nh + np.array([0, 0, nz])
    sil = np.vstack([np.array([p.T(-p.vis(R_dome(z)), z, R_dome(z)) for z in zs]), np.array([p.T(p.vis(R_dome(z)), z, R_dome(z)) for z in zs[::-1]])])
    p.fill(sil, p.col(cu, .15, .01))
    cv2.fillPoly(p.domem, [np.round((sil - (p.x0, p.y0)) * 8).astype(np.int32)], 1.0, cv2.LINE_AA, 3)
    p.dome_top = p.S(p.A + (0, 0, Z_TOP))
    ng = 16
    gore = r.normal(0, .012, ng)
    for i in range(ng):
        a0 = -math.pi + 2 * math.pi * i / ng; a1 = a0 + 2 * math.pi / ng
        for j, (z0, z1) in enumerate(zip(zs[:-1], zs[1:])):
            l0, l1 = p.vis(R_dome(z0)), p.vis(R_dome(z1))
            aa, bb = max(a0, -min(l0, l1)), min(a1, min(l0, l1))
            if bb - aa < .01: continue
            mt = (aa + bb) / 2
            q = np.array([p.T(aa, z0, R_dome(z0)), p.T(mt, z0 - .02, R_dome(z0)), p.T(bb, z0, R_dome(z0)), p.T(bb, z1 + .03, R_dome(z1)), p.T(aa, z1 + .03, R_dome(z1))])
            v = p.shade(dn(mt, (z0 + z1) / 2), amb=.22, k=.66, sky=.16) + gore[i] + r.normal(0, .012)
            cc = p.col(cu, v, .01)
            if r.random() < .12: cc = mix(cc, rgb(pal['stone'][2]), .2)
            p.fill(q, cc)
    for i in range(ng):
        a = -math.pi + 2 * math.pi * i / ng
        L = np.array([p.T(a, z, R_dome(z) + .02) for z in np.linspace(Z_DOME, Z_TOP - .05, 10) if abs(a) < p.vis(R_dome(z))])
        if len(L) < 3: continue
        v = p.shade(dn(a, Z_DOME + .5), amb=.22, k=.66, sky=.16)
        p.line(L, max(.5, p.pxm * .022), p.col(cu, max(0, v - .18), .02), .55, (.02, .3), ink=True)
        p.line(L + [-max(.5, p.pxm * .02), 0], max(.4, p.pxm * .012), p.col(cu, min(1, v + .15), .02), .45, (.02, .4), ink=True)
    # ball ventilator, rod
    cx, cy = p.S(p.A + (0, 0, Z_TOP + .26)); rb = .3 * p.pxm
    t = np.linspace(0, 2 * math.pi, 24)
    p.fill(np.c_[cx + rb * np.cos(t), cy + rb * np.sin(t)], p.col(cu, .25, .01))
    lx, ly = -p.cam.R[0] @ p.L, p.cam.R[1] @ p.L
    nrm = math.hypot(lx, ly) + 1e-6
    c.shade(np.c_[cx + rb * .75 * np.cos(t) + rb * .25 * (-lx / nrm), cy + rb * .75 * np.sin(t) - rb * .25 * (ly / nrm)], p.col(cu, .7, .01), within=np.c_[cx + rb * np.cos(t), cy + rb * np.sin(t)])
    a0 = p.S(p.A + (0, 0, Z_TOP + .5)); a1 = p.S(p.A + (0, 0, HEIGHT))
    p.line([a0, a1], max(.8, p.pxm * .04), rgb(pal['iron']), 1.0, (0, .6), ink=True)


def _railing(p, back):
    pal = p.pal
    iron = rgb(pal['iron'])
    e = p.cam.eye - p.A
    nposts = 36
    def far(th):
        return math.cos(th) < 0          # theta measured from the camera direction
    lw = lambda z, th: max(.7, float(p.cam.scale(p.W(th, z, R_RAIL))) * .045)
    for k in range(nposts):
        th = -math.pi + 2 * math.pi * (k + .5) / nposts
        if far(th) != back: continue
        P = np.array([p.T(th, Z_DECK, R_RAIL), p.T(th, Z_RAIL[-1], R_RAIL)])
        p.line(P, lw(16.4, th), iron, 1.0, (0, .1), ink=True)
    for z in Z_RAIL:
        th = np.linspace(-math.pi, math.pi, 181)
        sel = np.array([far(t) == back for t in th])
        # split into contiguous runs
        idx = np.nonzero(sel)[0]
        if len(idx) < 2: continue
        runs = np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1)
        if back and len(runs) == 2 and runs[0][0] == 0 and runs[1][-1] == 180:
            runs = [np.r_[runs[1], runs[0][1:] + 181]]
        for run in runs:
            tt = np.where(run > 180, th[run % 181] + 2 * math.pi, th[run % 181])
            for c0 in range(0, len(tt) - 1, 6):
                ts = tt[c0:c0 + 7]
                if len(ts) < 2: continue
                P = p.T(ts, z, R_RAIL)
                wv = lw(z, float(ts.mean()))
                p.line(P, wv * (1.25 if z == Z_RAIL[-1] else .8), iron, 1.0, (0, 0), ink=True)
                if z == Z_RAIL[-1]:
                    hi = mix(iron, rgb(pal['iron_hi']), .8)
                    p.line(P + [0, -wv * .35], wv * .4, hi, .6, (0, 0), ink=True)
                    if getattr(p, 'snow', 0):          # a soft line of snow along the top rail
                        p.line(P + [0, -wv * .9], wv * (1.1 + .5 * p.snow), _snow_col(p, .75), .9, (.3, .3), ink=True)


# ------------------------------------------------------------------ the keeper's cottage
def _house(p, lamp):
    r = p.r; pal = p.pal; c = p.c
    st = pal['stone']
    O = p.A + (HOUSE_AT[0], HOUSE_AT[1], -.15)
    Lx, Dy, Hw, Hr = 4.4, 3.0, 2.5, 3.9            # length (x), depth (y), wall height, ridge height
    ex, ey, ez = np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.])
    C = lambda u, v, w: O + ex * u + ey * v + ez * w
    walls = [  # (origin, e1, e2, width, height, normal, gable)
        (C(-Lx / 2, -Dy / 2, 0), ex, ez, Lx, Hw, -ey, False),
        (C(Lx / 2, Dy / 2, 0), -ex, ez, Lx, Hw, ey, False),
        (C(Lx / 2, -Dy / 2, 0), ey, ez, Dy, Hw, ex, True),
        (C(-Lx / 2, Dy / 2, 0), -ey, ez, Dy, Hw, -ex, True),
    ]
    E = p.cam.eye
    S = p.S
    for (o, e1, e2, wd, ht, n, gable) in walls:
        ctr = o + e1 * wd / 2 + e2 * ht / 2
        if (E - ctr) @ n <= 0: continue
        v0 = p.shade(n, amb=.28, k=.6)
        outline = [o, o + e1 * wd, o + e1 * wd + e2 * ht]
        if gable: outline.append(o + e1 * wd / 2 + e2 * Hr)
        outline.append(o + e2 * ht)
        p.fill(S(np.array(outline)), p.col(st, v0 - .12, .01))
        # whitewashed rubble: courses on the face
        vv = 0.
        while vv < (Hr if gable else ht) - .05:
            hh = r.uniform(.28, .4)
            u = -r.uniform(0, .5)
            while u < wd:
                ww = r.uniform(.45, .85)
                a, b = max(0, u), min(wd, u + ww)
                u += ww
                if b - a < .06: continue
                top = min(vv + hh, Hr if gable else ht)
                if gable and vv > ht:
                    lim_u = (top - ht) / (Hr - ht) * wd / 2
                    a, b = max(a, lim_u), min(b, wd - lim_u)
                    if b - a < .06: continue
                g = .018
                q = [o + e1 * (a + g) + e2 * (vv + g), o + e1 * (b - g) + e2 * (vv + g + r.normal(0, .01)), o + e1 * (b - g) + e2 * (top - g), o + e1 * (a + g) + e2 * (top - g + r.normal(0, .01))]
                p.fill(spl(S(np.array(q)), closed=True, corners=(0, 1, 2, 3), n=3), p.col(st, v0 + r.normal(0, .03) - .1 * smooth(.6, 0, vv), .01))
            vv += hh
        # window(s) and door on the long front wall; a small window on the gable
        ops = [(.75, .95, .75, .9, 'win'), (2.1, 0., .85, 1.85, 'door'), (3.25, .95, .75, .9, 'win')] if not gable else [(Dy / 2 - .3, 1.1, .6, .7, 'win')]
        if n @ ey > .5: ops = [(1.4, .95, .8, .9, 'win')]
        for (u, v, w_, h_, kind) in ops:
            q = np.array([o + e1 * u + e2 * v, o + e1 * (u + w_) + e2 * v, o + e1 * (u + w_) + e2 * (v + h_), o + e1 * u + e2 * (v + h_)])
            # stone surround
            qq = np.array([o + e1 * (u - .12) + e2 * (v - .1), o + e1 * (u + w_ + .12) + e2 * (v - .1), o + e1 * (u + w_ + .12) + e2 * (v + h_ + .14), o + e1 * (u - .12) + e2 * (v + h_ + .14)])
            p.fill(S(qq), p.col(st, v0 + .04, .02))
            if kind == 'door':
                p.fill(S(q), rgb(pal['door']))
                for j in range(1, 4):
                    a = o + e1 * (u + w_ * j / 4) + e2 * (v + .05); b = a + e2 * (h_ - .1)
                    p.line(S(np.array([a, b])), max(.5, p.pxm * .02), mix(rgb(pal['door']), rgb('#000000'), .3), .6)
                continue
            lit = lamp > 0 and kind == 'win'
            if lit:
                p.fill(S(q), mix(rgb('#7a3e3a'), rgb(pal['warm']), .85))
                inner = np.array([o + e1 * (u + .08) + e2 * (v + .08) + n * .01, o + e1 * (u + w_ - .08) + e2 * (v + .08) + n * .01,
                                  o + e1 * (u + w_ - .08) + e2 * (v + h_ - .1) + n * .01, o + e1 * (u + .08) + e2 * (v + h_ - .1) + n * .01])
                c.fill(S(inner), rgb('#ffe2a4'), .55)
                # curtain on one side, a pot on the sill: dark against the warm
                cur = np.array([o + e1 * (u + w_ * .62) + e2 * (v + h_ - .04), o + e1 * (u + w_ - .02) + e2 * (v + h_ - .04), o + e1 * (u + w_ - .02) + e2 * (v + .04), o + e1 * (u + w_ * .78) + e2 * (v + .04)])
                c.fill(S(cur), mix(rgb('#c47a48'), rgb(pal['warm']), .3), .9)
                pot = np.array([o + e1 * (u + .14) + e2 * (v + .02), o + e1 * (u + .3) + e2 * (v + .02), o + e1 * (u + .32) + e2 * (v + .2), o + e1 * (u + .12) + e2 * (v + .2)])
                c.fill(S(pot), rgb('#4a2a30'), .9)
            else:
                p.fill(S(q), rgb(pal['glass']))
            mx = o + e1 * (u + w_ / 2); my = o + e2 * (v + h_ / 2) - o
            p.line(S(np.array([mx + e2 * v, mx + e2 * (v + h_)])), max(.6, p.pxm * .035), rgb('#3a2a30') if lit else rgb(pal['iron']), .9)
            p.line(S(np.array([o + e1 * u + my, o + e1 * (u + w_) + my])), max(.6, p.pxm * .035), rgb('#3a2a30') if lit else rgb(pal['iron']), .9)
            sill = np.array([o + e1 * (u - .1) + e2 * v + n * .12, o + e1 * (u + w_ + .1) + e2 * v + n * .12, o + e1 * (u + w_ + .1) + e2 * (v - .1), o + e1 * (u - .1) + e2 * (v - .1)])
            p.fill(S(sill), p.col(st, v0 + .16, .02))
    # roof: two slate planes, eaves overhang
    ov = .3
    ridge0, ridge1 = C(-Lx / 2 - ov, 0, Hr), C(Lx / 2 + ov, 0, Hr)
    for s in (-1, 1):
        e0 = C(-Lx / 2 - ov, s * (Dy / 2 + ov), Hw - .22); e1_ = C(Lx / 2 + ov, s * (Dy / 2 + ov), Hw - .22)
        n = np.cross(e1_ - e0, ridge0 - e0) * (-s)
        n = n / np.linalg.norm(n)
        if n[2] < 0: n = -n
        ctr = (e0 + e1_ + ridge0 + ridge1) / 4
        if (E - ctr) @ n <= 0: continue
        v0 = p.shade(n, amb=.24, k=.55, sky=.12)
        p.fill(S(np.array([e0, e1_, ridge1, ridge0])), p.col(pal['roof'], v0 - .1, .01))
        rows = 9
        for j in range(rows):
            t0, t1 = j / rows, (j + 1) / rows + .02
            u = -r.uniform(0, .3)
            while u < 1:
                du = r.uniform(.05, .09)
                a, b = max(0, u), min(1, u + du); u += du
                if b - a < .01: continue
                P = lambda uu, tt: e0 + (e1_ - e0) * uu + (ridge0 - e0) * tt
                q = np.array([P(a + .002, t0), P(b - .002, t0), P(b - .002, t1), P(a + .002, t1)])
                p.fill(S(q), p.col(pal['roof'], v0 + r.normal(0, .05) - .06 * (j == 0), .01))
            p.line(S(np.array([e0 + (ridge0 - e0) * t0, e1_ + (ridge1 - e1_) * t0])), max(.5, p.pxm * .03), p.col(pal['roof'], max(0, v0 - .3)), .5, (0, 0))
        p.line(S(np.array([e0, e1_])), max(.7, p.pxm * .05), p.col(pal['roof'], max(0, v0 - .35)), .8, (0, 0))
    p.line(S(np.array([ridge0, ridge1])), max(.8, p.pxm * .07), p.col(pal['roof'], .8), .8, (.05, .05))
    if getattr(p, 'snow', 0): _snow_roof(p, C, Lx, Dy, Hw, Hr, ov)
    # chimney on the gable end nearest the tower, a little smoke is the shot's business
    ch = [C(-Lx / 2 + .25, -.3, 3.2), C(-Lx / 2 + .8, -.3, 3.2), C(-Lx / 2 + .8, -.3, 4.5), C(-Lx / 2 + .25, -.3, 4.5)]
    p.fill(S(np.array(ch)), p.col(st, p.shade(-ey) - .05, .02))
    cap = [C(-Lx / 2 + .18, -.35, 4.45), C(-Lx / 2 + .87, -.35, 4.45), C(-Lx / 2 + .87, -.35, 4.6), C(-Lx / 2 + .18, -.35, 4.6)]
    p.fill(S(np.array(cap)), p.col(st, .3, .02))
    if getattr(p, 'snow', 0):
        _snow_heap(p, C(-Lx / 2 + .16, -.36, 4.6), C(-Lx / 2 + .89, -.36, 4.6), .16)



# ------------------------------------------------------------------ winter: snow lying on the tower and the cottage
# paint_tower(..., snow=s) with s in 0..1 (1 = a thick winter's fall).  Snow draws from its own dice (p.rs), so the
# stones, slates and glass are the same with or without it.  A palette may carry its own 'snow' ramp (dark -> bright).
SNOW = ['#3a3c74', '#55588e', '#7c7eb4', '#b4b4dc', '#d8d6ee', '#eeecf8']
HOUSE_DIM = (4.4, 3.0, 2.5, 3.9)       # the cottage as _house builds it: length (x), depth (y), wall height, ridge height
HOUSE_DOOR = (2.1, .85, 1.85)          # its front door: offset from the front wall's west end, width, height


def house_door_world(at=(0, 0, 0)):
    """the cottage's front door (on the long wall facing -Y): world points of its sill at the hinge (west) and the
    latch (east) side, its height, and the unit vector it swings toward when it opens inward (+Y)"""
    Lx, Dy, _, _ = HOUSE_DIM
    o = np.asarray(at, float) + (HOUSE_AT[0] - Lx / 2, HOUSE_AT[1] - Dy / 2, -.15)
    u, w, h = HOUSE_DOOR
    return dict(hinge=o + (u, 0, 0), latch=o + (u + w, 0, 0), height=h, inward=np.array([0, 1., 0]), width=w)


def _snow_col(p, v, j=.02):
    pal = p.pal.get('snow', SNOW)
    v = float(np.clip(v + p.rs.normal(0, j), 0, 1))
    c = plants.pick(pal, np.array([v]))
    return jit_color(c, p.rs, .002, .006, .008)[0]


def _snow_v(p, n):
    """the value of snow facing n: the lit side pale lavender-rose, the side away blue-violet"""
    n = np.asarray(n, float); n = n / (np.linalg.norm(n) + 1e-9)
    lam = max(0., float(n @ p.L))
    return .26 + .58 * lam ** .8 + .14 * max(0., n[2])


def _lumps(p, n, amp=1.0, k=3):
    """smooth random wobble 0..~1 over n samples (soft heaps, never a ruler line)"""
    t = np.linspace(0, 1, n)
    out = np.zeros(n)
    for i in range(k):
        out += np.sin(t * (3 + 5 * i) * p.rs.uniform(.7, 1.3) + p.rs.uniform(0, 6.3)) / (1 + i)
    return .5 + .5 * amp * out / 1.8


def _snow_ring(p, z, R, h, top=False):
    """snow lying along a round ledge at height z (the plinth lip, the gallery deck): a lumpy band seen from below,
    the whole ledge top when the camera looks down on it"""
    h = h * (.5 + .5 * p.snow)
    lim = p.vis(R) + .02
    n = 56
    ths = np.linspace(-lim, lim, n)
    hh = h * (.55 + .7 * _lumps(p, n))
    if top:
        t = np.linspace(-math.pi, math.pi, 90, endpoint=False)
        p.fill(p.T(t, z + h * .6, R - .02), _snow_col(p, _snow_v(p, (0, 0, 1.)) - .04))
    for i in range(n - 1):
        a, b = ths[i], ths[i + 1]
        q = np.array([p.T(a, z - .01, R), p.T(b, z - .01, R), p.T(b, z + hh[i + 1], R - .04), p.T((a + b) / 2, z + (hh[i] + hh[i + 1]) / 2 + .02, R - .04), p.T(a, z + hh[i], R - .04)])
        nrm = p.ncyl((a + b) / 2) * .55 + np.array([0, 0, .8])
        p.fill(q, _snow_col(p, _snow_v(p, nrm)))
    # the lit crest and the shadowed underside of the band
    crest = np.array([p.T(t_, z + hh[i] + .01, R - .04) for i, t_ in enumerate(ths)])
    p.line(crest, max(.5, p.pxm * .035), _snow_col(p, .92), .6, (.2, .2))
    low = np.array([p.T(t_, z + .005, R + .005) for t_ in ths])
    p.line(low, max(.5, p.pxm * .03), _snow_col(p, .12), .45, (.2, .2))


def _snow_dome(p):
    """a cap of snow on the dome's upper, gentler slope, thinning to a ragged edge where the copper steepens; a line of
    it along the eave ring"""
    z0 = Z_DOME + .30 * (Z_TOP - Z_DOME)
    thk = .05 + .07 * p.snow
    lim0 = p.vis(R_dome(z0)) + .01
    n = 44
    ths = np.linspace(-lim0, lim0, n)
    edge = z0 + (Z_TOP - Z_DOME) * .22 * (_lumps(p, n, 1.2, 4) - .5)
    def dn(th, z):
        dr = (R_dome(z + .05) - R_dome(z - .05)) / .1
        return p.ncyl(th) / math.hypot(1, dr) + np.array([0, 0, -dr / math.hypot(1, dr)])
    for i in range(n - 1):
        a, b = ths[i], ths[i + 1]
        za = np.linspace(edge[i], Z_TOP - .02, 8); zb = np.linspace(edge[i + 1], Z_TOP - .02, 8)
        A = [p.T(float(np.clip(a, -p.vis(R_dome(z)), p.vis(R_dome(z)))), z, R_dome(z) + thk) for z in za]
        B = [p.T(float(np.clip(b, -p.vis(R_dome(z)), p.vis(R_dome(z)))), z, R_dome(z) + thk) for z in zb[::-1]]
        zm = (edge[i] + Z_TOP) / 2
        p.fill(np.array(A + B), _snow_col(p, _snow_v(p, dn((a + b) / 2, zm)) + .02))
    # a crisp lower lip, shadowed under the overhang
    lip = np.array([p.T(t_, edge[i] - .02, R_dome(edge[i]) + thk * .6) for i, t_ in enumerate(ths)])
    p.line(lip, max(.5, p.pxm * .04), _snow_col(p, .14), .55, (.3, .3))
    _snow_ring(p, Z_DOME + .05, 1.73, .10)


def _snow_roof(p, C, Lx, Dy, Hw, Hr, ov):
    """the cottage roof under snow: each slope covered to a soft, overhanging lip above the eave, a mound on the ridge"""
    E = p.cam.eye; S = p.S
    ridge0, ridge1 = C(-Lx / 2 - ov, 0, Hr), C(Lx / 2 + ov, 0, Hr)
    up = np.array([0, 0, 1.])
    thk = .10 + .12 * p.snow
    for s in (-1, 1):
        e0 = C(-Lx / 2 - ov, s * (Dy / 2 + ov), Hw - .22); e1_ = C(Lx / 2 + ov, s * (Dy / 2 + ov), Hw - .22)
        n = np.cross(e1_ - e0, ridge0 - e0) * (-s); n = n / np.linalg.norm(n)
        if n[2] < 0: n = -n
        ctr = (e0 + e1_ + ridge0 + ridge1) / 4
        if (E - ctr) @ n <= 0: continue
        m = 30
        u = np.linspace(0, 1, m)
        lip = .03 + .07 * _lumps(p, m, 1.1, 4)
        P = lambda uu, tt, k=0.: e0 + (e1_ - e0) * uu + (ridge0 - e0) * tt + n * k
        low = [P(uu, -tt, thk * .8) - up * thk * .5 for uu, tt in zip(u, lip)]
        high = [P(uu, 1.0, thk) + up * thk * .4 for uu in u[::-1]]
        v = _snow_v(p, n)
        p.fill(S(np.array(low + high)), _snow_col(p, v))
        # a second, paler sheet where the slope catches the light more, broken into drifts
        for j in range(5):
            a = p.rs.uniform(0, .8); b = min(1., a + p.rs.uniform(.12, .35)); t0 = p.rs.uniform(.15, .7); t1 = min(1., t0 + p.rs.uniform(.12, .3))
            q = np.array([P(a, t0, thk), P(b, t0 + p.rs.normal(0, .03), thk), P(b - .02, t1, thk), P(a + .03, t1, thk)])
            p.c.fill(spl(S(q), closed=True, n=4), _snow_col(p, v + p.rs.choice([-.06, .05])), .45)
        # lit crest of the lip and its blue shadow on the eave beneath
        L1 = np.array([P(uu, -tt, thk * .8) - up * thk * .5 for uu, tt in zip(u, lip)])
        p.line(S(L1 + up * thk * .35), max(.6, p.pxm * .05), _snow_col(p, min(1., v + .18)), .7, (.2, .2))
        p.line(S(L1 - up * thk * .2), max(.6, p.pxm * .06), _snow_col(p, .1), .55, (.2, .2))
    # the ridge mound
    R = np.array([ridge0 + (ridge1 - ridge0) * t + up * thk * (.8 + .5 * w) for t, w in zip(np.linspace(0, 1, 24), _lumps(p, 24))])
    p.line(S(R), max(.8, p.pxm * thk * 1.6), _snow_col(p, _snow_v(p, up) + .04), .95, (.15, .15))


def _snow_heap(p, a, b, h):
    """a small mound of snow on a ledge from world point a to b (the chimney cap)"""
    up = np.array([0, 0, 1.])
    t = np.linspace(0, 1, 12)
    hh = h * (.5 + .5 * p.snow) * np.sin(np.pi * t) ** .6 * (.8 + .4 * _lumps(p, 12))
    top = [a + (b - a) * tt + up * (hh_ + .01) for tt, hh_ in zip(t, hh)]
    q = np.array([a - up * .02] + top + [b - up * .02])
    p.fill(p.S(q), _snow_col(p, _snow_v(p, up)))

def house_window_px(cam, at=(0, 0, 0)):
    """screen centre of the cottage's warm front window (for a glow in the shot)"""
    O = np.asarray(at, float) + (HOUSE_AT[0], HOUSE_AT[1], -.15)
    P = O + (-2.2 + .75 + .375, -1.5, .95 + .45)
    q, _ = cam.project(P)
    return float(q[0]), float(q[1])
