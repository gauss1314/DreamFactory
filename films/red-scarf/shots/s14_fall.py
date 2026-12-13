"""s14 坠落.  Straight down from the gallery: we lean out over the rail and look down the tower.  The white shaft with its
two red bands drops away from us, narrowing hard to its foot far below; the gallery's floor slab cuts the right edge,
close.  At the foot the island's rock and the cottage roof lie in the tower's long shadow; beyond them the surf laces
the rocks and the afternoon sea fills the picture.  From 0.3 s the young gull tumbles down the frame, smaller and
smaller, wings thrashing, into the shadow at the tower foot.  The camera, on ones, sinks a little after it.

The shaft and the floor slab are ray-cast here (lighthouse.paint_tower is built for views from the side; straight down
its deck and courses break up), with the shared tower's measures: lighthouse.R_shaft, Z_PLINTH, Z_SHAFT, Z_DECK,
R_DECK, BANDS, and the day palette of gallery.TPAL.  Then the whole is repainted in gouache along the shaft."""
import math, os
import numpy as np, cv2
from lp import W, H, comp, cache_path
from lp.paint import f32, rgb, mix, fbm, ramp, repaint, mottle, Canvas, arcs, jit_color
from lp.cam import Camera3D
import lighthouse as lh
import island
import gallery as G
import gallery_lk as GL
import seascape as SS
import world

KEY = 's14'
AT = np.array(GL.AT_LK, float)
AZ = -102.0                           # which side of the gallery we lean over (the island's south shoulders below)
FOCAL = 860.
VER = 'v5'
_a = math.radians(AZ)
OUT = np.array([math.cos(_a), math.sin(_a), 0.]); TAN = np.array([-math.sin(_a), math.cos(_a), 0.])


def make_cam():
    # the eye is the otter's, leaning far out over the rail (a little beyond the deck's edge, so the shaft shows below it)
    eye = AT + OUT * 4.4 + np.array([0, 0, lh.Z_DECK + 1.3])
    d = OUT * -.2 + TAN * -.4 + np.array([0, 0, -1.])
    return Camera3D(eye, eye + d, focal=FOCAL, roll=-.3)


CAM = make_cam()
# the sun across the tower from our left: the shaft is half in light, its long shadow runs from the foot up the picture
# over the rock and out on the water, the way the gull falls
SUN = SS.sun_dir(AZ + 60., world.SUN[KEY]['alt'])
TP = G.TPAL['day']


def _cached(name, fn):
    p = cache_path(f'rs_{KEY}_{name}_{VER}.npy')
    if os.path.exists(p): return np.load(p).astype(f32)
    a = np.asarray(fn(), f32)
    np.save(p + '.tmp.npy', a.astype(np.float16)); os.replace(p + '.tmp.npy', p)
    return np.load(p).astype(f32)


def _R(z):
    """shaft radius at height z above the tower foot (the corbel flares out to the deck above Z_SHAFT)"""
    zz = np.asarray(z, float)
    r = np.interp(zz, [lh.Z_PLINTH, lh.Z_SHAFT], [2.85, 2.05])
    cor = np.clip((zz - lh.Z_SHAFT) / (lh.Z_DECK - lh.Z_SHAFT), 0, 1)
    return np.where(zz > lh.Z_SHAFT, 2.05 + (lh.R_DECK - 2.05) * cor ** 2.2, r)


def _cast(cam):
    """per pixel: what the ray hits of the tower.  -> kind (0 none, 1 shaft, 2 deck top, 3 deck edge), theta, z (rel.
    to the foot), normal, t"""
    d = cam.rays().astype(np.float64)
    e = cam.eye - AT
    h, w = d.shape[:2]
    kind = np.zeros((h, w), np.int8); th = np.zeros((h, w)); zz = np.zeros((h, w)); tt = np.full((h, w), 1e9)
    N = np.zeros((h, w, 3))
    # shaft (cone): fixed-point on the radius at the hit height
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = 2 * (e[0] * d[..., 0] + e[1] * d[..., 1])
    R = np.full((h, w), 2.4)
    t = np.full((h, w), np.nan)
    for _ in range(6):
        c = e[0] ** 2 + e[1] ** 2 - R ** 2
        disc = b * b - 4 * a * c
        ok = disc > 0
        t = np.where(ok, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-12), np.nan)
        z = e[2] + t * d[..., 2]
        R = _R(np.clip(z, 0, lh.Z_DECK))
    z = e[2] + t * d[..., 2]
    hit = np.isfinite(t) & (t > 0) & (z > 0) & (z < lh.Z_DECK)
    P = e[None, None] + t[..., None] * d
    kind[hit] = 1; tt[hit] = t[hit]; zz[hit] = z[hit]
    th[hit] = np.arctan2(P[..., 1], P[..., 0])[hit]
    slope = (2.85 - 2.05) / (lh.Z_SHAFT - lh.Z_PLINTH)
    nr = np.stack([np.cos(th), np.sin(th), np.where(z > lh.Z_SHAFT, -1.2, slope)], -1)
    nr /= np.linalg.norm(nr, axis=-1, keepdims=True)
    N[hit] = nr[hit]
    # the deck: its top (z = Z_DECK) out to R_DECK, and its edge face down to Z_DECK - .18
    t2 = (lh.Z_DECK - e[2]) / np.where(np.abs(d[..., 2]) > 1e-9, d[..., 2], -1e-9)
    P2 = e[None, None] + t2[..., None] * d
    r2 = np.hypot(P2[..., 0], P2[..., 1])
    top = (t2 > 0) & (r2 < lh.R_DECK) & (t2 < tt)
    kind[top] = 2; tt[top] = t2[top]; zz[top] = lh.Z_DECK; th[top] = np.arctan2(P2[..., 1], P2[..., 0])[top]
    rr = np.where(top, r2, 0.)
    N[top] = (0, 0, 1)
    c = e[0] ** 2 + e[1] ** 2 - lh.R_DECK ** 2
    disc = b * b - 4 * a * c
    t3 = np.where(disc > 0, (-b + np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-12), np.nan)
    t3b = np.where(disc > 0, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a + 1e-12), np.nan)
    t3 = np.where(np.isfinite(t3b) & (t3b > 0), t3b, t3)
    z3 = e[2] + t3 * d[..., 2]
    edge = np.isfinite(t3) & (t3 > 0) & (z3 < lh.Z_DECK) & (z3 > lh.Z_DECK - .18) & (t3 < tt)
    P3 = e[None, None] + t3[..., None] * d
    kind[edge] = 3; tt[edge] = t3[edge]; zz[edge] = z3[edge]; th[edge] = np.arctan2(P3[..., 1], P3[..., 0])[edge]
    N[edge] = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)[edge]
    return kind, th, zz, N, tt, rr


def _hash(*k):
    v = np.zeros_like(np.asarray(k[0], np.int64))
    for i, q in enumerate(k):
        v = v * 1000003 + (np.asarray(q, np.int64) + 7919 * (i + 1))
    v = (v ^ (v >> 13)) * 1274126177
    return ((v ^ (v >> 16)) & 0xffff) / 65535.


def _tower_layer(cam):
    kind, th, z, N, tt, rr = _cast(cam)
    h, w = kind.shape
    L = SUN / np.linalg.norm(SUN)
    lam = np.clip(N @ L, 0, 1)
    sky = np.clip(.5 + .5 * N[..., 2], 0, 1)
    st = [rgb(c) for c in TP['stone']]; rd = [rgb(c) for c in TP['red']]
    # courses of whitewashed stone: rows ~0.42 m, blocks ~ 1.2 m round the shaft, each block its own tone
    row = np.floor(z / .42).astype(np.int64)
    circ = th * 2.45
    blk = np.floor(circ / 1.2 + .5 * (row % 2)).astype(np.int64)
    jit = _hash(row, blk)
    inband = np.zeros((h, w), bool)
    for z0, z1 in lh.BANDS:
        inband |= (z >= z0) & (z < z1)
    # light: the sun on one side, the turn into shade soft; the shade lifted by the sky and the sea's bounce
    tl = np.clip(N @ L * 1.6 + .25, 0, 1)
    v = .26 + .50 * tl + .12 * sky + .08 * (jit - .5)
    v = v - .10 * np.clip(1 - z / 6., 0, 1)                         # the foot, deep in the tower's own shadow
    sv = np.clip(v, 0, 1)
    col_s = ramp(sv * .999, [(i / (len(st) - 1), c) for i, c in enumerate(st)])
    col_r = ramp(np.clip(v + .05, 0, 1) * .999, [(i / (len(rd) - 1), c) for i, c in enumerate(rd)])
    col = np.where(inband[..., None], col_r, col_s)
    # mortar lines (thin, a little darker), only where they would read
    frz = z / .42 - row; frc = circ / 1.2 + .5 * (row % 2) - blk
    pxm = cam.f / np.maximum(tt, .1)
    lw = np.clip(1.2 / (pxm * .42), 0, .5)
    mort = ((frz < lw) | (np.abs(frc - .5) > .5 - lw * .42 / 1.2)) & (kind == 1) & (pxm > 18)
    col = np.where(mort[..., None], mix(col, rgb(TP['mortar']), .55), col)
    # salt streaks down the shaft
    sk = fbm(h, w, (30, 400), (1, .5), 141)
    col = col * (1 - (.06 * np.clip(sk, 0, 1))[..., None] * (kind == 1)[..., None])
    # the deck: grey flags in the sun on top, its edge in shade
    # the deck: two rings of flags, each flag its own grey, the joints a darker line; lit by the high sun
    ring_ = (rr > 2.5).astype(np.int64)
    seg_ = np.floor(th * (2.5 + .45 * ring_) / .62 + .5 * ring_).astype(np.int64)
    fj = _hash(seg_, ring_ + 11)
    deck = mix(rgb(TP['stone'][4]), rgb(TP['stone'][5]), .5) * (.88 + .16 * fj[..., None])
    fr = th * (2.5 + .45 * ring_) / .62 + .5 * ring_ - seg_
    joint = (np.abs(rr - 2.5) < .018) | (fr < .03) | (fr > .97) | (rr > lh.R_DECK - .03)
    deck = np.where(joint[..., None], mix(deck, rgb(TP['mortar']), .6), deck)
    col = np.where((kind == 2)[..., None], deck, col)
    col = np.where((kind == 3)[..., None], mix(rgb(TP['stone'][1]), rgb('#5a5a88'), .3), col)
    a = (kind > 0).astype(f32)
    a = cv2.GaussianBlur(a, (0, 0), .6)
    col = col.astype(f32)
    # gouache: strokes run round the shaft (along the courses); labels keep stone, band and deck apart
    lab = (kind.astype(np.int32) * 10 + inband.astype(np.int32)).astype(np.int32)
    gx = cv2.Sobel(z.astype(f32), cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(z.astype(f32), cv2.CV_32F, 0, 1, ksize=3)
    ang = (np.arctan2(gy, gx) + np.pi / 2).astype(f32)
    g = repaint(col, (10, 5, 2.5), seed=143, angle=ang, lab=lab, mask=(kind > 0).astype(f32), thr=(0, .006, .01), density=1.0,
                aspect=3.2, jit=(.004, .012, .016), op=.6, dry=.3, curve=.2, bristle=.05)
    g = mottle(g, .015, 147, .004, scales=(60, 20, 7))
    col = np.where((kind > 0)[..., None], g, col)
    # the silhouette: a thin warm-dark line where the shaft turns away (lost toward the foot)
    edge = cv2.Canny((a * 255).astype(np.uint8), 40, 120) > 0
    col = np.where(edge[..., None] & (z[..., None] > 3), mix(col, rgb('#4a4c6a'), .5), col)
    return np.dstack([col * a[..., None], a]), dict(kind=kind, z=z)


def _soften_rocks(Li):
    """seen from straight above, the island's prisms read as a mosaic of columns: melt them into a few masses (median),
    then lay the masses in again with big flat strokes, so the rock is painted, not built"""
    a = Li[..., 3]
    col = Li[..., :3] / np.maximum(a[..., None], 1e-4)
    c8 = (np.clip(col, 0, 1) * 255).astype(np.uint8)
    c8 = cv2.medianBlur(c8, 9)
    col = c8.astype(f32) / 255.
    ang = fbm(H, W, (300, 120), (1, .5), 149) * .8
    g = repaint(col, (14, 7, 3.5), seed=151, angle=ang, mask=(a > .5).astype(f32), thr=(0, .008, .012), density=1.0, aspect=2.2,
                jit=(.006, .016, .02), op=.6, dry=.3, curve=.3, bristle=.05)
    g = mottle(g, .02, 153, .005, scales=(80, 25, 8))
    col = np.where((a > .02)[..., None], g, col)
    return np.dstack([col * a[..., None], a]).astype(f32)


def _surf(Li):
    """white water where the rock meets the sea: broken dabs along the waterline, lying along it, some thrown out a
    little onto the water; a second, fainter lace a stroke's width off (the backwash)"""
    a = (Li[..., 3] > .5).astype(np.uint8)
    edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.nonzero(edge)
    if len(xs) == 0: return Li
    r = np.random.default_rng(155)
    pick = r.random(len(xs)) < .06
    xs, ys = xs[pick].astype(f32), ys[pick].astype(f32)
    gy = cv2.Sobel(a.astype(f32), cv2.CV_32F, 0, 1, ksize=5); gx = cv2.Sobel(a.astype(f32), cv2.CV_32F, 1, 0, ksize=5)
    nx, ny = -gx[ys.astype(int), xs.astype(int)], -gy[ys.astype(int), xs.astype(int)]
    nn = np.hypot(nx, ny) + 1e-6; nx, ny = nx / nn, ny / nn          # outward, toward the water
    n = len(xs)
    off = np.abs(r.normal(0, 1, n)) * 7 + r.uniform(-2, 3, n)
    far = r.random(n) < .25
    off = np.where(far, off + r.uniform(10, 26, n), off)
    cx, cy = xs + nx * off, ys + ny * off
    ang = np.arctan2(ny, nx) + np.pi / 2 + r.normal(0, .25, n)
    L = r.uniform(6, 26, n) * np.where(far, .7, 1.)
    wd = r.uniform(1.2, 3.4, n) * np.where(far, .6, 1.)
    cv = Canvas(H, W, layer=True, color='#f4f8ff')
    cols = jit_color(np.repeat(rgb('#f2f6fc')[None], n, 0), r, .005, .02, .03)
    cv.strokes(arcs(cx, cy, ang, L, r.normal(0, .3, n), K=4), wd, np.clip(cols, 0, 1).astype(f32),
               op=np.where(far, r.uniform(.25, .5, n), r.uniform(.55, .9, n)), dry=.4, seed=157, shape='leaf', bristle=.06)
    S = cv.layer()
    # foam over the water and over the rock's wet foot (both premultiplied)
    al = S[..., 3:4]
    col = Li[..., :3] * (1 - al) + S[..., :3]
    a2 = Li[..., 3] * (1 - S[..., 3]) + S[..., 3]
    return np.dstack([col, a2]).astype(f32)


def _shadow_on_ground(cam, zg):
    """the tower's shadow on the ground plane z = zg (world): per pixel 0..1"""
    d = cam.rays().astype(np.float64)
    t = (zg - cam.eye[2]) / np.where(np.abs(d[..., 2]) > 1e-9, d[..., 2], -1e-9)
    P = cam.eye[None, None] + t[..., None] * d
    s = SUN / np.linalg.norm(SUN)
    # march from the ground point toward the sun: is the shaft in the way?
    q = P[..., :2] - AT[:2]
    sh = np.zeros(t.shape)
    for k in np.linspace(.5, 20., 50):
        zz = (zg - AT[2]) + k * s[2] / np.hypot(s[0], s[1])
        qq = q + s[:2] / np.hypot(s[0], s[1]) * k
        inside = (np.hypot(qq[..., 0], qq[..., 1]) < _R(np.clip(zz, 0, lh.Z_DECK))) & (zz < lh.Z_DECK + 4.4)
        sh = np.maximum(sh, inside)
    sh = cv2.GaussianBlur(sh.astype(f32), (0, 0), 6)
    return np.where(t > 0, sh, 0).astype(f32)


class Shot:
    n = 96
    finish = dict(hal_amt=.18, vig=.16)
    M = dict(fall_from=(1040., 240.), fall_to=(1100., 960.), gull_scale=140., gull_scale_end=40., wind=world.WIND[KEY],
             light=dict(dir=(-.6, -.8), color='#fff0d8', amt=.75), fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.3),
             order=('gull',), ground=1100.)

    def setup(self):
        cv2.setNumThreads(2)
        cam = CAM

        def far():
            sea, info = SS.sea_plate(cam, 'day', SUN, seed=141)
            return np.dstack([sea, info['ok']])
        F = _cached('far', far)
        self.sea, self.seamask = F[..., :3].copy(), F[..., 3].copy()

        def mid():
            r = np.random.default_rng(3)
            rocks = island.layout(tuple(AT), r)
            light = SUN * np.array([1, 1, .6]) + np.array([0, 0, .45])
            Li, info = island.paint_rocks(cam, rocks, SS.RPAL['day'], light=light, seed=3, wet=.35, sizes=(16, 8, 4), dabs=.4)
            Li = _soften_rocks(Li)
            Li = _surf(Li)
            sh = _shadow_on_ground(cam, AT[2])
            Lt, _ = _tower_layer(cam)
            return np.dstack([Lt, Li, sh])
        Mx = _cached('mid', mid)
        self.tower, self.rocks, self.shadow = Mx[..., :4].copy(), Mx[..., 4:8].copy(), Mx[..., 8].copy()
        self.fx = SS.SeaFX(cam, 'day', SUN, world.WIND[KEY], seed=152, cap_k=1.0)

    def frame(self, f):
        img = self.sea.copy()
        img = self.fx.draw(img, f, mask=self.seamask)
        img = comp.over(img, self.rocks)
        sh = self.shadow[..., None]
        img = img * (1 - .55 * sh) + img * rgb('#5a5a9a') * .55 * sh * 1.1
        img = comp.over(img, self.tower)
        import gullact
        img = gullact.draw(img, KEY, f, self.M)
        return img

    def actors(self, f):
        import gullact
        return [dict(a) for a in gullact.actors(KEY, f, self.M)]
