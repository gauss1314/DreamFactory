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
FPS = 24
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
FOCAL = 640.
D_OUT, D_TAN, ROLL = .32, .12, -.76
VER = 'v16'
_a = math.radians(AZ)
OUT = np.array([math.cos(_a), math.sin(_a), 0.]); TAN = np.array([-math.sin(_a), math.cos(_a), 0.])


def make_cam():
    # the eye is the otter's, leaning far out over the rail (a little beyond the deck's edge, so the shaft shows below it)
    eye = AT + OUT * 4.4 + np.array([0, 0, lh.Z_DECK + 1.3])
    # looking down and a little outward: the deck slab and the shaft come up from the bottom of the picture and run
    # away to the foot (the nadir) below the middle; beyond it the rock steps down to the sea at the top
    d = OUT * D_OUT + TAN * D_TAN + np.array([0, 0, -1.])
    return Camera3D(eye, eye + d, focal=FOCAL, roll=ROLL)


CAM = make_cam()
# the same afternoon sun as the gallery shots s10-s13 (world azimuth ~68 deg: their camera yaw + sun_off), so it is
# behind the tower from here: we look down the tower's shaded side, and its long shadow runs out from the foot under
# us, over the rock and the water -- the gull falls into it
SUN = SS.sun_dir(68., world.SUN[KEY]['alt'])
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
    c8 = cv2.medianBlur(cv2.medianBlur(c8, 15), 9)
    col = c8.astype(f32) / 255.
    # four value masses, each a local average colour (hue keeps its variation), edges kept hard between masses
    L = col @ np.array([.3, .59, .11], f32)
    m = a > .5
    qs = np.quantile(L[m], [.22, .48, .74]) if m.any() else [.3, .5, .7]
    lev = np.digitize(L, qs).astype(np.int32)
    flat = np.zeros_like(col)
    for k in range(4):
        mk = ((lev == k) & m).astype(f32)
        num = cv2.blur(col * mk[..., None], (61, 61)); den = cv2.blur(mk, (61, 61))[..., None]
        flat = np.where((lev == k)[..., None], num / np.maximum(den, 1e-4), flat)
    col = np.where(m[..., None], .75 * flat + .25 * col, col).astype(f32)
    # the masses still meet along the prisms' straight facet edges: push the paint about with a slow noise field so
    # every edge between two values wanders like weathered rock (the coastline, the alpha, stays where it is)
    mf = m.astype(f32)
    fill = cv2.GaussianBlur(col * mf[..., None], (0, 0), 12) / np.maximum(cv2.GaussianBlur(mf, (0, 0), 12)[..., None], 1e-4)
    colf = np.where(m[..., None], col, fill).astype(f32)
    yy, xx = np.mgrid[0:H, 0:W].astype(f32)
    dx = fbm(H, W, (140, 55), (1, .4), 161) * 20.
    dy = fbm(H, W, (140, 55), (1, .4), 162) * 20.
    col = np.where(m[..., None], cv2.remap(colf, xx + dx, yy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), col).astype(f32)
    lev = np.where(m, cv2.remap(lev.astype(f32), xx + dx, yy + dy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT).astype(np.int32), lev)
    ang = fbm(H, W, (300, 120), (1, .5), 149) * .8
    g = repaint(col, (12, 6, 3), seed=151, angle=ang, lab=lev * m, mask=m.astype(f32), thr=(0, .008, .012), density=1.0, aspect=2.4,
                jit=(.006, .016, .02), op=.7, dry=.3, curve=.3, bristle=.05)
    g = mottle(g, .02, 153, .005, scales=(80, 25, 8))
    col = np.where((a > .02)[..., None], g, col)
    return np.dstack([col * a[..., None], a]).astype(f32)


def _grass(cam, Li):
    """the plateau's winter turf, seen from above: olive and straw, laid in short tufts leaning downwind; ragged at
    its edge and broken where the rock shows through.  Over the rock layer (premultiplied)."""
    from lp import plants
    U, V, t = cam.uv((0., 0., AT[2]), (1., 0., 0.), (0., 1., 0.))
    cx, cy = AT[0] + 1.6, AT[1] - .6
    e = ((U - cx) / 7.4) ** 2 + ((V - cy) / 5.6) ** 2
    n1 = fbm(H, W, (160, 40, 9), (1, .6, .45), 181)
    m = (e + .25 * n1 < 1.) & (n1 < .75) & (t > 0) & (Li[..., 3] > .5)
    pal = SS.RPAL['day']['grass']
    v = np.clip(.38 + .22 * fbm(H, W, (220, 70, 20), (1, .5, .3), 183), 0, 1)
    base = mix(plants.pick(pal, v), rgb('#9a8e70'), .38).astype(f32)
    r = np.random.default_rng(185)
    cv = Canvas(H, W, img=base.copy())
    ys, xs = np.nonzero(m)
    k = r.random(len(xs)) < .05
    xs, ys = xs[k].astype(f32), ys[k].astype(f32)
    nn = len(xs)
    if nn:
        wd_ang = \
            float(_screen_dir(cam, np.array([AT[0]]), np.array([AT[1]]), WIND_W)[0][0])
        cols = mix(plants.pick(pal, np.clip(v[ys.astype(int), xs.astype(int)] + r.normal(0, .14, nn), 0, 1)), rgb('#a89a74'), .35)
        cols = jit_color(cols.astype(f32), r, .008, .03, .03)
        cv.strokes(arcs(xs, ys, wd_ang + r.normal(0, .35, nn), r.uniform(5, 16, nn), r.normal(0, .4, nn), K=4),
                   r.uniform(1.5, 3.5, nn), cols, op=r.uniform(.4, .8, nn), dry=.35, seed=187, shape='leaf', bristle=.06)
    g = cv.img
    a = cv2.GaussianBlur(m.astype(f32), (0, 0), 1.2)
    a = np.clip(a * 1.3, 0, 1) * Li[..., 3]
    col = Li[..., :3] / np.maximum(Li[..., 3:4], 1e-4)
    col = col * (1 - a[..., None]) + g * a[..., None]
    return np.dstack([col * Li[..., 3:4], Li[..., 3]]).astype(f32)


def _surf(Li, seed=155):
    """white water where the rock meets the sea: broken dabs along the waterline, lying along it, some thrown out a
    little onto the water; a second, fainter lace a stroke's width off (the backwash)"""
    a = (Li[..., 3] > .5).astype(np.uint8)
    edge = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    ys, xs = np.nonzero(edge)
    if len(xs) == 0: return Li
    r = np.random.default_rng(seed)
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
               op=np.where(far, r.uniform(.25, .5, n), r.uniform(.55, .9, n)), dry=.4, seed=seed + 2, shape='leaf', bristle=.06)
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
    for k in np.linspace(.3, 64., 160):
        zz = (zg - AT[2]) + k * s[2] / np.hypot(s[0], s[1])
        qq = q + s[:2] / np.hypot(s[0], s[1]) * k
        inside = (np.hypot(qq[..., 0], qq[..., 1]) < _R(np.clip(zz, 0, lh.Z_DECK))) & (zz < lh.Z_DECK + 4.4)
        sh = np.maximum(sh, inside)
    sh = cv2.GaussianBlur(sh.astype(f32), (0, 0), 6)
    return np.where(t > 0, sh, 0).astype(f32)



# the sea wind, as world direction (the water's crests lie across it); in the gallery shots it blows screen right->left
WIND_W = np.array([math.cos(math.radians(AZ + 150.)), math.sin(math.radians(AZ + 150.))])
CREST_W = np.array([-WIND_W[1], WIND_W[0]])
SEA = dict(deep='#3a6288', mid='#4a78a0', lit='#7aa0c0', trough='#30527a', shallow='#4e8c9c', shallow_hi='#7ab4b8',
           haze='#a8c0d8', foam='#f0f6ff')


def _screen_dir(cam, X, Y, dirw, step=.6):
    """screen angle of a world direction lying on the sea plane, at world points X, Y"""
    P0 = np.c_[X, Y, np.zeros_like(X)]
    P1 = P0 + np.c_[np.full_like(X, dirw[0]), np.full_like(X, dirw[1]), np.zeros_like(X)] * step
    a, _ = cam.project(P0); b, _ = cam.project(P1)
    return np.arctan2(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0]), np.hypot(b[:, 1] - a[:, 1], b[:, 0] - a[:, 0]) / step


def _sea_top(cam, land):
    """the sea seen from straight above, from 23 m: no horizon rows here.  A dark, cool wash with large soft
    patches (wind-ruffled and calm water), light teal over the shallows round the rock, then the water itself laid
    in stroke by stroke: short slightly bent marks lying along the crests (across the wind), each its own length,
    tilt and tone, clustered in wave groups; a few lit crest flicks on top.  -> rgb, sea mask"""
    h, w = cam.h, cam.w
    U, V, t = cam.uv((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    ok = (t > 0) & (land < .5)
    pxm = cam.f / np.maximum(t, 1.)                                        # px per metre on the water
    ruff = fbm(h, w, (520, 200, 70), (1, .5, .2), 161)                    # ruffled / calm patches
    base = mix(rgb(SEA['deep']), rgb(SEA['mid']), np.clip(.5 + .45 * ruff, 0, 1)[..., None])
    # shallows: within ~5 m of the rock the water goes teal and lighter (the rock shelf under it)
    dpx = cv2.distanceTransform((land < .5).astype(np.uint8), cv2.DIST_L2, 5)
    dm = dpx / np.maximum(pxm, 1.)
    wob = fbm(h, w, (90, 30), (1, .5), 163)
    sh = np.clip(1 - (dm + 1.2 * wob) / 5.5, 0, 1) ** 1.5
    base = mix(base, rgb(SEA['shallow']), (.6 * sh)[..., None])
    base = mix(base, rgb(SEA['shallow_hi']), (.35 * np.clip(1 - dm / 1.6, 0, 1) ** 2)[..., None])
    r = np.random.default_rng(165)
    cv = Canvas(h, w, img=base.astype(f32))
    # (count, length m, width m, opacity, (trough below, lit below, else foam), seed, how much calm water thins them)
    for (n, Lm, Wm, opr, kinds, sd, cl) in ((900, (3.0, 8.0), (.30, .70), (.12, .30), (.5, 1.0), 166, .5),
                                            (2600, (1.0, 3.2), (.07, .16), (.20, .45), (.45, .92), 167, .9),
                                            (500, (.4, 1.2), (.04, .08), (.45, .80), (.0, .55), 168, 1.0)):
        xx = r.uniform(0, w, n * 2); yy = r.uniform(0, h, n * 2)
        ix, iy = np.clip(xx.astype(int), 0, w - 1), np.clip(yy.astype(int), 0, h - 1)
        # wave groups: strokes thicker where the water is ruffled
        keep = ok[iy, ix] & (r.random(n * 2) < np.clip(1 - cl * (.6 - .6 * ruff[iy, ix]), .05, 1))
        xx, yy, ix, iy = xx[keep][:n], yy[keep][:n], ix[keep][:n], iy[keep][:n]
        m = len(xx)
        if m == 0: continue
        ang, sc = _screen_dir(cam, U[iy, ix], V[iy, ix], CREST_W)
        ang = ang + r.normal(0, .22, m)
        L = r.uniform(*Lm, m) ** 1.0 * sc
        wd = np.clip(r.uniform(*Wm, m) * sc, .8, 14)
        k = r.random(m)
        bc = base[iy, ix]
        lo, hi = kinds
        col = np.where((k < lo)[:, None], mix(bc, rgb(SEA['trough']), .30),
                       np.where((k < hi)[:, None], mix(bc, rgb(SEA['lit']), .28 + .25 * sh[iy, ix, None]),
                                mix(bc, rgb(SEA['foam']), .45)))
        col = jit_color(np.clip(col, 0, 1).astype(f32), r, .004, .02, .025)
        P = arcs(xx, yy, ang, L, r.normal(0, .35, m), K=5)
        cv.strokes(P, wd, col, op=r.uniform(*opr, m), dry=r.uniform(.15, .5, m), seed=sd, shape='leaf', bristle=.05)
    out = mottle(cv.img, .012, 169, .003, scales=(120, 40, 12))
    return np.clip(out, 0, 1).astype(f32), ok.astype(f32), U.astype(f32), V.astype(f32)


class SeaCaps:
    """whitecaps seen from above: each a few dry white dabs lying along its crest, its own size, birth and life,
    drifting downwind; on twos"""

    def __init__(self, cam, ok, U, V, n=420, seed=171):
        r = np.random.default_rng(seed)
        h, w = ok.shape
        xx = r.uniform(0, w, n * 3).astype(int); yy = r.uniform(0, h, n * 3).astype(int)
        keep = ok[yy, xx] > .5
        xx, yy = xx[keep][:n], yy[keep][:n]
        m = len(xx)
        self.cam = cam
        self.X, self.Y = U[yy, xx].astype(float), V[yy, xx].astype(float)
        self.size = r.uniform(.25, 1.1, m) * (1 + (r.random(m) < .12))
        self.t0, self.life, self.per = r.uniform(0, 4, m), r.uniform(.8, 2.2, m), r.uniform(2.5, 5.5, m)
        self.seed = r.integers(0, 1 << 20, m)
        self.n = m

    def draw(self, img, f, shade=None):
        t = (f // 2) * 2 / FPS
        age = (t - self.t0) % self.per
        live = age < self.life
        if not live.any(): return img
        a = age[live] / self.life[live]
        k = np.where(a < .2, a / .2, (1 - a) / .8) ** 1.1
        X = self.X[live] + WIND_W[0] * 1.6 * age[live]
        Y = self.Y[live] + WIND_W[1] * 1.6 * age[live]
        ang, sc = _screen_dir(self.cam, X, Y, CREST_W)
        xy, _ = self.cam.project(np.c_[X, Y, np.zeros_like(X)])
        sz = self.size[live]; sdd = self.seed[live]
        rr = np.random.default_rng(int(f // 2) * 7 + 3)
        xs, ys, angs, Ls, wds, ops = [], [], [], [], [], []
        for j in range(3):                                        # each cap: a few dabs strung along its crest
            o = (j - 1) * sz * .55 * sc + rr.normal(0, 1.5, len(sz))
            xs.append(xy[:, 0] + np.cos(ang) * o + rr.normal(0, 1.2, len(sz)))
            ys.append(xy[:, 1] + np.sin(ang) * o + rr.normal(0, 1.2, len(sz)))
            angs.append(ang + rr.normal(0, .3, len(sz)))
            Ls.append(np.clip(sz * sc * (.5 + .4 * ((sdd + j) % 3) / 2.) * (.6 + .4 * k), 2, 40))
            wds.append(np.clip(sz * sc * .12 * (.6 + .5 * k), .8, 5))
            ops.append(np.clip(k * (.95 - .25 * j), 0, 1))
        x, y, an, L, wd, op = [np.concatenate(q) for q in (xs, ys, angs, Ls, wds, ops)]
        ok = (x > -20) & (x < W + 20) & (y > -20) & (y < H + 20) & (op > .03)
        if not ok.any(): return img
        x, y, an, L, wd, op = x[ok], y[ok], an[ok], L[ok], wd[ok], op[ok]
        cv = Canvas(H, W, layer=True, color=SEA['foam'])
        cols = np.repeat(rgb(SEA['foam'])[None], len(x), 0).astype(f32)
        cv.strokes(arcs(x, y, an, L, rr.normal(0, .3, len(x)), K=4), wd, cols, op=op, dry=.45, seed=173 + f // 2, shape='leaf', bristle=.08)
        S = cv.layer()
        if shade is not None:                                     # foam in the tower's shadow goes cool
            S = np.dstack([S[..., :3] * (1 - .35 * shade[..., None]) + S[..., 3:4] * rgb('#8a9ac8') * .35 * shade[..., None], S[..., 3]])
        return comp.over(img, S.astype(f32))


def _roof(cam):
    """the cottage roof at the tower foot, seen from above: two slate slopes, a ridge, the chimney; the far slope
    in the sun.  -> premultiplied rgba layer"""
    A = AT + np.array([lh.HOUSE_AT[0], lh.HOUSE_AT[1], -.15])
    Lx, Dy, Hw, Hr = lh.HOUSE_DIM
    ov = .28
    rp = [rgb(c) for c in TP['roof']]
    Ls = SUN / np.linalg.norm(SUN)
    cv = Canvas(H, W, layer=True, color=TP['roof'][2])
    lab = np.zeros((H, W), np.int32)
    gcol = np.zeros((H, W, 3), f32); ga = np.zeros((H, W), f32)
    for k, sg in enumerate((-1, 1)):
        Q = np.array([[-Lx / 2 - ov, 0, Hr], [Lx / 2 + ov, 0, Hr], [Lx / 2 + ov, sg * (Dy / 2 + ov), Hw - .15], [-Lx / 2 - ov, sg * (Dy / 2 + ov), Hw - .15]])
        n = np.array([0, sg * (Hr - Hw + .15), Dy / 2 + ov]); n /= np.linalg.norm(n)
        v = np.clip(.22 + .55 * max(0., n @ Ls) * 1.6, 0, .78)
        v = float(np.clip(v + (.14 if n @ Ls > .5 else -.10), .12, .84))       # the sunny slope and the other, apart
        c = ramp(np.array([v * .999]), [(i / (len(rp) - 1), cc) for i, cc in enumerate(rp)])[0]
        xy, _ = cam.project(A + Q)
        q = np.round(xy * 8).astype(np.int32)
        cv2.fillPoly(lab, [q], k + 1, cv2.LINE_AA, 3)
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [q], 255, cv2.LINE_AA, 3)
        mm = m.astype(f32) / 255.
        gcol = gcol * (1 - mm[..., None]) + c * mm[..., None]; ga = np.maximum(ga, mm)
    # chimney at the west gable end, its sunny top
    ch = np.array([[-Lx / 2 + .35, -.25, Hr + .5], [-Lx / 2 + .85, -.25, Hr + .5], [-Lx / 2 + .85, .25, Hr + .5], [-Lx / 2 + .35, .25, Hr + .5]])
    xy, _ = cam.project(A + ch)
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.round(xy * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    mm = m.astype(f32) / 255.
    gcol = gcol * (1 - mm[..., None]) + rgb(TP['stone'][4]) * mm[..., None]; ga = np.maximum(ga, mm)
    lab[m > 0] = 9
    # courses of slate along the ridge: strokes in the slope's direction of the ridge
    ridge = cam.project(A + np.array([[-1., 0, Hr], [1., 0, Hr]]))[0]
    ra = math.atan2(ridge[1, 1] - ridge[0, 1], ridge[1, 0] - ridge[0, 0])
    g = repaint(gcol, (5, 2.5), seed=175, angle=np.full((H, W), ra, f32), lab=lab, mask=(ga > .5).astype(f32),
                thr=(0, .02), density=1.0, aspect=2.0, jit=(.006, .02, .02), op=.7, dry=.3, curve=.1, bristle=.05)
    g = mottle(g, .02, 177, .004, scales=(40, 14, 5))
    col = np.where((ga > .02)[..., None], g, gcol)
    # weather: the slate darker and greener toward the eaves where the rain runs off, rows of slate as broken lines
    # along the ridge, and coins of orange lichen (it loves sea-air slate)
    rr = np.random.default_rng(179)
    lines = Canvas(H, W, layer=True, color=TP['roof'][0])
    for sg in (-1, 1):
        for t in np.arange(.12, 1.0, .11):
            yv = sg * (Dy / 2 + ov) * t; zv = Hr + (Hw - .15 - Hr) * t
            u = np.linspace(-Lx / 2 - ov, Lx / 2 + ov, 24)
            P3 = np.c_[u, np.full_like(u, yv), np.full_like(u, zv)] + A
            xy, _ = cam.project(P3)
            keep = rr.random(len(xy) - 1) > .22
            segs = [xy[i:i + 2] for i in range(len(xy) - 1) if keep[i]]
            if segs:
                Pp = np.array([np.linspace(a_, b_, 3) for a_, b_ in segs])
                lines.strokes(Pp, np.full(len(segs), 1.1), np.repeat(rgb(TP['roof'][0])[None], len(segs), 0), op=rr.uniform(.25, .5, len(segs)), dry=.4, seed=int(180 + 10 * t + sg))
    LL = lines.layer()
    col = col * (1 - LL[..., 3:4] * ga[..., None]) + LL[..., :3] * ga[..., None]
    eave = np.zeros((H, W), f32)
    for sg in (-1, 1):
        Q = np.array([[-Lx / 2 - ov, sg * (Dy / 2 + ov) * .55, Hr + (Hw - .15 - Hr) * .55], [Lx / 2 + ov, sg * (Dy / 2 + ov) * .55, Hr + (Hw - .15 - Hr) * .55],
                      [Lx / 2 + ov, sg * (Dy / 2 + ov), Hw - .15], [-Lx / 2 - ov, sg * (Dy / 2 + ov), Hw - .15]])
        xy, _ = cam.project(A + Q)
        mm = np.zeros((H, W), np.uint8); cv2.fillPoly(mm, [np.round(xy * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
        eave = np.maximum(eave, mm.astype(f32) / 255.)
    eave = cv2.GaussianBlur(eave, (0, 0), 9) * (.6 + .4 * np.clip(fbm(H, W, (40, 14), (1, .5), 181) + .5, 0, 1))
    col = col + (eave * ga * .30)[..., None] * (rgb('#4e5a58') - col)
    ys, xs = np.nonzero(ga > .9)
    if len(ys):
        idx = rr.choice(len(ys), 6)
        idx = np.concatenate([np.argsort((ys - ys[i]) ** 2 + (xs - xs[i]) ** 2)[rr.integers(0, 400, 4)] for i in idx])     # in little colonies
        lc = Canvas(H, W, layer=True, color='#c8904a')
        n_ = len(idx)
        lc.strokes(arcs(xs[idx].astype(f32), ys[idx].astype(f32), rr.uniform(0, 6, n_), rr.uniform(2, 6, n_), rr.normal(0, .6, n_)),
                   rr.uniform(1.5, 3.0, n_), jit_color(np.repeat(rgb('#b48c5e')[None], n_, 0), rr, .02, .05, .05), op=rr.uniform(.25, .5, n_), dry=.5, seed=183, shape='round')
        LC = lc.layer()
        col = col * (1 - LC[..., 3:4] * ga[..., None]) + LC[..., :3] * ga[..., None]
    # eaves and verges: a warm-dark painted edge, so the roof reads as a thing and not a tint
    for sg in (-1, 1):
        Q = np.array([[-Lx / 2 - ov, 0, Hr], [-Lx / 2 - ov, sg * (Dy / 2 + ov), Hw - .15], [Lx / 2 + ov, sg * (Dy / 2 + ov), Hw - .15], [Lx / 2 + ov, 0, Hr]])
        xy, _ = cam.project(A + Q)
        cv2.polylines(col, [np.round(xy * 8).astype(np.int32)], False, tuple(float(x) for x in rgb('#3e3a58')), 2, cv2.LINE_AA, 3)
    # the ridge: one dark line, a little broken
    p0, p1 = cam.project(A + np.array([[-Lx / 2 - ov, 0, Hr], [Lx / 2 + ov, 0, Hr]]))[0]
    cv2.line(col, tuple(np.round(p0 * 8).astype(int)), tuple(np.round(p1 * 8).astype(int)), tuple(float(x) for x in rgb(TP['roof'][0])), 2, cv2.LINE_AA, 3)
    # the cottage's own shadow on the plateau, thrown away from the sun (it fills the cast-shadow channel)
    sh = np.zeros((H, W), np.uint8)
    Lsn = SUN / np.linalg.norm(SUN)
    box = np.array([[u, v, w] for u in (-Lx / 2, Lx / 2) for v in (-Dy / 2, Dy / 2) for w in (0., Hw, Hr)]) + A
    gz = AT[2]
    G_ = box - Lsn[None] * ((box[:, 2] - gz) / Lsn[2])[:, None]
    pts = np.vstack([cam.project(np.c_[box[:, :2], np.full(len(box), gz)])[0], cam.project(G_)[0]])
    hull = cv2.convexHull(np.round(pts * 8).astype(np.int32))
    cv2.fillPoly(sh, [hull], 255, cv2.LINE_AA, 3)
    shf = cv2.GaussianBlur(sh.astype(f32) / 255., (0, 0), 2.0) * (1 - ga)
    return np.dstack([col * ga[..., None], ga]).astype(f32), shf.astype(f32)


def _haze(img, amt):
    """air between us and the ground 20 m below: a cool veil"""
    return img + amt * (rgb(SEA['haze']) - img)


class Shot:
    n = 96
    finish = dict(hal_amt=.16, vig=.16)
    M = dict(gull_scale=140., gull_scale_end=26., wind=world.WIND[KEY],
             light=dict(dir=(.6, .8), color='#fff0d8', amt=.55), fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.45),
             order=('gull',), ground=1100.)

    def setup(self):
        cv2.setNumThreads(2)
        cam = CAM
        # the fall: from just beyond the rail, a metre and a half under our eye, down toward the foot's shadow
        # (falling things run to the nadir on screen); it is still well above the rock when the cut comes
        p0 = cam.eye + OUT * .9 + TAN * -.4 + np.array([0, 0, -1.6])
        p1 = cam.eye + OUT * -.6 + TAN * .3 + np.array([0, 0, -9.5])
        (a, b), _ = cam.project(np.array([p0, p1]))
        self.M = dict(self.M, fall_from=(float(a[0]), float(a[1])), fall_to=(float(b[0]), float(b[1])))

        def mid():
            r = np.random.default_rng(3)
            rocks = island.layout(tuple(AT), r)
            light = SUN * np.array([1, 1, .6]) + np.array([0, 0, .45])
            Li, info = island.paint_rocks(cam, rocks, SS.RPAL['day'], light=light, seed=3, wet=.35, sizes=(16, 8, 4), dabs=.4)
            Li = _soften_rocks(Li)
            Li = _grass(cam, Li)
            Lr, rsh = _roof(cam)
            Li = GL.over4(Lr, Li)
            S1 = _surf(Li, 155); S2 = _surf(Li, 255)
            sh = np.maximum(_shadow_on_ground(cam, AT[2]), rsh)
            shs = _shadow_on_ground(cam, 0.)
            Lt, _ = _tower_layer(cam)
            return np.dstack([Lt, S1, S2, sh, shs])
        Mx = _cached('mid', mid)
        self.tower, self.r1, self.r2 = Mx[..., :4].copy(), Mx[..., 4:8].copy(), Mx[..., 8:12].copy()
        self.shadow, self.shsea = Mx[..., 12].copy(), Mx[..., 13].copy()

        def far():
            sea, ok, U, V = _sea_top(cam, self.r1[..., 3])
            return np.dstack([sea, ok, U, V])
        F = _cached('far', far)
        self.sea, self.seamask = F[..., :3].copy(), F[..., 3].copy()
        self.caps = SeaCaps(cam, self.seamask, F[..., 4], F[..., 5])

    def frame(self, f):
        img = self.caps.draw(self.sea.copy(), f, shade=self.shsea)
        sh = self.shsea[..., None] * (1 - self.r1[..., 3:4])
        img = img * (1 - .5 * sh) + img * rgb('#4a5a9a') * .5 * sh * 1.15
        # the surf at the rock breathes: two lays of foam, one swelling as the other thins (on twos)
        t = (f // 2) * 2 / FPS
        k = .5 + .5 * math.sin(2 * math.pi * t / 2.6)
        rocks = self.r1 * (1 - k) + self.r2 * k
        img = comp.over(img, rocks)
        sh = self.shadow[..., None] * rocks[..., 3:4]
        img = img * (1 - .85 * sh) + img * rgb('#545494') * .85 * sh * 1.1
        img = _haze(img, .23)
        img = comp.over(img, self.tower)
        import gullact
        img = gullact.draw(img, KEY, f, self.M)
        return img

    def actors(self, f):
        import gullact
        return [dict(a) for a in gullact.actors(KEY, f, self.M)]
