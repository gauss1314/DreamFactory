"""The cottage at the foot of the tower, inside (s6 night by the stove, s8 the window, s9 a winter morning).
Owned by the interior lane.

World metres, +X right, +Y forward (towards the front wall and its window), +Z up.
The room: iron stove on the left wall, the window in the front wall (the warm window seen from outside in s1/s5),
the basket right of the stove, two crates stacked under the window, the door in the right wall.  Wooden floor,
rubble stone up to the dado, boards above, a boarded ceiling on three beams.

How it is painted (the point of this set): a camera ray-casts the geometry once (material, element, position,
normal), and then the picture is painted again piece by piece.  Every plank, stone, crate board, stripe of the rug
and band of the basket is an element with its own pigment; the brush goes over each element on its own (strokes
clipped to it, running along it), with hand-cut wobbly edges.  Light is not shaded per pixel: each light is
averaged over each element and stepped into a few values, so it arrives board by board; the sun patch is laid on
as its own hard-edged marks.  Edges stay crisp in the light and are lost in the shadows.
"""
import math, os, hashlib
import numpy as np, cv2
from lp import W, H, cache_path
from lp.paint import rgb, mix, smooth, ramp, fbm, warp_by, repaint, Canvas, arcs, jit_color, mottle, f32, lum
from lp.cam import Camera3D, voronoi_crevice

cv2.setNumThreads(2)
VER = 'c13'

# ------------------------------------------------------------------ the room
X0, X1 = -1.9, 1.9          # left wall (stove), right wall (door)
Y0, Y1 = -1.6, 2.2          # back (behind the cameras), front wall with the window
ZC = 2.25                   # ceiling
Z_DADO = .82                # rubble stone below, boards above
WALL_T = .34                # thickness of the front wall (the window reveal)
WIN = (.10, .92, .92, 1.72)  # window opening in the front wall: x0, x1, z0, z1
GLASS_Y = Y1 + .22          # the glass sits deep in the reveal
STOVE = (X0 + .05, X0 + .58, .62, 1.18, .20, .76)   # iron body x0 x1 y0 y1 z0 z1 (on legs)
STOVE_DOOR = (.76, 1.04, .28, .56)                   # the firebox door on its +x face: y0 y1 z0 z1 (open, fire inside)
FIRE = np.array([X0 + .45, .90, .38])                # the heart of the fire (inside the box)
FLUE = (X0 + .30, .90, .075)                         # flue pipe x, y, radius (to the ceiling)
HEARTH = (X0, X0 + .95, .38, 1.42, 0., .035)
BASKET = (-.92, .64, .25, 0., .19)                   # x, y, radius, z0, z1 (woven, open top)
BED_Z = .13                                          # the folded blanket in the basket
CRATES = [(.60, 1.26, 1.72, 2.20, 0., .40), (.66, 1.18, 1.78, 2.18, .40, .70)]   # two crates, stacked, under the right half of the window
DOOR = (.05, 1.02, 0., 1.86)                         # in the right wall: y0 y1 z0 z1
RUG = (-.62, .98, .02, 1.36, 0., .012)
SHELF = (-1.55, -.25, Y1 - .20, Y1, 1.40, 1.44)      # a shelf on the front wall, left of the window
BEAMS = (-.55, .55, 1.55)                            # y of the ceiling beams
BEAM_W, BEAM_D = .075, .16
JARS = [(-1.42, Y1 - .10, .075, 1.44, 1.62, '#7a8a8a'), (-1.22, Y1 - .10, .06, 1.44, 1.56, '#a85a3c'),
        (-1.02, Y1 - .11, .085, 1.44, 1.66, '#c8b48a'), (-.78, Y1 - .10, .055, 1.44, 1.53, '#5a6a8e'),
        (-.56, Y1 - .10, .07, 1.44, 1.60, '#8a5a52'),
        (-1.62, .30, .13, 0., .30, '#6e5a4a'),           # a wooden bucket of kindling by the hearth
        (X0 + .31, .88, .085, .76, .90, '#3e3a4c')]       # the kettle on the stove
LOGBOX = (-1.86, -1.42, -.15, .30, 0., .26)

# materials
(M_FLOOR, M_STONE, M_MORTAR, M_BOARD, M_CEIL, M_BEAM, M_STOVE, M_FIRE, M_FLUE, M_HEARTH, M_BASKET, M_BED, M_CRATE,
 M_FRAME, M_GLASS, M_SILL, M_DOOR, M_RUG, M_SHELF, M_JAR, M_LOGS, M_REVEAL) = range(1, 23)

ALB = {M_FLOOR: '#8a6248', M_STONE: '#8a7c80', M_MORTAR: '#5e5262', M_BOARD: '#8c6c52', M_CEIL: '#6e5040',
       M_BEAM: '#5e4234', M_STOVE: '#2c2834', M_FIRE: '#ff9a4a', M_FLUE: '#2e2a38', M_HEARTH: '#9a8a86',
       M_BASKET: '#b08a58', M_BED: '#b8a890', M_CRATE: '#9a7650', M_FRAME: '#7a5a48', M_GLASS: '#3a4072',
       M_SILL: '#8a6a52', M_DOOR: '#7a5440', M_RUG: '#9a4a3c', M_SHELF: '#7a5844', M_JAR: '#8a8a8a',
       M_LOGS: '#7a5a42', M_REVEAL: '#c8bcb0'}

CAMS = {
    's6': dict(eye=(0.0, -.60, .42), target=(-.55, 1.30, .50), f=1150),
    's9': dict(eye=(.25, -.10, .48), target=(-.05, 1.95, .62), f=1200),
    's8': dict(eye=(.22, 1.10, 1.42), target=(.40, 2.42, 1.29), f=1720),       # the window close, a little from above so the sill outside shows
}


def camera(key):
    c = CAMS[key]
    return Camera3D(c['eye'], c['target'], c['f'], W, H, cx=W * .5, cy=H * .5)


def layout_tag(key):
    h = hashlib.md5(repr((CAMS[key], WIN, STOVE, BASKET, CRATES, DOOR, RUG, SHELF, BEAMS, JARS, VER)).encode()).hexdigest()
    return h[:6]


# ------------------------------------------------------------------ ray casting
def _box(eye, d, x0, x1, y0, y1, z0, z1):
    lo = np.array([x0, y0, z0], f32); hi = np.array([x1, y1, z1], f32)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1.0 / d
        ta = (lo - eye) * inv; tb = (hi - eye) * inv
    tmin = np.nan_to_num(np.minimum(ta, tb), nan=-np.inf); tmax = np.nan_to_num(np.maximum(ta, tb), nan=np.inf)
    t0 = tmin.max(-1); t1 = tmax.min(-1)
    ok = (t1 >= t0) & (t0 > .02)
    ax = tmin.argmax(-1)
    n = np.zeros(d.shape, f32)
    sgn = -np.sign(np.take_along_axis(d, ax[..., None], -1)[..., 0])
    for k in range(3): n[..., k] = np.where(ax == k, sgn, 0)
    return np.where(ok, t0, np.inf).astype(f32), n


def _cyl(eye, d, cx, cy, r, z0, z1, inside=False):
    ex, ey = eye[0] - cx, eye[1] - cy
    a = d[..., 0] ** 2 + d[..., 1] ** 2
    b = 2 * (ex * d[..., 0] + ey * d[..., 1])
    c = ex * ex + ey * ey - r * r
    disc = b * b - 4 * a * c
    sq = np.sqrt(np.maximum(disc, 0))
    t = ((-b + sq) if inside else (-b - sq)) / (2 * a + 1e-9)
    z = eye[2] + t * d[..., 2]
    ok = (disc > 0) & (t > .02) & (z >= z0) & (z <= z1)
    t = np.where(ok, t, np.inf).astype(f32)
    p = eye + d * np.where(np.isfinite(t), t, 0)[..., None]
    rr = np.hypot(p[..., 0] - cx, p[..., 1] - cy) + 1e-6
    sg = -1. if inside else 1.
    n = np.stack([(p[..., 0] - cx) / rr * sg, (p[..., 1] - cy) / rr * sg, np.zeros_like(rr)], -1).astype(f32)
    return t, n


def _disc(eye, d, cx, cy, r, z):
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (z - eye[2]) / d[..., 2]
    x = eye[0] + t * d[..., 0]; y = eye[1] + t * d[..., 1]
    ok = np.isfinite(t) & (t > .02) & (np.hypot(x - cx, y - cy) <= r)
    return np.where(ok, t, np.inf).astype(f32)


def _plane(eye, d, ax, v, lo, hi):
    """axis-aligned plane coordinate ax = v, limited to the rectangle lo..hi on the other two axes"""
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (v - eye[ax]) / d[..., ax]
    p = eye + d * np.where(np.isfinite(t), t, 0)[..., None]
    ok = np.isfinite(t) & (t > .02)
    o = [k for k in range(3) if k != ax]
    for k, a, b in zip(o, lo, hi):
        ok &= (p[..., k] >= a) & (p[..., k] <= b)
    return np.where(ok, t, np.inf).astype(f32)


def geometry(cam):
    d = cam.rays()
    eye = cam.eye.astype(f32)
    T = np.full(d.shape[:2], np.inf, f32); mat = np.zeros(d.shape[:2], np.int16); N = np.zeros(d.shape, f32)

    def take(t, m, n):
        nonlocal T
        k = t < T
        T = np.where(k, t, T); mat[k] = m
        N[k] = n[k] if np.ndim(n) == 3 else n

    big = 99.
    take(_plane(eye, d, 2, 0., (X0, Y0), (X1, Y1 + WALL_T)), M_FLOOR, np.array([0, 0, 1.], f32))
    take(_plane(eye, d, 2, ZC, (X0, Y0), (X1, Y1)), M_CEIL, np.array([0, 0, -1.], f32))
    # walls: stone below the dado, boards above
    for ax, v, n, lo, hi in ((0, X0, (1, 0, 0), (Y0, 0), (Y1, ZC)), (0, X1, (-1, 0, 0), (Y0, 0), (Y1, ZC)),
                             (1, Y0, (0, 1, 0), (X0, 0), (X1, ZC))):
        t = _plane(eye, d, ax, v, lo, hi)
        z = eye[2] + t * d[..., 2]
        take(np.where(z < Z_DADO, t, np.inf), M_STONE, np.array(n, f32))
        take(np.where(z >= Z_DADO, t, np.inf), M_BOARD, np.array(n, f32))
    # front wall with the window hole and its reveal
    t = _plane(eye, d, 1, Y1, (X0, 0), (X1, ZC))
    p = eye + d * np.where(np.isfinite(t), t, 0)[..., None]
    hole = (p[..., 0] > WIN[0]) & (p[..., 0] < WIN[1]) & (p[..., 2] > WIN[2]) & (p[..., 2] < WIN[3])
    t = np.where(hole, np.inf, t)
    z = p[..., 2]
    take(np.where(z < Z_DADO, t, np.inf), M_STONE, np.array([0, -1, 0.], f32))
    take(np.where(z >= Z_DADO, t, np.inf), M_BOARD, np.array([0, -1, 0.], f32))
    for ax, v, n, lo, hi in ((0, WIN[0], (1, 0, 0), (Y1, WIN[2]), (GLASS_Y, WIN[3])), (0, WIN[1], (-1, 0, 0), (Y1, WIN[2]), (GLASS_Y, WIN[3])),
                             (2, WIN[3], (0, 0, -1), (WIN[0], Y1), (WIN[1], GLASS_Y))):
        take(_plane(eye, d, ax, v, lo, hi), M_REVEAL, np.array(n, f32))
    take(_plane(eye, d, 2, WIN[2], (WIN[0] - .05, Y1 - .07), (WIN[1] + .05, GLASS_Y)), M_SILL, np.array([0, 0, 1.], f32))
    t_, n_ = _box(eye, d, WIN[0] - .05, WIN[1] + .05, Y1 - .07, Y1, WIN[2] - .05, WIN[2])
    take(t_, M_SILL, n_)
    # the glass and its frame (a cross of mullions), seen through the reveal
    t = _plane(eye, d, 1, GLASS_Y, (WIN[0], WIN[2]), (WIN[1], WIN[3]))
    p = eye + d * np.where(np.isfinite(t), t, 0)[..., None]
    xm, zm = (WIN[0] + WIN[1]) / 2, WIN[2] + (WIN[3] - WIN[2]) * .55
    fr = (np.abs(p[..., 0] - xm) < .022) | (np.abs(p[..., 2] - zm) < .022) | (p[..., 0] < WIN[0] + .045) | (p[..., 0] > WIN[1] - .045) \
        | (p[..., 2] < WIN[2] + .05) | (p[..., 2] > WIN[3] - .045)
    take(np.where(fr, t, np.inf), M_FRAME, np.array([0, -1, 0.], f32))
    take(np.where(~fr, t, np.inf), M_GLASS, np.array([0, -1, 0.], f32))
    # ceiling beams
    for yb in BEAMS:
        t_, n_ = _box(eye, d, X0, X1, yb - BEAM_W, yb + BEAM_W, ZC - BEAM_D, ZC)
        take(t_, M_BEAM, n_)
    # the stove: legs, body, the flue to the ceiling, the hearth stone
    x0, x1, y0, y1, z0, z1 = STOVE
    t_, n_ = _box(eye, d, *HEARTH); take(t_, M_HEARTH, n_)
    for lx in (x0 + .04, x1 - .07):
        for ly in (y0 + .04, y1 - .07):
            t_, n_ = _box(eye, d, lx, lx + .035, ly, ly + .035, HEARTH[5], z0); take(t_, M_STOVE, n_)
    t_, n_ = _box(eye, d, x0, x1, y0, y1, z0, z1)
    pp = eye + d * np.where(np.isfinite(t_), t_, 0)[..., None]
    door = (np.abs(pp[..., 0] - x1) < 1e-3) & (pp[..., 1] > STOVE_DOOR[0]) & (pp[..., 1] < STOVE_DOOR[1]) & (pp[..., 2] > STOVE_DOOR[2]) & (pp[..., 2] < STOVE_DOOR[3])
    take(np.where(door, np.inf, t_), M_STOVE, n_)
    take(np.where(door, t_, np.inf), M_FIRE, n_)
    t_, n_ = _box(eye, d, x0 - .02, x1 + .03, y0 - .03, y1 + .03, z1, z1 + .035); take(t_, M_STOVE, n_)     # the top plate
    t_, n_ = _cyl(eye, d, FLUE[0], FLUE[1], FLUE[2], z1, ZC); take(t_, M_FLUE, n_)
    # basket, bed in it
    bx, by, br, bz0, bz1 = BASKET
    t_, n_ = _cyl(eye, d, bx, by, br, bz0, bz1); take(t_, M_BASKET, n_)
    t_, n_ = _cyl(eye, d, bx, by, br - .015, BED_Z, bz1, inside=True); take(t_, M_BASKET, n_)
    take(_disc(eye, d, bx, by, br - .015, BED_Z), M_BED, np.array([0, 0, 1.], f32))
    for cb in CRATES:
        t_, n_ = _box(eye, d, *cb); take(t_, M_CRATE, n_)
    t_, n_ = _box(eye, d, *RUG); take(t_, M_RUG, n_)
    t_, n_ = _box(eye, d, *SHELF); take(t_, M_SHELF, n_)
    for (jx, jy, jr, jz0, jz1, _c) in JARS:
        t_, n_ = _cyl(eye, d, jx, jy, jr, jz0, jz1); take(t_, M_JAR, n_)
        take(_disc(eye, d, jx, jy, jr, jz1), M_JAR, np.array([0, 0, 1.], f32))
    t_, n_ = _box(eye, d, *LOGBOX); take(t_, M_LOGS, n_)
    # the door: a slab standing proud of the right wall
    t_, n_ = _box(eye, d, X1 - .03, X1 + .01, DOOR[0], DOOR[1], DOOR[2], DOOR[3]); take(t_, M_DOOR, n_)
    T = np.where(np.isfinite(T), T, big).astype(f32)
    P = (eye + d * T[..., None]).astype(f32)
    return mat, P, N, T, d


# ------------------------------------------------------------------ elements
def _h(a, b=0, c=0):
    n = (np.asarray(a, np.int64) * 374761393 + np.asarray(b, np.int64) * 668265263 + np.asarray(c, np.int64) * 2147483647) & 0xffffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    return ((n ^ (n >> 16)) & 0xffff).astype(f32) / 65535.


PLANK = .16
WOOD = ['#8a6248', '#7a5442', '#96705a', '#6e4c3e', '#865e4a', '#7e5a48', '#9a7458']


def elements(mat, P, N):
    """element id per pixel (each plank, stone, board, stripe...), its pigment, and the brush direction (world)"""
    h, w = mat.shape
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    eid = np.zeros((h, w), np.int64); alb = np.zeros((h, w, 3), f32); tg = np.zeros((h, w, 3), f32)
    for m, c in ALB.items():
        alb[mat == m] = rgb(c)
    wood = np.stack([rgb(c) for c in WOOD])
    # floor: planks along +y, butt joints staggered
    k = mat == M_FLOOR
    ix = np.floor((x + 3) / PLANK).astype(np.int64)
    off = _h(ix, 7) * 2.3
    iy = np.floor((y + off) / (1.3 + .9 * _h(ix, 3))).astype(np.int64)
    eid[k] = (10000 + ix * 53 + iy)[k]
    alb[k] = (wood[(_h(ix, iy, 1) * len(WOOD)).astype(int) % len(WOOD)] * (.88 + .24 * _h(ix, iy, 5))[..., None])[k]
    tg[k] = (0, 1, 0)
    # board walls: vertical boards (left/right walls: along y; front/back: along x)
    k = mat == M_BOARD
    side = np.abs(N[..., 0]) > .5
    u = np.where(side, y, x) + np.where(N[..., 0] > .5, 0, 0) + np.where(N[..., 1] < -.5, 40, 0) + np.where(N[..., 0] < -.5, 80, 0)
    ib = np.floor((u + 3) / .135).astype(np.int64)
    eid[k] = (20000 + ib)[k]
    alb[k] = (rgb('#8c6c52') * (.84 + .30 * _h(ib, 2))[..., None] + .03 * (_h(ib, 9) - .5)[..., None] * np.array([1, .2, -1], f32))[k]
    tg[k] = (0, 0, 1)
    # rubble stone below the dado: a voronoi of stones in the wall's own (u, v), mortar between
    k = (mat == M_STONE) | (mat == M_HEARTH)
    hs = mat == M_HEARTH
    vv = np.where(hs, y * .83, z * 1.55)
    uu = np.where(hs, x * .83, u)
    cre, sid = voronoi_crevice(uu.astype(f32), vv.astype(f32), .25, seed=4, jitter=.85)
    sidi = (sid * 4095).astype(np.int64)
    mort = k & (cre < .055)
    eid[k] = (30000 + sidi + 5000 * (mat == M_HEARTH))[k]
    sc = np.stack([rgb(c) for c in ('#8a7c7a', '#7c7074', '#968a80', '#7a7280', '#9a8a7a', '#74686e')])
    alb[k] = (sc[(sid * 6).astype(int) % 6] * (.85 + .3 * _h(sidi, 4))[..., None])[k]
    mat = mat.copy(); mat[mort] = M_MORTAR
    eid[mort] = 39999
    alb[mort] = rgb('#5e5262')
    tg[k] = np.where(side[..., None], (0, 1, 0), (1, 0, 0))[k] if True else 0
    # ceiling boards along x
    k = mat == M_CEIL
    ic = np.floor((y + 3) / .17).astype(np.int64)
    eid[k] = (40000 + ic)[k]; alb[k] = (rgb('#6e5040') * (.82 + .3 * _h(ic, 6))[..., None])[k]; tg[k] = (1, 0, 0)
    k = mat == M_BEAM
    eid[k] = (41000 + np.round(y * 2).astype(np.int64) * 3 + (N[..., 2] < -.5))[k]; tg[k] = (1, 0, 0)
    # crates: horizontal boards on each face
    k = mat == M_CRATE
    lvl = (z > CRATES[1][4] - 1e-3).astype(np.int64)
    zb = np.where(lvl == 1, (z - CRATES[1][4]) / .107, z / .1).astype(np.int64)
    face = (N[..., 0] > .5) * 1 + (N[..., 0] < -.5) * 2 + (N[..., 1] < -.5) * 3 + (N[..., 2] > .5) * 4
    topb = np.floor((x - .1) / .11).astype(np.int64)
    eid[k] = (50000 + lvl * 1000 + face * 100 + np.where(face == 4, topb, zb))[k]
    alb[k] = (rgb('#9a7650') * (.80 + .35 * _h(lvl, face, np.where(face == 4, topb, zb)))[..., None])[k]
    tg[k] = np.where((face == 4)[..., None], (0, 1, 0), np.where((face == 3)[..., None], (1, 0, 0), (0, 1, 0)))[k]
    # rug: woven stripes across it
    k = mat == M_RUG
    st = np.floor((y - RUG[2]) / .115).astype(np.int64)
    eid[k] = (60000 + st)[k]
    rc = np.stack([rgb(c) for c in ('#8e4a40', '#a8704c', '#8e4a40', '#b89a74', '#8e4a40', '#6a4a5a')])
    alb[k] = (rc[np.abs(st) % 6] * (.9 + .15 * _h(st, 3))[..., None])[k]
    tg[k] = (1, 0, 0)
    # basket: woven bands
    k = mat == M_BASKET
    bx, by, br, bz0, bz1 = BASKET
    az = np.arctan2(y - by, x - bx)
    # wicker, not bricks: thin weavers, each passing in front of one stake and behind the next (so the rows are
    # staggered), round in section: light in the middle of each pass, dipping dark where it goes behind a stake
    band = np.floor((z - bz0) / .019).astype(np.int64)
    ph = (az + math.pi) / (2 * math.pi) * 26 + .5 * (band % 2)
    rib = np.floor(ph).astype(np.int64)
    fr = ph - rib
    vz = ((z - bz0) / .019) % 1.0
    inner = ((x - bx) * N[..., 0] + (y - by) * N[..., 1] < 0)
    eid[k] = (61000 + band * 60 + rib * 2 + inner)[k]
    roll = (.62 + .45 * np.sin(math.pi * fr) ** .7) * (.8 + .25 * np.sin(math.pi * vz))
    rim = (z > bz1 - .022)
    alb[k] = (rgb('#c09a62') * (roll * (.9 + .16 * _h(band, rib % 3)) * np.where(rim, 1.12, 1.))[..., None]
              * np.where(inner, .72, 1.)[..., None])[k]
    tg[k] = np.stack([-np.sin(az), np.cos(az), np.zeros_like(az)], -1)[k]
    k = mat == M_BED
    ang = np.floor((np.arctan2(y - by, x - bx) + math.pi) / (2 * math.pi) * 5).astype(np.int64)
    eid[k] = (62000 + ang)[k]; alb[k] = (rgb('#c0ae92') * (.9 + .15 * _h(ang, 2))[..., None])[k]; tg[k] = (1, .3, 0)
    # stove: each face its own, the door, the flue in sections
    for m, base in ((M_STOVE, 63000), (M_FLUE, 64000), (M_FIRE, 65000), (M_FRAME, 66000), (M_SILL, 67000), (M_REVEAL, 68000),
                    (M_SHELF, 69000), (M_LOGS, 70000), (M_GLASS, 71000)):
        k = mat == m
        f_ = (N[..., 0] > .5) * 1 + (N[..., 0] < -.5) * 2 + (N[..., 1] < -.5) * 3 + (N[..., 2] > .5) * 4 + (N[..., 2] < -.5) * 5
        sec = np.floor(z / .28).astype(np.int64) * (m == M_FLUE)
        eid[k] = (base + f_ * 10 + sec)[k]
        tg[k] = np.where((np.abs(N[..., 2]) > .5)[..., None], (1, 0, 0), (0, 0, 1))[k]
    # door planks
    k = mat == M_DOOR
    dp = np.floor((y - DOOR[0]) / .16).astype(np.int64)
    eid[k] = (72000 + dp)[k]; alb[k] = (rgb('#7a5440') * (.84 + .3 * _h(dp, 8))[..., None])[k]; tg[k] = (0, 0, 1)
    # jars: each its own colour
    k = mat == M_JAR
    for i, (jx, jy, jr, jz0, jz1, c) in enumerate(JARS):
        kk = k & (np.hypot(x - jx, y - jy) < jr + .01) & (z > jz0 - .01) & (z < jz1 + .01)
        eid[kk] = 73000 + i * 4 + (N[..., 2] > .5)[kk]
        alb[kk] = rgb(c)
        tg[kk] = (0, 0, 1)
    return mat, eid.astype(np.int32), np.clip(alb, 0, 1).astype(f32), tg


def _angles(cam, P, tg):
    a, _ = cam.project(P.astype(np.float64))
    b, _ = cam.project((P + tg * .02).astype(np.float64))
    dd = b - a
    return np.nan_to_num(np.arctan2(dd[..., 1], dd[..., 0])).astype(f32)


def _ao(mat, P, N):
    """painted occlusion: room corners, the wall foot, under the stove, round the basket and crates"""
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    a = np.ones(mat.shape, f32)
    dw = np.minimum.reduce([x - X0, X1 - x, Y1 - y, ZC - z])
    a -= .30 * np.exp(-np.maximum(dw, 0) / .10) * (np.abs(N[..., 2]) > .5)
    a -= .22 * np.exp(-z / .10) * (np.abs(N[..., 2]) < .5) * (mat != M_FIRE)
    fl = (mat == M_FLOOR) | (mat == M_RUG) | (mat == M_HEARTH) | (mat == M_MORTAR) | (mat == M_STONE)
    bx, by, br = BASKET[:3]
    a -= .40 * fl * np.exp(-np.maximum(np.hypot(x - bx, y - by) - br, 0) / .06) * (z < .05)
    for cb in CRATES[:1] + [LOGBOX, (STOVE[0], STOVE[1], STOVE[2], STOVE[3], 0, 0)]:
        dd = np.maximum(np.maximum(cb[0] - x, x - cb[1]), np.maximum(cb[2] - y, y - cb[3]))
        a -= .38 * fl * np.exp(-np.maximum(dd, 0) / .07) * (z < .06)
    a -= .25 * (mat == M_REVEAL) * (1 - np.clip((GLASS_Y - y) / WALL_T, 0, 1))
    k = mat == M_BED
    a -= .35 * k * np.clip((np.hypot(x - bx, y - by) / (br - .015)) ** 3, 0, 1)
    return np.clip(a, .25, 1).astype(f32)


# ------------------------------------------------------------------ light (in pieces)
def _norm(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def fire_light(P, N, mat):
    """the fire through the open firebox door: a broad lobe out of the door (+x), short falloff; the hot iron glows"""
    v = FIRE[None, None].astype(f32) - P
    dd = np.sqrt((v * v).sum(-1)) + 1e-6
    ndl = np.clip((v * N).sum(-1) / dd, 0, 1)
    lobe = np.clip(-v[..., 0] / dd, 0, 1) ** .6 * .85 + .15
    E = (.12 + .88 * ndl) * lobe / (1 + (dd / .80) ** 2.2)
    # the stove body throws a shadow behind it (towards -x of the door plane) and the front wall corner
    E = np.where(P[..., 0] < STOVE[0] + .02, E * .25, E)
    dc = np.array([STOVE[1] + .01, (STOVE_DOOR[0] + STOVE_DOOR[1]) / 2, (STOVE_DOOR[2] + STOVE_DOOR[3]) / 2], f32)
    heat = np.exp(-np.sqrt(((P - dc) ** 2).sum(-1)) / .10)
    rim = (mat == M_STOVE) & (N[..., 2] > .5) & (P[..., 0] > STOVE[1] - .06)
    E = np.where(mat == M_STOVE, .05 + .35 * E + .9 * heat + .45 * rim, E)
    E = np.where(mat == M_FLUE, .04 + .12 * np.clip((1.3 - P[..., 2]) / .6, 0, 1), E)
    E = np.where(mat == M_FIRE, 0, E)
    return E.astype(f32)


def window_light(P, N, mat, inward=(0, -1, -.35)):
    """the window as a soft area light: what faces it and is near it"""
    c = np.array([(WIN[0] + WIN[1]) / 2, Y1 + .05, (WIN[2] + WIN[3]) / 2], f32)
    v = c - P
    dd = np.sqrt((v * v).sum(-1)) + 1e-6
    ndl = np.clip((v * N).sum(-1) / dd, 0, 1)
    front = np.clip(-v[..., 1] / dd * -1, 0, 1)        # in front of the wall only
    E = ndl * (.25 + .75 * np.clip(v[..., 1] / dd, 0, 1)) / (1 + (dd / 1.15) ** 2)
    E = np.where(np.isin(mat, (M_GLASS, M_FRAME)), 0, E)
    E = np.where(mat == M_REVEAL, .5 + .4 * ndl, E)
    return E.astype(f32)


def sun_light(P, N, mat, Ld):
    """sun through the window: march from P back along the light to the glass plane; inside the opening and
    off the mullions it is lit.  Ld: unit direction the light travels (into the room)."""
    Ld = np.asarray(Ld, f32) / np.linalg.norm(Ld)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (GLASS_Y - P[..., 1]) / (-Ld[1])
    Q = P - Ld * t[..., None]
    xm, zm = (WIN[0] + WIN[1]) / 2, WIN[2] + (WIN[3] - WIN[2]) * .55
    inside = (Q[..., 0] > WIN[0] + .045) & (Q[..., 0] < WIN[1] - .045) & (Q[..., 2] > WIN[2] + .05) & (Q[..., 2] < WIN[3] - .045)
    inside &= (np.abs(Q[..., 0] - xm) > .022) & (np.abs(Q[..., 2] - zm) > .022) & (t > 0)
    # the reveal shades: the ray must also pass the inner face of the wall inside the opening
    with np.errstate(divide='ignore', invalid='ignore'):
        t2 = (Y1 - P[..., 1]) / (-Ld[1])
    Q2 = P - Ld * t2[..., None]
    inside &= (Q2[..., 0] > WIN[0]) & (Q2[..., 0] < WIN[1]) & (Q2[..., 2] > WIN[2]) & (Q2[..., 2] < WIN[3])
    # what stands between: the crates
    for cb in CRATES:
        for s in np.linspace(.05, 1.0, 10):
            R = P - Ld * (t * s)[..., None]
            inside &= ~((R[..., 0] > cb[0]) & (R[..., 0] < cb[1]) & (R[..., 1] > cb[2]) & (R[..., 1] < cb[3]) & (R[..., 2] > cb[4]) & (R[..., 2] < cb[5] - .005))
    ndl = np.clip(-(N * Ld).sum(-1), 0, 1)
    E = inside * ndl * (P[..., 1] < GLASS_Y - .01)
    return np.nan_to_num(E).astype(f32)


def piecewise(E, eid, keep=.38, P=None, mat=None, cell=.32):
    """light averaged over each element, a little of the true falloff kept inside it.  Long elements (floor
    planks, wall boards, rug stripes, ceiling boards) are cut across their length every `cell` metres or so,
    so the light still steps along them board-length by board-length."""
    eid = eid.astype(np.int64)
    if P is not None and mat is not None:
        o = _h(eid, 77) * cell
        along = np.where(mat == M_FLOOR, P[..., 1], np.where(mat == M_BOARD, P[..., 2], np.where(np.isin(mat, (M_RUG, M_CEIL)), P[..., 0], 0.)))
        ch = np.floor((along + o) / cell).astype(np.int64) % 97
        eid = eid * 97 + ch
    ids, inv = np.unique(eid.ravel(), return_inverse=True)
    s = np.bincount(inv, weights=E.ravel().astype(np.float64)); c = np.bincount(inv)
    m = (s / np.maximum(c, 1)).astype(f32)[inv].reshape(E.shape)
    return m * (1 - keep) + E * keep


def stepped(E, tx, levels=(0, .06, .16, .32, .55, .85, 1.2)):
    """a few painted values, edges between them broken by the brush (tx)"""
    e = np.clip(E, 0, 1.6) + tx * np.sqrt(np.clip(E, 0, 1))
    lv = np.array(levels, f32)
    out = np.zeros_like(e)
    for a, b in zip(lv[:-1], lv[1:]):
        m = (a + b) / 2
        out += (b - a) * smooth(m - (b - a) * .18, m + (b - a) * .18, e)
    return (.35 * e + .65 * out).astype(f32)


# ------------------------------------------------------------------ the outside, through the glass
def outside(cam, kind, snow=.10, bright=1.0):
    """what the window looks out on, as a painted picture keyed by direction: 'night' (snowing), 'day' (no snow)"""
    d = _norm(cam.rays())
    az = np.arctan2(d[..., 0], d[..., 1]); el = np.arcsin(np.clip(d[..., 2], -1, 1))
    n1 = fbm(H, W, (200, 70, 25), (1, .5, .25), 81, aspect=2.4)
    hz = -.05 + .015 * np.sin(az * 9) + .01 * n1
    if kind == 'night':
        sky = ramp(np.clip((el - hz) / .5, 0, 1), [(0, '#4a5288'), (.35, '#3a4072'), (1, '#262c58')])
        sky = sky * (1 + .05 * n1[..., None])
        gnd = ramp(np.clip((hz - el) / .25, 0, 1), [(0, '#6a70a8'), (.5, '#5a6098'), (1, '#4a5088')])
        rock = (n1 > .7) & (el < hz - .03)
        gnd = np.where(rock[..., None], rgb('#2e2c4e'), gnd)
    else:
        sky = ramp(np.clip((el - hz) / .5, 0, 1), [(0, '#e8e2dc'), (.4, '#c8d2e6'), (1, '#9ab0d0')])
        gnd = ramp(np.clip((hz - el) / .25, 0, 1), [(0, '#8a9a7a'), (.5, '#6a7a5e'), (1, '#5a6a50')])
        rock = (n1 > .5) & (el < hz - .02)
        gnd = np.where(rock[..., None], rgb('#7a7888'), gnd)
        # a few winter clouds, laid in flat with a lit top and a soft grey belly
        c1 = fbm(H, W, (260, 90, 30), (1, .5, .25), 83, aspect=3.2)
        cl = smooth(.48, .56, c1 - .9 * np.clip(el - hz - .35, 0, 1)) * (el > hz + .04)
        belly = smooth(.0, .25, fbm(H, W, (120, 40), (1, .4), 84, aspect=3.2) + (el - hz) * 1.5)
        sky = sky * (1 - cl[..., None]) + cl[..., None] * (rgb('#f4eee6') * belly[..., None] + rgb('#bcc2d4') * (1 - belly[..., None]))
        sea = (el < hz) & (el > hz - .035) & (n1 < .2)
        gnd = np.where(sea[..., None], rgb('#7a9ab8'), gnd)
    img = np.where((el > hz)[..., None], sky, gnd)
    return np.clip(img * bright, 0, 1).astype(f32)


# ------------------------------------------------------------------ painting
def paint_albedo(cam, mat, eid, alb, P, N, tg, seed=7):
    """every element painted as itself: hand-cut edges, a value drift across it, strokes along it"""
    ang = _angles(cam, P, tg)
    # hand-cut: wobble the element map a little so no edge is ruled
    x, y = np.meshgrid(np.arange(W, dtype=f32), np.arange(H, dtype=f32))
    nx = fbm(H, W, (30, 9), (1, .4), seed + 1) * 1.3; ny = fbm(H, W, (30, 9), (1, .4), seed + 2) * 1.3
    rm = lambda a: cv2.remap(a, x + nx, y + ny, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    eid = rm(eid.astype(f32)).astype(np.int32)
    alb = rm(alb); ang = rm(ang)
    # each element drifts in value across itself (light to dark along a random direction)
    ids, inv = np.unique(eid.ravel(), return_inverse=True)
    inv = inv.reshape(eid.shape)
    r = np.random.default_rng(seed)
    cx = np.bincount(inv.ravel(), weights=x.ravel()) / np.maximum(np.bincount(inv.ravel()), 1)
    cy = np.bincount(inv.ravel(), weights=y.ravel()) / np.maximum(np.bincount(inv.ravel()), 1)
    gd = r.uniform(0, 2 * np.pi, len(ids)); ga = r.normal(0, .0011, len(ids))
    drift = ((x - cx[inv]) * np.cos(gd)[inv] + (y - cy[inv]) * np.sin(gd)[inv]) * ga[inv]
    g = alb * (1 + np.clip(drift, -.12, .12))[..., None]
    g = g * (1 + .045 * fbm(H, W, (60, 20), (1, .5), seed + 3)[..., None])
    img = repaint(g.astype(f32), sizes=(20, 10, 5), seed=seed + 10, angle=ang, lab=eid, thr=(0, .010, .014),
                  jit=(.010, .04, .045), op=.92, dry=.22, aspect=3.6, curve=.35, bristle=.08)
    return img.astype(f32), eid


def seams(eid, mat, img, seed=3):
    """the painter's dark line between boards and round stones, broken here and there; lighter arris on the lit side"""
    e = np.zeros(eid.shape, bool)
    for dy, dx in ((0, 1), (1, 0)):
        e |= eid != np.roll(np.roll(eid, dy, 0), dx, 1)
    brk = fbm(H, W, (40, 12), (1, .5), seed) > -.6
    e = e & brk & ~np.isin(mat, (M_GLASS, M_BASKET))     # the wicker gets its own shading (weave), not lines
    m = cv2.GaussianBlur(e.astype(f32), (0, 0), .75) * 1.3
    dark = img * np.array([.42, .36, .44], f32)
    return img * (1 - np.clip(m, 0, .8)[..., None]) + dark * np.clip(m, 0, .8)[..., None]


def hangings(cam, mat, img):
    """things hung on the boards, drawn on top of the painted albedo so the room's light falls on them:
    a coil of rope and a net float on the front wall, a frying pan by the stove, a bunch of herbs from the beam,
    an oilskin on a peg by the door"""
    from lp.ink import Cel, spl
    c = Cel(W, H)
    r = np.random.default_rng(31)

    def on(wall, u, v):
        """points on a wall: wall 'front' (u = x), 'left' (u = y), 'right' (u = y); v = z"""
        u, v = np.asarray(u, float), np.asarray(v, float)
        if wall == 'front': P3 = np.c_[u, np.full(u.shape, Y1 - .012), v]
        elif wall == 'left': P3 = np.c_[np.full(u.shape, X0 + .012), u, v]
        else: P3 = np.c_[np.full(u.shape, X1 - .012), u, v]
        p, z = cam.project(P3)
        return p if (z > .1).all() else None

    def peg(wall, u, v):
        p = on(wall, [u, u + .001], [v, v - .02])
        if p is not None:
            c.line(p, 4, '#3a2a26', taper=(0, 0), seed=1)
    # a hank of rope on a peg: the loops go over the peg, are gathered under it by a few turns of the rope's own end,
    # and hang as long U's side by side (not one inside the other), each a thick laid rope with the lay of its strands
    # showing; the end of the binding hangs free.  The rope keeps its thickness in metres, so s8, close, sees it thick.
    u0, v0 = -.05, 1.32
    sc0 = float(np.ravel(cam.scale(np.array([[u0, Y1, v0]], float)))[0])
    rw = max(3.2, .015 * sc0)
    pv = v0 + .12

    def rope(p, col, dark, seed, back=False):
        """a laid rope along the pixel path p: dark edge, body, a lit crown, and the slanting lay of the strands"""
        c.line(p, rw * 1.12, '#3a2a20', taper=(0, 0), seed=seed, alpha=1.)
        c.line(p, rw * .84, dark if back else col, taper=(0, 0), seed=seed + 1, alpha=1.)
        c.line(p + [-rw * .14, -rw * .10], rw * .30, '#ecd8a8' if not back else col, taper=(.1, .1), seed=seed + 2, alpha=.55)
        if rw < 6: return
        seg = np.diff(p, axis=0); L = np.hypot(seg[:, 0], seg[:, 1]); cum = np.r_[0, np.cumsum(L)]
        for s_ in np.arange(rw * .6, cum[-1] - rw * .6, rw * .85):
            i = int(np.searchsorted(cum, s_)) - 1; i = max(0, min(i, len(seg) - 1))
            t = seg[i] / max(L[i], 1e-6); n = np.array([-t[1], t[0]])
            q = p[i] + t * (s_ - cum[i])
            tick = np.array([q - n * rw * .38 - t * rw * .22, q + n * rw * .38 + t * rw * .22])
            c.line(tick, max(1.2, rw * .13), dark, taper=(.3, .3), seed=seed + 3, alpha=.8)

    loops = [(-.010, .050, .300, 0), (.016, .056, .330, 1), (-.020, .062, .345, 2), (.006, .070, .360, 3),
             (.022, .052, .315, 4), (-.004, .066, .375, 5)]
    for (uc, a, bb, j) in loops:
        d = np.linspace(0, bb - a, 26)
        w = .010 + (a - .010) * np.clip(d / .17, 0, 1) ** 1.6 * (3 - 2 * np.clip(d / .17, 0, 1))
        sway = .010 * math.sin(j * 1.9) * np.clip((d - .1) / .2, 0, 1)
        th = np.linspace(math.pi, 2 * math.pi, 16)[1:-1]
        cu = u0 + uc * np.clip(d / .12, 0, 1)
        us = np.r_[cu - w + sway, u0 + uc + .010 * math.sin(j * 1.9) + a * np.cos(th), (cu + w + sway)[::-1]]
        vs = np.r_[pv - .004 - d, pv - bb + a + a * np.sin(th), (pv - .004 - d)[::-1]]
        p = on('front', us, vs)
        if p is not None:
            rope(p, ['#c8ac74', '#b89a64', '#d2b882'][j % 3], '#8a6e46', 40 + 10 * j, back=j < 2)
    for k in range(4):   # the binding: turns of the rope's end round the hank's neck, just under the peg
        vv = pv - .040 - k * .014
        p = on('front', np.linspace(u0 - .026, u0 + .026, 7), vv - .004 * np.sin(np.linspace(0, math.pi, 7)))
        if p is not None: rope(p, '#b49660', '#7a5e3c', 110 + k)
    p = on('front', u0 + .022 + .012 * np.sin(np.linspace(0, 1.6, 10)), np.linspace(pv - .085, pv - .21, 10))
    if p is not None:   # its free end, hanging beside the loops, a little frayed
        rope(p, '#c0a26c', '#7a5e3c', 130)
        c.line(np.array([p[-1], p[-1] + [-rw * .5, rw * 1.2]]), rw * .25, '#c8ae7a', taper=(.1, .8), seed=134, alpha=.8)
        c.line(np.array([p[-1], p[-1] + [rw * .4, rw * 1.3]]), rw * .22, '#b89a66', taper=(.1, .8), seed=135, alpha=.8)
    peg('front', u0, v0 + .13)
    # a cork net float on a string, two of them
    for (u, v, col) in ((-1.55, 1.15, '#c8783c'), (-1.42, 1.05, '#d8c8a0')):
        p = on('front', [u, u + .02], [v + .16, v + .05])
        if p is not None: c.line(p, 1.6, '#4a3a30', taper=(0, 0), seed=3)
        t = np.linspace(0, 6.3, 18)
        p = on('front', u + .02 + .045 * np.cos(t), v + .045 * np.sin(t))
        if p is not None:
            c.fill(p, col); c.line(np.vstack([p, p[:1]]), 1.6, '#2b1d1c', taper=(.05, .05), seed=4, alpha=.7)
    # frying pan on the left wall, beside the flue
    for (u, v) in ((.30, 1.18),):
        t = np.linspace(0, 6.3, 24)
        p = on('left', u + .11 * np.cos(t), v + .11 * np.sin(t))
        if p is not None:
            c.fill(p, '#2a2630'); c.line(np.vstack([p, p[:1]]), 2.0, '#1a1420', taper=(.05, .05), seed=5)
            q = on('left', u + .085 * np.cos(t[:10] + 3.5), v + .085 * np.sin(t[:10] + 3.5))
            c.line(q, 1.6, '#6a5a66', taper=(.3, .3), seed=6, alpha=.7)
        p = on('left', [u, u + .005], [v + .11, v + .34])
        if p is not None: c.line(p, 5, '#2a2630', taper=(0, .1), seed=7)
    # oilskin coat on a peg on the right wall, beside the door
    p = on('right', np.array([1.18, 1.30, 1.42, 1.50, 1.46, 1.36, 1.26, 1.14, 1.10]), np.array([1.62, 1.66, 1.62, 1.30, .98, .92, .96, .94, 1.30]))
    if p is not None:
        c.fill(spl(p, closed=True), '#b8923a')
        c.shade(spl(p[[2, 3, 4, 5]] * .6 + p.mean(0) * .4, closed=True), '#8a6a2c', within=spl(p, closed=True))
        c.line(np.vstack([spl(p, closed=True)]), 2.0, '#2b1d1c', taper=(.05, .05), seed=8, alpha=.8, closed=True)
    # a bunch of herbs hanging from the middle beam
    yb = BEAMS[1]
    for j in range(7):
        x0 = -.75 + r.normal(0, .02)
        a = r.normal(0, .25)
        P3 = np.array([[x0, yb, ZC - BEAM_D], [x0 + .03 * a, yb, ZC - BEAM_D - .12], [x0 + .16 * a, yb + r.normal(0, .02), ZC - BEAM_D - .34]])
        p, z = cam.project(P3)
        if (z > .1).all():
            c.line(spl(p), 3.4, ['#6a7a4a', '#7a8a52', '#8a7a4a'][j % 3], taper=(.1, .5), seed=40 + j)
    lay = c.rgba()
    k = np.isin(mat, (M_BOARD, M_BEAM, M_CEIL)).astype(f32)[..., None]
    return (img * (1 - lay[..., 3:4] * k) + lay[..., :3] * k).astype(f32)


def weave(mat, P, img):
    """the basket's wicker after the brush: each weaver round and lit in the middle of its pass, dark where it dips
    behind a stake, a hairline of shadow under each row"""
    k = mat == M_BASKET
    if not k.any(): return img
    bx, by, br, bz0, bz1 = BASKET
    x, y, z = (P[..., i].astype(f32) for i in range(3))
    az = np.arctan2(y - by, x - bx)
    band = np.floor((z - bz0) / .019)
    ph = (az + math.pi) / (2 * math.pi) * 26 + .5 * (band % 2)
    fr = ph - np.floor(ph)
    vz = ((z - bz0) / .019) % 1.0
    sh = (.58 + .5 * np.clip(np.sin(math.pi * fr), 0, 1) ** .6) * (.72 + .36 * np.clip(np.sin(math.pi * vz), 0, 1) ** .5)
    sh = cv2.GaussianBlur(sh.astype(f32), (0, 0), .6)
    sh = np.where(k, sh / .95, 1.)[..., None]
    return (img * sh).astype(f32)


class Set:
    """one camera on the cottage: the painted albedo plate, its geometry buffers and the light pieces, cached"""

    def __init__(self, key):
        self.key = key
        self.cam = camera(key)
        path = cache_path(f'rs_cottage_{key}_{VER}_{layout_tag(key)}.npz')
        if os.path.exists(path):
            z = np.load(path)
            for k in z.files: setattr(self, k, z[k])
        else:
            mat, P, N, T, d = geometry(self.cam)
            mat, eid, alb, tg = elements(mat, P, N)
            ao = _ao(mat, P, N)
            A, eid_w = paint_albedo(self.cam, mat, eid, alb, P, N, tg)
            A = seams(eid_w, mat, A)
            A = weave(mat, P, A)
            A = hangings(self.cam, mat, A)
            self.alb = alb.astype(np.float16); self.A = A.astype(np.float16); self.mat = mat.astype(np.int8)
            self.eid = eid.astype(np.int32); self.P = P.astype(np.float16); self.N = N.astype(np.float16); self.ao = ao.astype(np.float16)
            self.T = T.astype(np.float16)
            np.savez(path, alb=self.alb, A=self.A, mat=self.mat, eid=self.eid, P=self.P, N=self.N, ao=self.ao, T=self.T)
        self.mat = self.mat.astype(np.int16)
        self.tx = (fbm(H, W, (60, 22, 8), (1, .8, .5), 71, aspect=2.5) * .035).astype(f32)

    def f32(self, k):
        return getattr(self, k).astype(f32)

    def lights(self, which, **kw):
        P, N, mat = self.f32('P'), self.f32('N'), self.mat
        if which == 'fire': E = fire_light(P, N, mat)
        elif which == 'window': E = window_light(P, N, mat)
        elif which == 'sun': return sun_light(P, N, mat, kw['Ld'])
        elif which == 'amb': E = (.62 + .38 * np.clip(N[..., 2] * .5 + .5, 0, 1)) * (1 - .25 * np.clip(P[..., 2] / ZC, 0, 1))
        return piecewise(E.astype(f32), self.eid, kw.get('keep', .38), P, mat)

    def project(self, pts):
        q, z = self.cam.project(np.asarray(pts, float))
        return q

    def px(self, p):
        q = self.project(np.array([p]))[0]
        return (round(float(q[0]), 1), round(float(q[1]), 1))


def preview(key, out):
    """flat layout picture (material colours, no paint) to place the camera"""
    cam = camera(key)
    mat, P, N, T, d = geometry(cam)
    img = np.zeros((H, W, 3), f32)
    for m, c in ALB.items(): img[mat == m] = rgb(c)
    sh = .55 + .45 * np.clip((N * np.array([.4, -.5, .75], f32)).sum(-1), 0, 1)
    cv2.imwrite(out, (np.clip(img * sh[..., None], 0, 1)[..., ::-1] * 255).astype(np.uint8))


# ------------------------------------------------------------------ lit plates
VIOLET = rgb('#2e2236')


def _finish_plate(img, Lsum, violet=.35, col=None):
    """shadows end in violet (or col), never black; in the dark the brush loses its edges, in the light they stay"""
    img = 1 - (1 - np.clip(img, 0, 1.4)) * (1 - (VIOLET if col is None else col) * violet)
    lost = 1 - smooth(.10, .45, Lsum)
    soft = cv2.GaussianBlur(img, (0, 0), 2.2)
    return (img * (1 - .75 * lost[..., None]) + soft * (.75 * lost[..., None])).astype(f32)


def night_plates(S, fire_col='#ff9a4a', fire_hot='#ffcf7a', amb_col='#604a5a', win_col='#6a78b8'):
    """s6: (base, fire) -- the room by its violet dark and the snowy window, and the fire's light laid on top.
    frame = base + fire * flicker"""
    A = S.f32('A') * S.f32('ao')[..., None]
    amb = stepped(S.lights('amb'), S.tx) * .95
    win = stepped(S.lights('window', keep=.5), S.tx) * .75
    fire = stepped(S.lights('fire') * 3.6, S.tx)
    hot = smooth(.55, 1.1, fire)[..., None]
    fc = rgb(fire_col) * (1 - hot) + rgb(fire_hot) * hot
    base = A * (amb[..., None] * rgb(amb_col) * 1.25 + win[..., None] * rgb(win_col))
    firep = A * fire[..., None] * fc * 1.75
    Lsum = amb * .3 + win * .5 + fire
    b1 = _finish_plate(base, Lsum)
    b2 = _finish_plate(base + firep, Lsum)
    return b1, (b2 - b1).astype(f32)


def render3d(S, Lrgb):
    """for the comparison sheet: the same set the way a renderer would light it, per pixel, a brush texture on top"""
    alb = S.f32('alb') * S.f32('ao')[..., None]
    img = alb * Lrgb
    img = mottle(np.clip(img, 0, 1), .05, 9, .01, scales=(18, 7, 3))
    return 1 - (1 - np.clip(img, 0, 1)) * (1 - VIOLET * .55)


def masks(S):
    """screen masks the shot needs: glass, the fire hole, the outer face of the basket"""
    mat = S.mat
    glass = cv2.GaussianBlur((mat == M_GLASS).astype(f32), (0, 0), .7)
    fire = (mat == M_FIRE).astype(f32)
    bas = ((mat == M_BASKET) & (S.eid % 2 == 0)).astype(f32)
    return glass, fire, bas


SUN_S9 = (-.35, -.50, -.62)         # the winter sun, travelling into the room: a little left, down onto the open floor beside the crates


def sun_quad(cam, Ld=SUN_S9):
    """screen outline of the sunbeam: the glass corners and where they land on the floor"""
    Ld = np.asarray(Ld, float) / np.linalg.norm(Ld)
    g = np.array([[WIN[0] + .05, GLASS_Y, WIN[2] + .05], [WIN[1] - .05, GLASS_Y, WIN[2] + .05], [WIN[1] - .05, GLASS_Y, WIN[3] - .05], [WIN[0] + .05, GLASS_Y, WIN[3] - .05]])
    fl = g + Ld * (-g[:, 2:3] / Ld[2])
    return cam.project(g)[0], cam.project(fl)[0], fl


def day_plates(S, Ld=SUN_S9, sun_col='#ffd8a0', sky_col='#a8b8dc', amb_col='#a48c7c', seed=5):
    """s9: the room on a winter morning.  -> (plate, sun mask on the set)"""
    A = S.f32('A') * (S.f32('ao') ** 1.6)[..., None]
    P, N, mat = S.f32('P'), S.f32('N'), S.mat
    amb = stepped(S.lights('amb'), S.tx) * 1.7
    sky = stepped(S.lights('window', keep=.5) * 2.4, S.tx)
    sun = sun_light(P, N, mat, Ld)
    # the patch is laid on with a hand-cut edge: wobble it, keep it hard
    x, y = np.meshgrid(np.arange(W, dtype=f32), np.arange(H, dtype=f32))
    nx = fbm(H, W, (26, 8), (1, .4), seed) * 2.2; ny = fbm(H, W, (26, 8), (1, .4), seed + 1) * 2.2
    sun = cv2.remap(sun, x + nx, y + ny, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sun = cv2.GaussianBlur(sun, (0, 0), .9)
    sun = smooth(.25, .6, sun) * (1 + .06 * fbm(H, W, (40, 12), (1, .5), seed + 2))
    # warm light thrown back up from the patch on the boards
    fl = sun_quad(S.cam, Ld)[2]
    c = fl.mean(0) + [0, 0, .05]
    v = c - P; d = np.sqrt((v * v).sum(-1)) + 1e-6
    bounce = piecewise((np.clip((v * N).sum(-1) / d, 0, 1) / (1 + (d / 1.1) ** 2)).astype(f32), S.eid, .4, P, mat)
    L = amb[..., None] * rgb(amb_col) * 1.3 + sky[..., None] * rgb(sky_col) * .75 + bounce[..., None] * rgb('#e8a070') * .9
    # planes turn: tops take the room's light, fronts facing the camera (away from the window) sit back
    Nn = S.f32('N')
    form = (.80 + .14 * np.clip(Nn[..., 2], 0, 1) + .08 * np.clip(Nn[..., 0], 0, 1) - .06 * np.clip(-Nn[..., 1], 0, 1))
    form = np.where(mat == M_CRATE, form - .04 * np.clip(-Nn[..., 1], 0, 1), form)
    # the dado darkens toward the boards, where the room's light does not reach
    st = (mat == M_STONE) | (mat == M_MORTAR)
    form = np.where(st, form * (.82 + .18 * np.clip(P[..., 2] / Z_DADO, 0, 1)), form)
    L = L * form[..., None]
    img = A * L + A * sun[..., None] * rgb(sun_col) * 1.2
    img = _finish_plate(img, amb * .3 + sky * .5 + sun, .18)
    # a winter morning room is full of light: the colours sit back a little in the bright air
    g = img.mean(-1, keepdims=True)
    img = 1 - (1 - (g + (img - g) * .85)) * (1 - rgb('#ecdcb4') * .16)
    return img.astype(f32), sun.astype(f32)


# ------------------------------------------------------------------ the lighthouse beam, seen from inside
# The cottage stands at the tower's foot (lighthouse.HOUSE_AT, floor .15 m below the tower's base) with its front wall
# (our +Y) facing the world's -Y.  Interior (x, y, z) -> world (HX - x, HY - y, z - .15): a half turn, no mirror.
def world_cam(key):
    """the interior camera re-expressed in the island's world frame (tower base at the origin)"""
    import lighthouse as lh
    c = CAMS[key]
    hx, hy = lh.HOUSE_AT
    tw = lambda p: (hx - p[0], hy - p[1], p[2] - .15)
    return Camera3D(tw(c['eye']), tw(c['target']), c['f'], W, H, cx=W * .5, cy=H * .5)


def beams_outside(wcam, az, dip=.11):
    """both beams in the snowy air as seen from the cottage (0.. intensity per pixel); az = world azimuth of beam 1.
    The sweep is wide and soft this close under the lamp: it crosses the window as a pale shaft falling to the sea."""
    import lighthouse as lh
    B = np.zeros((H, W), f32)
    for k in range(2):
        I, _ = lh.beam_field(wcam, az + k * math.pi, (0, 0, 0), spread=.06, r0=.5, fade=240., cap=2.0, dip=dip, step=6)
        B += I
    return B
