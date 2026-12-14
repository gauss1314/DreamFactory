"""s5 回塔.  Low, by the cottage at the tower's foot, at dusk in the falling snow.  The cottage's stone corner fills the
left of the frame: its side wall with the warm window (only its lit sill shows, high up), its front wall with the
plank door, a stone plinth before the door and three snowy steps coming down to the right.  The otter, the gull
bundled in the scarf in its arms and the lantern hung on its left wrist, comes up the steps from the right; at
`door` (4.5 s) it shoulders the door open -- the door's edge goes in with its shoulder -- and the warm light inside
spills out over the plinth, the steps and the snow.  Over the cottage's shoulder, in the snowy sky on the right, the
lighthouse's two beams turn (the lamp is lit: world.lamp_on).

Set metres: the camera at the origin, 0.30 m above the snow, looking level along +Y; z up.  The cottage's front wall
faces us at Y = WALL_Y; the door is in it, hinged on its left, opening inward, the steps come down along the wall
to the right."""
import math
import numpy as np
import cv2
from lp import W, H, FPS
from lp.cam import Camera3D
from lp.paint import f32, rgb, mix, repaint, mottle, fbm, jit_color, Canvas, arcs
import island
import shore
import snow
import world

KEY = 's5'
EYE = (0., 0., .30)
FOCAL, CX, CY = 1900., 1318., 732.
# the cottage (set metres)
WALL_Y = 2.75                                                     # the front wall's face
X_L, X_R = -2.7, .55                                              # the front wall's ends (the left one out of frame)
DOOR_W, DOOR_H = .85, 1.85
SILL = .45                                                        # the plinth's top = the door sill
HINGE = np.array([-1.25, WALL_Y, 0.])
LATCH = HINGE + (DOOR_W, 0, 0)
WALL_H = 2.6
WIN = (-2.15, -1.55, SILL + .75, SILL + 1.55)                     # the warm window, left of the door (x0, x1, z0, z1)
# the plinth before the door and the steps down to the right
PL_X, PL_Y = (-1.50, -.15), (2.35, WALL_Y)
STEP_T, STEP_R = .28, .11                                         # tread, riser
N_STEPS = 3
WALK_Y = 2.60                                                     # the otter's path, this far from the lens
TOWER = (-5.5, 10.0, 0.0)                                         # the tower behind the cottage (for the beams)
SHOULDER_DX = -.08                                                # otteract's shoulder, left of its centre, in otter heights
DOOR_OPEN = 1.15                                                  # how far the door swings in by the end (radians)


def _cam():
    E = np.array(EYE, float)
    return Camera3D(E, E + (0, 100, 0), focal=FOCAL, cx=CX, cy=CY)


def _px(P):
    return _cam().project(np.asarray(P, float))[0]


def step_top(k):
    """the k-th step's tread (k = 0 just below the plinth): x range and height"""
    x0 = PL_X[1] + k * STEP_T
    return x0, x0 + STEP_T, SILL - STEP_R * (k + 1)


def _marks():
    cam = _cam()
    s = float(cam.scale(np.array([0, WALK_Y, 0])))
    feet = [(PL_X[1] + N_STEPS * STEP_T + .22, 0.)]
    for k in reversed(range(N_STEPS)):
        x0, x1, z = step_top(k)
        feet.append(((x0 + x1) / 2, z))
    feet.append((PL_X[1] - .18, SILL))
    st = [tuple(round(float(v), 1) for v in cam.project(np.array([x, WALK_Y, z]))[0]) for (x, z) in feet]
    door = cam.project(LATCH + (0, 0, SILL + .25))[0]
    door = door - (.22 * .40 * s + SHOULDER_DX * .40 * s, 0)     # where otteract stops: its shoulder then meets the latch edge
    gnd = cam.project(np.array([0, WALK_Y, 0]))[0][1]
    return dict(ground=round(float(gnd), 1), x0=st[-1][0], x1=st[0][0], scale=round(.40 * s, 1), gull_scale=round(.28 * s, 1),
                steps=st, door=(round(float(door[0]), 1), round(float(door[1]), 1)),
                light=dict(dir=(-.55, -.35), color='#ffc46b', amt=.8),          # the lantern on its left wrist, low, ahead
                fill=dict(dir=(-.5, -.85), color='#8a86c0', amt=.35),           # the dusk sky
                wind=world.WIND[KEY], horizon=CY, order=('otter',))


# ---------------------------------------------------------------- painting the cottage's stones
def _poly(cam, P):
    q, z = cam.project(np.asarray(P, float))
    return q, z


class Faces:
    """flat faces filled into one guide picture with a label each (so the repaint never drags a stroke across a
    joint): every stone of the walls, the plinth and the steps its own face, its own colour"""

    def __init__(self, cam):
        self.cam = cam
        self.col = np.zeros((H, W, 3), f32)
        self.a = np.zeros((H, W), f32)
        self.lab = np.zeros((H, W), np.int32)
        self.n = 1

    def add(self, P, col, a=1.0):
        q, z = self.cam.project(np.asarray(P, float))
        if (z < .1).any(): return
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(q * 8).astype(np.int32)], 255, cv2.LINE_8, 3)
        k = m > 127
        self.col[k] = col; self.a[k] = a; self.lab[k] = self.n
        self.n += 1


def _stones(F, o, eu, ev, u0, u1, v0, v1, holes, pal, r, row=(.16, .27), wid=(.22, .52), inset=.012, mortar=None, tone=0.):
    """a wall of coursed stones on the plane o + u eu + v ev: rows of stones, each a quad set a little in from its
    neighbours so the mortar shows between; no stone inside a hole (u0, u1, v0, v1)"""
    P = [rgb(c) for c in pal]
    if mortar is not None:
        F.add([o + eu * u0 + ev * v0, o + eu * u1 + ev * v0, o + eu * u1 + ev * v1, o + eu * u0 + ev * v1], rgb(mortar))
    v = v0
    while v < v1:
        h = r.uniform(*row)
        u = u0 - r.uniform(0, .2)
        while u < u1:
            w = r.uniform(*wid)
            a, b = max(u, u0), min(u + w, u1)
            va, vb = v, min(v + h, v1)
            hit = any(not (b <= hu0 or a >= hu1 or vb <= hv0 or va >= hv1) for (hu0, hu1, hv0, hv1) in holes)
            if not hit and b - a > .05:
                j = r.normal(0, .006, 8)
                Q = [o + eu * (a + inset + j[0]) + ev * (va + inset + j[1]), o + eu * (b - inset + j[2]) + ev * (va + inset * 1.5 + j[3]),
                     o + eu * (b - inset + j[4]) + ev * (vb - inset + j[5]), o + eu * (a + inset + j[6]) + ev * (vb - inset * .5 + j[7])]
                t = np.clip(tone + r.normal(0, .45), 0, len(P) - 1.01)
                i = int(t)
                c = P[i] * (1 - (t - i)) + P[i + 1] * (t - i)
                F.add(Q, jit_color(c[None], r, val=.03)[0])
            u += w
        v += h


def paint_cottage(cam, seed=50):
    """the cottage corner, the plinth and the steps -> premult RGBA plate layer, and the doorway's screen mask"""
    r = np.random.default_rng(seed)
    F = Faces(cam)
    up = np.array([0, 0, 1.])
    ex = np.array([1., 0, 0])
    o = np.array([X_L, WALL_Y, 0.])
    door_hole = (HINGE[0] - .16 - X_L, LATCH[0] + .16 - X_L, SILL, 9.)
    win_hole = (WIN[0] - X_L, WIN[1] - X_L, WIN[2] - .02, WIN[3] + .02)
    _stones(F, o, ex, up, 0, X_R - X_L, 0, WALL_H, [door_hole, win_hole], ['#3c3d70', '#44467a', '#4c4e84', '#56588e', '#5e6094'], r, mortar='#2a2a54', tone=2.0)
    # big quoins at the wall's right end and either side of the door
    for (u0, w0, w1) in ((X_R - X_L - .26, .26, .18), (door_hole[0], .16, .11), (door_hole[1] - .16, .16, .11)):
        v = 0. if u0 > door_hole[1] else SILL
        alt = 0
        while v < WALL_H:
            h = r.uniform(.24, .34)
            w = w0 if alt % 2 == 0 else w1
            a = u0 + (w0 - w if u0 < door_hole[0] + .01 and u0 > door_hole[0] - .01 else 0)
            Q = [o + ex * (a + .008) + up * (v + .008), o + ex * (a + w - .008) + up * (v + .008), o + ex * (a + w - .008) + up * (v + h - .008), o + ex * (a + .008) + up * (v + h - .008)]
            F.add(Q, jit_color(rgb('#545688')[None], r, val=.04)[0])
            v += h; alt += 1
    F.side = np.zeros((H, W), bool)
    # the window: warm glass behind a cross of glazing bars, a stone sill
    wo = np.array([WIN[0], WALL_Y + .06, WIN[2]])
    ww, wh = WIN[1] - WIN[0], WIN[3] - WIN[2]
    F.add([wo, wo + ex * ww, wo + ex * ww + up * wh, wo + up * wh], rgb('#ffc46b'))
    gl = F.n - 1
    bar = rgb('#3a2c48')
    F.add([wo + ex * (ww / 2 - .022), wo + ex * (ww / 2 + .022), wo + ex * (ww / 2 + .022) + up * wh, wo + ex * (ww / 2 - .022) + up * wh], bar)
    F.add([wo + up * .36, wo + ex * ww + up * .36, wo + ex * ww + up * .40, wo + up * .40], bar)
    so = np.array([WIN[0] - .08, WALL_Y - .05, WIN[2] - .08])
    F.add([so, so + ex * (ww + .16), so + ex * (ww + .16) + up * .08, so + up * .08], rgb('#5e5e92'))
    F.wall_end = F.n
    # the doorway's reveal on the hinge side (the wall's thickness; we see it once the door swings away)
    rv = HINGE + up * SILL
    F.add([rv, rv + (0, .30, 0), rv + (0, .30, 0) + up * DOOR_H, rv + up * DOOR_H], rgb('#26244a'))
    # the plinth before the door: its front face (toward us) and its end (toward the steps), coursed stone
    x0, x1 = PL_X; y0 = PL_Y[0]
    _stones(F, np.array([x0, y0, 0.]), np.array([1., 0, 0]), up, 0, x1 - x0, 0, SILL, [], shore.ROCK['rock'][2:7], r, row=(.13, .17), wid=(.25, .45), mortar='#1c1a3a', tone=1.7)
    # the steps: each a block, its face toward us and the riser end where we can see it (left of the lens)
    for k in range(N_STEPS):
        a, b, z = step_top(k)
        _stones(F, np.array([a, y0, 0.]), np.array([1., 0, 0]), up, 0, b - a + .002, 0, z, [], shore.ROCK['rock'][2:7], r, row=(.10, .13), wid=(.18, .32), mortar='#1c1a3a', tone=2.0 + .3 * k)
        if a < -.02:
            o = np.array([a, y0, z - STEP_R])
            F.add([o, o + (0, PL_Y[1] - y0, 0), o + (0, PL_Y[1] - y0, STEP_R), o + (0, 0, STEP_R)], rgb('#2c2a4e'))
    # the treads seen from above (only the lower ones are below the eye)
    for k in range(N_STEPS):
        a, b, z = step_top(k)
        if z < EYE[2] - .01:
            F.add([(a, y0, z), (b, y0, z), (b, PL_Y[1], z), (a, PL_Y[1], z)], rgb(snow.PAL[2]))
    lab = F.lab
    # the walls are limewashed over the stone, worn: the wash is painted as plaster (broad strokes, no joints), the
    # coursed stone shows only where it has flaked off -- small patches, more of them low down where snow and spray
    # get at it -- each patch with the plaster's broken edge throwing a thin shadow under it
    yy = np.arange(H, dtype=f32)[:, None]
    low = smooth_(380, 760, yy)
    nz = fbm(H, W, (110, 40, 14), (1, .6, .35), seed + 5)
    wall = (F.lab > 0) & (F.lab < gl)                    # stone faces only: not the glass, bars or sill
    q1, q2 = np.quantile(nz[wall], [.03, .11])            # a few patches up high, more toward the snow
    thr = q1 + (q2 - q1) * low
    wash = smooth_(thr - .035, thr + .035, nz)
    stone = repaint(F.col, (9, 4.5, 2.2), seed=seed + 1, lab=lab, thr=(0, .006, .01), aspect=2.6, jit=(.008, .02, .025), op=.9, dry=.3, curve=.3)
    # the plaster: white limewash late in the dusk, in shade, takes the snow's shade tones (toward #55588e): a touch
    # of the sky's lavender up high, cooler and darker toward the snow, uneven
    pc = rgb('#5a5a90') + (low * .45)[..., None] * (rgb('#474a80') - rgb('#5a5a90'))
    pc = pc * (1 + .05 * fbm(H, W, (240, 80), (1, .5), seed + 6))[..., None]
    ang = (math.pi / 2 + .5 * fbm(H, W, (200, 60), (1, .5), seed + 7)).astype(f32)
    plaster = repaint(pc.astype(f32), (22, 10, 4.5), seed=seed + 8, angle=ang, mask=wall.astype(f32), thr=(0, .004, .006), aspect=2.2, jit=(.006, .015, .02), op=.85, dry=.35, curve=.6)
    # where the wash is gone the stone still holds a film of it: patches read as worn, not as holes
    stone = stone + .45 * wall[..., None] * (plaster - stone)
    k = (wash * wall)[..., None]
    g = stone * (1 - k) + plaster * k
    # the flaked edge: a thin dark line just below and right of each patch edge (plaster thickness, light from up-left)
    rim = np.clip(np.roll(np.roll(wash, 3, 0), 2, 1) - wash, 0, 1) * wall
    g = g * (1 - .25 * cv2.GaussianBlur(rim, (0, 0), 1.2))[..., None]
    g = mottle(g, .02, seed + 2, .004, scales=(40, 14, 5))
    A = cv2.GaussianBlur(F.a, (0, 0), .6)
    # the doorway: where the door and the warm room are seen (drawn each frame)
    dm = np.zeros((H, W), np.uint8)
    q, _ = cam.project(np.array([LATCH + up * SILL, HINGE + up * SILL, HINGE + up * (SILL + DOOR_H), LATCH + up * (SILL + DOOR_H)]))
    cv2.fillPoly(dm, [np.round(q * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    dm = dm.astype(f32) / 255
    win_m = (lab == gl).astype(f32)
    # the glass is not a flat card: brighter low and toward the middle (the lamp is on the table), dimmer at the
    # top corners; the lamp's glow lies faintly on the plaster around the frame
    wy, wx = np.nonzero(win_m > 0)
    if len(wy):
        cy0, cy1, cx0, cx1 = wy.min(), wy.max(), wx.min(), wx.max()
        yy2 = (yy - cy0) / max(cy1 - cy0, 1)
        xx2 = (np.arange(W, dtype=f32)[None, :] - (cx0 + cx1) / 2) / max(cx1 - cx0, 1)
        gls = np.clip(.78 + .3 * yy2 - .5 * xx2 ** 2, .55, 1.05)
        gls = gls * (1 + .06 * fbm(H, W, (30, 10), (1, .5), seed + 9))
        # the glass glows: amber at the dim top corners to a pale warm core low in the middle, no stone grain in it
        u = np.clip((gls - .55) / .5, 0, 1)[..., None]
        glass = rgb('#d8904c') + u * (rgb('#ffe2a8') - rgb('#d8904c'))
        g = g * (1 - win_m[..., None]) + glass * win_m[..., None]
        halo = cv2.GaussianBlur(win_m, (0, 0), 38) * wall * (1 - win_m)
        g = g + (halo * .55)[..., None] * (rgb('#ffb867') - g) * .5
    return np.dstack([g * A[..., None], A]), dm, win_m


DUSK = 1.2                 # the set's snow is later in the dusk than s1's: its tones one step down snow.PAL


def paint_snow(cam, img, A, seed=60):
    """snow on the set: a soft cushion on the plinth and on every tread (lumpy, rounded at the ends, its lip hanging
    over the front edge), drifts banked against the side wall's foot, flakes caught on a few of the stones' ledges"""
    r = np.random.default_rng(seed)
    y0 = PL_Y[0]
    def edge(xa, xb, y, z):
        X = np.linspace(xa, xb, 24)
        return cam.project(np.c_[X, np.full(24, y), np.full(24, z)])[0]
    s = float(cam.scale(np.array([0, y0, 0])))
    # the drifts along the front wall's foot, left of the plinth and right of the steps
    img = snow.cushion(img, edge(X_L, PL_X[0] + .05, WALL_Y - .03, 0.), .17 * s, seed + 1, droop=.3, hump=.7, ends=.04, feather=36, dusk=DUSK)
    img = snow.cushion(img, edge(X_R - .15, X_R + 1.8, WALL_Y + .2, 0.), .22 * s, seed + 7, droop=.3, hump=.8, ends=.15, feather=36, dusk=DUSK)
    img = snow.cushion(img, edge(PL_X[1] + N_STEPS * STEP_T - .05, X_R + .4, WALL_Y - .03, 0.), .15 * s, seed + 8, droop=.3, hump=.7, ends=.1, feather=36, dusk=DUSK)
    # the plinth, then the treads from the top down (each lower one in front of the one above)
    img = snow.cushion(img, edge(PL_X[0] - .02, PL_X[1] + .02, y0 - .015, SILL), .075 * s, seed + 2, droop=.4, hump=.5, ends=.06, dusk=DUSK)
    for k in range(N_STEPS):
        a, b, z = step_top(k)
        img = snow.cushion(img, edge(a - .01, b + .02, y0 - .015, z), .065 * s, seed + 3 + k, droop=.45, hump=.45, lit=.8, ends=.12, dusk=DUSK)
    # the ground's own snow heaped at the bottom step's foot
    img = snow.cushion(img, edge(PL_X[0] - .4, PL_X[1] + N_STEPS * STEP_T + .45, y0 - .06, 0.), .07 * s, seed + 9, droop=.5, hump=.9, lit=.9, ends=.2, feather=40, dusk=DUSK)
    # snow caught on a few stones' ledges: short flat flicks
    cv = Canvas(img=img, h=H, w=W)
    pal = [rgb(c) for c in snow.PAL]
    ys_, xs_ = np.nonzero(A[::9, ::9] > .9)
    m = len(xs_)
    if m:
        k = r.choice(m, min(m, 30), replace=False)
        X = xs_[k] * 9.; Y = ys_[k] * 9.
        cv.strokes(arcs(X, Y, r.normal(0, .12, len(k)), r.uniform(8, 18, len(k)), 0), r.uniform(2, 3.5, len(k)), pal[2], op=r.uniform(.35, .7, len(k)), seed=seed + 9, shape='round')
    return cv.img


def paint_room(seed=70):
    """the warm room seen through the doorway, as a texture on the plane just inside it: lamplight from the left
    (the stove), the dim shapes of a shelf and a chair back -- soft, nothing to read in it but warmth"""
    th, tw = 740, 340                                  # 2.0 x 0.92 m at 370 px/m
    r = np.random.default_rng(seed)
    y, x = np.mgrid[0:th, 0:tw].astype(f32)
    c = np.zeros((th, tw, 3), f32)
    t = np.clip(1 - np.hypot((x - tw * .15) / 380, (y - th * .55) / 520), 0, 1)
    c[:] = rgb('#7a4a40')
    c = c + (t ** 1.3)[..., None] * (rgb('#ffcf7a') - c)
    c = c + (smooth_(th * .78, th, y) * .5)[..., None] * (rgb('#c87a4a') - c)         # the warm floor
    for (x0, y0, x1, y1, col) in ((tw * .55, th * .18, tw * 1.0, th * .22, '#6a3a34'), (tw * .6, th * .5, tw * .95, th * .86, '#5a3432')):
        c[int(y0):int(y1), int(x0):int(x1)] = c[int(y0):int(y1), int(x0):int(x1)] * .4 + rgb(col) * .6
    c = repaint(c, (14, 7, 3), seed=seed + 1, thr=(0, .006, .01), aspect=3, op=.85, dry=.2)
    return c


def smooth_(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def paint_door(seed=80):
    """the plank door as a texture (0.85 x 1.85 m at 400 px/m): five upright planks, each its own colour, two
    battens, an iron latch ring; dusk-shaded wood"""
    tw, th = 340, 740
    r = np.random.default_rng(seed)
    c = np.zeros((th, tw, 3), f32)
    lab = np.zeros((th, tw), np.int32)
    xs = np.linspace(0, tw, 6)
    wood = ['#3e2c48', '#4a3450', '#56385a', '#5e4060', '#4e3a58']
    for i in range(5):
        a, b = int(xs[i]), int(xs[i + 1])
        c[:, a:b] = jit_color(rgb(wood[r.integers(5)])[None], r, val=.06)[0]
        lab[:, a:b] = i + 1
        c[:, max(0, b - 3):b] = rgb('#241a34')                    # the joint
    for (v, h) in ((.16, .07), (.74, .07)):
        y0, y1 = int(th * v), int(th * (v + h))
        c[y0:y1] = c[y0:y1] * .75 + rgb('#5a4466') * .25
        lab[y0:y1] = 10 + int(v * 10)
        c[y1:y1 + 4] = rgb('#241a34')
    g = repaint(c, (8, 4, 2), seed=seed + 1, lab=lab, angle=np.full((th, tw), math.pi / 2, f32), thr=(0, .006, .01), aspect=4.5, op=.85, dry=.35, curve=.1)
    # grain: a few dry vertical streaks
    cv = Canvas(img=g, h=th, w=tw)
    n = 90
    cv.strokes(arcs(r.uniform(0, tw, n), r.uniform(0, th, n), math.pi / 2 + r.normal(0, .02, n), r.uniform(60, 200, n), 0), r.uniform(1, 2.2, n), rgb('#2e2240'), op=r.uniform(.2, .5, n), dry=.6, seed=seed + 2)
    g = cv.img
    # the latch ring, near the latch edge at an otter's shoulder... and a man's hand
    yy, xx = np.mgrid[0:th, 0:tw].astype(f32)
    for (cx_, cy_, R_) in ((30, th * .48, 16),):
        d = np.abs(np.hypot(xx - cx_, yy - cy_) - R_)
        g = g + (np.clip(1 - d / 3.0, 0, 1) * .9)[..., None] * (rgb('#1c1a34') - g)
    return np.dstack([g, np.ones((th, tw), f32)])


class Shot(shore.ShoreShot):
    n = 144
    key = KEY
    VER = 'v16'
    SEED = 50
    EYE, FOCAL, CX, CY = EYE, FOCAL, CX, CY
    TOWER = TOWER
    CAST = ('otter', 'gull')
    SLAB = 0.
    DABS = .05
    TEX = .03
    CAP_SIZES = (6., 3.)
    ROCK_SIZES = (8, 4, 2)
    SUN_X = 200.
    LAMP_R = 1.1
    LAMP_BELOW = 1.6
    NIGHT = .65
    LAMP_AMT = .9
    DRIFT = .5
    NEAR_OP = .6
    finish = dict(hal_amt=.14, vig=.12)
    M = _marks()

    def rocks(self):
        r = np.random.default_rng(55)
        P = island.prism
        return [dict(P(cx, cy, rx, ry, -.03, z1, r, k=8, inset=.45, dome=.7), name='r')
                for (cx, cy, rx, ry, z1) in ((2.4, 6.4, .5, .35, .45), (3.6, 8.8, .9, .5, .6), (1.7, 9.6, .4, .3, .25), (5.6, 7.6, .6, .4, .5))]

    def after_rocks(self, cam, R):
        def mk():
            L, dm, wm = paint_cottage(cam, self.SEED)
            return np.dstack([L, dm, wm])
        C = shore.cached(f'rs_s5_cottage_{self.VER}.npy', mk)
        self.doorway, self.winmask = C[..., 4].astype(f32).copy(), C[..., 5].astype(f32).copy()
        L = C[..., :4].astype(f32)
        self._rocks_a, self._cottage_a = R[..., 3].copy(), L[..., 3].copy()
        return L + R * (1 - L[..., 3:4])

    def bank_rock_a(self, R):
        # shore's banks pile against the far rocks only; the cottage gets its own drifts (after_bank)
        return getattr(self, '_rocks_a', R[..., 3])

    def after_bank(self, cam, img):
        # the drifts run past the cottage onto the ground, so they are painted over the whole plate
        return paint_snow(cam, np.ascontiguousarray(img, f32), self._cottage_a)

    def setup(self):
        super().setup()
        if not hasattr(self, 'doorway'):
            C = np.load(shore.cache_path(f'rs_s5_cottage_{self.VER}.npy'), mmap_mode='r')
            self.doorway, self.winmask = np.array(C[..., 4], f32), np.array(C[..., 5], f32)
        self.room = paint_room()
        self.door_tex = paint_door()
        self.M = dict(self.M)
        self.M['between'] = self._gull
        self.theta = self._door_angles()

    def _gull(self, img, f):
        import gullact
        return gullact.draw(img, self.key, f, self.M)

    # ------------------------------------------------------------ the door
    def _edge(self, th, z):
        """the latch edge of the door swung in by th, at height z (set metres)"""
        return HINGE + DOOR_W * np.array([math.cos(th), math.sin(th), 0.]) + np.array([0, 0, z])

    def _door_angles(self):
        """the door's swing for every frame: shut until the otter's shoulder reaches it, then its edge goes in with
        the shoulder (never back out); after the push it keeps swinging slowly open as the warm air pulls it"""
        import otteract
        cam = self.cam
        door_f = world.ev(KEY, 'door') * FPS
        grid = np.linspace(0, DOOR_OPEN, 241)
        ez = SILL + .25
        ex = np.array([cam.project(self._edge(t, ez))[0][0] for t in grid])
        th = np.zeros(self.n)
        last = 0.
        th12 = 0.
        for f in range(self.n):
            t = 0.
            if f >= door_f - 6:
                a = [q for q in otteract.actors(KEY, f, self.M) if q.get('name') == '水獭']
                if a and 'shoulder' in a[0].get('points', {}):
                    sx = a[0]['points']['shoulder'][0]
                    ok = np.nonzero(ex <= sx)[0]
                    t = float(grid[ok[0]]) if len(ok) and ex[0] > sx else 0.
            if f == int(door_f) + 12:
                th12 = last
            if f >= door_f + 12:      # past the push: it swings on by itself, easing out
                u = min(1., (f - door_f - 12) / (self.n - 1 - door_f - 12))
                t = max(t, th12 + (DOOR_OPEN - th12) * (1 - (1 - u) ** 2))
            last = max(last, t)
            th[f] = last
        return th

    def open_amt(self, f):
        """how much of the room's light is out: the swing, but never faster than a breath (the push is quick, the
        door's first few degrees open no gap we can see)"""
        ramp = (f - world.ev(KEY, 'door') * FPS) / 16.
        return float(np.clip(min(self.theta[f] / .9, ramp), 0, 1))

    def draw_props(self, img, f):
        cam = self.cam
        th = float(self.theta[f])
        up = np.array([0, 0, 1.])
        dm = self.doorway
        # the room behind the doorway
        o = HINGE + up * (SILL + DOOR_H) + (-.05, .45, 0)
        room = cam.warp_plane(np.dstack([self.room, np.ones(self.room.shape[:2], f32)]), o, np.array([1., 0, 0]), -up, DOOR_W + .1, DOOR_H)
        img = img * (1 - dm[..., None]) + room[..., :3] * dm[..., None]
        # the door, swung in by th about its hinge
        e1 = np.array([math.cos(th), math.sin(th), 0.])
        o = HINGE + up * (SILL + DOOR_H) + (0, .03, 0)
        L = cam.warp_plane(self.door_tex, o, e1, -up, DOOR_W, DOOR_H)
        k = L[..., 3] * dm
        # the open door's face turns from the dusk toward the room's light
        shade = 1 - .35 * min(1., th / .6)
        img = img * (1 - k[..., None]) + (L[..., :3] * shade) * k[..., None]
        # the light pouring out of the gap over the plinth, the steps and the snow
        a = self.open_amt(f)
        if a > 0:
            p = cam.project(LATCH + up * (SILL + .05) + (-.15, -.45, 0))[0]
            yy, xx = np.mgrid[0:H, 0:W].astype(f32)
            dx, dy = (xx - p[0]) / 520., (yy - p[1]) / 190.
            fan = np.exp(-(dx ** 2 + dy ** 2) ** .8) * (yy > p[1] - 260)
            Lm = (fan * a).astype(f32)
            img = shore.lamp_on_background(img, Lm, amt=.75, air=.05)
            # the gap itself glows
            img = img + (dm * (1 - k) * a * .15)[..., None] * (rgb('#ffcf7a') - img)
        # the window's warm glass breathes a little (the stove inside)
        fl = 1 + .04 * math.sin(f * .7) + .02 * math.sin(f * 1.9 + 1)
        img = img + (self.winmask * (fl - 1) * 2)[..., None] * rgb('#ffc46b')
        return img

    def actors(self, f):
        acts = self.actors_raw(f)
        cam = self.cam
        o = [a for a in acts if a.get('name') == '水獭']
        z = SILL + .25
        if o and 'shoulder' in o[0].get('points', {}):
            sy = o[0]['points']['shoulder'][1]
            # the edge at the shoulder's height on screen
            P0, P1 = self._edge(self.theta[f], SILL), self._edge(self.theta[f], SILL + DOOR_H)
            q0, q1 = cam.project(np.stack([P0, P1]))[0]
            u = (sy - q0[1]) / (q1[1] - q0[1]) if abs(q1[1] - q0[1]) > 1e-3 else 0.
            e = q0 + (q1 - q0) * float(np.clip(u, 0, 1))
        else:
            e = cam.project(self._edge(self.theta[f], z))[0]
        acts.append(dict(name='门', x=float(e[0]), y=float(e[1]), s=1.0, prop=True, points={'edge': [float(e[0]), float(e[1])]}))
        return acts
