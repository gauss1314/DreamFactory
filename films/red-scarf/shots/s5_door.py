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
# low: the eye just above the plinth (an otter's head height), looking level at the front wall, so the treads of the
# steps show as they climb from the lower right to the door at the upper left
EYE = (0., 0., .50)
LOOK = (0., 100.)                                                 # level and square to the wall
FOCAL, CX, CY = 1650., 1150., 540.
# the cottage (set metres)
WALL_Y = 2.75                                                     # the front wall's face
X_L, X_R = -3.0, .95                                              # the front wall's ends (X_R: the outer face of the right side wall)
CORNER_R = .35                                                    # the right corner is rounded (old harled stone): its radius
DOOR_W, DOOR_H = .85, 1.85
SILL = .45                                                        # the plinth's top = the door sill
HINGE = np.array([-1.25, WALL_Y, 0.])
LATCH = HINGE + (DOOR_W, 0, 0)
WALL_H = 2.6
WIN = (-2.15, -1.55, SILL + .75, SILL + 1.55)                     # the warm window, left of the door (x0, x1, z0, z1)
# the plinth before the door and the steps down to the right, all as deep as the plinth
PL_X, PL_Y = (-1.50, -.15), (2.05, WALL_Y)
STEP_T, STEP_R = .30, .11                                         # tread, riser
N_STEPS = 3
WALK_Y = 2.40                                                     # the otter's path, this far from the lens
NOSE_IN = .08                                                     # the foot lands this far behind a tread's front edge
TOWER = (-5.5, 10.0, 0.0)                                         # the tower behind the cottage (for the beams)
SHOULDER_DX = -.16                                                # otteract's shoulder at `door`, left of its centre, in otter heights
                                                                  # (measured: it leans into the push from 0.25 s before)
DOOR_OPEN = 1.15                                                  # how far the door swings in by the end (radians)


def _cam():
    E = np.array(EYE, float)
    return Camera3D(E, np.array([LOOK[0], LOOK[1], EYE[2]]), focal=FOCAL, cx=CX, cy=CY)


def _px(P):
    return _cam().project(np.asarray(P, float))[0]


def step_top(k):
    """the k-th step's tread (k = 0 just below the plinth): x range and height"""
    x0 = PL_X[1] + k * STEP_T
    return x0, x0 + STEP_T, SILL - STEP_R * (k + 1)


def _marks():
    """the marks, all from the set: `steps` (CONTRACT) runs from the snow at the foot of the flight up to the plinth
    before the door, one point per tread on its front edge (the nosing, toward the climber) midway across the
    tread and NOSE_IN behind the edge, where a foot lands; `step_back` the same treads' back edges (screen px) so a
    foot can be put anywhere on a tread; `door_edge` the latch edge of the shut door at an otter's shoulder height;
    `door` where otteract stops so that its shoulder meets that edge"""
    cam = _cam()
    s = float(cam.scale(np.array([0, WALK_Y, 0])))
    xe = PL_X[1] + N_STEPS * STEP_T
    feet, backs = [(xe + .30, 0.)], [(xe + .30, 0.)]
    for k in reversed(range(N_STEPS)):
        x0, x1, z = step_top(k)
        feet.append((x1 - NOSE_IN, z)); backs.append((x0 + .02, z))
    feet.append((PL_X[1] - NOSE_IN, SILL)); backs.append((PL_X[1] - .30, SILL))
    rnd = lambda q: (round(float(q[0]), 1), round(float(q[1]), 1))
    st = [rnd(cam.project(np.array([x, WALK_Y, z]))[0]) for (x, z) in feet]
    sb = [rnd(cam.project(np.array([x, WALK_Y, z]))[0]) for (x, z) in backs]
    edge = cam.project(LATCH + (0, 0, SILL + .25))[0]
    so = float(cam.scale(LATCH)) * .40
    door = edge - (.22 * so + SHOULDER_DX * so, 0)                # where otteract stops: its shoulder then meets the latch edge
    gnd = cam.project(np.array([0, WALK_Y, 0]))[0][1]
    return dict(ground=round(float(gnd), 1), x0=st[-1][0], x1=st[0][0], scale=round(.40 * s, 1), gull_scale=round(.28 * s, 1),
                steps=st, step_back=sb, door=rnd(door), door_edge=rnd(edge),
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
    wpal = ['#3c3d70', '#44467a', '#4c4e84', '#56588e', '#5e6094']
    _stones(F, o, ex, up, 0, X_R - CORNER_R - X_L, 0, WALL_H, [door_hole, win_hole], wpal, r, mortar='#2a2a54', tone=2.0)
    # the right corner turns away from us, rounded: a few narrow upright facets round a quarter circle, each coursed
    # like the wall, as far round as we can see (the last ones face away); `turn` darkens them as they turn from
    # the dusk sky in front of the wall
    facets = []
    C = np.array([X_R - CORNER_R, WALL_Y + CORNER_R, 0.])
    nf = 8
    for i in range(nf):
        p0, p1 = (i / nf) * math.pi / 2, ((i + 1) / nf) * math.pi / 2
        A0 = C + CORNER_R * np.array([math.sin(p0), -math.cos(p0), 0.])
        A1 = C + CORNER_R * np.array([math.sin(p1), -math.cos(p1), 0.])
        pm = (p0 + p1) / 2
        n_ = np.array([math.sin(pm), -math.cos(pm), 0.])
        if n_ @ (np.array(EYE) - (A0 + A1) / 2) <= 0:
            break
        e = A1 - A0; L_ = float(np.linalg.norm(e))
        n0 = F.n
        _stones(F, A0, e / L_, up, 0, L_ + .004, 0, WALL_H, [], wpal, np.random.default_rng(seed + 30 + i), row=(.16, .27), wid=(.9, 1.), mortar='#2a2a54', tone=2.0 - .2 * i)
        facets.append((n0, F.n, math.sin(pm) ** 1.3))
    # big quoins either side of the door
    for (u0, w0, w1) in ((door_hole[0], .16, .11), (door_hole[1] - .16, .16, .11)):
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
    # the plinth before the door and the steps: blocks of coursed stone as deep as the plinth.  Each shows its face
    # toward us, its end toward the climber (the riser) where the eye is right of it, and its tread from above
    y0 = PL_Y[0]
    def block(xa, xb, z, row, wid, tone):
        _stones(F, np.array([xa, y0, 0.]), ex, up, 0, xb - xa + .002, 0, z, [], shore.ROCK['rock'][2:7], r, row=row, wid=wid, mortar='#1c1a3a', tone=tone)
        if EYE[0] > xb:
            _stones(F, np.array([xb, y0, 0.]), np.array([0, 1., 0]), up, 0, PL_Y[1] - y0, 0, z, [], shore.ROCK['rock'][2:7], r, row=row, wid=wid, mortar='#1c1a3a', tone=tone + .6)
        if z < EYE[2] - .005:
            F.add([(xa, y0, z), (xb, y0, z), (xb, PL_Y[1], z), (xa, PL_Y[1], z)], rgb(snow.PAL[2]))
    block(PL_X[0], PL_X[1], SILL, (.13, .17), (.25, .45), 1.7)
    for k in range(N_STEPS):
        a, b, z = step_top(k)
        block(a, b, z, (.10, .13), (.18, .32), 2.0 + .3 * k)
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
    # the wash wears off the corner's arris first: the coursed stones show round the turn
    cm = np.zeros((H, W), f32)
    for (l0, l1, v) in facets:
        cm[(lab >= l0) & (lab < l1)] = 1.
    cm = cv2.GaussianBlur(cm, (0, 0), 18) * wall * low                  # (low down, where the weather gets at it)
    thr = thr + (np.quantile(nz[wall], .20) - thr) * np.clip(cm * 1.0, 0, 1) * (.6 + .4 * fbm(H, W, (60, 20), (1, .5), seed + 11))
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
    turn = np.zeros((H, W), f32)
    for (l0, l1, v) in facets:
        turn[(lab >= l0) & (lab < l1)] = v
    g = g * (1 - .55 * cv2.GaussianBlur(turn, (0, 0), 6))[..., None]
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
    # each tread under its snow, seen from just above: lit along its front, going blue toward the wall, a soft
    # shadow where it meets the wall and where it meets the riser of the step above
    pal = [rgb(c) for c in snow.PAL]
    yy, xx = np.mgrid[0:H, 0:W].astype(f32)
    treads = [(PL_X[0], PL_X[1], SILL)] + [step_top(k) for k in range(N_STEPS)]
    tb = np.zeros((H, W, 3), f32); tm = np.zeros((H, W), f32)
    for (a, b, z) in treads:
        q, _ = cam.project(np.array([(a, y0, z), (b, y0, z), (b, WALL_Y, z), (a, WALL_Y, z)]))
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(q * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
        m = m.astype(f32) / 255
        yf, yb = (q[0, 1] + q[1, 1]) / 2, (q[2, 1] + q[3, 1]) / 2
        u = np.clip((yf - yy) / max(yf - yb, 1.), 0, 1)                 # 0 at the front edge, 1 at the wall
        c = pal[4] + (u ** .8)[..., None] * (pal[2] - pal[4])
        sh = smooth_(.70, 1., u) * .18 + np.clip(1 - (xx - q[0, 0]) / (.08 * s), 0, 1) * .18 * (z < SILL - .01)
        c = c * (1 - sh)[..., None]
        tb = tb * (1 - m[..., None]) + c * m[..., None]
        tm = np.maximum(tm, m)
    # the snow on them is soft and uneven: brushed along the treads, a few lumps and hollows
    tb = tb * (1 + .04 * (fbm(H, W, (26, 9), (1, .5), seed + 12) - .5))[..., None]
    tb = repaint(tb.astype(f32), (7, 3.5, 1.8), seed=seed + 13, angle=np.zeros((H, W), f32), mask=tm, thr=(0, .006, .01), aspect=3.2, op=.9, dry=.25, curve=.2)
    img = img * (1 - tm[..., None]) + tb * tm[..., None]
    img = snow.cushion(img, edge(PL_X[0] - .02, PL_X[1] + .02, y0 - .015, SILL), .040 * s, seed + 2, droop=.35, hump=.35, ends=.06, dusk=DUSK)
    for k in range(N_STEPS):
        a, b, z = step_top(k)
        img = snow.cushion(img, edge(a + .01, b + .015, y0 - .012, z), .030 * s, seed + 3 + k, droop=.40, hump=.30, lit=.9, ends=.10, dusk=DUSK)
    # the ground's own snow heaped at the bottom step's foot
    img = snow.cushion(img, edge(PL_X[0] - .4, PL_X[1] + N_STEPS * STEP_T + .45, y0 - .06, 0.), .07 * s, seed + 9, droop=.5, hump=.9, lit=.9, ends=.2, feather=40, dusk=DUSK)
    # snow caught on a few stones' ledges: short flat flicks
    cv = Canvas(img=img, h=H, w=W)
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


# the light inside, spread over the room (the stove, the lamp, the walls they light): a few points, each weighted
ROOM_LIGHTS = [(np.array([HINGE[0] + .25, WALL_Y + .7, 2.2]), .40), (np.array([LATCH[0] - .05, WALL_Y + .6, 2.15]), .35),
               (np.array([LATCH[0] + .55, WALL_Y + .8, 2.2]), .30)]


class DoorSpill:
    """the open doorway's light on the set: rays from the room's light through the clear part of the doorway (the
    door swung in by th shades the rest) onto the plinth before the door, the treads and the snow in front -- a
    wedge that widens as the door opens, fading with distance, cut off under the plinth's and the steps' edges.
    The faces turned away from the door (the plinth's and steps' fronts, the wall) get none."""

    def __init__(self, cam):
        pts = []
        def surf(x0, x1, y0_, y1_, z, nx, ny):
            X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(y0_, y1_, ny))
            pts.append(np.c_[X.ravel(), Y.ravel(), np.full(X.size, z)])
        surf(PL_X[0], PL_X[1], PL_Y[0], WALL_Y, SILL, 140, 30)
        for k in range(N_STEPS):
            a, b, z = step_top(k)
            surf(a, b, PL_Y[0], WALL_Y, z, 40, 40)
        surf(-3.2, 2.6, .9, PL_Y[0], 0., 600, 120)
        surf(PL_X[1] + N_STEPS * STEP_T, 2.6, PL_Y[0], WALL_Y, 0., 240, 40)
        P = np.vstack(pts)
        q, z = cam.project(P)
        ok = (z > .1) & (q[:, 0] >= 0) & (q[:, 0] < W - 1) & (q[:, 1] >= 0) & (q[:, 1] < H - 1)
        self.P, self.xi, self.yi = P[ok], q[ok, 0].astype(int), q[ok, 1].astype(int)
        cnt = np.zeros((H, W), f32)
        np.add.at(cnt, (self.yi, self.xi), 1.)
        self.cnt = cv2.GaussianBlur(cnt, (0, 0), 9)
        self.cover = smooth_(.002, .02, self.cnt)
        # the ray from each light to each point: where it crosses the doorway's plane, and its height over the
        # plinth's / steps' front edge (it must clear them to reach the snow in front)
        P = self.P
        self.rays = []
        for (R, wt) in ROOM_LIGHTS:
            t = (WALL_Y - R[1]) / (P[:, 1] - R[1])
            xh, zh = R[0] + t * (P[:, 0] - R[0]), R[2] + t * (P[:, 2] - R[2])
            t2 = (PL_Y[0] - R[1]) / np.minimum(P[:, 1] - R[1], -1e-3)
            x2, z2 = R[0] + t2 * (P[:, 0] - R[0]), R[2] + t2 * (P[:, 2] - R[2])
            top = np.where((x2 >= PL_X[0]) & (x2 <= PL_X[1]), SILL, 0.)
            for k in range(N_STEPS):
                a, b, zk = step_top(k)
                top = np.where((x2 > a) & (x2 <= b), zk, top)
            front = P[:, 1] < PL_Y[0] - .005
            clear = np.where(front, smooth_(-.02, .03, z2 - top), 1.)
            vert = smooth_(SILL - .03, SILL + .02, zh) * smooth_(SILL + DOOR_H + .02, SILL + DOOR_H - .05, zh)
            self.rays.append((R, wt, xh, clear * vert))
        d = np.linalg.norm(P - np.array([(HINGE[0] + LATCH[0]) / 2, WALL_Y, SILL]), axis=1)
        self.fall = 1 / (1 + (d / 1.4) ** 2) * np.where(P[:, 2] <= 0, 1.9, 1.)     # the snow out front: the light's broad pool
        tread = (P[:, 2] > .01) & (P[:, 0] > PL_X[1])
        self.bounce = .75 * tread * np.exp(-np.maximum(P[:, 0] - PL_X[1], 0) / .70) * smooth_(PL_Y[0], WALL_Y - .1, P[:, 1]) ** .5

    def __call__(self, th):
        """(H, W) 0..1 for the door swung in by th"""
        E = HINGE + DOOR_W * np.array([math.cos(th), math.sin(th), 0.])
        w = 0.
        for (R, wt, xh, cv) in self.rays:
            xe = R[0] + (WALL_Y - R[1]) / (E[1] - R[1]) * (E[0] - R[0]) if E[1] < R[1] - 1e-3 else HINGE[0]
            x0 = max(HINGE[0], min(xe, LATCH[0]))
            w = w + wt * smooth_(x0 - .015, x0 + .03, xh) * smooth_(LATCH[0] + .015, LATCH[0] - .03, xh) * cv
        w = w * self.fall
        # what the lit plinth and sill throw back onto the treads beside them (soft, fading down the flight)
        w = w + self.bounce * smooth_(.05, .5, th)
        acc = np.zeros((H, W), f32)
        np.add.at(acc, (self.yi, self.xi), w.astype(f32))
        L = cv2.GaussianBlur(acc, (0, 0), 9) / np.maximum(self.cnt, 1e-4) * self.cover
        return cv2.GaussianBlur(L, (0, 0), 5).astype(f32)


class Shot(shore.ShoreShot):
    n = 144
    key = KEY
    VER = 'v25'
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
                for (cx, cy, rx, ry, z1) in ((2.4, 6.4, .5, .35, .45), (3.6, 8.8, .9, .5, .6), (5.6, 7.6, .6, .4, .5))]   # none hidden behind the cottage (their snow banks would be painted over its wall)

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
        ra = getattr(self, '_rocks_a', R[..., 3])
        return ra * (1 - getattr(self, '_cottage_a', 0.))

    def after_bank(self, cam, img):
        # the drifts run past the cottage onto the ground, so they are painted over the whole plate
        return paint_snow(cam, np.ascontiguousarray(img, f32), self._cottage_a)

    def camera(self):
        return _cam()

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
        self.spill = DoorSpill(self.cam)
        q = self.cam.project(np.array([(HINGE + LATCH) / 2 + (0, -.3, SILL + .5)]))[0][0]
        yy, xx = np.mgrid[0:H, 0:W].astype(f32)
        self.haze = np.exp(-(((xx - q[0]) / 380.) ** 2 + ((yy - q[1]) / 330.) ** 2)).astype(f32)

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
            if f >= door_f:                      # shut until the door event, whatever the shoulder does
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
        # the doorway's reveal on the hinge side (the wall's thickness), lit warm from the room
        rv = HINGE + up * SILL
        q, _ = cam.project(np.array([rv, rv + (0, .32, 0), rv + (0, .32, 0) + up * DOOR_H, rv + up * DOOR_H]))
        rm = np.zeros((H, W), np.uint8)
        cv2.fillPoly(rm, [np.round(q * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
        rm = rm.astype(f32) / 255 * dm
        img = img * (1 - rm[..., None]) + mix(rgb('#2c2648'), rgb('#7a4a3c'), .5 * self.open_amt(f))[None, None] * rm[..., None]
        # the door, swung in by th about its hinge
        e1 = np.array([math.cos(th), math.sin(th), 0.])
        o = HINGE + up * (SILL + DOOR_H) + (0, .03, 0)
        L = cam.warp_plane(self.door_tex, o, e1, -up, DOOR_W, DOOR_H)
        k = L[..., 3] * dm
        # the open door's face turns from the dusk toward the room's light
        shade = 1 - .35 * self.open_amt(f)
        img = img * (1 - k[..., None]) + (L[..., :3] * shade) * k[..., None]
        # the light pouring out of the gap over the plinth, the steps and the snow
        a = self.open_amt(f)
        if a > 0:
            img = shore.lamp_on_background(img, self.spill(th) * min(1., 3 * a), amt=1.0, air=.06, albedo=1.3)
            # the warm air in and just before the doorway, where the falling snow catches the light
            img = img + (self.haze * a * .10)[..., None] * (rgb('#ffcf7a') - img)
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
