"""s8 Thaw (144 f).  Interior lane; nobody acts.

The cottage window close to, by day: days go by in six seconds.  The cold daylight comes and goes (dim at 0, 2 and 4 s,
full at each drip and held from the last one to the cut), clouds hurry over, the snow on the ground outside and on the outer sill sinks away
patch by patch (world.snow_depth_s8), the frost in the pane corners draws back, and from the icicles under the
outer lintel one drop falls at each `drip` and strikes the sill.  Quiet, left empty on purpose.

Same room as s6 and s9 (cottage.py): the same window, its cross of mullions, the deep plastered reveal and the
wooden inner sill; the camera stands left of the window so it sits right of centre.
"""
import math, os
import numpy as np, cv2
from lp import W, H, comp, cache_path
from lp.paint import rgb, f32, fbm, smooth, ramp, repaint
from lp.ink import Cel, spl, over_roi
import world
import cottage as CT

cv2.setNumThreads(2)
KEY = 's8'
_CAM = CT.camera(KEY)
FPS = 24
OUT_Y = CT.Y1 + CT.WALL_T          # outer face of the front wall
SILL_Z, LINTEL_Z = CT.WIN[2], CT.WIN[3]
SILL_Y = (CT.GLASS_Y, OUT_Y + .05)   # the outer sill slab runs from the glass to just proud of the wall
DRIP_X = .655                        # the icicle that drips, over the right-hand pane
ICE_Y = OUT_Y - .018                 # icicles hang from the lintel's front edge
TIP_Z = LINTEL_Z - .255
GRAV = 9.81
MOUND = .055                         # the lump of clear ice the drips have built on the sill under the icicle
VER = 'v13'


def _px(p):
    q = _CAM.project(np.array([p], float))[0][0]
    return (round(float(q[0]), 1), round(float(q[1]), 1))


def _pj(P):
    return _CAM.project(np.asarray(P, float))[0]


def drips():
    return list(world.EVENTS[KEY]['drip'])


DIM_FLOOR = .4


def daylight(f):
    """0..1: the light of the days going by.  Dim at the start, between drips and at the end; full at each drip
    (the thaw comes at midday), and the last day stays.  Cosine-eased between those keys, so it never steps.
    The nights between are only dimmed to DIM_FLOOR: a full swing from dark to day in one second strobes."""
    t = f / FPS
    d = drips()
    keys = [(0., DIM_FLOOR)]
    for i, td in enumerate(d):
        keys.append((td, 1.))
        # the last day does not close: it holds into the morning of s9
        keys.append(((td + d[i + 1]) / 2, DIM_FLOOR) if i + 1 < len(d) else (world.FRAMES[KEY] / FPS, 1.))
    for (t0, a), (t1, b) in zip(keys[:-1], keys[1:]):
        if t0 <= t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-6)
            return float(a + (b - a) * (.5 - .5 * math.cos(math.pi * u)))
    return keys[-1][1]


def cover(f):
    """0..1 of the snow left outside (world.snow_depth_s8 is the one source)"""
    return float(world.snow_depth_s8(f) / world.SNOW_DEPTH[KEY])


def drift_h(x, c):
    """height (m) of the snow on the outer sill at x, for cover c: deepest in the corners, gone at c = 0"""
    u = (np.asarray(x, float) - CT.WIN[0]) / (CT.WIN[1] - CT.WIN[0])
    base = .040 + .010 * np.sin(u * 6.3 + .7) + .030 * (np.exp(-u / .10) + np.exp(-(1 - u) / .10))
    corner = np.exp(-u / .10) + np.exp(-(1 - u) / .10)
    # the open middle melts first, the corners last
    keep = np.clip(c * 1.35 - (1 - np.clip(corner, 0, 1)) * .35, 0, 1)
    return base * keep


# ------------------------------------------------------------------ outside, painted once per state
def _sample(tile, u, v):
    th, tw = tile.shape
    return cv2.remap(tile, (u % tw).astype(f32), (v % th).astype(f32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def _outside(seed=81):
    """(snowy, bare, melt, sky_mask, cloud): the view out of the window keyed by the camera's rays.  The ground is
    the island's top falling away to the shore, then the sea to a pale horizon.  melt: where the snow goes first
    (low) and last (high: hollows, the lee of rocks).  cloud: a band of winter cloud as alpha, to scroll."""
    d = CT._norm(_CAM.rays()).astype(f32)
    e = _CAM.eye
    el = np.arcsin(np.clip(d[..., 2], -1, 1))
    hor = np.hypot(d[..., 0], d[..., 1]) + 1e-6
    az = np.arctan2(d[..., 0], d[..., 1])
    down = np.maximum(-d[..., 2], 1e-4)
    zg = .25                                            # ground outside sits a little above the floor
    tg = (e[2] - zg) / down
    gx, gy = e[0] + tg * d[..., 0], e[1] + tg * d[..., 1]
    Dg = tg * hor
    edge = 13. + 3. * np.sin(az * 5 + 1.) + 2. * np.sin(az * 11 + .3) + .9 * np.sin(az * 41 + 2.) + .5 * np.sin(az * 97 + .4)
    sea_el = -math.atan2(e[2] + 3.5, 400.)              # the horizon dips under the eye a hair
    T1 = fbm(512, 512, (60, 22, 8), (1, .5, .25), seed); T2 = fbm(512, 512, (24, 9, 4), (1, .5, .3), seed + 1)
    T3 = fbm(512, 512, (120, 40), (1, .4), seed + 2)
    k = 38.                                             # px of noise tile per metre of ground
    rock = _sample(T1, gx * k, gy * k * 1.2)
    fine = _sample(T2, gx * k * 2.3, gy * k * 2.3)
    big = _sample(T3, gx * k * .5, gy * k * .5)
    is_g = (d[..., 2] < 0) & (Dg < edge)
    is_sea = ~is_g & (el < sea_el)
    # bare ground: winter grass and heather, grey rocks breaking through, darker wet earth in the hollows
    rk = smooth(.55, .70, rock + .12 * fine)
    grass = ramp(np.clip(.5 + .3 * big + .05 * fine, 0, 1), [(0, '#5a5a62'), (.5, '#767480'), (1, '#928c8c')])   # winter straw under a white sky, not green
    stone = ramp(np.clip(.5 + .3 * rock, 0, 1), [(0, '#5a5668'), (.6, '#7a7688'), (1, '#9894a4')])
    bare = grass * (1 - rk[..., None]) + stone * rk[..., None]
    wet = smooth(.4, .9, -big) * (1 - rk) * .5
    bare = bare * (1 - wet[..., None]) + rgb('#4a4c5e') * wet[..., None]
    # thawing ground is wet all over at midday: it gives back the white sky, most where it lies wettest
    sheen = (.22 + .45 * wet)[..., None]
    bare = bare * (1 - sheen) + rgb('#b8c4de') * sheen
    # snowy: soft drifts, lit tops faintly rose, hollows blue; the boulder tops stay dark where they break through
    sh = np.clip(.55 + .12 * fine + .3 * big, 0, 1)
    snow = ramp(sh, [(0, '#9aa4cc'), (.45, '#c4cae6'), (.8, '#e2e4f4'), (1, '#eee8f0')])
    poke = smooth(.88, .98, rock + .08 * fine)
    snowy = snow * (1 - poke[..., None]) + stone * poke[..., None] * .85
    # fade both to the far shore: paler, cooler, flatter
    far = np.clip((Dg - 3.) / 10., 0, 1)[..., None]
    haze = rgb('#b8c0d8')
    bare = bare * (1 - .55 * far) + haze * .55 * far
    snowy = snowy * (1 - .45 * far) + rgb('#d4d8ea') * .45 * far
    # the sea: long horizontal strokes, paler toward the horizon
    ts = (e[2] + 3.5) / down
    sx, sy = e[0] + ts * d[..., 0], e[1] + ts * d[..., 1]
    sw = _sample(T3, sx * .6, sy * 6.0)
    seaq = np.clip((sea_el - el) / .10, 0, 1)
    sea = ramp(seaq, [(0, '#aab6cc'), (.3, '#7c90ae'), (1, '#5e7498')]) * (1 + .04 * sw[..., None])
    sea = sea + (smooth(1.1, 1.5, sw) * (1 - seaq) * .22)[..., None] * rgb('#e8eef8')
    # sky: cold white low, pale blue up
    sky = ramp(np.clip((el - sea_el) / .45, 0, 1), [(0, '#dae2f0'), (.3, '#c0cce6'), (1, '#90a4cc')])
    snowy = np.where(is_g[..., None], snowy, np.where(is_sea[..., None], sea, sky))
    bare = np.where(is_g[..., None], bare, np.where(is_sea[..., None], sea, sky))
    # the shore line where ground meets sea: a dark lip of rock
    lip = is_g & (Dg > edge - .9)
    snowy = np.where(lip[..., None], rgb('#4e4c62'), snowy); bare = np.where(lip[..., None], rgb('#4e4c62'), bare)
    melt = np.where(is_g, .9 * big - .7 * rk + .35 * fine + .35 * smooth(6, 13, Dg), 5.).astype(f32)
    # paint both the same way (same strokes, same seed) so only the colour changes as the snow goes: the ground in
    # short strokes along the slope, the sea in long flat ones; the sky stays a wash (mottled, no strokes)
    ang = np.where(is_g, .25 * fine + .1, .0).astype(f32)
    lab = (is_g * 1 + is_sea * 2).astype(np.int32)
    msk = (is_g | is_sea).astype(f32)
    kg = dict(sizes=(14, 7), seed=seed + 5, angle=ang, lab=lab, mask=is_g.astype(f32), thr=(0, .018), jit=(.004, .012, .016),
              op=.85, dry=.15, aspect=3.2, curve=.5, bristle=.06)
    ks = dict(sizes=(9, 4), seed=seed + 6, angle=ang, lab=lab, mask=is_sea.astype(f32), thr=(0, .012), jit=(.003, .008, .01),
              op=.8, dry=.2, aspect=9., curve=.15, bristle=.05)
    snowy = repaint(repaint(np.clip(snowy, 0, 1).astype(f32), **kg), **ks)
    bare = repaint(repaint(np.clip(bare, 0, 1).astype(f32), **kg), **ks)
    mo = (1 + .025 * fbm(H, W, (90, 30), (1, .5), seed + 9, aspect=2.5))[..., None]
    snowy = np.where(is_g[..., None] | is_sea[..., None], snowy, snowy * mo)
    bare = np.where(is_g[..., None] | is_sea[..., None], bare, bare * mo)
    # a long band of winter cloud, its alpha laid wider than the window so it can drift across
    c1 = fbm(H, 2 * W, (240, 80, 26), (1, .5, .25), seed + 7, aspect=3.5)
    el2 = np.concatenate([el, el], 1)
    band = np.exp(-((el2 - .14 - .04 * c1) / .07) ** 2)
    cloud = (smooth(-.1, .45, c1) * band).astype(f32)          # twice the frame wide: it slides, never wraps
    sky_m = ((~is_g) & (~is_sea)).astype(f32)
    return snowy.astype(f32), bare.astype(f32), melt, sky_m, cloud



def _boards(S):
    """the board wall close to, as a gain on the plates (the light stays the light): each board its own value, the
    grain running up it, the dark gap between boards with a lit arris on the side towards the window, nail heads on
    the two battens behind.  Returns an (H, W, 1) gain, 1 off the boards."""
    P = S.f32('P'); N = S.f32('N')
    k = (S.mat == CT.M_BOARD)
    side = np.abs(N[..., 0]) > .5
    u = np.where(side, P[..., 1], P[..., 0]); z = P[..., 2]
    bw = .135                                            # the board width cottage.elements uses
    ib = np.floor((u + 3) / bw).astype(np.int64)
    fu = (u + 3) / bw - ib                               # 0..1 across the board
    h1, h2, h3 = CT._h(ib, 13), CT._h(ib, 14), CT._h(ib, 15)
    G = .86 + .26 * h1                                   # each board its own value
    # grain: fine lines up the board, wandering a little, with a long soft figure
    ph = fu * 6 + 1.3 * np.sin(z * 2.7 + h2 * 6.3) + .45 * np.sin(z * 9.1 + h3 * 6.3) + .2 * np.sin(z * 31 + h2 * 9)
    line = np.clip((np.sin(ph * 2 * np.pi) - .55) / .45, 0, 1)
    G = G * (1 - .08 * line) * (1 + .05 * np.sin(z * 1.9 + h3 * 6.3 + fu * 2))
    # the gap between boards, and the lit arris beside it (on the edge that faces the window)
    e = np.minimum(fu, 1 - fu) * bw                      # metres from the nearest gap
    G = G * (1 - .55 * np.exp(-(e / .0035) ** 2))
    towards = np.where(u < (CT.WIN[0] + CT.WIN[1]) / 2, 1 - fu, fu) * bw
    G = G * (1 + .16 * np.exp(-((towards - .007) / .0028) ** 2))
    # nail heads where the boards cross the battens behind, each with a little rust run under it
    for zn in (1.08, 1.98):
        dn = np.hypot((fu - .5 - .12 * (h2 - .5)) * bw, z - zn - .02 * (h3 - .5))
        G = G * (1 - .45 * np.exp(-(dn / .0045) ** 2))
        run = np.exp(-((fu - .5 - .12 * (h2 - .5)) * bw / .004) ** 2) * np.clip((zn - z) / .05, 0, 1) * np.exp(-np.clip(zn - z, 0, None) / .05)
        G = G * (1 - .10 * run)
    G = np.where(k, G, 1.).astype(f32)
    G = cv2.GaussianBlur(G, (0, 0), .7)
    return G[..., None]


def _frame_wood(S, img, sky):
    """the window frame as weathered wood: its warm brown kept under the cold light (the value stays), and the
    edges of the frame round each pane catching the sky in the glass"""
    fr = (S.mat == CT.M_FRAME)
    if not fr.any(): return img
    g = img.mean(-1, keepdims=True)
    col = rgb('#7a5a48'); col = col / col.mean()
    wood = g * col
    k = cv2.GaussianBlur(fr.astype(f32), (0, 0), .8)[..., None]
    img = img * (1 - .55 * k) + wood * .55 * k
    # the arris round each pane: distance from the glass, inside the frame
    dist = cv2.distanceTransform((S.mat != CT.M_GLASS).astype(np.uint8), cv2.DIST_L2, 5).astype(f32)
    edge = (fr * np.exp(-dist / 3.5))[..., None]
    return img + edge * rgb(sky) * .22

class Shot:
    n = 144
    finish = dict(hal_amt=.16, vig=.14)
    # Marks (frame px; the camera does not move; nobody acts in this shot).
    #   window: the middle of the glass; icicle_tip: where each drop forms; sill_hit: where it strikes the outer
    #   sill (at the first drip, on the snow; later lower, on the bare stone); light: the cold daylight through the
    #   glass; daylight(f) 0..1 and cover(f) 0..1 are the days' light and the snow left, for anything that follows them.
    M = dict(window=_px(((CT.WIN[0] + CT.WIN[1]) / 2, CT.GLASS_Y, (CT.WIN[2] + CT.WIN[3]) / 2)),
             icicle_tip=_px((DRIP_X, ICE_Y, TIP_Z)), sill_hit=_px((DRIP_X, ICE_Y, SILL_Z + max(MOUND, float(drift_h(DRIP_X, 1.))))),
             light=dict(dir=(-.3, .95), color='#c8d2e6', amt=.7), wind=(0., 0., 0.),
             daylight=daylight, cover=cover)

    def setup(self):
        S = CT.Set(KEY)
        tag = CT.layout_tag(KEY)
        path = cache_path(f'rs_s8_plates_{VER}_{tag}.npz')
        if os.path.exists(path):
            z = np.load(path)
            for k in z.files: setattr(self, k, z[k].astype(f32))
        else:
            self.day, self.dim = self.plates(S)
            self.snowy, self.bare, self.melt, self.skym, self.cloud = _outside()
            np.savez(path, **{k: getattr(self, k).astype(np.float16) for k in ('day', 'dim', 'snowy', 'bare', 'melt', 'skym', 'cloud')})
        self.glass, _, _ = CT.masks(S)
        ys, xs = np.nonzero(self.glass > .05)
        self.gbox = (max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2), min(W, int(xs.max()) + 3), min(H, int(ys.max()) + 3))
        x0, y0, x1, y1 = self.gbox
        self.g_roi = self.glass[y0:y1, x0:x1]
        # frost in the pane corners: feathery, growing in from each pane's corners; it draws back over the days
        g8 = (self.glass > .5).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(g8)
        yy, xx = np.mgrid[0:H, 0:W].astype(f32)
        cd = np.full((H, W), 1e4, f32)
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a < 2000: continue
            k = lab == i
            for (cx, cy) in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
                dd = np.hypot(xx - cx, (yy - cy) * (.8 if cy == y + h else 1.))
                cd = np.where(k, np.minimum(cd, dd), cd)
        fe = fbm(H, W, (9, 4, 2), (1, .8, .6), 88)
        fa = fbm(H, W, (40,), (1,), 89)
        self.frost_f = (cd / 150. - .10 * fe - .08 * fa).astype(f32)
        self.icicles = self.ice_set()

    # ---------------------------------------------------------------- plates
    @staticmethod
    def plates(S):
        """the room near the window by full cold daylight and by the dim of a winter dawn: (day, dim)"""
        A = S.f32('A') * S.f32('ao')[..., None]
        amb = CT.stepped(S.lights('amb'), S.tx)
        win = CT.stepped(S.lights('window', keep=.5) * 2.3, S.tx)
        rev = (S.mat == CT.M_REVEAL)
        win = np.where(rev, np.minimum(win, .62) * (.93 + .07 * S.tx * 6), win)    # the white reveal, not blown
        # by day the room is lit by the sky in the window: a cold, high ambient (a white winter sky, not the stove)
        day = A * (amb[..., None] * rgb('#7a9ad8') * 1.40 + win[..., None] * rgb('#c8d2e6') * 1.35)
        dim = A * (amb[..., None] * rgb('#3e3c5c') * .95 + win[..., None] * rgb('#66729e') * .85)
        # the bright reveal and sill throw a cold bounce back onto the wall round the opening, falling off with distance
        opening = np.isin(S.mat, (CT.M_REVEAL, CT.M_SILL, CT.M_GLASS, CT.M_FRAME)).astype(np.uint8)
        dist = cv2.distanceTransform(1 - opening, cv2.DIST_L2, 5).astype(f32)
        wall = np.isin(S.mat, (CT.M_BOARD, CT.M_STONE, CT.M_MORTAR, CT.M_SHELF, CT.M_JAR)).astype(f32)
        bounce = CT.stepped(np.exp(-dist / 560.) * wall * .65, S.tx)
        day = day + A * bounce[..., None] * rgb('#c4cce4') * 1.2
        dim = dim + A * bounce[..., None] * rgb('#5a6290') * .35
        Ls = amb * .3 + win * .5 + bounce * .5
        day = CT._finish_plate(day, Ls * 1.6, .30, rgb('#3c4c78'))   # by day the shadows end in the sky's blue, not violet
        dim = CT._finish_plate(dim, Ls * .7, .35)
        # a cold daylit room: the colours sit back in the bright air
        g = day.mean(-1, keepdims=True)
        # (still the wood of s6/s9, only cooler: the browns go grey-violet in the sky light, the air is pale and cold)
        pre = day
        cold = 1 - (1 - (g + (day - g) * .88)) * (1 - rgb('#a8bce6') * .16)
        # the window frame keeps its own warm wood (#6a5048 under the sky light): only half the cold air on it
        fr = (S.mat == CT.M_FRAME)[..., None]
        day = np.where(fr, (g + (day - g) * 1.15) * .55 + cold * .45, cold)
        # the hank of rope (light straw in the albedo) keeps its straw colour too, so it reads as the rope of s6/s9
        Ab = S.f32('A')
        straw = np.clip((Ab[..., 0] - Ab[..., 2] - .14) / .10, 0, 1) * np.clip((Ab.mean(-1) - .42) / .12, 0, 1)
        straw = cv2.GaussianBlur(straw.astype(f32), (0, 0), 1.0)[..., None]
        day = day * (1 - straw) + (g + (pre - g) * 1.45) * rgb('#fff4e0') * straw
        G = _boards(S)
        G = 1 + (G - 1) * (1 - np.clip(straw * 1.5, 0, 1))     # the rope hangs in front of the boards' gaps and nails
        # (and the boards take the cold of the sky a little more, the wood's warmth kept in the frame and the rope)
        bd = (S.mat == CT.M_BOARD)[..., None] * (1 - np.clip(straw * 1.5, 0, 1))
        day = day * G * (1 + bd * (rgb('#f0f4ff') / rgb('#f0f4ff').mean() - 1) * 2.8)
        dim = dim * G
        day = _frame_wood(S, day, '#c8d2e6')
        dim = _frame_wood(S, dim, '#66729e')
        return day.astype(f32), dim.astype(f32)

    def ice_set(self):
        """the icicles along the lintel's front edge: (x, length, width, seed); one of them (DRIP_X) drips"""
        r = np.random.default_rng(808)
        out = []
        x = CT.WIN[0] + .03
        while x < CT.WIN[1] - .02:
            L = r.uniform(.04, .16) * (1.6 if r.uniform() < .25 else 1.)
            out.append([x, L, r.uniform(.010, .020), int(r.integers(1000))])
            x += r.uniform(.035, .085)
        # the dripping one, longest over the right pane
        out = [q for q in out if abs(q[0] - DRIP_X) > .04] + [[DRIP_X, LINTEL_Z - TIP_Z, .022, 7]]
        return sorted(out)

    # ---------------------------------------------------------------- frame
    def frame(self, f):
        b = daylight(f)
        c = cover(f)
        img = self.dim * (1 - b) + self.day * b
        x0, y0, x1, y1 = self.gbox
        out = self.view(f, b, c)
        g = self.g_roi[..., None]
        roi = img[y0:y1, x0:x1]
        roi[:] = roi * (1 - g) + out * g
        lay = self.near_outside(f, b, c)
        roi[:] = roi * (1 - lay[..., 3:4] * g) + lay[..., :3] * g
        self.frost(roi, f, b)
        # the daylight breathes in the room as well: a little bloom off the panes at full day
        img = comp.glow(img, *self.M['window'], 760, '#e4eaf6', .07 * b, 2.0)
        return img.astype(f32)

    def view(self, f, b, c):
        """outside through the glass: snow patches going, clouds hurrying over, the light of the day on all of it"""
        x0, y0, x1, y1 = self.gbox
        th = 1.6 - 3.4 * c                                       # snow stays where melt > th
        m = smooth(th - .08, th + .08, self.melt[y0:y1, x0:x1])[..., None]
        v = self.bare[y0:y1, x0:x1] * (1 - m) + self.snowy[y0:y1, x0:x1] * m
        # clouds go by fast (days in seconds): the band slides left, a lit top and a grey belly
        sh = int(f * 7)
        cl = self.cloud[y0:y1, x0 + sh:x1 + sh][..., None] * self.skym[y0:y1, x0:x1, None]
        ccol = rgb('#f2f0f0') * b + rgb('#9aa0bc') * (1 - b)
        v = v * (1 - cl * .85) + ccol * cl * .85
        # the day's light: cold white at full day, blue-violet dusk between
        lit = rgb('#ffffff') * b + rgb('#5c6894') * (1 - b)
        return np.clip(v * lit, 0, 1)

    def near_outside(self, f, b, c):
        """the things just beyond the glass: the outer sill and its snow, the lintel underside, the icicles, the drops"""
        x0, y0, x1, y1 = self.gbox
        cel = Cel(x1 - x0, y1 - y0, x0, y0)
        light = rgb('#ffffff') * (.35 + .65 * b) * np.array([1, 1, 1], f32) + rgb('#4a5890') * (1 - b) * .25
        L = lambda col, k=1.0: np.clip(rgb(col) * light * k, 0, 1)
        wx0, wx1 = CT.WIN[0] - .02, CT.WIN[1] + .02
        # lintel underside (seen from below), then the sill slab: stone, wet as the snow goes
        q = _pj([[wx0, CT.GLASS_Y, LINTEL_Z], [wx1, CT.GLASS_Y, LINTEL_Z], [wx1, OUT_Y, LINTEL_Z], [wx0, OUT_Y, LINTEL_Z]])
        cel.fill(q, L('#6e6678', .8))
        q = _pj([[wx0, SILL_Y[0], SILL_Z], [wx1, SILL_Y[0], SILL_Z], [wx1, SILL_Y[1], SILL_Z], [wx0, SILL_Y[1], SILL_Z]])
        wet = 1 - c
        cel.fill(q, L('#8a8090') * (1 - .25 * wet) + L('#5a5266') * .25 * wet)
        # the sheen of meltwater on the bare stone
        if wet > .05:
            s = _pj([[wx0 + .1, SILL_Y[0] + .03, SILL_Z + .001], [wx1 - .2, SILL_Y[0] + .03, SILL_Z + .001]])
            cel.line(s, 2.2, L('#d8e0f0'), taper=(.4, .4), seed=3, alpha=.35 * wet * b)
        # the snow on the sill
        xs = np.linspace(wx0 + .005, wx1 - .005, 30)
        hh = drift_h(xs, c)
        if hh.max() > .002:
            yb = SILL_Y[0] + .015
            top = _pj(np.c_[xs, np.full(30, yb + .02), SILL_Z + hh])
            frt = _pj(np.c_[xs[::-1], np.full(30, SILL_Y[1] - .01), np.full(30, SILL_Z + .002)])
            back = _pj(np.c_[xs[::-1], np.full(30, yb), np.full(30, SILL_Z + .002)])
            cel.fill(spl(np.vstack([back, top[::-1][::-1]]), closed=True), L('#aab2d8'))
            cel.fill(spl(np.vstack([top, frt]), closed=True), L('#c8cce8'))
            crest = _pj(np.c_[xs, np.full(30, yb + .03), SILL_Z + hh * .92])
            ridge = crest[hh > .004]
            if len(ridge) >= 2:   # late in the thaw only a speck is left: no line to draw
                cel.line(ridge, 2.4, L('#eef0fa'), taper=(.2, .2), seed=5, alpha=.8)
        # the ice lump under the dripping icicle: low, lopsided, clear (the view shows through it), a bright rim on top
        a = np.linspace(0, math.pi, 17)
        bump = 1 + .07 * np.sin(a * 2 + .5)
        mx = DRIP_X + .006 + .05 * np.cos(a) * (1 + .25 * (np.cos(a) > 0)); mz = SILL_Z + MOUND * np.sin(a) ** .6 * bump
        dome = _pj(np.c_[mx, np.full(17, ICE_Y), mz])
        cel.fill(spl(dome, closed=True), L('#b4c4e4'), .55)
        cel.fill(spl(_pj(np.c_[mx[5:14] * .9 + DRIP_X * .1, np.full(9, ICE_Y), SILL_Z + (mz[5:14] - SILL_Z) * .45]), closed=True), L('#7e90bc'), .3)
        cel.line(_pj(np.c_[mx[3:-3], np.full(11, ICE_Y), mz[3:-3] - .003]), 2.0, L('#f4f8ff', 1.1), taper=(.4, .4), seed=9, alpha=.85)
        # icicles
        for (x, Ln, wd, sd) in self.icicles:
            self.icicle(cel, x, Ln, wd, sd, L, c)
        for td in drips():
            self.drop(cel, f, td, L, c)
        return cel.rgba()

    def icicle(self, cel, x, Ln, wd, sd, L, c):
        r = np.random.default_rng(sd)
        if abs(x - DRIP_X) > 1e-3:
            Ln = Ln * (.55 + .45 * c)                 # the small ones shorten as the days warm
        n = 9
        zz = LINTEL_Z - np.linspace(0, Ln, n)
        w = wd * (1 - np.linspace(0, 1, n)) ** .8 * (1 + .25 * np.sin(np.arange(n) * 1.9 + sd) * (np.arange(n) % 2))
        lean = r.normal(0, .004)
        xc = x + lean * np.linspace(0, 1, n) ** 2
        left = _pj(np.c_[xc - w, np.full(n, ICE_Y), zz]); right = _pj(np.c_[xc + w, np.full(n, ICE_Y), zz])
        P = np.vstack([left, right[::-1]])
        cel.fill(spl(P, closed=True), L('#b4c4e2'), .72)
        cel.fill(spl(np.vstack([left[:-2] * .55 + right[:-2] * .45, right[:-2][::-1]]), closed=True), L('#8a9cc6'), .45)
        hl = left[1:-2] * .72 + right[1:-2] * .28
        cel.line(hl, 1.6, L('#eef4ff', 1.1), taper=(.2, .6), seed=sd, alpha=.9)
        cel.line(spl(P, closed=True), 1.0, L('#6a78a4'), taper=(.1, .1), seed=sd + 1, alpha=.45, closed=True)

    def drop(self, cel, f, td, L, c):
        """one drop: swells at the tip, lets go, falls under gravity and strikes the sill at td (a crown of spray,
        then a wet ring that fades)"""
        t = f / FPS
        zh = SILL_Z + max(MOUND, float(drift_h(DRIP_X, cover(int(round(td * FPS))))))
        fall = math.sqrt(2 * (TIP_Z - zh) / GRAV)
        t0 = td - fall
        rmax = .0065
        sc = float(np.ravel(_CAM.scale(np.array([[DRIP_X, ICE_Y, TIP_Z]], float)))[0])
        if td - 1.2 <= t < t0:
            u = (t - (td - 1.2)) / 1.2
            r = rmax * (.3 + .7 * u ** 1.5)
            p = np.array(_px((DRIP_X, ICE_Y, TIP_Z - r * .9)))
            self.bead(cel, p, r * sc, r * sc * (1 + .5 * u ** 3), L)
        elif t0 <= t < td:
            tau = t - t0
            z = TIP_Z - .5 * GRAV * tau * tau
            vz = GRAV * tau
            p = np.array(_px((DRIP_X, ICE_Y, z)))
            st = max(1., vz / FPS * sc * .22)              # a smear of one frame's travel at speed
            self.bead(cel, p, rmax * sc * .9, rmax * sc * .9 + st * .5, L, up=st)
        elif td <= t < td + .9:
            u = t - td
            hit = np.array(_px((DRIP_X, ICE_Y, zh)))
            r_ring = (4 + 22 * u ** .6) * sc / 900
            if u < .17:
                # crown: a few beads thrown up and out, on parabolas
                rr = np.random.default_rng(int(td * 10))
                for k in range(7):
                    a = rr.uniform(-2.6, -.5); sp = rr.uniform(.35, .8)
                    dx = math.cos(a) * sp * u * 1.6 * sc / 10
                    dz = (-math.sin(a) * sp * u * 1.2 - .5 * GRAV * u * u) * sc
                    q = hit + [dx * 10, -dz]
                    cel.fill(np.array([[q[0] + 1.8 * math.cos(v), q[1] + 1.8 * math.sin(v)] for v in np.linspace(0, 6.3, 7)]), L('#e8f0ff'), .85 * (1 - u / .17))
            ang = np.linspace(0, 2 * math.pi, 26)
            e = np.c_[hit[0] + r_ring * np.cos(ang), hit[1] + r_ring * .28 * np.sin(ang)]
            on_snow = zh > SILL_Z + MOUND + .002
            cel.line(np.vstack([e, e[:1]]), 1.4, L('#7a84b0' if on_snow else '#e0e8f6'), taper=(.1, .1), seed=int(td), alpha=.6 * (1 - u / .9), closed=True)
            # the dark of the wet spot
            cel.fill(np.c_[hit[0] + r_ring * .6 * np.cos(ang), hit[1] + r_ring * .18 * np.sin(ang)], L('#4e4866'), .35 * (1 - u / .9))

    @staticmethod
    def bead(cel, p, rx, ry, L, up=0.):
        a = np.linspace(0, 2 * math.pi, 16)
        P = np.c_[p[0] + rx * np.cos(a), p[1] + ry * np.sin(a) * np.where(np.sin(a) < 0, 1 + up / max(ry, 1), 1)]
        cel.fill(P, L('#c4d0ea'), .85)
        cel.fill(np.c_[p[0] - rx * .35 + rx * .3 * np.cos(a), p[1] - ry * .3 + ry * .3 * np.sin(a)], L('#ffffff', 1.1), .9)
        cel.line(np.vstack([P, P[:1]]), 1.0, L('#5a6894'), taper=(.1, .1), seed=1, alpha=.5, closed=True)

    def frost(self, roi, f, b):
        """frost feathers in the pane corners, drawing back over the days (gone by about 4 s)"""
        t = f / FPS
        k = max(0., 1 - t / 4.2) ** 1.2
        if k <= 0: return
        x0, y0, x1, y1 = self.gbox
        r = .55 * k
        m = smooth(r, r - .18, self.frost_f[y0:y1, x0:x1]) * self.g_roi
        m = (m * .6)[..., None]
        col = rgb('#e2eaf8') * (.55 + .45 * b)
        roi[:] = roi * (1 - m) + col * m

    def actors(self, f):
        return []
