"""The winter-dusk sets of The Red Scarf, s1-s5: the dusk sky, the dusk sea, the island and tower under snow seen from
afar, and the new shore at the island's south side (snowy rocks, a pebble beach under snow, the crevice at the foot of
the biggest rock, the stone steps up to the cottage door).  Owned by the snow-shore lane.

Rocks are island.prism slabs painted with island.paint_rocks / island.slabs (the island's own way); the tower and
cottage are lighthouse.paint_tower with snow=; the sea is the tower lane's seascape.sea_plate / SeaFX with a dusk
palette.  Snow lying and falling comes from snow.py.  Every number of the world (snow, wind, lamp, events) comes
from world.py.

  sky = sky_plate(h, w, hz, seed, sun_x=...)      # straight rgb
  rocks = shore_rocks()                            # [prism dicts] in shore metres (see SHORE below)
  L = paint_set(cam, rocks, key, seed, ...)        # premult RGBA: painted rocks with their snow
  g, gm = beach(cam, key, seed)                    # straight rgb of the snow-covered beach, and its mask
"""
import math
import os
import importlib.util
import numpy as np
import cv2
from lp import W, H, FPS, comp, clouds, cache_path
from lp.paint import f32, rgb, mix, ramp, smooth, fbm, grid, repaint, mottle, Canvas, arcs, jit_color, scatter_mask, lum
from lp.ink import Cel, spl
import island
import lighthouse as lh
import snow
import world

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# ------------------------------------------------------------------ colour script s1-s5 (CONTRACT.md)
SKY = [(0, '#3a3f72'), (.58, '#6a6aa0'), (.89, '#b08aa8'), (.975, '#e0b0a8'), (1, '#ecc2a6')]
ROCK = dict(rock=['#14132e', '#1c1a3a', '#22203e', '#2c2a4e', '#34325a', '#403d66', '#4a4868', '#605a7c'],
            wet='#1a1834', weed='#24283e', grass=['#1e1e34', '#2a2a40', '#3a3a50', '#4a4a60', '#5a5a70'],
            thrift=['#2a2038', '#3e2c4c', '#5a3e66', '#74547e', '#9a7aa2'], foam='#c8cce8', lichen='#5e5878')
TOWER = dict(stone=['#34366a', '#44457a', '#56568a', '#6c6a9c', '#8884b0', '#a8a0c4', '#cbc0d8'],
             red=['#3a2442', '#4c2846', '#62304a', '#7a3a50', '#924456', '#a85e6a'],
             copper=['#22304e', '#2e4662', '#3a5a6e', '#46687a', '#5e8088', '#7c9ca0', '#a8c4c0'],
             iron='#1c1c3a', iron_hi='#66689a', glass='#2a2c5c', sky='#9a8ab0', mortar='#34366a',
             roof=['#22223e', '#2c2c4c', '#38385c', '#4a4a70', '#6a6890'], warm='#ffc46b', door='#3a2c48',
             grime='#3e4068', rust='#4e3048', snow=snow.PAL, bloom=.8)
SEA = dict(sky=SKY, sea_near='#2c3462', sea_mid='#3a4478', sea_far='#46508a', haze='#7a78a6',
           lit='#5e6496', trough='#232a52', foam='#c8cce8', glint='#e0b0a8', sun='#ecc2a6', glow='#e0b0a8')
WARM = '#ffc46b'
BEAM = '#fff0c8'


def lk_shot(name):
    """a shot module of The Lighthouse Keeper (same world: s1 gives the island's camera and the tower's place)"""
    p = os.path.join(REPO, 'films', 'lighthouse-keeper', 'shots', name + '.py')
    spec = importlib.util.spec_from_file_location('lk_' + name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cached(name, fn):
    """cache a plate as float16 (name starts rs_, carries a version)"""
    p = cache_path(name)
    if os.path.exists(p):
        return np.load(p).astype(f32)
    a = np.asarray(fn(), f32)
    np.save(p + '.tmp.npy', a.astype(np.float16)); os.replace(p + '.tmp.npy', p)
    return a.astype(np.float16).astype(f32)


# ================================================================= sky
def sky_plate(h, w, hz, seed=1, sun_x=None, banks=True, oy=0, glow=1.0):
    """the winter dusk: blue-violet overhead to rose, an apricot line on the horizon, the afterglow brighter where the
    sun went down; soft snow-cloud banks lit rose underneath; painted in broad horizontal strokes"""
    x, y = grid(h, w)
    yy = y + oy
    t = np.clip(yy / max(hz, 1), 0, 1)
    base = ramp(t ** 1.05, SKY)
    if sun_x is not None:
        d = np.sqrt(((x - sun_x) / 900.) ** 2 + ((yy - hz) / 260.) ** 2)
        base = base + (np.exp(-d ** 1.5) * .14 * glow)[..., None] * (rgb('#f2c4a2') - base)
    base = base + (np.exp(-np.maximum(0, hz - yy) / 16.) * .35)[..., None] * (rgb('#f4cfae') - base) * (yy <= hz + 2)[..., None]
    if banks:
        S = clouds.Sky(h, w, base, light=(-.4, .55, .7), seed=seed)
        T_hi = clouds.tones('#8a7ea8', '#6e6a9a', '#56568a', '#44457a')
        T_lo = clouds.tones('#c8a0ac', '#a286a8', '#8276a2', '#666496')
        # a high veil of snow cloud, torn, overhead
        for (cx, b, wd, ht, sd, T, mist) in ((380, hz * .30 - oy, 900, 70, 3, T_hi, '#5a5c92'), (1500, hz * .22 - oy, 1100, 80, 4, T_hi, '#5a5c92'),
                                            (900, hz * .50 - oy, 760, 50, 5, T_hi, '#6e6aa0'), (1820, hz * .58 - oy, 520, 44, 6, T_lo, '#8a7aa6')):
            S.bank(cx, b, wd, ht, T, mist, seed=seed * 10 + sd, n=7, levels=2, pool=.4, lit=.10, half=.26, soft=1.4, detail=.6)
        # low banks sitting on the horizon, warm underneath
        for (cx, wd, ht, sd) in ((160, 420, 34, 11), (700, 300, 22, 12), (1240, 520, 40, 13), (1960, 460, 30, 14)):
            S.bank(cx, hz - oy + 2, wd, ht, T_lo, '#a888a8', seed=seed * 10 + sd, tiers=2, levels=2, n=6, pool=.4, lit=.2)
        S.strata(hz * .62 - oy, hz * .9 - oy, 18, ['#c49aac', '#a888ac', '#d8b0aa'], seed=seed + 33, x=(0, w), w=(.06, .25), th=(1.2, 3.6), op=(.15, .45), power=1.0)
        base = S.paint(seed + 5)
    ang = fbm(h, w, (260, 90), (1, .4), seed + 7) * .05
    out = repaint(base, (48, 22), seed=seed + 4, angle=ang, thr=(0, .004), density=.9, aspect=6.5, jit=(.001, .004, .008), op=.45, dry=.2, curve=.1, bristle=.02)
    return mottle(out, .008, seed + 5, .002)


def sun_dir(key):
    """world direction toward the set sun for the sea's sheen; world.SUN gives side and altitude"""
    s = world.SUN[key]
    az = math.radians(140 if s['side'] == 'left' else 40)
    return np.array([math.cos(az) * math.cos(s['alt']), math.sin(az) * math.cos(s['alt']), math.sin(s['alt'])])


# ================================================================= the shore
# Shore metres: the shore lies on the island's south side, about 20 m east of the cottage.  Origin on the beach;
# +Y runs out toward the sea (south), +X to the right as we face the sea, z up.  The waterline is at Y = SEA_Y.
SEA_Y = 9.0
CREVICE = np.array([-1.27, 4.50, 0.0])        # the gull's hole: the mouth of the gap at the foot of the big rock
LAMP_ROCK = (-.54, 3.83, .06)                 # a flat stone right of the crevice: centre x, y, top z


def shore_rocks():
    """the shore's rocks: the big rock (two leaning slabs with the crevice between them), lesser rocks along the beach,
    and the reef running out into the water"""
    r = np.random.default_rng(41)
    P = island.prism
    R = []
    # the big rock: a taller slab left of the crevice, a lower one right of it, a third behind closing the gap
    R.append(dict(P(-1.82, 4.78, .42, .32, -.03, .62, r, k=10, tilt=(.12, .02), rough=.1, flare=.12), name='big_l'))
    R.append(dict(P(-.72, 4.86, .34, .30, -.03, .44, r, k=9, tilt=(-.16, .03), rough=.1, flare=.12), name='big_r'))
    R.append(dict(P(-1.27, 5.30, .36, .25, -.03, .52, r, k=8, tilt=(0, .05)), name='big_b'))
    R.append(dict(P(*LAMP_ROCK[:2], .16, .11, -.03, LAMP_ROCK[2], r, k=8, dome=.1, rough=.12, flare=.12), name='lamp'))   # s4: the lantern is set on it
    # lesser rocks along the beach
    for (cx, cy, rx, ry, z1, nm) in ((-3.4, 6.2, .5, .35, .40, 'l1'), (-2.9, 4.9, .22, .16, .14, 'l2'), (1.2, 6.4, .45, .35, .35, 'r1'),
                                     (2.6, 7.0, .6, .4, .45, 'r2'), (.45, 5.6, .18, .14, .10, 'p1'), (-4.8, 7.4, .5, .35, .35, 'l3'),
                                     (4.4, 6.0, .4, .3, .30, 'r3'), (3.5, 4.6, .25, .18, .15, 'r4'), (-5.5, 5.2, .35, .25, .25, 'l4')):
        R.append(dict(P(cx, cy, rx, ry, -.03, z1, r, k=8, tilt=(r.normal(0, .05), r.normal(0, .04))), name=nm))
    # the reef: low wet rocks running out past the waterline
    for (cx, cy, rx, ry, z1) in ((-3.0, 9.6, 1.1, .5, .35), (-1.2, 10.8, .8, .4, .25), (2.2, 10.2, 1.0, .45, .3), (4.6, 11.8, 1.3, .5, .4),
                                 (-5.8, 11.0, 1.2, .5, .3), (6.8, 9.8, .9, .4, .3)):
        R.append(dict(P(cx, cy, rx, ry, -.3, z1, r, k=8, tilt=(r.normal(0, .04), r.normal(0, .03))), name='reef'))
    return R


def paint_set(cam, rocks, key, seed=3, light=None, slab=0., sizes=(7, 3.5, 1.8), tex=.05, cap_sizes=(5., 2.5), keep=.2, snowy=True, rim=.6, drape=(.10, .34), gain=1.0, dabs=0., thick=2.6, skirt=0., vmax=1.0):
    """rocks under snow through cam: island.paint_rocks (+ island.slabs when slab > 0), then snow.caps over them.
    -> premult RGBA"""
    L, info = island.paint_rocks(cam, rocks, ROCK, light=light, seed=seed, sizes=sizes, tex=tex, wet=-.4, rim=rim, dabs=dabs)
    # paint_rocks' joint lines are sized for rocks seen from afar; close up they spill past the stone: keep them in
    hm = np.zeros((cam.h, cam.w), np.uint8)
    for q in rocks:
        if cam.cam(q['c'])[2] < .5: continue
        P = cam.project(np.vstack(q['rings']))[0]
        cv2.fillConvexPoly(hm, np.round(cv2.convexHull(P.astype(np.float32))[:, 0] * 8).astype(np.int32), 255, cv2.LINE_AA, 3)
    L = L * (hm.astype(f32) / 255)[..., None]
    if slab > 0:
        L = island.slabs(L, ROCK, seed=seed + 9, size=slab, side=-1, dens=.8, chips=.7, keep=keep, upper=.45, rim=.6)
    if snowy:
        C = snow.caps(cam, rocks, light if light is not None else (-.5, .3, .8), key=key, seed=seed + 2, sizes=cap_sizes, drape=drape, gain=gain, thick=thick, skirt=skirt, vmax=vmax)
        L = C + L * (1 - C[..., 3:4])
    return L


def beach(cam, key, seed=5, x_range=(-12, 12), shade=None):
    """the pebble beach under snow, from the camera out to the waterline: drifts (a world height field) lit from the
    dusk sky, pebbles poking through near the water, the wet dark strand at the edge.
    -> straight rgb, mask (H, W) where the beach is (in front of SEA_Y)"""
    h, w = cam.h, cam.w
    X, Y, t = cam.uv((0, 0, 0), (1, 0, 0), (0, 1, 0))
    ok = (t > 0) & (Y > .05) & (Y < SEA_Y + .6)
    Xs = np.where(ok, X, 0).astype(f32); Ys = np.where(ok, Y, 0).astype(f32)
    r = np.random.default_rng(seed)
    # drifts: smooth world-space bumps; the normal turns them toward or away from the light
    def hf(Xa, Ya):
        v = np.zeros_like(Xa)
        for (a, kx, ky, ph) in ((.10, .7, .9, 1.0), (.05, 1.9, 1.3, 2.2), (.025, 3.7, 4.1, .3), (.012, 7.3, 6.1, 4.0)):
            v += a * np.sin(Xa * kx + Ya * ky * .6 + ph) * np.cos(Ya * ky - Xa * kx * .3 + ph * 1.7)
        return v
    e = .03
    hx = (hf(Xs + e, Ys) - hf(Xs - e, Ys)) / (2 * e); hy = (hf(Xs, Ys + e) - hf(Xs, Ys - e)) / (2 * e)
    n = np.stack([-hx, -hy, np.ones_like(hx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Ld = np.array([-.55, .35, .75]) if shade is None else np.asarray(shade, float)
    Ld = Ld / np.linalg.norm(Ld)
    lam = np.clip(n @ Ld.astype(f32), 0, 1)
    v = .10 + .26 * lam ** .9 + .05 * fbm(h, w, (90, 30), (1, .5), seed + 1)
    # farther snow takes more of the sky (rose), nearer is bluer; thinning toward the strand
    far = smooth(2.0, SEA_Y, Ys)
    col = np.empty((h, w, 3), f32)
    pal = [rgb(c) for c in snow.PAL]
    vv = np.clip(v, 0, 1)
    idx = vv * (len(pal) - 1)
    i0 = np.clip(idx.astype(int), 0, len(pal) - 2); fr = (idx - i0)[..., None]
    P = np.stack(pal)
    col = P[i0] * (1 - fr) + P[i0 + 1] * fr
    col = col + (far * .14)[..., None] * (rgb('#9a86aa') - col)
    # the strand: the snow gives out to wet dark shingle a metre before the water
    strand = smooth(SEA_Y - 1.1, SEA_Y - .3, Ys)
    col = col + strand[..., None] * (rgb('#2a2a4a') - col)
    col = col + (smooth(SEA_Y - .35, SEA_Y + .2, Ys) * .5)[..., None] * (rgb('#4a4a72') - col)    # wet sheen at the edge
    col = np.where(ok[..., None], col, 0).astype(f32)
    # paint it: strokes lying along the drifts (horizontal in the distance)
    ang = (fbm(h, w, (120, 40), (1, .5), seed + 3) * .12).astype(f32)
    g = repaint(col, (10, 5, 2.5), seed=seed + 4, angle=ang, mask=ok.astype(f32), thr=(0, .008, .012), density=1.0, aspect=4.5,
                jit=(.003, .010, .012), op=.6, dry=.25, curve=.3, bristle=.04)
    g = mottle(g, .012, seed + 6, .003, scales=(60, 20, 7))
    return np.where(ok[..., None], g, 0).astype(f32), ok.astype(f32), Ys


def pebbles(cam, seed=7, n=900, y_range=(5.5, SEA_Y + .1), x_range=(-9, 9), light=(-.55, .35, .75), cover=None):
    """pebbles poking through the snow, thicker toward the water: each a dark, hand-cut oval with a cap of snow
    toward the sky, a cast shadow in blue -> premult RGBA"""
    r = np.random.default_rng(seed)
    c = Cel(cam.w, cam.h, 0, 0, ss=2)
    Yw = y_range[0] + (y_range[1] - y_range[0]) * r.uniform(0, 1, n) ** .6
    Xw = r.uniform(*x_range, n)
    sz = r.uniform(.03, .11, n) * (1 + (r.random(n) < .08) * 1.2)
    o = np.argsort(-Yw)
    Ld = np.asarray(light, float); Ld /= np.linalg.norm(Ld)
    wet = smooth(SEA_Y - 1.1, SEA_Y - .4, Yw)
    for i in o:
        C = np.array([Xw[i], Yw[i], 0.])
        p, z = cam.project(C)
        if z < .3 or not (-40 < p[0] < cam.w + 40 and -40 < p[1] < cam.h + 40): continue
        s = float(cam.scale(C)) * sz[i]
        if s < .7: continue
        k = 9
        a = np.linspace(0, 2 * math.pi, k, endpoint=False) + r.uniform(0, 1)
        rad = 1 + r.uniform(-.18, .18, k)
        sq = max(.25, min(.8, cam.eye[2] / (np.hypot(Yw[i] - cam.eye[1], .1)) * 1.4 + .2))
        P = np.c_[p[0] + s * rad * np.cos(a), p[1] + s * rad * np.sin(a) * sq - s * sq * .4]
        dark = mix(rgb(ROCK['rock'][2]), rgb(ROCK['rock'][4]), r.uniform(0, 1))
        dark = mix(dark, rgb('#5a5880'), r.uniform(0, .25))
        c.fill(np.c_[P[:, 0] + s * .25, P[:, 1] + s * sq * .45], '#3e4076', .35)          # blue shadow on the snow
        c.fill(spl(P, closed=True, n=3), dark)
        c.fill(spl(np.c_[P[:, 0] - s * .25, P[:, 1] - s * sq * .25], closed=True, n=3), mix(dark, rgb('#7a7298'), .35), .5)   # the lit side
        if wet[i] < .7 and r.random() < .85:       # a cap of snow, toward the sky
            cap = np.c_[p[0] + s * .9 * rad * np.cos(a) * r.uniform(.85, 1.0), p[1] - s * sq * .4 + s * .55 * np.sin(a) * sq - s * .25]
            cap[:, 1] = np.minimum(cap[:, 1], p[1] - s * sq * .3)
            c.fill(spl(cap, closed=True, n=3), snow.pick(.48 + .12 * (1 - wet[i]), r), .95)
        elif r.random() < .5:                       # wet: a glint of the sky
            c.line(np.array([[p[0] - s * .5, p[1] - s * sq * .6], [p[0] + s * .2, p[1] - s * sq * .75]]), max(.5, s * .14), '#a898b8', (.3, .3), .2, seed=i, alpha=.6)
    return c.rgba()


def lamp_on_background(img, Lm, amt=1.0, col=WARM, air=.10):
    """a lamp's warm light on what is already painted (its albedo): what it reaches turns toward albedo x warm light
    (lavender snow goes cream-amber, dark rock goes umber), and the air glows a little"""
    c = rgb(col)
    k = np.clip(Lm * amt, 0, 1)[..., None]
    lit = img * c * 2.1
    return img + k * (lit - img) + k * Lm[..., None] * air * c


def bank(cam, rocks, img, ground, seed=5, hgt=(.03, .08)):
    """the snow banked up against the foot of each rock, so the rocks stand in the snow and not on it: a lumpy band
    of the ground's own snow over the bottom of the rock, its top edge catching a little light.  Rocks are taken far
    to near and each nearer rock hides the banks behind it."""
    r = np.random.default_rng(seed)
    E = cam.eye
    up = np.array([0, 0, 1.])
    m = np.zeros((cam.h, cam.w), f32)
    hi = np.zeros((cam.h, cam.w), f32)
    for q in sorted(rocks, key=lambda q: -np.linalg.norm(q['c'][:2] - E[:2])):
        if cam.cam(q['c'])[2] < .5: continue
        hull = cv2.convexHull(cam.project(np.vstack(q['rings']))[0].astype(np.float32))[:, 0]
        hm = np.zeros_like(m)
        cv2.fillConvexPoly(hm, np.round(hull * 8).astype(np.int32), 1.0, cv2.LINE_AA, 3)
        m *= 1 - hm; hi *= 1 - hm
        if q['z0'] < -.1: continue
        b = q['rings'][0].copy(); b[:, 2] = 0
        n = len(b)
        hh = r.uniform(*hgt, n) * min(1., (q['z1'] - q['z0']) / .4 + .3)
        hh = .5 * hh + .25 * (np.roll(hh, 1) + np.roll(hh, -1))
        ctr = np.r_[q['c'][:2], 0]
        for i in range(n):
            j = (i + 1) % n
            mid = (b[i] + b[j]) / 2
            o = mid - ctr; o /= np.linalg.norm(o) + 1e-9
            if (E - mid)[:2] @ o[:2] <= 0: continue                    # only the foot that faces us
            w_ = np.linspace(-.05, 1.05, 9)
            lo = np.array([b[i] + (b[j] - b[i]) * x + o * .07 for x in w_])
            top = np.array([b[i] + (b[j] - b[i]) * x + up * ((hh[i] + (hh[j] - hh[i]) * x) * (1 + .35 * math.sin(9 * x + 3 * i))) for x in w_])
            Pl = cam.project(lo)[0]; Pt = spl(cam.project(top)[0], n=3)
            P = np.vstack([Pl, Pt[::-1]])
            cv2.fillPoly(m, [np.round(P * 8).astype(np.int32)], 1.0, cv2.LINE_AA, 3)
            cv2.polylines(hi, [np.round(Pt * 8).astype(np.int32)], False, 1.0, max(1, int(cam.scale(q['c']) * .006)), cv2.LINE_AA, 3)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    hi = cv2.GaussianBlur(hi * m, (0, 0), 1.2) * .18
    out = img + m[..., None] * (ground - img)
    return out + hi[..., None] * (rgb('#b4b4dc') - out)


# ================================================================= surf
class Surf:
    """the sea meeting the shore: a lace of foam washing up the strand and drawing back, and further out the waves
    turning white as they break.  Each stretch of each line has its own period and phase; every cycle the dabs are
    thrown again from (stretch, cycle), so no two washes are the same.  Moves on twos."""

    def __init__(self, cam, seed=13, x_range=(-14, 14), lines=((0.0, 'wash'), (2.2, 'break'), (5.5, 'break'), (11., 'break'))):
        r = np.random.default_rng(seed)
        self.cam = cam
        self.segs = []
        for (dy, kind) in lines:
            x = x_range[0] + r.uniform(0, 1.5)
            while x < x_range[1]:
                L = r.uniform(1.2, 3.2) * (1 + dy * .08)
                self.segs.append(dict(x=x, L=L, Y=SEA_Y + dy + r.normal(0, .25), kind=kind, per=r.uniform(5.0, 8.5), ph=r.uniform(0, 1), sd=int(r.integers(1 << 20))))
                x += L + r.uniform(-.3, .9)

    def draw(self, img, f, mask=None, col='#c8cce8', amt=1.0):
        d = (f // 2) * 2; t = d / FPS
        cam = self.cam
        P, Wd, Op, C = [], [], [], []
        for s in self.segs:
            u = (t / s['per'] + s['ph']) % 1.0
            cyc = int(math.floor(t / s['per'] + s['ph']))
            rr = np.random.default_rng(s['sd'] * 131 + cyc)
            if s['kind'] == 'wash':
                run = .55 * math.sin(math.pi * min(1., u / .55)) if u < .55 else .55 * (1 - (u - .55) / .45) ** 1.5 * 0
                Yf = s['Y'] - run - .1 * u
                k = (1 - u) ** .8
                m = 14
            else:
                if u > .6: continue
                Yf = s['Y'] - .9 * u
                k = math.sin(math.pi * min(1., u / .6)) ** .7
                m = 10
            xs = s['x'] + rr.uniform(0, s['L'], m)
            ys = Yf + rr.normal(0, .06, m) + (u * .25 * rr.random(m) if s['kind'] == 'wash' else 0)
            ln = rr.uniform(.15, .55, m) * (1 + .5 * (s['kind'] == 'break'))
            for x, y, l in zip(xs, ys, ln):
                Q = np.array([[x - l / 2, y, 0.], [x, y + rr.normal(0, .02), 0.], [x + l / 2, y + rr.normal(0, .03), 0.]])
                q, z = cam.project(Q)
                if (z < .5).any(): continue
                if not (-50 < q[1, 0] < cam.w + 50 and 0 < q[1, 1] < cam.h): continue
                P.append(np.stack([q[0], (q[0] + q[1]) / 2, q[1], (q[1] + q[2]) / 2, q[2]]))
                Wd.append(max(.6, float(cam.f / z[1]) * rr.uniform(.012, .03)))
                Op.append(k * rr.uniform(.4, .9) * amt)
        if not P: return img
        P = np.array(P, f32)
        x0, y0 = int(max(0, P[..., 0].min() - 20)), int(max(0, P[..., 1].min() - 20))
        x1, y1 = int(min(img.shape[1], P[..., 0].max() + 20)), int(min(img.shape[0], P[..., 1].max() + 20))
        if x1 <= x0 or y1 <= y0: return img
        cv = Canvas(y1 - y0, x1 - x0, layer=True, color=col)
        cv.strokes(P - np.array([x0, y0], f32), np.array(Wd), rgb(col), op=np.clip(Op, 0, 1), dry=.4, seed=d + 7, shape='round', bristle=.05)
        L = cv.layer()
        if mask is not None: L = L * mask[y0:y1, x0:x1, None]
        img[y0:y1, x0:x1] = comp.over(img[y0:y1, x0:x1], L)
        return img


# ================================================================= a shot on the shore (s2, s3, s4)
class ShoreShot:
    """A camera on the shore looking out to sea.  Subclasses set: key-dependent class attributes EYE (shore metres),
    FOCAL, CX, CY (screen centre / horizon), VER, SEED, CAST (back to front), M (marks), and may override
    `extra_plate(cam, img)` / `lantern(f)` / `draw_props(img, f)`.  The plate (sky, sea, beach, pebbles, rocks and their
    snow) is painted once and cached; a frame adds the surf, the lantern's light, the characters and the snow."""
    key = 's2'
    VER = 'v1'
    SEED = 1
    EYE = (0., 0., .55)
    FOCAL = 1800.
    CX, CY = 1150., 430.
    CAST = ('otter',)
    SLAB = 2.0
    CAP_SIZES = (6., 3.)
    ROCK_SIZES = (8, 4, 2)
    DRAPE = (.04, .14)
    SKIRT = 0.             # drifts banked at the rocks' feet (snow.caps skirt)
    SNOW_VMAX = .62        # the brightest lying snow (on PAL): the shore is in dusk shade, the lantern is the light
    SUN_X = -200.
    LAMP_R = 2.0           # the lantern's reach, in otter heights
    DABS = 0.
    TEX = .05              # the rocks' grain (island.paint_rocks tex)
    NEAR_OP = .8           # the out-of-focus flakes right by the lens
    THICK = 1.0            # the snow on the rocks, times world.SNOW_DEPTH (seen close it is what it is)
    SNOW_GAIN = .7         # how much of the dusk light the lying snow gets (the shore is in the island's shade)
    finish = dict(hal_amt=.14, vig=.12)
    M = {}

    def camera(self):
        from lp.cam import Camera3D
        E = np.array(self.EYE, float)
        return Camera3D(E, E + (0, 100, 0), focal=self.FOCAL, cx=self.CX, cy=self.CY)

    def rocks(self):
        return shore_rocks()

    def extra_plate(self, cam, img):
        return img

    def after_rocks(self, cam, R):
        return R

    def setup(self):
        cv2.setNumThreads(2)
        self.cam = cam = self.camera()
        k, V, sd_ = self.key, self.VER, self.SEED
        light = np.array([-.65, .25, .7])

        def plate():
            sky = sky_plate(H, W, self.CY, seed=sd_ + 20, sun_x=self.SUN_X) * np.array([.89, .955, 1.0], f32)
            sea, info = __import__('seascape').sea_plate(cam, SEA, sun_dir(k), seed=sd_ + 16, sky=sky, density=.8)
            g, gm, _ = beach(cam, k, seed=sd_ + 4, shade=light)
            img = sea * (1 - gm[..., None]) + g * gm[..., None]
            pb = pebbles(cam, seed=sd_ + 7, light=light)
            img = comp.over(img, pb)
            img = self.extra_plate(cam, img)
            R = paint_set(cam, self.rocks(), k, seed=sd_ + 3, light=light, slab=self.SLAB, sizes=self.ROCK_SIZES, tex=self.TEX, cap_sizes=self.CAP_SIZES, drape=self.DRAPE, gain=self.SNOW_GAIN, dabs=self.DABS, thick=self.THICK, skirt=self.SKIRT, vmax=self.SNOW_VMAX)
            R = self.after_rocks(cam, R)
            img = comp.over(img, R)
            img = bank(cam, self.rocks(), img, g, seed=sd_ + 5)
            seam = info['ok'].astype(f32) * (1 - gm) * (1 - R[..., 3])
            return np.dstack([img, R[..., 3], seam])
        P = cached(f'rs_{k}_plate_{V}.npy', plate)
        self.plate, self.rockA, self.seamask = P[..., :3].copy(), P[..., 3].copy(), P[..., 4].copy()
        del P
        self.surf = Surf(cam, seed=sd_ + 13)
        import seascape
        self.fx = seascape.SeaFX(cam, SEA, sun_dir(k), world.WIND[k], seed=sd_ + 11, caps=500, glints=0, dmax=600., cap_k=.6)
        self.fall = snow.Fall(k, seed=sd_ + 9, n=2000)
        self.prints = self.footfalls()

    def footfalls(self):
        return []

    # what lights the scene: the lantern's flame (screen px) and how strong
    def lantern(self, f, acts):
        for a in acts:
            if a.get('name') == '水獭' and 'lantern' in a.get('points', {}):
                return a['points']['lantern'], 1.0
        return None, 0.

    def draw_props(self, img, f):
        return img

    def actors_raw(self, f):
        import otteract, gullact
        out = []
        for who in self.CAST:
            out += (otteract if who == 'otter' else gullact).actors(self.key, f, self.M)
        return out

    def order(self, f):
        o = self.M.get('order', self.CAST)
        return o(f) if callable(o) else o

    def contact_shadows(self, img, acts):
        for a in acts:
            if a.get('prop') or a.get('air') or a.get('name') not in ('水獭', '海鸥'): continue
            s = float(a.get('s', 1.0)); x, y = float(a['x']), float(a['y'])
            hpx = s * (330. if a['name'] == '水獭' else 230.)
            rx, ry = hpx * .30, hpx * .045
            x0, x1, y0, y1 = int(max(0, x - rx * 2)), int(min(W, x + rx * 2)), int(max(0, y - ry * 4)), int(min(H, y + ry * 4))
            if x1 <= x0 or y1 <= y0: continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
            m = np.exp(-(((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2) ** 1.2) * .5
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m[..., None]) + m[..., None] * rgb('#2e2e60') * img[y0:y1, x0:x1] * 1.2
        return img

    def frame(self, f):
        import otteract, gullact
        img = self.plate.copy()
        img = self.fx.draw(img, f, glitter=0, mask=self.seamask)
        img = self.surf.draw(img, f, mask=self.seamask)
        img = snow.footprints(img, self.prints, f, float(self.M.get('scale', 300)))
        acts = self.actors_raw(f)
        pos, amt = self.lantern(f, acts)
        Lm = None
        if pos is not None and amt > 0:
            fx_, fy_ = pos
            R = self.LAMP_R * float(self.M.get('scale', 300))
            Lm = snow.lamp_light(H, W, fx_, fy_, R, f=f) * amt
            img = lamp_on_background(img, Lm, amt=.75)
        img = self.contact_shadows(img, acts)
        img = self.draw_props(img, f)
        for who in self.order(f):
            img = (otteract if who == 'otter' else gullact).draw(img, self.key, f, self.M)
        glow = None if Lm is None else (Lm * .7)[..., None] * rgb(WARM)[None, None]
        img = self.fall.draw(img, f, glow=glow, near_op=self.NEAR_OP)
        return np.clip(img, 0, 1.2).astype(f32)

    def actors(self, f):
        return self.actors_raw(f)


def crevice_dark(cam, R, at=None, w=.17, h=.34, seed=3):
    """the hole between the big rock's two slabs: a dark wedge narrowing upward, deepest inside, painted into the rock
    layer R (premult RGBA) so the gull can sit in its mouth"""
    at = CREVICE if at is None else np.asarray(at, float)
    r = np.random.default_rng(seed)
    c = Cel(cam.w, cam.h, 0, 0, ss=2)
    up = np.array([0, 0, 1.])
    def wedge(sc, back):
        pts = [at + (-w / 2 * sc, back, 0), at + (-w * .32 * sc, back, h * .45 * sc), at + (-w * .08, back, h * sc),
               at + (w * .1, back, h * .9 * sc), at + (w * .3 * sc, back, h * .4 * sc), at + (w / 2 * sc, back, 0)]
        return spl(cam.project(np.array(pts))[0], closed=True, corners=(0, 5), n=4)
    c.fill(wedge(1.15, .02), '#2a2848', .9)
    c.fill(wedge(.95, .06), '#1a1834', 1.)
    c.fill(wedge(.6, .12), '#100f26', 1.)
    L = c.rgba()
    return L + R * (1 - L[..., 3:4])
