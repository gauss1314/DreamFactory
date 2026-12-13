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
CREVICE = np.array([-1.32, 4.55, 0.0])        # the gull's hole: the mouth of the gap at the foot of the big rock


def shore_rocks():
    """the shore's rocks: the big rock (two leaning slabs with the crevice between them), lesser rocks along the beach,
    and the reef running out into the water"""
    r = np.random.default_rng(41)
    P = island.prism
    R = []
    # the big rock: a tall slab to the left of the crevice, a lower one to its right, leaning together
    R.append(dict(P(-2.25, 5.0, .95, .80, -.05, 1.45, r, k=10, tilt=(.10, .02), rough=.18, flare=.22), name='big_l'))
    R.append(dict(P(-.55, 5.25, .70, .65, -.05, 1.05, r, k=9, tilt=(-.12, .03), rough=.2, flare=.25), name='big_r'))
    R.append(dict(P(-1.45, 6.1, .70, .45, -.05, 1.25, r, k=8, tilt=(0, .05)), name='big_b'))      # behind: closes the gap
    # lesser rocks
    for (cx, cy, rx, ry, z1, nm) in ((-4.4, 6.6, .7, .5, .55, 'l1'), (-3.6, 3.4, .35, .28, .22, 'l2'), (1.4, 6.4, .55, .42, .45, 'r1'),
                                     (2.6, 4.2, .42, .30, .30, 'r2'), (3.9, 7.3, .8, .55, .7, 'r3'), (.6, 3.3, .22, .18, .12, 'p1'),
                                     (-5.6, 4.6, .55, .4, .4, 'l3'), (5.4, 5.2, .5, .36, .36, 'r4')):
        R.append(dict(P(cx, cy, rx, ry, -.05, z1, r, k=8, tilt=(r.normal(0, .05), r.normal(0, .04))), name=nm))
    # the reef: low wet rocks running out past the waterline
    for (cx, cy, rx, ry, z1) in ((-3.0, 9.6, 1.1, .5, .35), (-1.2, 10.8, .8, .4, .25), (2.2, 10.2, 1.0, .45, .3), (4.6, 11.8, 1.3, .5, .4),
                                 (-5.8, 11.0, 1.2, .5, .3), (6.8, 9.8, .9, .4, .3)):
        R.append(dict(P(cx, cy, rx, ry, -.3, z1, r, k=8, tilt=(r.normal(0, .04), r.normal(0, .03))), name='reef'))
    return R


def paint_set(cam, rocks, key, seed=3, light=None, slab=0., sizes=(7, 3.5, 1.8), tex=.05, cap_sizes=(5., 2.5), keep=.2, snowy=True, rim=.6, drape=(.10, .34)):
    """rocks under snow through cam: island.paint_rocks (+ island.slabs when slab > 0), then snow.caps over them.
    -> premult RGBA"""
    L, info = island.paint_rocks(cam, rocks, ROCK, light=light, seed=seed, sizes=sizes, tex=tex, wet=-.4, rim=rim)
    if slab > 0:
        L = island.slabs(L, ROCK, seed=seed + 9, size=slab, side=-1, dens=.8, chips=.7, keep=keep, upper=.45, rim=.6)
    if snowy:
        C = snow.caps(cam, rocks, light if light is not None else (-.5, .3, .8), key=key, seed=seed + 2, sizes=cap_sizes, drape=drape)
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
    v = .30 + .45 * lam ** .9 + .06 * fbm(h, w, (90, 30), (1, .5), seed + 1)
    # farther snow takes more of the sky (rose), nearer is bluer; thinning toward the strand
    far = smooth(2.0, SEA_Y, Ys)
    col = np.empty((h, w, 3), f32)
    pal = [rgb(c) for c in snow.PAL]
    vv = np.clip(v, 0, 1)
    idx = vv * (len(pal) - 1)
    i0 = np.clip(idx.astype(int), 0, len(pal) - 2); fr = (idx - i0)[..., None]
    P = np.stack(pal)
    col = P[i0] * (1 - fr) + P[i0 + 1] * fr
    col = col + (far * .18)[..., None] * (rgb('#c4a2b6') - col)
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
            c.fill(spl(cap, closed=True, n=3), snow.pick(.72 + .2 * (1 - wet[i]), r), .95)
        elif r.random() < .5:                       # wet: a glint of the sky
            c.line(np.array([[p[0] - s * .5, p[1] - s * sq * .6], [p[0] + s * .2, p[1] - s * sq * .75]]), max(.5, s * .14), '#a898b8', (.3, .3), .2, seed=i, alpha=.6)
    return c.rgba()


def lamp_on_background(img, Lm, amt=1.0, col=WARM, air=.10):
    """a lamp's warm light on what is already painted (its albedo): the lit side warms, the air glows a little"""
    c = rgb(col)
    return img + (Lm * amt)[..., None] * (img * (c * 1.6 - img * .4) * .9 + air * Lm[..., None] * c)
