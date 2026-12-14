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
def sky_plate(h, w, hz, seed=1, sun_x=None, banks=True, oy=0, glow=1.0, night=0.):
    """the winter dusk: blue-violet overhead to rose, an apricot line on the horizon, the afterglow brighter where the
    sun went down; soft snow-cloud banks lit rose underneath; painted in broad horizontal strokes.
    night (0..1): later in the same dusk -- the deep blue comes further down the sky, the rose and the apricot line
    thin out (0 = s1's sky)"""
    x, y = grid(h, w)
    yy = y + oy
    t = np.clip(yy / max(hz, 1), 0, 1)
    base = ramp(t ** (1.05 + 1.6 * night), SKY)
    if sun_x is not None:
        d = np.sqrt(((x - sun_x) / 900.) ** 2 + ((yy - hz) / 260.) ** 2)
        base = base + (np.exp(-d ** 1.5) * .14 * glow * (1 - .5 * night))[..., None] * (rgb('#f2c4a2') - base)
    base = base + (np.exp(-np.maximum(0, hz - yy) / 16.) * .35 * (1 - .4 * night))[..., None] * (rgb('#f4cfae') - base) * (yy <= hz + 2)[..., None]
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
CREVICE_W, CREVICE_H = .30, .40               # its mouth: wide and tall enough for a huddled young gull (0.28 m)
LAMP_ROCK = (-.54, 3.83, .06)                 # a flat stone right of the crevice: centre x, y, top z
# The tower in shore metres.  The shore faces south, so shore axes are the island's turned half a turn (shore +X is
# west, +Y south); the tower foot is ~24 m west and 6 m inland, on the plateau 5 m above the beach.  The two beams
# are opposite each other, so the half turn leaves world.beam_az as it is.
TOWER_AT = (24.0, -6.0, 5.0)


def shore_rocks():
    """the shore's rocks: the big rock (two leaning slabs with the crevice between them), lesser rocks along the beach,
    and the reef running out into the water"""
    r = np.random.default_rng(41)
    P = island.prism
    R = []
    # the big rock: a taller slab left of the crevice, a lower one right of it, a third behind closing the gap
    R.append(dict(P(-1.82, 4.78, .42, .32, -.03, .62, r, k=10, tilt=(.12, .02), rough=.1, flare=.12, inset=.38, dome=.6), name='big_l'))
    R.append(dict(P(-.72, 4.86, .34, .30, -.03, .44, r, k=9, tilt=(-.16, .03), rough=.1, flare=.12, inset=.40, dome=.6), name='big_r'))
    R.append(dict(P(-1.27, 5.30, .36, .25, -.03, .52, r, k=8, tilt=(0, .05), inset=.40, dome=.6), name='big_b'))
    R.append(dict(P(*LAMP_ROCK[:2], .16, .11, -.03, LAMP_ROCK[2], r, k=8, dome=.9, inset=.45, rough=.12, flare=.12), name='lamp'))   # s4: the lantern is set on it
    # lesser rocks along the beach
    for (cx, cy, rx, ry, z1, nm) in ((-3.4, 6.2, .5, .35, .40, 'l1'), (-2.9, 4.9, .22, .16, .14, 'l2'), (1.2, 6.4, .45, .35, .35, 'r1'),
                                     (2.6, 7.0, .6, .4, .45, 'r2'), (.45, 5.6, .18, .14, .10, 'p1'), (-4.8, 7.4, .5, .35, .35, 'l3'),
                                     (4.4, 6.0, .4, .3, .30, 'r3'), (3.5, 4.6, .25, .18, .15, 'r4'), (-5.5, 5.2, .35, .25, .25, 'l4')):
        R.append(dict(P(cx, cy, rx, ry, -.03, z1, r, k=8, tilt=(r.normal(0, .05), r.normal(0, .04)), inset=.46, dome=.7), name=nm))   # worn round
    # the reef: low wet rocks running out past the waterline
    for (cx, cy, rx, ry, z1) in ((-3.0, 9.6, 1.1, .5, .35), (-1.2, 10.8, .8, .4, .25), (2.2, 10.2, 1.0, .45, .3), (4.6, 11.8, 1.3, .5, .4),
                                 (-5.8, 11.0, 1.2, .5, .3), (6.8, 9.8, .9, .4, .3)):
        R.append(dict(P(cx, cy, rx, ry, -.3, z1, r, k=8, tilt=(r.normal(0, .04), r.normal(0, .03)), inset=.42, dome=.6), name='reef'))
    return R


def jagged(poly, seed, amp=.10, levels=4, closed=True, cap=300.):
    """a hand-cut outline: every edge of poly split again and again, each new point pushed off the line by a share of
    the edge's length (big notches first, then small ones) -- a rock's silhouette, never a ruler line"""
    r = np.random.default_rng(seed)
    P = np.asarray(poly, float)
    for lv in range(levels):
        Q = np.roll(P, -1, 0) if closed else P[1:]
        A = P if closed else P[:-1]
        d = Q - A
        L = np.hypot(d[:, 0], d[:, 1])[:, None]
        nrm = np.c_[-d[:, 1], d[:, 0]] / (L + 1e-9)
        mid = (A + Q) / 2 + nrm * np.minimum(L, cap) * r.normal(0, amp, (len(A), 1)) + d * r.uniform(-.12, .12, (len(A), 1))
        out = np.empty((len(A) * 2 + (0 if closed else 1), 2))
        out[0:len(A) * 2:2] = A; out[1:len(A) * 2:2] = mid
        if not closed: out[-1] = P[-1]
        P = out
        amp *= .62
    return P


def crag(h, w, poly, seed, light=(1., -.35), cells=24, tone=0., ledges=1.0, sizes=(16, 8, 3.5), stretch=1.9):
    """a near rock face painted in screen space, for a close shot: a jagged silhouette, broken into facets (each one
    stroke-painted in its own tone from ROCK, lit by its tilt toward `light`, a screen direction), dark cracks along
    some facet joins, a lit lip where the silhouette faces the light, and snow lodged on the ledges that face up.
    -> premult RGBA (h, w, 4)"""
    r = np.random.default_rng(seed)
    P = jagged(poly, seed + 1)
    m8 = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m8, [np.round(P * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    a = m8.astype(f32) / 255
    ys, xs = np.nonzero(a > .5)
    if xs.size == 0:
        return np.zeros((h, w, 4), f32)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    hh, ww = y1 - y0, x1 - x0
    # facets: nearest of `cells` seeds, the distance stretched up and down (the stone splits along its bedding)
    sx = r.uniform(x0, x1, cells); sy = r.uniform(y0, y1, cells)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
    xx = xx + 5 * fbm(hh, ww, (60, 20), (1, .5), seed + 2); yy = yy + 5 * fbm(hh, ww, (60, 20), (1, .5), seed + 3)   # planes, not blobs
    best = np.full((hh, ww), 1e12, f32); lab = np.zeros((hh, ww), np.int32)
    for i in range(cells):
        d = (xx - sx[i]) ** 2 + ((yy - sy[i]) / stretch) ** 2
        k = d < best; best[k] = d[k]; lab[k] = i
    ang = r.uniform(0, 2 * math.pi, cells); tilt = r.uniform(.2, .9, cells)
    nx, ny = np.cos(ang) * tilt, np.sin(ang) * tilt
    lx, ly = np.asarray(light, float) / np.hypot(*light)
    sh = nx * lx + ny * ly                                         # -1..1 per facet
    pal = np.stack([rgb(c) for c in ROCK['rock']])
    v = np.clip(2.6 + tone + 2.4 * sh + r.normal(0, .35, cells), 0, len(pal) - 1.01)
    i0 = v.astype(int); fr = (v - i0)[:, None]
    fcol = pal[i0] * (1 - fr) + pal[i0 + 1] * fr
    G = fcol[lab]
    # inside a facet the tone drifts a little, darker toward the foot (the snow's cool bounce lifts the very bottom)
    yn = (yy - y0) / max(hh, 1)
    G = G * (1 + .06 * fbm(hh, ww, (140, 50), (1, .5), seed + 4))[..., None] * (1.05 - .18 * yn)[..., None]
    G = G + (smooth(.80, 1.0, yn) * .25)[..., None] * (rgb('#55588e') - G)
    st = (np.arctan2(ny, nx) + math.pi / 2)[lab] + .15 * fbm(hh, ww, (120, 40), (1, .5), seed + 5)    # strokes across the tilt
    g = repaint(G.astype(f32), sizes, seed=seed + 6, angle=st.astype(f32), lab=lab, thr=(0, .006, .010), aspect=3.2,
                jit=(.010, .025, .03), op=.9, dry=.3, curve=.3)
    # cracks: some of the facet joins, a dark broken line
    jl = np.zeros((hh, ww), bool)
    jl[:, 1:] |= lab[:, 1:] != lab[:, :-1]; jl[1:] |= lab[1:] != lab[:-1]
    keep = np.isin(lab, np.nonzero(r.random(cells) < .55)[0])
    jl &= keep & (fbm(hh, ww, (40, 14), (1, .5), seed + 7) > -.15)
    jl = cv2.dilate(jl.astype(np.uint8), np.ones((2, 2), np.uint8)).astype(f32)
    jl = cv2.GaussianBlur(jl, (0, 0), .7)
    g = g + (jl * .75)[..., None] * (rgb('#14132e') - g)
    full = np.zeros((h, w, 3), f32); full[y0:y1, x0:x1] = g
    # the lit lip: the silhouette's edge where it faces the light
    ab = cv2.GaussianBlur(a, (0, 0), 3)
    gx_ = cv2.Sobel(ab, cv2.CV_32F, 1, 0, ksize=3); gy_ = cv2.Sobel(ab, cv2.CV_32F, 0, 1, ksize=3)
    face = np.clip(-(gx_ * lx + gy_ * ly) / (np.hypot(gx_, gy_) + 1e-4), 0, 1)
    lip = face * smooth(.0, .25, np.hypot(gx_, gy_)) * (fbm(h, w, (60, 20), (1, .5), seed + 8) > -.3)
    full = full + (lip * .55)[..., None] * (rgb('#7a7298') - full)
    # snow lodged on the ledges: along the top of each facet that faces up, a soft lumpy cushion
    if ledges > 0:
        cv = Canvas(img=full, h=h, w=w)
        snowpal = [rgb(c) for c in snow.PAL]
        for i in range(cells):
            if ny[i] > -.3 or r.random() > .3 * ledges: continue
            m = lab == i
            top = m & ~np.vstack([np.zeros((6, ww), bool), m[:-6]])
            ty, tx = np.nonzero(top)
            if tx.size < 20: continue
            o = np.argsort(tx); tx, ty = tx[o], ty[o]
            run = int(min(tx.size, r.uniform(50, 150)))                # one short ledge, not the whole join
            a0 = int(r.integers(0, tx.size - run + 1)); tx, ty = tx[a0:a0 + run], ty[a0:a0 + run]
            nn = max(2, run // 22)
            k = np.sort(r.choice(tx.size, nn, replace=False))
            X = tx[k] + x0; Y = ty[k] + y0 + 3
            wd = r.uniform(6, 15, nn) * (.6 + .4 * -ny[i])
            col = snowpal[3] * (1 - (sh[i] > 0)) + snowpal[4] * (sh[i] > 0)
            cv.strokes(arcs(X, Y - wd * .3, r.normal(0, .15, nn), wd * r.uniform(1.4, 2.6, nn), r.normal(0, .4, nn)), wd,
                       jit_color(np.tile(col, (nn, 1)), r, val=.05), op=r.uniform(.8, 1., nn), seed=seed + 40 + i, shape='round')
            cv.strokes(arcs(X, Y + wd * .25, r.normal(0, .15, nn), wd * r.uniform(1.2, 2.0, nn), 0), wd * .35,
                       rgb(snow.PAL[1]), op=.5, seed=seed + 80 + i, shape='round')
        full = cv.img
    return np.dstack([full * a[..., None], a]).astype(f32)


def paint_set(cam, rocks, key, seed=3, light=None, rock_light=None, slab=0., sizes=(7, 3.5, 1.8), tex=.05, cap_sizes=(5., 2.5), keep=.2, snowy=True, rim=.6, drape=(.10, .34), gain=1.0, dabs=0., thick=2.6, skirt=0., vmax=1.0):
    """rocks under snow through cam: island.paint_rocks (+ island.slabs when slab > 0), then snow.caps over them.
    -> premult RGBA"""
    L, info = island.paint_rocks(cam, rocks, ROCK, light=light if rock_light is None else rock_light, seed=seed, sizes=sizes, tex=tex, wet=-.4, rim=rim, dabs=dabs)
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


def drifts(seed=5, x_range=(-12, 12), y_range=(-1, SEA_Y), dens=.28, scale=1.0):
    """the snow's relief on the beach: wind-cut drifts, each a ridge with a sharp crest -- a long gentle back toward
    the wind and a short steep lee -- on a few broad soft swells.  -> H_(X, Y) -> (h, dh/dx, dh/dy), and the crest
    lines [(N, 3) world polylines] for their lit lips"""
    r = np.random.default_rng(seed)
    n = int((x_range[1] - x_range[0]) * (y_range[1] - y_range[0]) * dens / scale ** 2) + 4
    cx = r.uniform(x_range[0], x_range[1], n); cy = r.uniform(y_range[0] + .5, y_range[1] - 1.2, n)
    th = r.normal(.35, .7, n)                               # ridge direction (radians from +X): no two parallel
    L = r.uniform(.6, 2.4, n) * scale; a = r.uniform(.03, .08, n) * (L / 2 / scale) ** .4 * scale
    sl, sw = r.uniform(.06, .14, n) * scale, r.uniform(.35, .8, n) * scale  # lee and windward lengths
    bend = r.normal(0, .55, n)                              # wind-cut drifts curve like dunes, never ruler-straight
    m = n // 2
    mx = r.uniform(x_range[0], x_range[1], m); my = r.uniform(*y_range, m); mr = r.uniform(1.2, 3.5, m) * scale; mh = r.uniform(.02, .06, m) * scale

    def h_(X, Y):
        h = np.zeros_like(X)
        for i in range(n):
            c, s_ = math.cos(th[i]), math.sin(th[i])
            dx, dy = X - cx[i], Y - cy[i]
            u = (c * dx + s_ * dy) / L[i]
            sel = np.abs(u) < 1.2
            if not sel.any(): continue
            v = -s_ * dx + c * dy - bend[i] * L[i] * u * u
            env = np.clip(1 - u * u, 0, 1) ** 1.5
            prof = np.where(v > 0, np.exp(-v / sl[i]), np.exp(v / sw[i]))
            h += np.where(sel, a[i] * env * prof, 0)
        for i in range(m):
            q = ((X - mx[i]) ** 2 + (Y - my[i]) ** 2) / mr[i] ** 2
            h += mh[i] * np.exp(-q)
        return h

    def H_(X, Y):
        e = .012
        h = h_(X, Y)
        return h, (h_(X + e, Y) - h_(X - e, Y)) / (2 * e), (h_(X, Y + e) - h_(X, Y - e)) / (2 * e)
    crests = []
    for i in range(n):
        u = np.linspace(-.85, .85, 12)
        c, s_ = math.cos(th[i]), math.sin(th[i])
        v = bend[i] * L[i] * u * u
        X = cx[i] + c * u * L[i] - s_ * v; Y = cy[i] + s_ * u * L[i] + c * v
        Z = a[i] * np.clip(1 - u * u, 0, 1) ** 1.5 + .005
        crests.append(np.c_[X, Y, Z])
    H_.crests = crests
    return H_


def beach(cam, key, seed=5, x_range=(-12, 12), shade=None, drift=1.0, tone=(.30, .16, .10), rose=(.22, '#c8a8c4'), haze=(.12, '#9a86aa'), lip='#c8bedc'):
    """the pebble beach under snow, from the camera out to the waterline: drifts (a world height field of soft mounds)
    lit from the dusk sky in three soft tones -- rose on the sides toward the afterglow, lavender on top, blue-violet in
    the lee -- grains of light on the lit snow, the wet dark strand at the edge.
    tone = (lee value, + the tops, + the sides facing the light) on snow.PAL; rose / haze = (amount, colour) of the
    afterglow on the lit sides and of the air over the far beach; lip = the drifts' lit crest line.
    -> straight rgb, mask (H, W) where the beach is (in front of SEA_Y), Ys"""
    h, w = cam.h, cam.w
    X, Y, t = cam.uv((0, 0, 0), (1, 0, 0), (0, 1, 0))
    ok = (t > 0) & (Y > -1.5) & (Y < SEA_Y + .6)
    Xs = np.where(ok, X, 0).astype(f32); Ys = np.where(ok, Y, 0).astype(f32)
    r = np.random.default_rng(seed)
    xv, yv = Xs[ok & (Ys < SEA_Y)], Ys[ok & (Ys < SEA_Y)]
    xr = (float(np.percentile(xv, 1)) - 2, float(np.percentile(xv, 99)) + 2) if xv.size else x_range
    xr = (max(xr[0], -40.), min(xr[1], 40.))
    yr = (float(yv.min()) - 1 if yv.size else -1, SEA_Y)
    DR = drifts(seed, xr, yr, scale=drift)
    # evaluated at half size (the drifts are smooth), the crests' edges sharpened again by the tone thresholds
    h2, w2 = h // 2, w // 2
    sm = lambda a: cv2.resize(a, (w2, h2), interpolation=cv2.INTER_AREA)
    hf, hx, hy = [cv2.resize(a.astype(f32), (w, h), interpolation=cv2.INTER_LINEAR) for a in DR(sm(Xs), sm(Ys))]
    n = np.stack([-hx, -hy, np.ones_like(hx)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    Ld = np.array([-.55, .35, .75]) if shade is None else np.asarray(shade, float)
    Ld = Ld / np.linalg.norm(Ld)
    lam = np.clip(n @ Ld.astype(f32), 0, 1)
    lam0 = float(np.array([0, 0, 1.]) @ Ld)
    # three soft tones (a painter's simplification of the light, not a gradient)
    d = lam - lam0
    v = tone[0] + tone[1] * smooth(-.04, -.025, d) + tone[2] * smooth(.008, .02, d) + .015 * fbm(h, w, (300, 90), (1, .5), seed + 1)
    far = smooth(1.5, SEA_Y, Ys)
    v = v * (1 - .10 * far)
    pal = [rgb(c) for c in snow.PAL]
    vv = np.clip(v, 0, 1)
    idx = vv * (len(pal) - 1)
    i0 = np.clip(idx.astype(int), 0, len(pal) - 2); fr = (idx - i0)[..., None]
    P = np.stack(pal)
    col = P[i0] * (1 - fr) + P[i0 + 1] * fr
    # the sides toward the afterglow take its rose; the lee goes blue
    col = col + (smooth(.008, .025, d) * rose[0])[..., None] * (rgb(rose[1]) - col)
    col = col + (smooth(-.03, -.05, d) * .25)[..., None] * (rgb('#4a4c86') - col)
    col = col + (far * haze[0])[..., None] * (rgb(haze[1]) - col)
    # the strand: the snow gives out to wet dark shingle a metre before the water
    strand = smooth(SEA_Y - 1.1, SEA_Y - .3, Ys)
    col = col + strand[..., None] * (rgb('#2a2a4a') - col)
    col = col + (smooth(SEA_Y - .35, SEA_Y + .2, Ys) * .5)[..., None] * (rgb('#4a4a72') - col)    # wet sheen at the edge
    col = np.where(ok[..., None], col, 0).astype(f32)
    # paint it: strokes lying along the drifts' contours (horizontal in the distance)
    Lv = cv2.GaussianBlur(hf.astype(f32), (0, 0), 3)
    gx = cv2.Sobel(Lv, cv2.CV_32F, 1, 0); gy = cv2.Sobel(Lv, cv2.CV_32F, 0, 1)
    ang = np.arctan2(gy, gx) + np.pi / 2
    flat = smooth(0, 1e-4, gx * gx + gy * gy)
    ang = (ang * flat + fbm(h, w, (120, 40), (1, .5), seed + 3) * .12).astype(f32)
    ang = ang * (1 - far) + far * fbm(h, w, (120, 40), (1, .5), seed + 3) * .05
    g = repaint(col, (12, 6, 2.5), seed=seed + 4, angle=ang.astype(f32), mask=ok.astype(f32), thr=(0, .008, .012), density=1.0, aspect=3.5,
                jit=(.003, .010, .012), op=.6, dry=.25, curve=.4, bristle=.04)
    g = mottle(g, .010, seed + 6, .003, scales=(60, 20, 7))
    # grains of light on the lit snow, fewer and finer with distance
    # the drifts' crests: a lit lip drawn along each, broken where a pencil would lift
    cv = Canvas(img=g, h=h, w=w)
    for k_, C in enumerate(DR.crests):
        q, z = cam.project(C)
        if (z < .4).any() or z.mean() > 7. or C[:, 1].max() > SEA_Y - 1.0: continue
        wd = np.clip(cam.f / z * .006, .5, 3.0)
        for j0 in range(2, len(q) - 4, 4):
            seg = q[j0:j0 + 5]
            cv.strokes(seg[None].astype(f32), np.array([float(wd[j0])]), rgb(lip), op=np.array([r.uniform(.15, .4)]), dry=.4, seed=seed + k_ * 7 + j0, shape='round', bristle=.05)
    g = cv.img
    lit = ((d > .008) & ok & (Ys < SEA_Y - 1.2)).astype(f32) * (1 - .7 * far)
    nn = int(lit.sum() / 900)
    if nn > 4:
        gx_, gy_ = scatter_mask(lit, nn, r)
        sz = np.interp(gy_, [cam.cy, h], [.35, 1.3]).astype(f32)
        cv = Canvas(img=g, h=h, w=w)
        cv.strokes(arcs(gx_, gy_, r.uniform(0, 3, nn), sz * r.uniform(.8, 2.2, nn)), sz * r.uniform(.5, .9, nn), rgb('#eeeaf8'), op=r.uniform(.25, .7, nn), seed=seed + 9, shape='round')
        g = cv.img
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


def lamp_on_background(img, Lm, amt=1.0, col=WARM, air=.10, albedo=1.0, warm=1.0):
    """a lamp's warm light on what is already painted (its albedo): what it reaches turns toward albedo x warm light
    (lavender snow goes cream-amber, dark rock goes umber, never blown out), and the air glows a little.
    albedo: how much brighter the surface really is than it was painted in the dusk shade (snow in deep shade is
    still white snow under the flame); warm: > 1 deepens the flame's colour (c ** warm)"""
    c = rgb(col) ** warm
    k = np.clip(Lm * amt, 0, 1)[..., None]
    lit = 1 - np.exp(-img * albedo * c * 2.8)
    lit = np.maximum(lit, img * .9)
    return img + k * (lit - img) + k * Lm[..., None] * air * c


def _noise1(n, L, r, lo=0.0, hi=1.0):
    """a smooth 1-D noise of n samples, features about L samples long"""
    k = int(n / max(L, 1)) + 3
    v = r.uniform(lo, hi, k)
    x = np.arange(n) / max(L, 1)
    i = np.clip(x.astype(int), 0, k - 2); t = x - i
    t = t * t * (3 - 2 * t)
    return v[i] * (1 - t) + v[i + 1] * t


def bank(cam, rocks, img, ground, rock_a=None, seed=5, hgt=(.03, .10), bounce='#56589a'):
    """the snow banked up against the foot of each rock, so the rocks stand in the snow and not on it: along the
    rock's bottom edge (as seen) the ground's own snow climbs the stone to an uneven line, a crease of shadow on the
    stone just above it, its lip catching a little light.  The stone just above the snow takes the snow's blue bounce
    light.  Rocks are taken far to near and each nearer rock hides the banks behind it."""
    r = np.random.default_rng(seed)
    E = cam.eye
    h, w = cam.h, cam.w
    m = np.zeros((h, w), f32); crease = np.zeros((h, w), f32); hi = np.zeros((h, w), f32); bo = np.zeros((h, w), f32)
    yy = np.arange(h, dtype=f32)[:, None]
    for q in sorted(rocks, key=lambda q: -np.linalg.norm(q['c'][:2] - E[:2])):
        if cam.cam(q['c'])[2] < .5: continue
        hull = cv2.convexHull(cam.project(np.vstack(q['rings']))[0].astype(np.float32))[:, 0]
        hm = np.zeros_like(m)
        cv2.fillConvexPoly(hm, np.round(hull * 8).astype(np.int32), 1.0, cv2.LINE_AA, 3)
        for a_ in (m, crease, hi, bo): a_ *= 1 - hm
        if q['z0'] < -.1: continue
        cols = np.nonzero(hm.max(0) > .5)[0]
        if len(cols) < 3: continue
        xa, xb = int(cols[0]), int(cols[-1])
        sub = hm[:, xa:xb + 1] > .5
        ybot = (h - 1 - np.argmax(sub[::-1], 0)).astype(f32)
        ytop = np.argmax(sub, 0).astype(f32)
        px = float(cam.scale(np.r_[q['c'][:2], 0.]))
        nw = xb - xa + 1
        n1 = _noise1(nw, max(8., px * .30), r); n2 = _noise1(nw, max(4., px * .09), r); n3 = _noise1(nw, max(2., px * .025), r)
        hm_ = hgt[0] + (hgt[1] - hgt[0]) * np.clip(.15 + .75 * n1 + .30 * (n2 - .5) + .10 * (n3 - .5), 0, 1.2)
        tt = np.linspace(0, 1, nw)
        taper = np.clip(np.sin(np.pi * tt) * 2.2, .35, 1.0)
        zh = q['z1'] - q['z0']
        if zh < .16:       # a low stone: buried to its cap, only the snow on it shows above the drift
            hpx = (ybot - ytop) * (.86 + .1 * hm_ / hgt[1])
        else:
            hpx = np.minimum(hm_ * px * taper * min(1., zh / .3 + .35), (ybot - ytop) * .55)
        top = ybot - hpx
        x = np.arange(xa, xb + 1, dtype=f32)
        P = np.vstack([np.c_[x, top], np.c_[x[::-1], ybot[::-1] + 3]])
        cv2.fillPoly(m, [np.round(P * 8).astype(np.int32)], 1.0, cv2.LINE_AA, 3)
        lw = max(1, int(px * .006))
        cv2.polylines(hi, [np.round(np.c_[x, top + lw * .5] * 8).astype(np.int32)], False, 1.0, lw, cv2.LINE_AA, 3)
        ck = np.clip(_noise1(nw, max(6., px * .12), r) * 1.6 - .3, 0, 1)
        for j0 in range(0, nw - 1, 3):
            j1 = min(nw - 1, j0 + 3)
            cv2.line(crease, (int(round(x[j0] * 8)), int(round((top[j0] - lw) * 8))), (int(round(x[j1] * 8)), int(round((top[j1] - lw) * 8))), float(ck[j0]), lw * 2 + 1, cv2.LINE_AA, 3)
        # bounce: strongest on the stone right above the snow, fading up the face
        band = np.exp(-np.maximum(0, top[None] - yy) / float(np.clip(px * .16, 4., 45.))) * (yy < top[None])
        bo[:, xa:xb + 1] = np.maximum(bo[:, xa:xb + 1], band * hm[:, xa:xb + 1])
    m = cv2.GaussianBlur(m, (0, 0), 1.0)
    crease = cv2.GaussianBlur(crease, (0, 0), 1.5) * (1 - m)
    hi = cv2.GaussianBlur(hi * m, (0, 0), .8) * .22
    ra = np.ones((h, w), f32) if rock_a is None else rock_a
    out = img + (bo * ra * .24)[..., None] * (rgb(bounce) - img)
    out = out * (1 - (crease * ra * .25)[..., None])
    out = out + m[..., None] * (ground - out)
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
            if s['kind'] == 'break':
                # a breaking crest is not a bar: clusters of short dabs strung along a wavering line, the biggest
                # where the lip curls over, thinning out toward the ends
                m = 26
                xs = s['x'] + s['L'] * rr.beta(1.6, 1.6, m)
                wav = .10 * np.sin((xs - s['x']) / s['L'] * math.pi * rr.uniform(1.5, 3.0) + rr.uniform(0, 6))
                ys = Yf + wav + rr.normal(0, .07, m) - .12 * rr.random(m) ** 2
                ln = rr.uniform(.04, .22, m) * (1.2 - .8 * np.abs((xs - s['x']) / s['L'] - .5) * 2)
            else:
                xs = s['x'] + rr.uniform(0, s['L'], m)
                ys = Yf + rr.normal(0, .06, m) + u * .25 * rr.random(m)
                ln = rr.uniform(.15, .55, m)
            for x, y, l in zip(xs, ys, ln):
                bow = rr.uniform(.005, .03) if s['kind'] == 'break' else rr.normal(0, .02)
                Q = np.array([[x - l / 2, y + rr.normal(0, .015), 0.], [x, y - bow, 0.], [x + l / 2, y + rr.normal(0, .03), 0.]])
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
    SNOW_VMAX = .56        # the brightest lying snow (on PAL): the shore is in dusk shade, the lantern is the light
    SUN_X = -200.
    LAMP_R = 2.0           # the lantern's reach, in otter heights
    LAMP_POW = 2.0         # its fall-off: a pool on the snow with a soft edge, the dusk shade beyond it
    LAMP_BELOW = 1.15      # the pool on the ground below the flame is flatter (lamp_light below)
    LAMP_ABOVE = 1.15
    LAMP_ALBEDO = 1.5      # the shaded snow is still white under the flame
    LAMP_WARM = 1.6
    LAMP_EDGE = (.05, .60)  # the pool's edge: Lm remapped through smooth(a, b) so the warm and the blue meet over a
                            # short soft edge, not a long grey mix of the two
    DABS = 0.
    TEX = .05              # the rocks' grain (island.paint_rocks tex)
    NEAR_OP = .8           # the out-of-focus flakes right by the lens
    THICK = 1.0            # the snow on the rocks, times world.SNOW_DEPTH (seen close it is what it is)
    SNOW_GAIN = .7         # how much of the dusk light the lying snow gets (the shore is in the island's shade)
    DRIFT = 1.0            # the size of the drifts (1 = metres-long wind-cut ridges)
    PEBBLES_NEAR = None    # (y0, y1, n, x0, x1): stones poking through the snow near the lens
    LAMP_AIR = .06         # the lantern's glow in the snowy air
    LAMP_AMT = .9          # how strongly the lantern warms what it reaches
    ROCK_LIGHT = (-.6, -.5, .6)   # the rocks' facets are modelled by the sky over the island behind us, to the west
    BEAMS = True           # the lamp is lit (world.lamp_on): its beams sweep over the sea
    # later in the dusk than s1: the shore lies in the island's shade, the lying snow takes the shade tones of the
    # colour script (#55588e, #7c7eb4), only the tops facing the sky reach toward #b4b4dc; the lantern is the light
    NIGHT = .45            # sky_plate night (s2 .45, s4 .55, s5 .65: the sky goes on toward night shot by shot)
    BEACH_TONE = (.10, .14, .10)
    BEACH_ROSE = (.08, '#b08aa8')
    BEACH_HAZE = (.22, '#565c8e')
    BEACH_LIP = '#9c9ccc'
    PRINT_TONES = ('#4a4c82', '#36386c', '#8e8ec4')   # footprints' near wall, floor, lit far rim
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

    def bank_rock_a(self, R):
        """the alpha that shore snow banks up against (default: everything after_rocks returned)"""
        return R[..., 3]

    def after_bank(self, cam, img):
        return img

    def setup(self):
        cv2.setNumThreads(2)
        self.cam = cam = self.camera()
        k, V, sd_ = self.key, self.VER, self.SEED
        light = np.array([-.65, .25, .7])

        def plate():
            sky = sky_plate(H, W, self.CY, seed=sd_ + 20, sun_x=self.SUN_X, night=self.NIGHT) * np.array([.89, .955, 1.0], f32)
            sea, info = __import__('seascape').sea_plate(cam, SEA, sun_dir(k), seed=sd_ + 16, sky=sky, density=.8)
            g, gm, _ = beach(cam, k, seed=sd_ + 4, shade=light, drift=self.DRIFT, tone=self.BEACH_TONE, rose=self.BEACH_ROSE, haze=self.BEACH_HAZE, lip=self.BEACH_LIP)
            img = sea * (1 - gm[..., None]) + g * gm[..., None]
            pb = pebbles(cam, seed=sd_ + 7, light=light)
            img = comp.over(img, pb)
            if self.PEBBLES_NEAR:
                y0_, y1_, n_, x0_, x1_ = self.PEBBLES_NEAR
                img = comp.over(img, pebbles(cam, seed=sd_ + 8, n=n_, y_range=(y0_, y1_), x_range=(x0_, x1_), light=light))
            img = self.extra_plate(cam, img)
            R = paint_set(cam, self.rocks(), k, seed=sd_ + 3, light=light, rock_light=np.array(self.ROCK_LIGHT), slab=self.SLAB, sizes=self.ROCK_SIZES, tex=self.TEX, cap_sizes=self.CAP_SIZES, drape=self.DRAPE, gain=self.SNOW_GAIN, dabs=self.DABS, thick=self.THICK, skirt=self.SKIRT, vmax=self.SNOW_VMAX)
            R = self.after_rocks(cam, R)
            img = comp.over(img, R)
            img = bank(cam, self.rocks(), img, g, rock_a=self.bank_rock_a(R), seed=sd_ + 5)
            img = self.after_bank(cam, img)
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

    def beams(self, f):
        """the lighthouse's two beams turning far over our heads, out over the sea in the snowy air (the tower is
        behind us): (H, W) intensity, hidden by the rocks; None while the lamp is out"""
        lamp = world.lamp_on(self.key, f)
        if lamp <= 0 or not self.BEAMS:
            return None
        az = world.beam_az(self.key, f)
        B = np.zeros((H, W), f32)
        for k in range(2):
            I, _ = lh.beam_field(self.cam, az + k * math.pi, getattr(self, 'TOWER', TOWER_AT), spread=.06, r0=.5, fade=260., cap=2.0, dip=.11, step=8)
            B += I
        y = np.arange(H, dtype=f32)[:, None]
        return B * (1 - self.rockA) * (.55 + .45 * smooth(self.CY + 40, self.CY - 60, y)) * lamp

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
        B = self.beams(f)
        if B is not None:
            img = comp.screen(img, (B * .30)[..., None] * rgb(BEAM))
        glow = None
        img = snow.footprints(img, self.prints, f, float(self.M.get('scale', 300)), tones=self.PRINT_TONES)
        acts = self.actors_raw(f)
        pos, amt = self.lantern(f, acts)
        Lm = None
        if pos is not None and amt > 0:
            fx_, fy_ = pos
            R = self.LAMP_R * float(self.M.get('scale', 300))
            Lm = snow.lamp_light(H, W, fx_, fy_, R, f=f, power=self.LAMP_POW, below=self.LAMP_BELOW, above=self.LAMP_ABOVE)
            if self.LAMP_EDGE: Lm = smooth(self.LAMP_EDGE[0], self.LAMP_EDGE[1], Lm) * Lm ** .8   # still brightest by the flame
            Lm = Lm * amt
            img = lamp_on_background(img, Lm, amt=self.LAMP_AMT, air=self.LAMP_AIR, albedo=self.LAMP_ALBEDO, warm=self.LAMP_WARM)
        img = self.contact_shadows(img, acts)
        img = self.draw_props(img, f)
        for who in self.order(f):
            img = (otteract if who == 'otter' else gullact).draw(img, self.key, f, self.M)
        if Lm is not None:
            glow = (Lm * .7)[..., None] * rgb(WARM)[None, None]
        if B is not None:
            g2 = (B * .55)[..., None] * rgb(BEAM)[None, None]
            glow = g2 if glow is None else glow + g2
        img = self.fall.draw(img, f, glow=glow, near_op=self.NEAR_OP)
        return np.clip(img, 0, 1.2).astype(f32)

    def actors(self, f):
        return self.actors_raw(f)


def mouth(img, nest, w, h, seed=7):
    """the crevice's dark mouth painted onto the plate down to the snow it opens on (after the drifts were banked
    against the rocks): a ragged arch, deepest inside, its sill a soft lip of snow.  nest = the floor of the mouth
    on screen; w, h its width and height in px"""
    x, y = nest
    c = Cel(img.shape[1], img.shape[0], 0, 0, ss=2)
    def arch(sc, dy):
        P = [(x - w / 2 * sc, y + dy), (x - w * .42 * sc, y - h * .45 * sc), (x - w * .12 * sc, y - h * sc), (x + w * .1 * sc, y - h * .92 * sc),
             (x + w * .38 * sc, y - h * .5 * sc), (x + w / 2 * sc, y + dy)]
        return jagged(P, seed + int(sc * 10), amp=.06, levels=3)
    c.fill(arch(1.0, 4), '#22203e', .95)
    c.fill(arch(.8, 2), '#1a1836', 1.)
    c.fill(arch(.55, 0), '#110f26', 1.)
    L = c.rgba()
    img = img * (1 - L[..., 3:4]) + L[..., :3]
    # the sill: snow drifted into the mouth, lit on its top edge
    cv = Canvas(img=img, h=img.shape[0], w=img.shape[1])
    r = np.random.default_rng(seed)
    n = 16
    X = x + r.uniform(-w * .5, w * .5, n); Y = y + 6 + r.normal(0, 3, n)
    X = x + r.uniform(-w * .42, w * .42, n)
    cv.strokes(arcs(X, Y - 4, r.normal(0, .1, n), r.uniform(.12, .25, n) * w, r.normal(0, .3, n)), r.uniform(.025, .05, n) * w,
               jit_color(np.tile(rgb(snow.PAL[2]), (n, 1)), r), op=r.uniform(.5, .8, n), seed=seed + 3, shape='round')
    return cv.img


def crevice_dark(cam, R, at=None, w=CREVICE_W, h=CREVICE_H, seed=3):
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
    c.fill(wedge(1.0, .02), '#1c1a3a', .9)
    c.fill(wedge(.78, .06), '#15132c', 1.)
    c.fill(wedge(.5, .12), '#0f0e24', 1.)
    L = c.rgba()
    L = L * np.clip(R[..., 3:4], 0, 1)          # only on the stone: the snow on the crevice floor stays snow
    return L + R * (1 - L[..., 3:4])
