"""The red scarf when it is not round the otter's neck: held in a paw, streaming in the wind, offered in both paws,
over the otter's eyes, being tied.  Owned by the otter lane (whoever holds the scarf draws it: CONTRACT.md).

A free scarf is a centre line in screen px (root first) plus a width.  The band is drawn as a knitted ribbon: flat
red with a darker back face where it twists, one hard shadow, knit ribs across, a fringe on each free end, and a
warm dark pencil line that lifts where the band turns.  Shapes are functions of the frame only.

  pts = held(anchor, d0, L, w, t, wind, ...)       # centre line of a scarf held at one end
  pts = slung(a, b, L, w, sag, t, wind)            # held at both ends (between two paws), hanging in a U
  fn = band_fn(pts, w, env, seed, twist, ...)      # draw it into an lp.ink.Cel
"""
import math
import numpy as np
from lp.ink import spl, resample
from lp.paint import rgb, mix
import otter as O

f32 = np.float32
SCARF_REL = 1.75            # unfolded length / the otter's standing height (CONTRACT: 70 cm on a 40 cm otter)
WIDTH_REL = .115            # band width / standing height (a flat knitted band, about 4.5 cm on the 40 cm otter)
G_DIR = np.array([0.0, 1.0])


def _unit(v):
    v = np.asarray(v, float); return v / (np.hypot(*v) + 1e-9)


def _ang(v):
    return math.atan2(v[1], v[0])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def held(anchor, d0, L, w, t, wind=(-1.0, 0.0, .5), droop=1.0, flutter=1.0, n=20, seed=0, lift=0.0):
    """a scarf held at one end: a chain of n nodes from the paw, each link's direction a pure function of (u, t).
    anchor: the held end (screen px); d0: direction it leaves the paw; L: length px; t: seconds (on twos by the
    caller); wind (dx, dy, strength) from world.WIND (+ world.gust folded into the strength by the caller);
    droop: how much gravity wins over the wind (1 = limp); flutter: wave amplitude; lift: extra up-lift (gusts).
    The rest direction of each link is where its weight and the wind's drag on the band beyond it balance (the free
    end sags a little more than the root); on it ride a travelling bend wave that grows toward the free end and a
    slow sway of the whole band.  No state between frames."""
    a = np.asarray(anchor, float)
    wx, wy, ws = wind
    # the snow shots give the wind a downward slant for the flakes; the band only takes its horizontal push
    wd = _unit([wx, .25 * wy]) if abs(wx) + abs(wy) > 1e-6 else np.array([0, 1.0])
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6.28)
    lam = .62 + .12 * r.random()
    d0a = _ang(_unit(d0))
    step = L / (n - 1)
    out = [a.copy()]
    p = a.copy()
    amp = flutter * (.12 + .50 * ws)
    f1 = .7 + 1.9 * ws                          # wave frequency (Hz): a stronger wind flutters faster
    sway = (.10 + .22 * ws) * math.sin(2 * math.pi * t / (2.6 - ws) + ph * .7) + .06 * math.sin(2 * math.pi * t / 1.13 + ph)
    for i in range(1, n):
        u = (i - .5) / (n - 1)
        far = _unit(wd * ws * 2.2 * (1 - .55 * droop) + G_DIR * (.35 + 1.1 * droop + .45 * u * (1 - .5 * droop))
                    + np.array([0, -1.0]) * lift * (1 - .4 * u))
        bl = 1 - math.exp(-u * 4.5)
        base = d0a + _wrap(_ang(far) - d0a) * bl
        wave = amp * u ** 1.1 * (math.sin(2 * math.pi * (u / lam - t * f1) + ph)
                                 + .38 * math.sin(2 * math.pi * (u / (lam * .46) - t * f1 * 1.9) + ph * 1.7))
        th = base + wave + sway * u ** .6
        p = p + np.array([math.cos(th), math.sin(th)]) * step
        out.append(p.copy())
    return np.array(out)


def slung(a, b, L, w, sag=1.0, t=0.0, wind=(-1.0, 0.0, .3), n=26, seed=0):
    """held at both ends: a catenary-like U between a and b with the band's slack hanging down, swaying a little"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ch = np.hypot(*(b - a))
    slack = max(L - ch, 0.0)
    depth = sag * math.sqrt(max(slack * ch * .38, 0)) + slack * .18
    s = np.linspace(0, 1, n)
    P = a[None] * (1 - s[:, None]) + b[None] * s[:, None]
    sw = wind[2] * (.15 * math.sin(t * 2.1 + seed) + .1) * depth
    P[:, 1] += depth * 4 * s * (1 - s)
    P[:, 0] += np.sign(wind[0] or -1) * sw * 4 * s * (1 - s)
    return P


def band_fn(P, w, env, seed=0, twist=None, fringe=(True, True), lw=None, alpha=1.0, flat=0.0, t=None, wind=None):
    """draw the band along centre line P (screen px) of width w.  twist(u) -> angle (rad) of the band about its
    centre line at u in 0..1 (the width shows |cos|; a negative cos shows the back face).  t, wind: let the fringe
    swing with the same wind as the band.  -> fn(cel)
    A soft knitted band: the edges scallop with the knit, three tones on the front face (lit, half, shadow) by how
    each stretch faces the light and how hard it bends, a darker back face where it twists, the thickness of the
    cloth as a heavier pencil line on the shadow edge, knitted ribs running down its length, and a row of wool
    tassels on each free end that hang with gravity and stream with the wind."""
    P = resample(np.asarray(P, float), max(2.0, w * .2))
    n = len(P)
    if n < 3:
        return lambda cel: None
    u = np.linspace(0, 1, n)
    T = np.gradient(P, axis=0); T /= np.hypot(*T.T)[:, None] + 1e-9
    N = np.c_[-T[:, 1], T[:, 0]]
    tw = np.array([twist(x) for x in u]) if twist is not None else .25 * np.sin(u * 7.0 + seed)
    c = np.cos(tw)
    arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    # the knit edge: a small even scallop, a stitch every ~third of the width
    sc = 1 + .055 * np.sin(arc / max(w * .34, 1.0) * 2 * math.pi + seed)
    half = w * .5 * np.maximum(np.abs(c), .17) * sc
    L_ = P + N * half[:, None]
    R_ = P - N * half[:, None]
    lit, shd, rimc = env.colors('scarf')
    mid = mix(lit, shd, .45)
    back = shd * .82
    if lw is None:
        lw = float(np.clip(1.2 + w * .05, 1.6, 3.2))
    line = env.line
    Ld = np.asarray(env.L2, float)
    # bending: the inside of a bend is in the fold's shadow
    curv = np.gradient(np.unwrap(np.arctan2(T[:, 1], T[:, 0]))) / (np.gradient(arc) + 1e-6) * w
    face = (N @ Ld) * np.sign(np.sin(tw) + 1e-6) - .9 * np.abs(curv)
    kk = max(1, int(round(w * .8 / max(arc[-1] / (n - 1), 1e-3))))
    face = np.convolve(np.pad(face, kk, mode='edge'), np.ones(2 * kk + 1) / (2 * kk + 1), mode='same')[kk:-kk]
    tone = []
    for i in range(n - 1):
        if c[i] + c[i + 1] <= 0:
            tone.append(3)
            continue
        tone.append(0 if face[i] > -.05 else (1 if face[i] > -.55 else 2))
    pal = [lit, mid, shd, back]
    # which long edge is the shadow side (away from the light): the thickness of the cloth shows there
    shadow_L = float(np.mean(N @ Ld)) < 0
    tt = 0.0 if t is None else float(t)
    if wind is None:
        wdv, ws = np.array([0.0, 0.0]), 0.0
    else:
        wdv, ws = _unit([wind[0], .25 * wind[1]]), float(wind[2])

    # fold lines run slantwise across the band (a knitted band creases on the bias), not square like planks
    sk = max(1, int(round(w * .45 / max(arc[-1] / (n - 1), 1e-3))))

    def fn(cel):
        cel.fill(np.vstack([L_, R_[::-1]]), mix(lit, lit, 0) if flat <= 0 else mix(lit, lit, flat), alpha)
        i = 0
        while i < n - 1:
            j = i
            while j + 1 < n - 1 and tone[j + 1] == tone[i]: j += 1
            if tone[i] != 0:
                a0, a1 = min(n - 1, i + sk), min(n - 1, j + 1 + sk)
                q = np.vstack([L_[a0:a1 + 1] if a1 > a0 else L_[a0:a0 + 1], R_[i:j + 2][::-1]])
                col = pal[tone[i]]
                if flat > 0: col = mix(col, lit, flat)
                if len(q) >= 3: cel.fill(q, col, alpha)
            i = j + 1
        # knitted ribs down the length (three columns of stitches) where the front face is open to us
        for qx in (-.5, 0.0, .5):
            runs, cur = [], []
            for j in range(n):
                if c[j] > .45:
                    cur.append(P[j] + N[j] * qx * half[j] * .92)
                elif len(cur) > 3:
                    runs.append(np.array(cur)); cur = []
                else:
                    cur = []
            if len(cur) > 3: runs.append(np.array(cur))
            for k_, rp in enumerate(runs):
                cel.line(rp, max(.6, lw * .42), shd, (.2, .2), .25, seed=seed * 23 + k_ + int(qx * 9), alpha=.42 * alpha)
        # stitch rows across: small chevrons, every ~quarter width, faint
        rr = np.random.default_rng(seed + 5)
        st = max(3, int(w * .26 / max(arc[-1] / (n - 1), 1e-3)))
        for j in range(int(rr.integers(1, st + 1)), n - 1, st):
            if c[j] <= .3: continue
            for qx in (-.5, 0.0, .5):
                o = P[j] + N[j] * qx * half[j] * .92
                hw = half[j] * .24
                v = np.array([o + N[j] * hw - T[j] * hw * .7, o, o - N[j] * hw - T[j] * hw * .7])
                cel.line(v, max(.5, lw * .28), shd, (.1, .1), .1, seed=seed * 7 + j, alpha=.16 * alpha)
        # the two long edges as pencil strokes, heavier on the shadow side (the band's thickness), lifted where
        # the band turns edge-on
        for E, sd, heavy in ((L_, 1, shadow_L), (R_, 2, not shadow_L)):
            cut = np.abs(c) < .3
            runs, cur = [], []
            for j in range(n):
                if cut[j] and len(cur) > 3:
                    runs.append(np.array(cur)); cur = []
                else:
                    cur.append(E[j])
            if len(cur) > 3: runs.append(np.array(cur))
            for k_, rp in enumerate(runs):
                cel.line(rp, lw * (1.45 if heavy else .85), line, (.12, .12), .25, seed=seed * 11 + sd * 7 + k_, alpha=alpha)
        # fringe: seven wool tassels on each free end, hanging with gravity, swinging with the wind and the band
        for end, on in ((0, fringe[0]), (n - 1, fringe[1])):
            if not on: continue
            dv = T[end] * (1 if end else -1)
            nn = np.array([-dv[1], dv[0]])
            hw = half[end] / max(sc[end], .5)
            ln = w * .78
            for j, q in enumerate(np.linspace(-.88, .88, 7)):
                b0 = P[end] + nn * q * hw
                sw = math.sin(tt * (3.1 + 4.0 * ws) + seed * .7 + j * 1.3)
                pull = _unit(dv * 1.0 + G_DIR * (.55 - .35 * ws) + wdv * ws * 1.2 + nn * .25 * sw)
                m1 = b0 + dv * ln * .38 + nn * ln * .06 * sw
                tip = b0 + pull * ln * (.92 + .1 * math.sin(j * 2.3 + seed))
                strand = spl(np.array([b0, m1, tip]), n=4)
                cel.line(strand, max(.9, lw * .75), shd if j % 2 else lit * .92, (.05, .5), .1, seed=seed * 13 + j + end, alpha=alpha)
                cel.line(strand, max(.5, lw * .3), line, (.05, .6), .1, seed=seed * 17 + j + end, alpha=.55 * alpha)
            cel.line(np.array([L_[end], R_[end]]), lw * 1.1, line, (0, 0), .2, seed=seed * 19 + end, alpha=alpha)
    # the screen box the band and its fringe cover (otteract widens the otter's drawing box to it)
    fn.bb = (float(P[:, 0].min() - w * 1.2), float(P[:, 1].min() - w * 1.2), float(P[:, 0].max() + w * 1.2), float(P[:, 1].max() + w * 1.2))
    return fn


def bunch_fn(c, rx, ry, env, seed=0, rot=0.0, lw=None, folds=4, crumple=0.0):
    """the scarf crushed into a soft wad (clutched in both paws): a lumpy rounded silhouette, a few folds shown as
    shadowed creases with knit ribs following them, and the warm pencil outline.  c: centre (screen px);
    rx, ry: half sizes; rot: tilt (rad).  -> fn(cel)"""
    c = np.asarray(c, float)
    r = np.random.default_rng(seed)
    ca, sa = math.cos(rot), math.sin(rot)
    Rm = np.array([[ca, -sa], [sa, ca]])
    th = np.linspace(0, 2 * math.pi, 9, endpoint=False) + r.uniform(0, .5)
    rad = 1 + r.uniform(-.10, .12, len(th))
    if crumple > 0:
        # crushed in a fist: a lumpier outline (more lobes, some pushed out between the fingers)
        r2 = np.random.default_rng(seed + 991)
        th = np.linspace(0, 2 * math.pi, 15, endpoint=False) + r2.uniform(0, .4)
        rad = 1 + crumple * (r2.uniform(-.14, .16, len(th)) + .22 * (r2.random(len(th)) < .3))
    ring = np.c_[np.cos(th) * rx * rad, np.sin(th) * ry * rad] @ Rm.T + c
    lit, shd, rimc = env.colors('scarf')
    back = shd * .86
    if lw is None:
        lw = float(np.clip(1.2 + rx * .03, 1.6, 3.2))
    line = env.line
    # folds: S-shaped creases across the wad, each a lit lobe over a shadowed tuck
    F = []
    for i in range(folds):
        y0 = (-.75 + 1.5 * (i + .5) / folds) + r.uniform(-.08, .08)
        bow = r.uniform(.12, .28) * (1 if i % 2 else -1)
        xs = np.linspace(-.92, .92, 7)
        q = np.c_[xs * rx * math.sqrt(max(0.05, 1 - y0 * y0)), (y0 + bow * (1 - xs ** 2)) * ry] @ Rm.T + c
        if crumple > 0:
            # creases run every which way, from the rim in toward the knot of the fist
            a0 = 2 * math.pi * (i + .5) / folds + r.uniform(-.4, .4)
            ln = r.uniform(.45, .8)
            ss = np.linspace(.92, .92 - ln, 7)
            bend = r.uniform(-.5, .5)
            ang = a0 + bend * (1 - ss)
            q = np.c_[np.cos(ang) * ss * rx, np.sin(ang) * ss * ry] @ Rm.T + c
        F.append(q)
    Ld = env.L2

    def fn(cel):
        sil = spl(ring, closed=True)
        cel.fill(sil, lit)
        # shadow side of the whole wad (away from the light)
        off = -np.asarray(Ld, float) * min(rx, ry) * .35
        cel.fill(spl(ring * .9 + c * .1 + off, closed=True), shd, .55)
        cel.fill(spl(ring * .55 + c * .45 - off * .6, closed=True), lit, .9)
        for i, q in enumerate(F):
            qq = spl(q, n=4)
            # the tuck under each fold: a shadow crescent below the crease
            nrm = np.array([-(qq[-1] - qq[0])[1], (qq[-1] - qq[0])[0]]); nrm /= np.hypot(*nrm) + 1e-9
            if nrm @ (Rm @ [0, 1]) < 0: nrm = -nrm
            tw_ = .16 if crumple <= 0 else .22 * (1 - np.abs(np.linspace(-1, 1, len(qq))) ** 2)[:, None]
            tuck = np.vstack([qq, (qq + nrm * ry * tw_)[::-1]])
            cel.fill(tuck, back if i % 2 else shd, .8 if crumple <= 0 else .5)
            cel.line(qq, max(.8, lw * (.7 if crumple <= 0 else .45)), line, (.25, .3), .25, seed=seed * 7 + i, alpha=.85 if crumple <= 0 else .5)
            # knit ribs running across the fold
            for j in range(1, len(qq) - 1, max(1, len(qq) // 7)):
                a = qq[j] - nrm * ry * .14; b = qq[j] - nrm * ry * .02
                cel.line(np.array([a, b]), max(.6, lw * .35), shd, (.3, .3), .2, seed=seed * 5 + i * 31 + j, alpha=.6)
        cel.line(sil, lw, line, (.06, .06), .3, seed=seed * 3 + 1)
    return fn
