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
WIDTH_REL = .085            # band width / standing height


def _unit(v):
    v = np.asarray(v, float); return v / (np.hypot(*v) + 1e-9)


def held(anchor, d0, L, w, t, wind=(-1.0, 0.0, .5), droop=1.0, flutter=1.0, n=26, seed=0, lift=0.0):
    """a scarf held at one end.  anchor: the held end (screen px); d0: direction it leaves the paw;
    L: length px; t: seconds (on twos by the caller); wind (dx, dy, strength) from world.WIND;
    droop: how much gravity wins over the wind (1 = limp); flutter: wave amplitude; lift: extra up-lift (gusts)."""
    a = np.asarray(anchor, float)
    wx, wy, ws = wind
    wd = _unit([wx, wy]) if abs(wx) + abs(wy) > 1e-6 else np.array([0, 1.0])
    g = np.array([0, 1.0])
    # the direction far along the band: the wind blows it out, gravity pulls it down
    far = _unit(wd * ws * 2.2 * (1 - .55 * droop) + g * (.35 + 1.1 * droop) + np.array([0, -1.0]) * lift)
    d0 = _unit(d0)
    s = np.linspace(0, 1, n)
    out = [a]
    p = a.copy()
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 6.28)
    lam = .55 + .1 * r.random()
    for i in range(1, n):
        u = s[i]
        bl = 1 - math.exp(-u * 4.0)
        dirv = _unit(d0 * (1 - bl) + far * bl)
        nrm = np.array([-dirv[1], dirv[0]])
        # a travelling wave down the band, growing toward the free end; faster and bigger in a stronger wind
        amp = flutter * (.22 + .55 * ws) * u ** 1.2
        wave = amp * math.sin(2 * math.pi * (u / lam - t * (1.1 + 1.6 * ws)) + ph) + .35 * amp * math.sin(2 * math.pi * (u / (lam * .47) - t * 2.3) + ph * 1.7)
        dirv = _unit(dirv + nrm * wave)
        p = p + dirv * L / (n - 1)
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


def band_fn(P, w, env, seed=0, twist=None, fringe=(True, True), lw=None, alpha=1.0, flat=0.0):
    """draw the band along centre line P (screen px) of width w.  twist(u) -> angle (rad) of the band about its
    centre line at u in 0..1 (the width shows |cos|; a negative cos shows the back face).  -> fn(cel)"""
    P = resample(np.asarray(P, float), max(2.0, w * .25))
    n = len(P)
    if n < 3:
        return lambda cel: None
    u = np.linspace(0, 1, n)
    T = np.gradient(P, axis=0); T /= np.hypot(*T.T)[:, None] + 1e-9
    N = np.c_[-T[:, 1], T[:, 0]]
    tw = np.array([twist(x) for x in u]) if twist is not None else .25 * np.sin(u * 7.0 + seed)
    c = np.cos(tw)
    half = w * .5 * np.maximum(np.abs(c), .16)
    L_ = P + N * half[:, None]
    R_ = P - N * half[:, None]
    lit, shd, rimc = env.colors('scarf')
    back = shd * .86
    if lw is None:
        lw = float(np.clip(1.2 + w * .05, 1.6, 3.2))
    line = env.line
    Ld = env.L2

    def fn(cel):
        # faces, quad by quad (front lit/shadow by which way the band faces the light; back face dark)
        cols = []
        for i in range(n - 1):
            fr = (c[i] + c[i + 1]) > 0
            if fr:
                lean = float(N[i] @ Ld) * np.sign(math.sin(tw[i]) + 1e-6)
                cols.append(0 if lean > -.25 else 1)
            else:
                cols.append(2)
        pal = [lit, shd, back]
        i = 0
        while i < n - 1:
            j = i
            while j + 1 < n - 1 and cols[j + 1] == cols[i]: j += 1
            q = np.vstack([L_[i:j + 2], R_[i:j + 2][::-1]])
            col = pal[cols[i]]
            if flat > 0: col = mix(col, lit, flat)
            cel.fill(q, col, alpha)
            i = j + 1
        # knit ribs across the band, every few px, on the front face
        rr = np.random.default_rng(seed + 5)
        step = max(3, int(w * .22))
        i = int(rr.integers(1, step))
        while i < n - 2:
            if c[i] > .2:
                a, b = L_[i] * .92 + R_[i] * .08, R_[i] * .92 + L_[i] * .08
                cel.line(np.array([a, b]), max(.7, lw * .4), shd, (.3, .3), .2, seed=seed * 3 + i, alpha=.7 * alpha)
            i += step + int(rr.integers(0, 2))
        # two long edges as pencil strokes, lifted where the band turns edge-on
        for E, sd in ((L_, 1), (R_, 2)):
            cut = np.where(np.abs(c) < .3)[0]
            runs, cur = [], []
            for j in range(n):
                if j in cut and len(cur) > 3:
                    runs.append(np.array(cur)); cur = []
                else:
                    cur.append(E[j])
            if len(cur) > 3: runs.append(np.array(cur))
            for k_, rp in enumerate(runs):
                cel.line(rp, lw, line, (.12, .12), .25, seed=seed * 11 + sd * 7 + k_, alpha=alpha)
        # fringe: a row of short tassels on each free end, swinging with the band's direction
        for end, on in ((0, fringe[0]), (n - 1, fringe[1])):
            if not on: continue
            dv = T[end] * (1 if end else -1)
            nn = np.array([-dv[1], dv[0]])
            hw = half[end]
            for j, q in enumerate(np.linspace(-.85, .85, 5)):
                b0 = P[end] + nn * q * hw
                bend = dv * w * .55 + nn * w * .08 * math.sin(seed * .7 + j * 1.9)
                cel.line(np.array([b0, b0 + bend * .55, b0 + bend]), max(.8, lw * .55), shd if j % 2 else lit * .9, (.05, .6), .1,
                         seed=seed * 13 + j + end, alpha=alpha)
                cel.line(np.array([b0, b0 + bend]), max(.6, lw * .3), line, (.05, .7), .1, seed=seed * 17 + j + end, alpha=.7 * alpha)
            cel.line(np.array([L_[end], R_[end]]), lw * .9, line, (0, 0), .2, seed=seed * 19 + end, alpha=alpha)
    return fn


def bunch_fn(c, rx, ry, env, seed=0, rot=0.0, lw=None, folds=4):
    """the scarf crushed into a soft wad (clutched in both paws): a lumpy rounded silhouette, a few folds shown as
    shadowed creases with knit ribs following them, and the warm pencil outline.  c: centre (screen px);
    rx, ry: half sizes; rot: tilt (rad).  -> fn(cel)"""
    c = np.asarray(c, float)
    r = np.random.default_rng(seed)
    ca, sa = math.cos(rot), math.sin(rot)
    Rm = np.array([[ca, -sa], [sa, ca]])
    th = np.linspace(0, 2 * math.pi, 9, endpoint=False) + r.uniform(0, .5)
    rad = 1 + r.uniform(-.10, .12, len(th))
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
            tuck = np.vstack([qq, (qq + nrm * ry * .16)[::-1]])
            cel.fill(tuck, back if i % 2 else shd, .8)
            cel.line(qq, max(.8, lw * .7), line, (.25, .3), .25, seed=seed * 7 + i, alpha=.85)
            # knit ribs running across the fold
            for j in range(1, len(qq) - 1, max(1, len(qq) // 7)):
                a = qq[j] - nrm * ry * .14; b = qq[j] - nrm * ry * .02
                cel.line(np.array([a, b]), max(.6, lw * .35), shd, (.3, .3), .2, seed=seed * 5 + i * 31 + j, alpha=.6)
        cel.line(sil, lw, line, (.06, .06), .3, seed=seed * 3 + 1)
    return fn
