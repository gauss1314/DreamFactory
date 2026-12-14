"""Snow for The Red Scarf (s1-s5): the snow in the air, the snow lying on rocks and ground, footprints in it.
Owned by the snow-shore lane.  How much falls and which way the wind leans it come only from world.py.

    import snow
    F = snow.Fall('s2', seed=3)               # flakes for one shot: amount world.SNOWFALL, lean world.WIND
    img = F.draw(img, f, glow=None)           # composite the flakes of shot frame f (on twos); glow (H, W, 3) adds
                                              #  light to the flakes where a lamp or a beam lights the air
    L = snow.caps(cam, rocks, light, key='s2', seed=1)   # (H, W, 4) premult: soft heaps of snow on island.prism rocks
    img = snow.footprints(img, prints, f, scale)          # dents in the snow, each from the frame its foot came down

Snow is never grey-white: lit it is pale lavender-rose, in shade blue-violet (CONTRACT.md, colour script s1-s5).
"""
import math
import numpy as np
import cv2
import cairo
from lp import W, H, FPS, comp
from lp.paint import f32, rgb, mix, smooth, fbm, repaint, mottle, Canvas, arcs, scatter_mask, jit_color
from lp.ink import Cel, spl
from lp import plants
import world

PAL = ['#3a3c74', '#55588e', '#7c7eb4', '#b4b4dc', '#d8d6ee', '#eeecf8']      # dark -> bright (shade #55588e #7c7eb4, lit #b4b4dc #d8d6ee)
FLAKE = '#dcdaf0'
MARGIN = 80


def value(n, L):
    """value of a snow surface with normal n under light L (0..1 on PAL)"""
    n = np.asarray(n, float); n = n / (np.linalg.norm(n) + 1e-9)
    lam = max(0., float(n @ L))
    return .24 + .58 * lam ** .8 + .16 * max(0., n[2])


def pick(v, r=None, j=.02):
    v = float(np.clip(v + (r.normal(0, j) if r is not None else 0), 0, 1))
    c = plants.pick(PAL, np.array([v]))
    return jit_color(c, r, .002, .008, .01)[0] if r is not None else c[0]


# ================================================================= falling snow
class Fall:
    """Flakes for one shot.  Every flake has its own size, depth, fall speed, sway and outline, fixed by the seed; its
    place at frame f is a closed formula of f (no state between frames).  Far flakes are tiny and many, near ones big,
    few and out of focus.  They fall along world.WIND[key] and move on twos."""

    def __init__(self, key, seed=1, n=2000, scale=1.0, near=1.0, w=W, h=H):
        r = np.random.default_rng(seed)
        amt = world.SNOWFALL[key]
        dx, dy, k = world.WIND[key]
        self.w, self.h = w, h
        self.lean = dx / dy
        N = int(n * amt)
        z = r.uniform(0, 1, N) ** 1.7
        z = np.where(r.random(N) < .06 * near, r.uniform(.78, 1.0, N), z)    # a few flakes drift right past the lens
        self.z = z
        self.size = (.55 + 10.5 * z ** 3.0) * scale
        self.v = (30 + 250 * z ** 1.35) * scale * (.8 + .4 * r.random(N))
        self.x0 = r.uniform(0, w + 2 * MARGIN, N)
        self.y0 = r.uniform(0, h + 2 * MARGIN, N)
        self.sa = (1.5 + 14 * z) * (.5 + r.random(N)) * (.6 + k)
        self.sf = r.uniform(.18, .55, N)
        self.sp = r.uniform(0, 2 * math.pi, N)
        self.rot0 = r.uniform(0, 2 * math.pi, N)
        self.rot = r.normal(0, 1.2, N)
        self.shape = r.uniform(.35, 1.2, (N, 6))
        self.op = np.clip(.25 + .9 * z, .2, .95) * r.uniform(.6, 1.0, N)
        self.bands = [(z < .32), (z >= .32) & (z < .66), (z >= .66)]

    def place(self, f):
        t = (f // 2) * 2 / FPS
        W2, H2 = self.w + 2 * MARGIN, self.h + 2 * MARGIN
        fall = self.v * t
        sway = self.sa * np.sin(2 * math.pi * self.sf * t + self.sp)
        y = (self.y0 + fall) % H2 - MARGIN
        x = (self.x0 + self.lean * fall + sway) % W2 - MARGIN
        return x, y, t

    def masks(self, f):
        """three (h, w) coverage masks, far / mid / near, already defocused"""
        x, y, t = self.place(f)
        a = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        out = []
        for bi, sel in enumerate(self.bands):
            m = np.zeros((self.h, self.w), f32)
            idx = np.nonzero(sel & (x > -30) & (x < self.w + 30) & (y > -30) & (y < self.h + 30))[0]
            if len(idx):
                ang = a[None] + (self.rot0[idx] + self.rot[idx] * t)[:, None]
                rad = self.size[idx, None] * self.shape[idx]
                P = np.stack([x[idx, None] + np.cos(ang) * rad, y[idx, None] + np.sin(ang) * rad * .85], -1)
                # draw by opacity class so faint far flakes stay faint
                ops = self.op[idx]
                for lo, hi in ((0, .55), (.55, .75), (.75, 2)):
                    s = (ops >= lo) & (ops < hi)
                    if not s.any(): continue
                    q = [np.round(p * 8).astype(np.int32) for p in P[s]]
                    cv2.fillPoly(m, q, float(min(1., (lo + min(hi, 1.)) / 2 + .1)), cv2.LINE_AA, 3)
            if bi == 1:
                m = cv2.GaussianBlur(m, (0, 0), .7)
            elif bi == 2:
                m = comp.blur(m, 3.2)
                m = np.clip(m * 1.35, 0, 1)
            out.append(m)
        return out

    def draw(self, img, f, glow=None, amt=1.0, col=FLAKE, behind=None, near_op=1.0):
        """composite the flakes.  glow: (h, w, 3) light added to a flake (a lamp, a beam); behind: optional (h, w) 0..1
        where the far and mid flakes are hidden (a foreground rock in front of the air)"""
        far, mid, near = self.masks(f)
        c = rgb(col) if isinstance(col, str) else np.asarray(col, f32)
        for k, (m, op) in enumerate(((far, .55), (mid, .85), (near, .55 * near_op))):
            a = m * op * amt
            if behind is not None and k < 2:
                a = a * (1 - behind)
            colr = c[None, None] if glow is None else np.clip(c[None, None] + glow * (.6 + .4 * k), 0, 1)
            img = img + (colr - img) * a[..., None]
        return img


# ================================================================= snow lying on rocks
def caps(cam, rocks, light, key='s1', seed=1, drape=(.10, .34), sizes=(5.0, 2.5), thick=2.6, gouache=True, grain=1.0, gain=1.0, skirt=0.0, vmax=1.0):
    """Soft heaps of snow on a list of island.prism rocks, as a premultiplied (H, W, 4) layer to lay over the painted
    rocks.  Each cap is raised above the rock's top (thickness from world.SNOW_DEPTH[key], exaggerated `thick` times
    the way a painter would), overhangs its edge a little, and drapes down the faces toward the camera to a soft, lumpy
    hem between `drape` of the rock's height.  Nearer rocks hide the caps of farther ones."""
    r = np.random.default_rng(seed)
    Ld = np.asarray(light, float); Ld = Ld / np.linalg.norm(Ld)
    E = cam.eye
    up = np.array([0, 0, 1.])
    depth = world.SNOW_DEPTH[key] * thick
    order = sorted(rocks, key=lambda q: -np.linalg.norm(q['c'][:2] - E[:2]))
    c = Cel(cam.w, cam.h, 0, 0, ss=2)
    lab = np.zeros((cam.h, cam.w), np.int32)
    k = [0]
    S = lambda P: cam.project(np.asarray(P, float))[0]

    val = lambda n_, L_: min(vmax, .24 + (value(n_, L_) - .24) * gain)

    def fill(P, col, a=1.0):
        P = np.asarray(P, float)
        c.fill(P, col, a)
        k[0] += 1
        cv2.fillPoly(lab, [np.round(P * 8).astype(np.int32)], k[0], cv2.LINE_8, 3)

    Lsx = -float(cam.R[0] @ Ld); Lsy = -float(cam.R[1] @ Ld)          # screen direction the light comes from
    nL = math.hypot(Lsx, Lsy) + 1e-9; Lsx, Lsy = Lsx / nL, Lsy / nL
    for q in order:
        if cam.cam(q['c'])[2] < .5: continue
        rings = q['rings']; b, t = rings[0], rings[-1]
        allp = S(np.vstack(rings))
        hull = cv2.convexHull(allp.astype(np.float32))[:, 0]
        # the rock hides what is behind it
        c.ctx.set_operator(cairo.OPERATOR_CLEAR); c.fill(hull, '#000000'); c.ctx.set_operator(cairo.OPERATOR_OVER)
        cv2.fillPoly(lab, [np.round(hull * 8).astype(np.int32)], 0, cv2.LINE_8, 3)
        n = len(t)
        hgt = max(.06, q['z1'] - q['z0'])
        size = float(np.mean(np.linalg.norm(t[:, :2] - q['c'][:2], axis=1)))
        th = min(depth, .25 * hgt + .025) * (1 + .3 * min(1, size / 2.5))
        out = (t[:, :2] - q['c'][:2]); out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)
        outv = np.c_[out, np.zeros(n)]
        # the snow's top: the rock's top ring pulled in a little at the corners, raised, and rounded
        tc = q['c'] + (t - q['c']) * np.array([.96, .96, 1.])
        lift = th * r.uniform(.6, 1.0, n)
        tr = tc + up[None] * lift[:, None] + outv * th * .18
        m = 5
        ring = []
        for i in range(n):
            j = (i + 1) % n
            for w_ in np.linspace(0, 1, m, endpoint=False):
                ring.append(tr[i] + (tr[j] - tr[i]) * w_ + up * th * .16 * math.sin(math.pi * w_) * r.uniform(.3, 1.0))
        ring = np.array(ring)
        TP = spl(S(ring), closed=True, n=3)
        pxm = float(cam.scale(q['c']))
        # drape: on the faces toward us, a lumpy hem a short way down the rock.  One soft body of snow in three
        # tones -- a pale shoulder where it rounds over, the face, a deeper band where it curls under at the hem --
        # the same on every face, so the rock's facets never show through as facets of the snow
        u = r.uniform(*drape, n)
        u = .5 * u + .25 * (np.roll(u, 1) + np.roll(u, -1))
        dv = t + (b - t) * u[:, None] + outv * th * .12
        vis = []
        for i in range(n):
            j = (i + 1) % n
            mid = (t[i] + t[j]) / 2
            nf = np.cross(t[j] - t[i], up); nf = nf / (np.linalg.norm(nf) + 1e-9)
            if nf[:2] @ (mid[:2] - q['c'][:2]) < 0: nf = -nf
            if (E - mid) @ nf > 0: vis.append((i, nf))
        if vis:
            nav = np.mean([v_[1] for v_ in vis], 0); nav = nav / (np.linalg.norm(nav) + 1e-9)
            vd = val(nav * .85 + up * .3, Ld) - .10 + .08 * max(0., float(nav @ Ld))
            cf, cs, cd = pick(vd, r, .01), pick(vd + .07, r, .01), pick(vd - .11, r, .01)
            hems = {}
            for i, nf in vis:
                j = (i + 1) % n
                s_ = np.linspace(-.03, 1.03, 8)
                hems[i] = [dv[i] + (dv[j] - dv[i]) * w_ + up * hgt * .05 * math.sin(math.pi * w_) * r.uniform(-1, 1) for w_ in s_]
            for i, nf in vis:
                j = (i + 1) % n
                s_ = np.linspace(-.03, 1.03, 8)
                hem = hems[i]
                top = [tr[i] + (tr[j] - tr[i]) * w_ for w_ in s_[::-1]]
                P = spl(S(np.array(hem + top)), closed=True, n=3)
                fill(P, cf)
                hm = np.array(hem); tp = np.array(top[::-1])
                c.clip(P)
                band = [hm[x] + (tp[x] - hm[x]) * (.40 + .10 * math.sin(x * 1.7 + i)) for x in range(len(hm))]
                c.fill(spl(S(np.array(hem + band[::-1])), closed=True, n=3), cd, .55)
                sho = [hm[x] + (tp[x] - hm[x]) * (.78 + .06 * math.sin(x * 2.3 + i)) for x in range(len(hm))]
                c.fill(spl(S(np.array(sho + top)), closed=True, n=3), cs, .6)
                c.unclip()
        # a drift banked against the foot of the rock on the sides toward us: it settles the rock into the snow
        if skirt > 0:
            vis = [i for i in range(n) if (E - b[i]) @ outv[i] > 0]
            if len(vis) >= 2:
                vis = sorted(vis, key=lambda i: S(b[i])[0])
                for i0, i1 in zip(vis[:-1], vis[1:]):
                    if abs(i0 - i1) not in (1, n - 1): continue
                    s_ = np.linspace(0, 1, 6)
                    hh = depth / thick * skirt * (1.2 + .8 * r.random())
                    lowp = [b[i0] + (b[i1] - b[i0]) * w_ + (outv[i0] + outv[i1]) * .5 * hh * 1.4 for w_ in s_]
                    hip = [b[i0] + (b[i1] - b[i0]) * w_ + up * hh * (1 + .5 * math.sin(math.pi * w_) * r.uniform(-.5, 1)) for w_ in s_[::-1]]
                    P = spl(S(np.array(lowp + hip)), closed=True, n=3)
                    fill(P, pick(val(up * .5 + outv[i0] * .5, Ld) - .08, r))
        # the top: a pillow in two tones, the side toward the light paler (a soft cel edge, not facets)
        fill(TP, pick(val(up * .8 + np.array([-Ld[0], -Ld[1], 0]) * .5, Ld) + .02, r))
        c.clip(TP)
        ext = np.ptp(TP, axis=0)
        sh = np.array([Lsx * ext[0] * .22, Lsy * ext[1] * .30 - ext[1] * .08])
        lit = TP * np.array([.9, .85]) + TP.mean(0) * np.array([.1, .15]) + sh
        c.fill(lit, pick(val(up, Ld) + .07, r), .9)
        c.unclip()
        # the front lip of the top, catching the light
        o = np.argsort(TP[:, 0])
        front = TP[TP[:, 1] > np.interp(TP[:, 0], TP[o, 0], TP[o, 1]) - 1e-3]
        if len(front) > 3:
            front = front[np.argsort(front[:, 0])]
            c.line(front[::2], max(.6, pxm * th * .10), pick(min(.88, vmax + .12), r), (.4, .4), .3, seed=k[0] + 7, alpha=.35)
    rgba = c.rgba()
    a = rgba[..., 3]
    col = rgba[..., :3] / np.maximum(a[..., None], 1e-4)
    if gouache and (a > .5).any():
        ys, xs = np.nonzero(a > .01)
        x0, y0, x1, y1 = max(0, xs.min() - 6), max(0, ys.min() - 6), min(cam.w, xs.max() + 7), min(cam.h, ys.max() + 7)
        sl = (slice(y0, y1), slice(x0, x1))
        g = repaint(col[sl], sizes, seed=seed + 3, lab=lab[sl], mask=(a[sl] > .4).astype(f32), thr=(0, .008), density=1.1, aspect=2.2,
                    angle=fbm(y1 - y0, x1 - x0, (80,), None, seed) * .3, jit=(.006, .018, .02), op=.75, dry=.3, curve=.6, bristle=.05)
        g = mottle(g, .02, seed + 5, .003, scales=(40, 14, 5))
        col[sl] = g
        if grain > 0:      # tiny crystal glints on the lit snow
            lit = ((col[sl] @ np.array([.3, .5, .2], f32)) > .62) * (a[sl] > .9)
            nn = int(lit.sum() / 260 * grain)
            if nn > 4:
                gx, gy = scatter_mask(lit.astype(f32), nn, r)
                cv = Canvas(img=col[sl], h=y1 - y0, w=x1 - x0)
                cv.strokes(arcs(gx, gy, r.uniform(0, 3, nn), r.uniform(.6, 1.8, nn)), r.uniform(.4, .9, nn), rgb('#f6f4ff'), op=r.uniform(.3, .8, nn), seed=seed + 9, shape='round')
                col[sl] = cv.img
    return np.dstack([col * a[..., None], a]).astype(f32)


# ================================================================= footprints
def footprints(img, prints, f, scale, light_dir=(-.6, -.8), tones=None):
    """prints: [(x, y, f_down, side, facing)] in screen px; draw every print whose foot came down at or before f.
    A print is a small oval dent: its far wall catches the light, its floor and near wall sit in blue shadow."""
    if not prints: return img
    sel = [p for p in prints if p[2] <= f]
    if not sel: return img
    x0 = int(max(0, min(p[0] for p in sel) - scale)); x1 = int(min(img.shape[1], max(p[0] for p in sel) + scale))
    y0 = int(max(0, min(p[1] for p in sel) - scale * .3)); y1 = int(min(img.shape[0], max(p[1] for p in sel) + scale * .3))
    if x1 <= x0 or y1 <= y0: return img
    c = Cel(x1 - x0, y1 - y0, x0, y0, ss=2)
    sh, hi = rgb('#55588e'), rgb('#e4e0f4')
    wall, floor_c = mix(sh, rgb('#7c7eb4'), .25), rgb('#3e4078')
    if tones is not None:      # (wall, floor, rim): prints in snow that is itself in shade, later in the dusk
        wall, floor_c, hi = [rgb(c) for c in tones]
    for (x, y, fd, side, facing) in sel:
        rr = np.random.default_rng(int(x * 7 + y * 13) & 0xffff)
        L = scale * .062 * rr.uniform(.85, 1.1); Wd = L * .7          # an otter's hind paw: ~5 cm long
        t = np.linspace(0, 2 * math.pi, 14, endpoint=False)
        sq = .48                                   # seen from low: an oval squashed in depth
        jit = 1 + rr.uniform(-.08, .08, 14)
        P = np.c_[x + L * np.cos(t) * (1 + .12 * np.cos(2 * t)) * jit, y + Wd * sq * np.sin(t) * jit]
        c.fill(spl(P, closed=True, n=3), wall, .85)
        floor = np.c_[x + L * .74 * np.cos(t), y + Wd * sq * .62 * np.sin(t) - Wd * sq * .22]
        c.fill(spl(floor, closed=True, n=3), floor_c, .7)
        # toes: three little dents at the leading end
        for k in (-1, 0, 1):
            tx = x + facing * L * .95; ty = y + k * Wd * sq * .45
            c.fill(np.c_[tx + L * .18 * np.cos(t), ty + Wd * sq * .22 * np.sin(t)], sh, .5)
        # the far rim catches the light; the kicked-up lip in front
        rim = np.c_[x + L * 1.05 * np.cos(t[7:14]), y + Wd * sq * 1.15 * np.sin(t[7:14])]
        c.line(rim, max(.8, scale * .006), hi, (.3, .3), .2, seed=int(x), alpha=.6)
    L_ = c.rgba()
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - L_[..., 3:4]) + L_[..., :3]
    return img


def lamp_light(h, w, x, y, R, f=0, flick=.05, power=1.6, ox=0, oy=0, below=1.15, above=1.15):
    """a lamp's light falling off from its centre (no hard edge): (h, w) 0..1, with a slow deterministic flicker.
    below / above: how much the pool is squashed under / over the flame (the ground seen in perspective is flatter
    than a wall; over the flame on a low shot lies the far shore, further from the lamp than it looks)"""
    yy, xx = np.mgrid[0:h, 0:w].astype(f32)
    dy = yy + oy - y
    d = np.sqrt((xx + ox - x) ** 2 + (dy * np.where(dy > 0, below, above)) ** 2) / R
    k = 1 + flick * (math.sin(f * .9) * .6 + math.sin(f * 2.3 + 1.3) * .4)
    return (np.exp(-d ** power) * k).astype(f32)


def cushion(img, q, th, seed, droop=.35, hump=.5, lit=1.0, ends=.25, rough=1.0, feather=0., dusk=0.):
    """a soft cushion of lying snow along a screen edge q ((n, 2), left to right): a lumpy rounded top standing `th`
    px above the edge, its underside drooping over it, lit on top (PAL 4 -> 3), blue in the underside (PAL 2 -> 1;
    dusk > 0 takes all of it that far down PAL),
    the two ends rounded off; painted in strokes that follow it.  -> img"""
    from lp.paint import repaint
    r = np.random.default_rng(seed)
    q = np.asarray(q, float)
    L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if L[-1] < 4: return img
    s = np.arange(0, L[-1], 3.0)
    x = np.interp(s, L, q[:, 0]); y = np.interp(s, L, q[:, 1])
    n = len(s)
    def noise(Lk):
        k = max(3, int(L[-1] / Lk) + 3)
        v = r.uniform(0, 1, k)
        return np.interp(np.linspace(0, k - 1, n), np.arange(k), v)
    u = s / L[-1]
    tap = np.clip(np.minimum(u, 1 - u) / max(ends, 1e-3), 0, 1) ** .5
    top = y - th * (.55 + hump * (noise(th * 2.5) - .3) + .15 * rough * (noise(th * .8) - .5)) * tap
    bot = y + th * droop * (.3 + .9 * noise(th * 1.2) + .4 * (noise(th * .4) - .5)) * tap
    x0, x1 = int(max(0, x.min() - 4)), int(min(img.shape[1], x.max() + 5))
    y0, y1 = int(max(0, top.min() - 4)), int(min(img.shape[0], bot.max() + 5))
    if x1 <= x0 or y1 <= y0: return img
    P = np.vstack([np.c_[x, top], np.c_[x[::-1], bot[::-1]]]) - (x0, y0)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(P * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    a = m.astype(f32) / 255
    yy = np.arange(y0, y1, dtype=f32)[:, None]
    xx = np.arange(x0, x1)
    tt = np.interp(xx, x, top); bb = np.interp(xx, x, bot); ee = np.interp(xx, x, y)
    t = np.clip((yy - tt[None]) / np.maximum(bb - tt, 1)[None], 0, 1)
    P = np.stack([rgb(c) for c in PAL])
    def tone(i):            # PAL at a fractional index; dusk moves all three tones down the palette (later, in shade)
        i = float(np.clip(i - dusk, 0, len(P) - 1.001)); k = int(i)
        return P[k] + (i - k) * (P[k + 1] - P[k])
    hi, body, low = tone(3 + lit), tone(3), tone(2)
    # lit top -> body -> the underside in shadow (a painter's three tones, softly joined)
    c = hi[None, None] + smooth(.30, .55, t)[..., None] * (body - hi)[None, None]
    under = smooth(.0, .8, (yy - ee[None]) / np.maximum(bb - ee, 1)[None]) * (yy > ee[None] - 1)
    c = c + under[..., None] * .75 * (low - c)
    g = repaint(c.astype(f32), (max(2.5, th * .18), max(1.5, th * .09)), seed=seed + 1, angle=np.zeros(a.shape, f32), mask=a, thr=(0, .006), aspect=3.5,
                jit=(.004, .012, .015), op=.85, dry=.3, curve=.6)
    if feather > 0:                      # lying on the ground: its foot melts into the snow it rises from
        a = a * np.clip((bb[None] - yy) / feather, 0, 1)
    sub = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = sub + a[..., None] * (g - sub)
    return img
