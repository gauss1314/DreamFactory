"""The lighthouse gallery up close: the flagstone floor round the lantern, the slab's outer edge, the one railing
(NPOST posts and the four rails of lighthouse.Z_RAIL at lighthouse.R_RAIL) and the posts' shadows.  Shared by The
Lighthouse Keeper (s9, where it was first painted) and The Red Scarf (the gallery shots s10-s18).

The defaults reproduce The Lighthouse Keeper s9 exactly (its tower stands at AT_LK, the otter leans at OAZ_LK);
another shot passes its own `at`, `oaz` (or None) and palette (a lighthouse.PAL key or a dict like it).

  L = floor(cam, light, at)                         # premultiplied RGBA: the floor and the slab's edge
  R = railing(cam, light, 'back'|'front'|'lean', at, oaz)
  sh = post_shadows(cam, sun_dir, at)               # 0..1 mask of the posts' shadows on the floor
"""
import math
import numpy as np, cv2
from lp import W, H
from lp.paint import f32, rgb, mix, smooth, fbm, Canvas, arcs, jit_color
from lp.ink import Cel
import lighthouse as lh

AT_LK = (0., 0., 5.6)                    # where The Lighthouse Keeper s9 stands the tower
OAZ_LK = -118.5                          # its otter's place on the walkway (deg)
NPOST = 36                               # the railing's posts, as lighthouse._railing: every 10 degrees
POST_W, RAIL_W, TOP_W = .045, .036, .056 # post, rail and top-rail thickness (m), lighthouse._railing's proportions


def ring(at, az_deg, r, z):
    """world points on a horizontal circle round the tower axis at `at`"""
    a = np.radians(np.atleast_1d(az_deg))
    return np.stack([at[0] + r * np.cos(a), at[1] + r * np.sin(a), np.full(a.shape, z)], -1)


def post_az():
    """world azimuths (deg) of the railing's posts"""
    return -180. + 360. * (np.arange(NPOST) + .5) / NPOST


def wall_light(L, glass):
    """the iron lantern wall in shade: sunlight bounced off the floor warms its foot, the paint is weathered"""
    h, w = glass.shape
    ys = np.arange(h, dtype=f32)[:, None]
    gb = np.where(glass.max(0) > .3, h - np.argmax((glass > .3)[::-1], 0), 0).astype(f32)[None]     # glass bottom per column
    below = smooth(gb + 4, gb + 30, ys) * (L[..., 3] > .5)
    foot = h - np.argmax((L[..., 3] > .5)[::-1], 0).astype(f32)[None]
    q = np.clip((ys - gb) / np.maximum(foot - gb, 1), 0, 1)
    tex = fbm(h, w, (90, 30, 9), (1, .5, .3), 61)
    col = L[..., :3] / np.maximum(L[..., 3:], 1e-4)
    col = col * (1 + .045 * tex[..., None] * below[..., None])
    col = col + (below * q ** 1.6 * .16)[..., None] * (rgb('#f0c8a8') - col)
    col = col + (below * (1 - q) ** 3 * .10)[..., None] * (rgb('#3e3656') - col)
    return np.dstack([col * L[..., 3:], L[..., 3:]])


def over4(a, b):
    """premult a over premult b"""
    return a + b * (1 - a[..., 3:4])


def cut(u0, u1, v0, v1, r, gap=.014, chip=.05, pchip=.18, wob=.006, n=4):
    """hand-cut rectangle outline in metric (u, v): proud corners, nicked edges, now and then a chipped corner
    (after The Last Page, balc_stone.cut)"""
    u0, u1, v0, v1 = u0 + gap, u1 - gap, v0 + gap, v1 - gap
    cs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    out = []
    for k in range(4):
        a = np.array(cs[k]); b = np.array(cs[(k + 1) % 4]); p = np.array(cs[k - 1])
        e1 = b - a; L1 = np.linalg.norm(e1) + 1e-6; e0 = p - a; L0 = np.linalg.norm(e0) + 1e-6
        c = chip * r.uniform(.12, .3) if r.random() > pchip else chip * r.uniform(.8, 1.9)
        c0 = min(c * r.uniform(.6, 1.5), L0 * .4); c1 = min(c * r.uniform(.6, 1.5), L1 * .4)
        A = a + e0 / L0 * c0; B = a + e1 / L1 * c1
        out.append(A); out.append((A + B) / 2 + (a - (A + B) / 2) * (r.uniform(-.1, .55) if c > chip * .5 else .45)); out.append(B)
        nn = np.array([-e1[1], e1[0]]) / L1
        for t in np.linspace(0, 1, n + 2)[1:-1]:
            q = a + e1 * t
            if np.linalg.norm(q - a) > c1 * 1.2 and np.linalg.norm(q - b) > c1 * 1.2:
                out.append(q + nn * abs(r.normal(0, wob)) + (nn * wob * 3.2 if r.random() < .06 else 0))
    return np.array(out)


def floor(cam, light, at=AT_LK, seed=5, palette='dawn'):
    """the gallery floor: hand-cut flagstones round the lantern, each its own stone and pigment, worn at the edges,
    strokes laid along the stone; the sun comes in low past the lantern, which throws a long violet shadow across
    the floor; lichen in the damp ring by the rail.  Plus the slab's outer edge."""
    AT = at; ZD = at[2] + lh.Z_DECK
    pal = lh.PAL[palette] if isinstance(palette, str) else palette; st = pal['stone']
    r = np.random.default_rng(seed)
    Lt = light / np.linalg.norm(light)
    sh = Lt[:2] / np.linalg.norm(Lt[:2])
    def P3(u, v, rm):                     # (arc length at radius rm, radius) -> world
        a = u / rm
        return np.stack([AT[0] + v * np.cos(a), AT[1] + v * np.sin(a), np.full(np.shape(v), ZD)], -1)
    def shade_at(Q):
        """sunlit 1 .. in the lantern's shadow 0 (a horizontal ray toward the sun passing the lantern wall)"""
        rel = Q[..., :2] - np.array(AT[:2]); t = -(rel @ sh)
        d = np.abs(rel[..., 0] * sh[1] - rel[..., 1] * sh[0])
        return np.where((t > 0) & (d < 1.62), smooth(1.45, 1.75, d), 1.0)
    c = Cel(W, H)
    lab = np.zeros((H, W), np.int32)
    blocks = []
    # the joints: one dark wash under the whole floor
    az = np.radians(np.arange(-180, 181, 2.))
    for a0, a1 in zip(az[:-1], az[1:]):
        q = np.array([[AT[0] + rr * math.cos(aa), AT[1] + rr * math.sin(aa), ZD] for rr, aa in ((1.6, a0), (1.6, a1), (lh.R_DECK, a1), (lh.R_DECK, a0))])
        if (cam.cam(q)[..., 2] < .25).any(): continue
        c.fill(cam.project(q)[0], plants_pick(st, .24) * np.array([.98, .96, 1.0], f32))
    k = 0
    for (r0, r1, wr) in ((1.6, 2.22, (.42, .66)), (2.22, lh.R_DECK, (.5, .82))):
        rm = (r0 + r1) / 2; U = 2 * math.pi * rm
        u = r.uniform(0, .3)
        while u < U - .1:
            wdt = r.uniform(*wr); u1 = min(U, u + wdt)
            if U - u1 < .2: u1 = U
            o = cut(u, u1, r0, r1, r, gap=.018, chip=.07, wob=.008)
            Q = P3(o[:, 0], o[:, 1], rm)
            zc = cam.cam(Q)[..., 2]
            if (zc > .25).all():
                S, _ = cam.project(Q)
                if S[:, 0].max() > -40 and S[:, 0].min() < W + 40 and S[:, 1].max() > -40 and S[:, 1].min() < H + 40:
                    ctr = P3(np.array([(u + u1) / 2]), np.array([rm]), rm)[0]
                    lit = float(shade_at(ctr))
                    v = .64 + r.normal(0, .085) - .10 * float(smooth(2.0, 1.6, rm)) - .05 * float(smooth(2.6, 2.95, rm))
                    v = v - .22 * (1 - lit)
                    col = plants_pick(st, v)
                    col = col * (np.array([1.045, 1.0, .94], f32) * lit + np.array([.96, .95, 1.06], f32) * (1 - lit))
                    q_ = r.random()
                    if q_ < .18: col = col * np.array([1.05, 1.0, .93], f32)          # ochre flags
                    elif q_ < .34: col = col * np.array([.96, .96, 1.05], f32)        # lavender flags
                    k += 1
                    c.fill(S, np.clip(col, 0, 1))
                    cv2.fillPoly(lab, [np.round(S * 8).astype(np.int32)], k, cv2.LINE_8, 3)
                    ta = P3(np.array([u, u1]), np.array([rm, rm]), rm); tp, _ = cam.project(ta)
                    blocks.append((S, np.clip(col, 0, 1), math.atan2(*(tp[1] - tp[0])[::-1]), lit, k, (u, u1, r0, r1, rm)))
            u = u1
    rgba = c.rgba()
    al = rgba[..., 3]
    cv = Canvas(H, W, img=rgba[..., :3] / np.maximum(al[..., None], 1e-4), layer=True); cv.a = al.copy()
    # strokes along each stone, its worn arrises, lichen, cracks
    for (S, col, an, lit, kk, (u, u1, r0, r1, rm)) in blocks:
        mn, mx = S.min(0), S.max(0); sz = mx - mn
        th = max(2., min(sz) * .09)
        n = int(min(220, max(6, sz[0] * sz[1] / (th * th * 16))))
        x = r.uniform(mn[0], mx[0], n); y = r.uniform(mn[1], mx[1], n)
        sd2 = np.array([1., -.3]) / 1.044
        tg = ((x - (mn[0] + mx[0]) / 2) * sd2[0] + (y - (mn[1] + mx[1]) / 2) * sd2[1]) / (np.hypot(*sz) * .5 + 1)
        cc = jit_color(np.repeat(col[None], n, 0) * (1 + (.14 * tg * lit + r.normal(0, .03, n))[:, None]).astype(f32), r, .008, .02, .03)
        cv.strokes(arcs(x, y, an + r.normal(0, .12, n), th * r.uniform(2.5, 7, n), r.normal(0, .15, n)), th * r.uniform(.5, 1.1, n), np.clip(cc, 0, 1),
                   r.uniform(.35, .8, n), r.uniform(0, .5, n), seed=kk, lab=lab, LAB=kk, bristle=.05)
        # arrises: the edge toward the sun catches it, the far edge is a dark line
        hi = np.clip(col * 1.2 + .06, 0, 1); lo = col * .62 + np.array([-.01, -.02, .03], f32)
        ctr = S.mean(0)
        for j in range(len(S)):
            p0, p1 = S[j], S[(j + 1) % len(S)]; e = p1 - p0; Lq = np.hypot(*e)
            if Lq < 3 or r.random() < .2: continue
            nn = np.array([e[1], -e[0]]) / Lq
            if nn @ ((p0 + p1) / 2 - ctr) < 0: nn = -nn
            s_ = nn @ np.array([.6, -.8]) * (.4 + .6 * lit)
            if abs(s_) < .15: continue
            wdt = np.clip(min(sz) * .03, .8, 3.5)
            A = p0 - nn * wdt * .7; B = p1 - nn * wdt * .7
            if s_ < 0:      # the undercut on the shade side: a soft violet band inside the flag
                A2 = p0 - nn * wdt * 2.2; B2 = p1 - nn * wdt * 2.2
                cv.strokes(np.stack([A2 + (B2 - A2) * t for t in (0, .33, .66, 1)])[None], wdt * 2.4, np.clip(lo * 1.1, 0, 1), .32 * min(1, -s_ * 1.5), .3,
                           seed=kk * 11 + j, shape='flat', lab=lab, LAB=kk, bristle=.04)
            cv.strokes(np.stack([A + (B - A) * t for t in (0, .33, .66, 1)])[None], wdt * r.uniform(.6, 1.1), np.clip(hi if s_ > 0 else lo, 0, 1),
                       min(1, abs(s_)) * r.uniform(.5, .9), r.uniform(0, .4), seed=kk * 7 + j, shape='round', lab=lab, LAB=kk, bristle=.04)
        if rm > 2.5 and r.random() < .45:          # lichen in the damp ring by the rail
            cx, cy = S[r.integers(len(S))] * .4 + ctr * .6
            rad = min(sz) * r.uniform(.12, .3)
            m = 22; aa = r.uniform(0, 2 * math.pi, m); qq = np.sqrt(r.uniform(.12, 1, m))
            px = cx + np.cos(aa) * rad * qq; py = cy + np.sin(aa) * rad * .55 * qq
            cols = np.stack([rgb(h) for h in ('#c8a870', '#b9a765', '#a7a58a', '#d4b884')])[r.integers(0, 4, m)]
            cv.strokes(arcs(px, py, r.uniform(0, 3.1, m), rad * r.uniform(.1, .3, m), r.normal(0, .8, m)), np.maximum(.6, rad * r.uniform(.05, .14, m)),
                       jit_color(cols, r, .01, .03, .04), r.uniform(.3, .75, m), .2, seed=kk + 900, lab=lab, LAB=kk)
        if r.random() < .22:                       # a crack
            a0 = S[r.integers(len(S))]; b0 = ctr + (ctr - a0) * r.uniform(-.2, .5)
            n_ = 6; nn = np.array([-(b0 - a0)[1], (b0 - a0)[0]]) / (np.hypot(*(b0 - a0)) + 1e-6)
            pts = np.array([a0 + (b0 - a0) * t + nn * r.normal(0, 3) * (0 < t < 1) for t in np.linspace(0, 1, n_)])
            cv.strokes(pts[None, ::max(1, n_ // 5)][:, :5] if False else pts[None, :5], max(.6, min(sz) * .012), col * .6, .7, 0, seed=kk + 1300, shape='taper', lab=lab, LAB=kk)
    # the long violet shadow of the lantern across the floor, and the sun's warmth beside it, as one soft wash
    ys, xs = np.mgrid[0:H, 0:W].astype(f32)
    G = np.zeros((H, W), f32)
    for (S, col, an, lit, kk, _) in blocks:
        cv2.fillPoly(G, [np.round(S * 8).astype(np.int32)], float(lit), cv2.LINE_8, 3)
    G = cv2.GaussianBlur(G, (0, 0), 6)
    img = cv.img * (1 + .04 * (G[..., None] - .5))
    L = np.dstack([img * cv.a[..., None], cv.a])
    # the slab's outer edge, seen from just above: a band below the rim, lit by the low sun
    c = Cel(W, H)
    az = np.arange(-180, 181, 2.)
    bv = r.normal(0, .035, 60)                    # the edge is dressed stone: one value per block (8 degrees, ~.4 m)
    for a0, a1 in zip(az[:-1], az[1:]):
        q = np.vstack([ring(at, [a0, a1], lh.R_DECK, ZD), ring(at, [a1, a0], lh.R_DECK, ZD - .26)])
        if (cam.cam(q)[..., 2] < .2).any(): continue
        nrm = np.array([math.cos(math.radians(a0 + 1)), math.sin(math.radians(a0 + 1)), 0])
        if (cam.eye - q.mean(0)) @ nrm <= 0: continue
        v = .3 + .55 * max(0., float(nrm @ Lt)) + bv[int((a0 + 180) // 8) % 60]
        c.fill(cam.project(q)[0], plants_pick(st, v + r.normal(0, .008)))
    for a in np.arange(-180, 180, 8.) + 1.:        # the joints between the blocks, a weathered drip under the lip
        q = np.vstack([ring(at, [a], lh.R_DECK + .004, ZD - .01), ring(at, [a], lh.R_DECK + .004, ZD - .25)])
        nrm = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
        if (cam.cam(q)[..., 2] < .2).any() or (cam.eye - q.mean(0)) @ nrm <= .3: continue
        v = .3 + .55 * max(0., float(nrm @ Lt))
        c.line(cam.project(q)[0], max(.8, float(cam.scale(q[0])) * .012), plants_pick(st, v - .2), (.1, .1), .3, seed=int(a) + 900, alpha=.6)
    for a in r.uniform(-180, 180, 40):
        q = np.vstack([ring(at, [a], lh.R_DECK + .004, ZD - .02), ring(at, [a + r.normal(0, .3)], lh.R_DECK + .004, ZD - r.uniform(.12, .25))])
        nrm = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
        if (cam.cam(q)[..., 2] < .2).any() or (cam.eye - q.mean(0)) @ nrm <= .3: continue
        c.line(cam.project(q)[0], max(.8, float(cam.scale(q[0])) * r.uniform(.02, .05)), mix(plants_pick(st, .3), rgb(pal['grime']), .5), (.05, .8), .4,
               seed=int(a * 10) + 1900, alpha=r.uniform(.15, .3))
    for a0, a1 in zip(az[:-1:3], az[3::3]):          # the worn lip catches the sun
        q = ring(at, np.linspace(a0, a1, 4), lh.R_DECK, ZD + .005)
        if (cam.cam(q)[..., 2] < .2).any() or r.random() < .2: continue
        nrm = np.array([math.cos(math.radians(a0)), math.sin(math.radians(a0)), 0])
        if (cam.eye - q.mean(0)) @ nrm <= 0: continue
        c.line(cam.project(q)[0], max(1., float(cam.scale(q[1])) * .02), mix(plants_pick(st, .9), rgb('#ffe8c8'), .3), (.2, .2), .3, seed=int(a0) + 500, alpha=.7 * max(0., float(nrm @ Lt)) + .2)
    E = c.layer()
    return over4(L, E)


def plants_pick(pal, v):
    from lp import plants
    return plants.pick(pal, np.array([float(np.clip(v, 0, 1))]))[0]


def railing(cam, light, part='front', at=AT_LK, oaz=OAZ_LK, palette='dawn', lean_rail=1, lean_half=14., hi_col='#ffe2b8'):
    """the gallery railing of lighthouse.paint_tower, close: NPOST round iron posts and the four rails of lh.Z_RAIL at
    lh.R_RAIL, in its proportions (posts POST_W, rails RAIL_W, top rail TOP_W), steady ink with a sunlit edge.
    part='back': the far half (laid under the lantern, which hides what is behind it); 'front': the near half except
    the low rail in front of the otter; 'lean': that low rail alone (drawn under its forearms)"""
    AT = at; ZD = at[2] + lh.Z_DECK
    phc = math.atan2(cam.eye[1] - at[1], cam.eye[0] - at[0])
    _front = lambda az: math.cos(math.radians(az) - phc) >= 0
    pal = lh.PAL[palette] if isinstance(palette, str) else palette
    iron, hi = rgb(pal['iron']), mix(rgb(pal['iron_hi']), rgb(hi_col), .35)
    Lt = light / np.linalg.norm(light)
    c = Cel(W, H)
    def seg(a, b, wm, col, alpha=1., taper=(0, 0)):
        s = cam.clip_seg(a, b)
        if s is None: return
        if np.abs(s).max() > 2e4: return
        w = max(.8, float(cam.scale((a + b) / 2)) * wm)
        c.line(s, w, col, taper, .04, tremor=.05, alpha=alpha)
    want = lambda az: (not _front(az)) if part == 'back' else _front(az)
    if part != 'lean':
        pa = sorted(post_az(), key=lambda az: -np.linalg.norm(ring(at, az, lh.R_RAIL, ZD)[0] - cam.eye))
        for az in pa:
            if not want(az): continue
            b = ring(at, az, lh.R_RAIL, ZD)[0]; t = ring(at, az, lh.R_RAIL, AT[2] + lh.Z_RAIL[-1])[0]
            seg(b, t, POST_W, iron)
            lv = np.array([math.cos(math.radians(az)), math.sin(math.radians(az)), 0]) @ Lt
            if lv > -.2 and part == 'front':
                side = np.cross(cam.R[2], [0, 0, 1.]); side /= np.linalg.norm(side) + 1e-9
                sgn = 1 if side @ light > 0 else -1
                seg(b + side * POST_W * .3 * sgn, t + side * POST_W * .3 * sgn, POST_W * .3, hi, .6)
    for zr in lh.Z_RAIL:
        az = np.arange(-180, 181, 1.5)
        P = ring(at, az, lh.R_RAIL, AT[2] + zr)
        dd = np.linalg.norm(P - cam.eye, axis=-1)
        for i in np.argsort(-dd[:-1]):
            am = az[i] + .75
            if not (part == 'lean' or want(am)): continue
            near_otter = oaz is not None and zr == lh.Z_RAIL[lean_rail] and abs(((am - oaz + 180) % 360) - 180) < lean_half
            if near_otter != (part == 'lean'): continue
            top = zr == lh.Z_RAIL[-1]
            seg(P[i], P[i + 1], TOP_W if top else RAIL_W, iron)
            if top: seg(P[i] + [0, 0, TOP_W * .3], P[i + 1] + [0, 0, TOP_W * .3], TOP_W * .35, hi, .6 if part != 'back' else .35)
    return c.layer()


def post_shadows(cam, sd, at=AT_LK):
    AT = at; ZD = at[2] + lh.Z_DECK
    """the low sun lays the posts' shadows long across the floor"""
    sh = sd[:2] / np.linalg.norm(sd[:2]); el = math.atan2(sd[2], np.linalg.norm(sd[:2]))
    Ls = min(7., (lh.Z_RAIL[-1] - lh.Z_DECK) / math.tan(max(el, .02)))
    cv = Canvas(H, W, layer=True, color='#000000')
    P = []; WD = []
    for k in range(36):
        az = -math.pi + 2 * math.pi * (k + .5) / 36
        B = np.array([AT[0] + lh.R_RAIL * math.cos(az), AT[1] + lh.R_RAIL * math.sin(az)])
        ss = np.linspace(0, Ls, 80)
        Q = B[None] - sh[None] * ss[:, None]
        rr = np.hypot(Q[:, 0] - AT[0], Q[:, 1] - AT[1])
        ok = (rr > 1.62) & (rr < lh.R_DECK - .03)
        if ok.sum() < 4: continue
        i0 = int(np.argmax(ok)); i1 = i0 + (int(np.argmin(ok[i0:])) if not ok[i0:].all() else len(ok) - i0)
        Q = Q[i0:i1]
        if len(Q) < 4: continue
        idx = np.linspace(0, len(Q) - 1, 6).astype(int)
        S, z = cam.project(np.c_[Q[idx], np.full(6, ZD + .005)])
        if (z < .3).any() or np.abs(S).max() > 2e4: continue
        P.append(S); WD.append(float(cam.f / z.mean()) * .03)
    if P:
        cv.strokes(np.array(P, f32), np.array(WD), np.zeros(3, f32), op=.9, seed=4, shape='flat', bristle=.03)
    return cv2.GaussianBlur(cv.a, (0, 0), 1.0)
