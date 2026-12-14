"""The Red Scarf: the afternoon and sunset sea and sky seen from the lighthouse gallery (and from far off, s11, s17).
Owned by the tower lane.

The far sea is laid in long horizontal gouache strokes, row on row: thin, short and close-packed toward the horizon,
broad and loose near; each stroke its own tone of the swell (lit face, trough), the whole getting lighter and cooler
with distance into a haze band.  The whitecaps are dabbed one by one (each its own size and life) and drift with the
wind; the sun's glitter is a field of small dry flicks along its reflection, each twinkling on its own phase.
No stripes, no repeated waveform, no pixel noise.

  pal = PAL['day' | 'golden' | 'sunset']
  sky = sky_plate(h, w, hz, sun_xy, pal, seed, clouds=[...])          # straight rgb
  sea, info = sea_plate(cam, pal, sun_dir, seed)                       # straight rgb (sky where no sea) + maps
  fx = SeaFX(cam, pal, sun_dir, wind, seed)                            # per-frame glitter and whitecaps
  img = fx.draw(img, f, ox=0, oy=0)
"""
import math
import numpy as np, cv2
from lp import W, H, comp, clouds
from lp.paint import f32, rgb, mix, ramp, smooth, fbm, grid, repaint, mottle, Canvas, arcs, jit_color
from lp.cam import Camera3D

FPS = 24

# colour script (CONTRACT.md): s10-s16 afternoon, s16 toward gold against the light, s17-s18 sunset
PAL = {
    'day': dict(sky=[(0, '#6f9ccc'), (.45, '#94b6d8'), (.8, '#bcd0e4'), (1, '#dce6ee')],
                cloud=('#f6f4f0', '#dcdee6', '#c0c6d8', '#9aa4c0'), cloud_mist='#dce2ec', strata=('#eef0f2', '#d6dce8', '#c8d2e2'),
                sea_near='#355f88', sea_mid='#4c78a0', sea_far='#7ea2c0', haze='#c4d4e2',
                lit='#8cb0cc', trough='#2e4c78', foam='#f0f6ff', glint='#fffaf0', sun='#fffaf0', glow='#fff4e0'),
    'golden': dict(sky=[(0, '#b49298'), (.25, '#d6a08a'), (.55, '#e4a67a'), (.8, '#ecba82'), (1, '#f4d09a')], glow_r=1500., glow_amt=.40,
                   cloud=('#ffe6bc', '#e8ae86', '#bc7e80', '#86688a'), cloud_mist='#eab88e', strata=('#ffe0ac', '#f2b886', '#dc9a7a'),
                   sea_near='#5e5a84', sea_mid='#86788e', sea_far='#d0a088', haze='#ecb888',
                   lit='#eab88c', trough='#4a4a74', foam='#fff0d4', glint='#fff0c8', sun='#fff4d0', glow='#ffd28a',
                   sheen_sv=.42, sheen_sh=.10, sky_refl=.18),
    'sunset': dict(sky=[(0, '#5e5a90'), (.38, '#a86e98'), (.72, '#e08a78'), (1, '#f0b070')],
                   cloud=('#ffd8a8', '#f0a888', '#c07a8c', '#7a6290'), cloud_mist='#e0a08c', strata=('#ffcc98', '#f0a080', '#d08a88'),
                   sea_near='#6a5286', sea_mid='#7e628e', sea_far='#a8789a', haze='#e8a088',
                   lit='#d49aa0', trough='#4a3866', foam='#ffe8d0', glint='#ffd8a0', sun='#fff0c0', glow='#ffd8a0',
                   sheen_sv=.55, sheen_sh=.085, sky_refl=.22),
}


def _glow(img, cx, cy, r, col, amt=1.0, power=2.0):
    """comp.glow for a plate of any size"""
    h, w = img.shape[:2]
    y = np.arange(h, dtype=f32)[:, None]; x = np.arange(w, dtype=f32)[None]
    g = np.exp(-(np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / r) ** power).astype(f32)
    return comp.screen(img, g[..., None] * (rgb(col) if isinstance(col, str) else col) * amt)


def _refl(rf, md, sh, sv):
    """sun glitter lobe: how close a reflected ray is to the sun direction md (azimuth width sh, elevation sv)"""
    az = np.arctan2(rf[..., 0], rf[..., 1]) - math.atan2(md[0], md[1])
    az = (az + np.pi) % (2 * np.pi) - np.pi
    el = np.arctan2(rf[..., 2], np.hypot(rf[..., 0], rf[..., 1])) - math.atan2(md[2], math.hypot(md[0], md[1]))
    return np.exp(-(az / sh) ** 2 - (el / sv) ** 2).astype(f32)


def sun_dir(az_deg, alt):
    """world direction toward the sun: azimuth (deg, counter-clockwise from +X) and altitude (rad)"""
    a = math.radians(az_deg)
    return np.array([math.cos(a) * math.cos(alt), math.sin(a) * math.cos(alt), math.sin(alt)])


def horizon_y(cam, x=None):
    """screen y of the sea horizon (level camera direction at infinity; the dip from 20 m up is ~3 px)"""
    fh = cam.R[2][:2] / (np.linalg.norm(cam.R[2][:2]) + 1e-9)
    p, _ = cam.project(cam.eye + np.r_[fh, -.0026] * 1e6)
    return float(p[1])


# ------------------------------------------------------------------ sky
def sky_plate(h, w, hz, sun_xy, pal, seed=1, banks=(), strata=True, sun_disc=True, sun_r=40., oy=0):
    """the sky down to the horizon at y=hz (plate rows; oy shifts everything for a plate taller than the frame).
    banks: [(x, base, width, height, seed)] cumulus banks, lit from the sun's side"""
    P = PAL[pal] if isinstance(pal, str) else pal
    y = np.arange(h, dtype=f32)[:, None]; x = np.arange(w, dtype=f32)[None]
    t = np.clip((y + 1) / max(hz + 1, 1), 0, 1)
    base = ramp(np.broadcast_to(t, (h, w)), P['sky'])
    sx, sy = sun_xy
    d = np.sqrt((x - sx) ** 2 + ((y - sy) * 1.4) ** 2)
    base = base + (np.exp(-(d / P.get('glow_r', 900.)) ** 1.3) * P.get('glow_amt', .30))[..., None] * (rgb(P['glow']) - base)
    base = base + (np.exp(-(d / 200.) ** 2) * .25)[..., None] * (rgb(P['sun']) - base)
    # the wash is never one smooth gradient: broad uneven passes of the brush, a little warmer here, cooler there
    wv = fbm(h, w, (520, 210, 80), (1, .5, .25), seed + 2, aspect=2.5)
    base = base * (1 + .03 * wv[..., None]) + (.012 * fbm(h, w, (700, 260), (1, .5), seed + 4))[..., None] * np.array([1, .3, -1], f32)
    ang = fbm(h, w, (300, 110), (1, .4), seed + 3) * .08
    out = repaint(base, (70, 34, 16), seed=seed + 6, angle=ang, thr=(0, .003, .004), density=.9, aspect=5.0, jit=(.003, .008, .010), op=.55, dry=.25, curve=.14, bristle=.03)
    out = mottle(out, .007, seed + 5, .002, scales=(120, 40, 12))
    if sun_disc and -200 < sx < w + 200 and -200 < sy < h + 200:
        out = _glow(out, sx, sy, sun_r * 5, P['glow'], .35, 2.0)
    lx = -1.0 if sx < w / 2 else 1.0
    back = pal in ('golden', 'sunset') if isinstance(pal, str) else False
    light = (lx * .75, -.25, -.35) if back else (lx * .7, -.45, .5)
    S = clouds.Sky(h, w, out, light=light, seed=seed + 30)
    T = clouds.tones(*P['cloud'])
    for b in banks:
        (bx, bb, bw, bh, sd), kw = b[:5], (b[5] if len(b) > 5 else {})
        kw = dict(dict(tiers=3, levels=3, n=7, pool=.35, lit=.26, soft=.6, detail=.9), **kw)
        if back: kw.setdefault('rim', P['sun']); kw.setdefault('rim_amt', .9)
        S.bank(bx, bb, bw, bh, T, P['cloud_mist'], seed=sd, **kw)
    if strata:
        S.strata(hz - 34, hz - 6, 16, list(P['strata']), seed=seed + 13, x=(0, w), w=(.05, .22), th=(1.2, 3.2), op=(.3, .6))
        S.strata(max(10, hz * .15), hz * .7, 7, list(P['strata']), seed=seed + 14, x=(0, w), w=(.08, .3), th=(1.5, 4.0), op=(.18, .4), power=1.0)
    out = S.paint(seed + 5)
    if sun_disc and -200 < sx < w + 200 and -200 < sy < h + 200:
        # the disc: a slightly irregular round of thick white paint, its edge lost in the glare
        r = np.random.default_rng(seed + 77)
        tt = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        rr = sun_r * (1 + .03 * np.sin(3 * tt + r.uniform(0, 6)) + .02 * np.sin(5 * tt + r.uniform(0, 6)))
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.c_[sx + rr * np.cos(tt), sy + rr * np.sin(tt)] * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
        a = cv2.GaussianBlur(m.astype(f32) / 255, (0, 0), 1.6)[..., None]
        out = out * (1 - a) + rgb(P['sun']) * a
        out = _glow(out, sx, sy, sun_r * 2.2, P['sun'], .35, 2.0)
    return np.clip(out, 0, 1).astype(f32)


# ------------------------------------------------------------------ sea
def _plane(cam):
    """per pixel: horizontal distance D from the eye to the sea point, the lateral coordinate X, the screen-space
    metres-per-pixel along the view (foreshortening); NaN-free (1e6 above the horizon)"""
    fh = cam.R[2][:2] / (np.linalg.norm(cam.R[2][:2]) + 1e-9)
    rh = np.array([fh[1], -fh[0]])
    X, D, t = cam.uv((cam.eye[0], cam.eye[1], 0.), (rh[0], rh[1], 0.), (fh[0], fh[1], 0.))
    ok = t > 0
    return np.where(ok, D, 1e6).astype(f32), np.where(ok, X, 0).astype(f32), ok, fh, rh


def sea_plate(cam, pal, sd, seed=7, density=1.0, sky=None):
    """the sea seen through cam: base wash by distance + rows of long horizontal strokes + the sun's sheen.
    -> rgb (sky where no sea, if given), dict(D=distance map, ok=sea mask, sheen)"""
    P = PAL[pal] if isinstance(pal, str) else pal
    h, w = cam.h, cam.w
    D, X, ok, fh, rh = _plane(cam)
    hgt = cam.eye[2]
    q = np.clip(np.log(np.maximum(D, 1.)) / math.log(9000.), 0, 1)          # 0 near .. 1 at the horizon
    base = ramp(q, [(0, P['sea_near']), (.45, P['sea_near']), (.62, P['sea_mid']), (.82, P['sea_far']), (.93, P['haze']), (1, P['haze'])])
    d = cam.rays(); d /= np.linalg.norm(d, axis=-1, keepdims=True)
    rf = d * np.array([1, 1, -1], f32)
    sheen = _refl(rf, sd, P.get('sheen_sh', .10), P.get('sheen_sv', .22)) * ok
    base = base + (sheen * .55)[..., None] * (rgb(P['glint']) - base)
    # a little sky in the far water
    base = base + (smooth(.75, 1., q) * P.get('sky_refl', .12))[..., None] * (rgb(P['sky'][-1][1]) - base)
    r = np.random.default_rng(seed)
    cv = Canvas(h, w, img=base.copy())
    ys = np.nonzero(ok.any(1))[0]
    if len(ys):
        y0 = int(ys.min())
        # strokes: sample screen rows with a bias to the far water (it needs the finest, densest marks)
        n = int(9000 * density)
        u = r.uniform(0, 1, n)
        yy = y0 + 1 + (h - y0 - 1) * u ** 1.6
        xx = r.uniform(-60, w + 60, n)
        iy = np.clip(yy.astype(int), 0, h - 1); ix = np.clip(xx.astype(int), 0, w - 1)
        keep = ok[iy, ix]
        yy, xx, iy, ix = yy[keep], xx[keep], iy[keep], ix[keep]
        Dk = D[iy, ix]
        z = np.maximum(Dk, 1.)
        px_m = cam.f / np.hypot(z, hgt)                       # px per metre across the view at that distance
        dep = np.arctan2(hgt, z)                               # how steeply we look down: rows squash with it
        Lw = r.uniform(4, 18, len(yy)) * (1 + .5 * (r.random(len(yy)) < .25))      # metres of swell along a stroke
        L = np.clip(Lw * px_m, 6, 340)
        th = np.clip(Lw * .12 * px_m * np.sin(dep) * r.uniform(.6, 1.4, len(yy)), .5, 14)
        kind = r.random(len(yy))
        bc = base[iy, ix]
        col = np.where((kind < .42)[:, None], mix(bc, rgb(P['lit']), .28 + .2 * sheen[iy, ix, None]),
                       np.where((kind < .80)[:, None], mix(bc, rgb(P['trough']), .22), bc * (1 + r.normal(0, .03, len(yy)))[:, None]))
        col = jit_color(np.clip(col, 0, 1).astype(f32), r, .004, .02, .02)
        ang = r.normal(0, .015, len(yy))
        Pp = arcs(xx, yy, ang, L, r.normal(0, .05, len(yy)), K=5)
        # a slight sag along the stroke (a swell's back), more near
        sag = (np.linspace(-1, 1, 5) ** 2 - .5)[None] * th[:, None] * r.normal(0, .5, len(yy))[:, None]
        Pp[..., 1] += sag
        order = np.argsort(-Dk)                                 # far first, near over it
        op = r.uniform(.35, .75, len(yy))
        cv.strokes(Pp[order], th[order], col[order], op=op[order], dry=r.uniform(.1, .45, len(yy))[order], seed=seed + 1, shape='round', bristle=.04)
    out = cv.img
    out = mottle(out, .006, seed + 9, .002, scales=(90, 30, 9))
    if sky is not None:
        m = cv2.GaussianBlur(ok.astype(f32), (0, 0), .7)[..., None]
        out = sky * (1 - m) + out * m
    return np.clip(out, 0, 1).astype(f32), dict(D=D, ok=ok, sheen=sheen.astype(f32))


class SeaFX:
    """per-frame life on the sea: whitecaps dabbed one by one (each with its own size, birth and life, drifting
    downwind) and the sun's glitter (small dry flicks along the reflection, twinkling on two's).  World positions are
    sampled once; a frame only projects and paints the live ones."""

    def __init__(self, cam, pal, sd, wind, seed=11, caps=1600, glints=9000, dmax=3000., ox=0, oy=0, cap_k=1.0):
        P = PAL[pal] if isinstance(pal, str) else pal
        self.P = P; self.cam = cam
        r = np.random.default_rng(seed)
        fh = cam.R[2][:2] / (np.linalg.norm(cam.R[2][:2]) + 1e-9); rh = np.array([fh[1], -fh[0]])
        self.fh, self.rh = fh, rh
        hgt = cam.eye[2]
        hf = math.tan(math.atan2(cam.w * .5, cam.f) + .15)
        # whitecaps: denser near (in world they are uniform; on screen the far ones are tiny and many)
        m = int(caps * cap_k)
        Dw = 25 + (dmax - 25) * r.uniform(0, 1, m) ** 2.2
        Xw = r.uniform(-1, 1, m) * Dw * hf
        self.cap = dict(D=Dw, X=Xw, size=r.uniform(.4, 2.2, m) * (1 + (r.random(m) < .1) * 1.5), life=r.uniform(1.2, 3.2, m),
                        t0=r.uniform(0, 4, m), per=r.uniform(3.5, 7.5, m), ang=r.normal(0, .25, m), seed=r.integers(0, 1 << 20, m))
        # the wind's drift on the water: screen right->left means world -rh
        dx = float(wind[0]); st = float(wind[2])
        self.drift = np.array(rh) * dx * (1.2 + 2.0 * st)      # m/s along the surface
        # glitter: samples where the reflected view ray meets the sun
        g = int(glints)
        Dg = 12 + 6000 * r.uniform(0, 1, g) ** 2.6
        sh = sd[:2] / (np.linalg.norm(sd[:2]) + 1e-9)
        a0 = math.atan2(sh @ rh, sh @ fh)
        Xg = Dg * math.tan(np.clip(a0, -1.2, 1.2)) + r.normal(0, 1, g) * (2 + Dg * .14)
        Q = np.c_[cam.eye[0] + fh[0] * Dg + rh[0] * Xg, cam.eye[1] + fh[1] * Dg + rh[1] * Xg, np.zeros(g)]
        dv = Q - cam.eye; dv /= np.linalg.norm(dv, axis=-1, keepdims=True)
        pr = _refl(dv * np.array([1, 1, -1]), sd, P.get('sheen_sh', .10) * .9, P.get('sheen_sv', .22) * .9)
        keep = r.random(g) < pr * 1.4
        Q = Q[keep]
        xy, z = cam.project(Q)
        ok = (z > 1) & (xy[:, 0] > -30) & (xy[:, 0] < cam.w + 30) & (xy[:, 1] > 0) & (xy[:, 1] < cam.h + 10)
        xy, z = xy[ok], z[ok]
        s = cam.f / z
        n = len(xy)
        self.gl = dict(xy=(xy + np.array([ox, oy])).astype(f32), L=np.clip(s * r.uniform(.3, 2.4, n) ** 1.3, 1.5, 44).astype(f32),
                       w=np.clip(s * r.uniform(.03, .11, n), .4, 2.6).astype(f32), ph=r.uniform(0, 1, n).astype(f32),
                       rate=r.uniform(.3, .9, n).astype(f32), b=r.uniform(.4, 1., n).astype(f32),
                       ang=r.normal(0, .05, n).astype(f32), bend=r.normal(0, .12, n).astype(f32))
        self.ox, self.oy = ox, oy

    def _caps(self, img, f, mask=None):
        d = (f // 2) * 2; t = d / FPS
        C = self.cap; cam = self.cam
        age = (t - C['t0']) % C['per']
        live = age < C['life']
        if not live.any(): return img
        a = age[live] / C['life'][live]
        k = np.where(a < .15, a / .15, (1 - a) / .85) ** 1.2         # a quick bloom, a slow thinning
        Dw = C['D'][live]; Xw = C['X'][live]
        cyc = np.floor((t - C['t0'][live]) / C['per'][live])         # each rebirth somewhere a little different
        Xw = Xw + (np.sin(cyc * 12.9898 + C['seed'][live]) * 3.0)
        Dw = Dw + (np.cos(cyc * 4.1414 + C['seed'][live]) * 3.0)
        pos = (self.cam.eye[:2] + self.fh[None] * Dw[:, None] + self.rh[None] * Xw[:, None] + self.drift[None] * age[live][:, None])
        Q = np.c_[pos, np.zeros(len(pos))]
        xy, z = cam.project(Q)
        ok = (z > 1) & (xy[:, 0] > -20) & (xy[:, 0] < cam.w + 20) & (xy[:, 1] > 0) & (xy[:, 1] < cam.h + 10)
        if not ok.any(): return img
        xy, z, k = xy[ok], z[ok], k[ok]
        sz = C['size'][live][ok]; an = C['ang'][live][ok]; sdd = C['seed'][live][ok]
        hgt = cam.eye[2]
        pxm = cam.f / np.hypot(z, hgt)
        dep = np.arctan2(hgt, z)
        L = np.clip(sz * pxm * (.6 + .4 * k), .8, 60)
        th = np.minimum(np.clip(sz * .35 * pxm * np.sin(dep) + .25 * L * np.sin(dep), .5, 10), np.maximum(L * np.clip(.8 * np.sin(dep), .05, .14), .5))   # wd is a half-width
        xy = xy + np.array([self.ox, self.oy])
        if mask is not None:
            iy = np.clip(xy[:, 1].astype(int), 0, mask.shape[0] - 1); ix = np.clip(xy[:, 0].astype(int), 0, mask.shape[1] - 1)
            k = k * mask[iy, ix]
        x0, y0 = int(max(0, xy[:, 0].min() - 70)), int(max(0, xy[:, 1].min() - 20))
        x1, y1 = int(min(img.shape[1], xy[:, 0].max() + 70)), int(min(img.shape[0], xy[:, 1].max() + 20))
        if x1 <= x0 or y1 <= y0: return img
        cv = Canvas(y1 - y0, x1 - x0, layer=True, color=self.P['foam'])
        # each cap: a main dab plus a smaller trailing flick downwind (the spray the wind tears off).  A cap close to
        # the eye is never one clean oval: it breaks into a few touches of uneven size along the crest
        big = L > 14
        mx, my, ma, mL, mt, mk, mb = [xy[~big, 0]], [xy[~big, 1]], [an[~big] * .2], [L[~big]], [th[~big]], [k[~big]], [(sdd[~big] % 7 - 3) * .08]
        if big.any():
            for j in range(4):
                u = ((sdd[big] * (j + 3) * 2654435761) % 1000) / 1000.
                v = ((sdd[big] * (j + 7) * 40503) % 1000) / 1000.
                keep = (j == 0) | (v > .25)
                mx.append((xy[big, 0] + (u - .5) * L[big] * 1.1)[keep]); my.append((xy[big, 1] + (v - .5) * th[big] * .8)[keep])
                ma.append((an[big] * .2 + (u - .5) * .3)[keep]); mL.append((L[big] * (.25 + .3 * v))[keep])
                mt.append((th[big] * (.45 + .4 * u))[keep]); mk.append((k[big] * (.6 + .4 * v))[keep]); mb.append(((u - .5) * .4)[keep])
        mx, my, ma, mL, mt, mk, mb = [np.concatenate(q) for q in (mx, my, ma, mL, mt, mk, mb)]
        mt = np.minimum(mt, np.maximum(mL * .12, .5))
        Pm = arcs(mx - x0, my - y0, ma, mL, mb, K=4)
        cv.strokes(Pm, mt, rgb(self.P['foam']), op=np.clip(mk * (.55 + .3 * ((np.arange(len(mk)) * 37) % 10) / 10.), 0, 1), dry=.55, seed=d + 3, shape='leaf', bristle=.07)
        sel = (sdd % 3 == 0) & (k > .3)
        if sel.any():
            dxs = np.sign(self.drift @ self.rh) * -1
            Pt = arcs(xy[sel, 0] - x0 - dxs * L[sel] * .7, xy[sel, 1] - y0 - th[sel] * .3, an[sel] * .2, L[sel] * .6, .1, K=4)
            cv.strokes(Pt, th[sel] * .5, rgb(self.P['foam']), op=np.clip(k[sel] * .45, 0, 1), dry=.6, seed=d + 5, shape='taper', bristle=.05)
        img[y0:y1, x0:x1] = comp.over(img[y0:y1, x0:x1], cv.layer())
        return img

    def _glitter(self, img, f, amt=1.0, mask=None):
        g = self.gl
        d = (f // 2) * 2; t = d / FPS
        if len(g['xy']) == 0: return img
        tw = np.clip(np.sin(2 * np.pi * (g['ph'] + t * g['rate'])), 0, 1) ** 2.5
        b = g['b'] * tw * amt
        if mask is not None:
            iy = np.clip(g['xy'][:, 1].astype(int), 0, mask.shape[0] - 1); ix = np.clip(g['xy'][:, 0].astype(int), 0, mask.shape[1] - 1)
            b = b * mask[iy, ix]
        on = b > .05
        if not on.any(): return img
        xy, L, w, an, bd = g['xy'][on], g['L'][on], g['w'][on], g['ang'][on], g['bend'][on]
        x0, y0 = int(max(0, xy[:, 0].min() - 50)), int(max(0, xy[:, 1].min() - 6))
        x1, y1 = int(min(img.shape[1], xy[:, 0].max() + 50)), int(min(img.shape[0], xy[:, 1].max() + 6))
        if x1 <= x0 or y1 <= y0: return img
        cv = Canvas(y1 - y0, x1 - x0, layer=True, color=self.P['glint'])
        Pg = arcs(xy[:, 0] - x0, xy[:, 1] - y0, an, L, bd, K=4)
        cv.strokes(Pg, w, rgb(self.P['glint']), op=np.clip(b[on], 0, 1), dry=.3, seed=d, shape='leaf', bristle=.04)
        img[y0:y1, x0:x1] = comp.over(img[y0:y1, x0:x1], cv.layer())
        return img

    def draw(self, img, f, glitter=1.0, caps=True, mask=None):
        if caps: img = self._caps(img, f, mask)
        if glitter > 0: img = self._glitter(img, f, glitter, mask)
        return img


# ------------------------------------------------------------------ the fishing boat coming home (shared boat.py)
def boat_pal(tod):
    """boat.PAL['dawn'] carried into this film's light: the same red-and-white boat, tinted by the hour"""
    import boat
    from lp.paint import mix as _mix
    base = boat.PAL['dawn']
    tint = dict(day=('#e8eef6', .18, '#3e4a6a'), golden=('#ffe0b0', .22, '#4a4466'), sunset=('#ffb890', .30, '#3a2e50'))[tod]
    out = {}
    for k_, v in base.items():
        c = rgb(v)
        c = _mix(c, rgb(tint[0]), tint[1] * (1.0 if k_ in ('strake', 'cabin', 'rim') else .5))
        if k_.endswith('_sh') or k_ in ('line', 'rail', 'metal'):
            c = _mix(c, rgb(tint[2]), .3)
        out[k_] = '#%02x%02x%02x' % tuple(int(round(float(x) * 255)) for x in np.clip(c, 0, 1))
    return out


class BoatRun:
    """the boat on a straight course from world (x, y) at t=0 to (x, y) at t=dur (s), right to left on screen (east to
    west, home to the island); its wake; a white puff of steam for each horn blast"""

    def __init__(self, cam, p0, p1, dur, tod, horns=(), seed=3, ox=0, oy=0, swell=.12):
        self.cam, self.p0, self.p1, self.dur, self.tod = cam, np.asarray(p0, float), np.asarray(p1, float), dur, tod
        self.horns, self.seed, self.ox, self.oy, self.swell = list(horns), seed, ox, oy, swell
        d = self.p1 - self.p0
        self.hdg = math.atan2(d[1], d[0])
        self.pal = boat_pal(tod)

    def at(self, t):
        return self.p0 + (self.p1 - self.p0) * (t / self.dur)

    def pose(self, t):
        import boat
        X, Y = self.at(t)
        sw = self.swell
        hf = lambda xs, ys: sw * np.sin(.35 * np.asarray(xs) + .5 * np.asarray(ys) + t * 1.3)
        p = boat.place(self.cam, X, Y, self.hdg, hf)
        p['x'] += self.ox; p['y'] += self.oy
        return p

    def px(self, f):
        """(x, y, scale) of the stern on screen at frame f (the flock follows it): stern = the wheelhouse end"""
        d = (f // 2) * 2
        p = self.pose(d / FPS)
        sx, sy = p['stern_px']
        return float(sx + self.ox), float(sy + self.oy), float(p['scale'])

    def wake(self, img, f):
        """the boat's wake: two spreading arms of broken foam and the churned water behind the stern, every mark its
        own length, tilt, weight and gap (no chain of equal ticks); the marks are tied to the water (each sits where
        the boat was `age` seconds ago), so they hold still and thin out instead of crawling"""
        cam = self.cam; d = (f // 2) * 2; t = d / FPS
        dx, dy = math.cos(self.hdg), math.sin(self.hdg); px_, py_ = -dy, dx
        # marks are laid at fixed moments of the run (world-tied): the k-th mark was dropped at time k*step
        step = .16
        k1 = int(math.floor(t / step))
        ks = np.arange(k1 - 40, k1 + 1)
        P = []; WD = []; OP = []
        for k in ks:
            t0 = k * step
            a = t - t0
            if a < .05 or a > 6.4: continue
            rk = np.random.default_rng((self.seed * 7919 + int(k) * 104729) & 0x7fffffff)
            X, Y = self.at(t0); X -= dx * 4.2; Y -= dy * 4.2
            for s in (-1, 1):
                if rk.random() < .45: continue                  # gaps: the arm is lace, not a rope
                off = s * (.7 + a * rk.uniform(.7, 1.15))
                cx, cy = X + px_ * off + dx * rk.normal(0, .5), Y + py_ * off + dy * rk.normal(0, .5)
                L = (.6 + a * .35) * rk.uniform(.4, 1.3)
                ang = self.hdg + math.pi + s * math.radians(rk.uniform(35, 75))
                q = np.array([[cx - math.cos(ang) * L * .5, cy - math.sin(ang) * L * .5, 0], [cx, cy, 0], [cx + math.cos(ang) * L * .5, cy + math.sin(ang) * L * .5, 0]])
                S, z = cam.project(q)
                if (z < 2).any(): continue
                bend = rk.normal(0, .15) * np.array([0, 1])
                P.append(np.vstack([S[0], (S[0] + S[1]) / 2 + bend * 2, S[1], (S[1] + S[2]) / 2 + bend, S[2]]) + np.array([self.ox, self.oy]))
                WD.append(max(.5, float(cam.f / z[1]) * rk.uniform(.08, .2)))
                OP.append(float(np.exp(-a / 2.6) * rk.uniform(.35, .8)))
            if a < 3.0 and rk.random() < .6:
                # the churn straight behind the stern: soft broken dabs, wider and fainter with age
                X2 = X - dx * .4 + px_ * rk.normal(0, .25 + a * .15); Y2 = Y - dy * .4 + py_ * rk.normal(0, .25 + a * .15)
                L = rk.uniform(.4, 1.1)
                q = np.array([[X2 - dx * L, Y2 - dy * L, 0], [X2, Y2, 0], [X2 + dx * L, Y2 + dy * L, 0]])
                S, z = cam.project(q)
                if (z < 2).any(): continue
                P.append(np.vstack([S[0], (S[0] + S[1]) / 2, S[1], (S[1] + S[2]) / 2, S[2]]) + np.array([self.ox, self.oy]))
                WD.append(max(.6, float(cam.f / z[1]) * rk.uniform(.15, .35)))
                OP.append(float(np.exp(-a / .9) * rk.uniform(.3, .6)))
        if not P: return img
        P = np.array(P, f32)
        x0, y0 = int(max(0, P[..., 0].min() - 10)), int(max(0, P[..., 1].min() - 10))
        x1, y1 = int(min(img.shape[1], P[..., 0].max() + 10)), int(min(img.shape[0], P[..., 1].max() + 10))
        if x1 <= x0 or y1 <= y0: return img
        col = PAL[self.tod]['foam']
        cv = Canvas(y1 - y0, x1 - x0, layer=True, color=col)
        cv.strokes(P - np.array([x0, y0], f32), np.array(WD), rgb(col), op=np.clip(np.array(OP), 0, 1), dry=.45, seed=7, shape='taper', bristle=.06)
        img[y0:y1, x0:x1] = comp.over(img[y0:y1, x0:x1], cv.layer())
        return img

    def draw(self, img, f, horn_t=None):
        import boat
        d = (f // 2) * 2; t = d / FPS
        img = self.wake(img, f)
        p = self.pose(t); p2 = self.pose(t - 2 / FPS)
        swing = .25 * math.sin(t * 2.1) - 2. * (p['pitch'] - p2['pitch'])
        X, Y = self.at(t)
        dep = math.atan2(self.cam.eye[2], math.hypot(X - self.cam.eye[0], Y - self.cam.eye[1]))
        if p['scale'] < 6:
            # a speck: a red-and-white dab
            c = Canvas(12, 16, layer=True, color=self.pal['hull'])
            c.strokes(arcs(np.array([8.]), np.array([7.]), np.array([0.]), np.array([max(2., p['scale'])]), 0., K=3), max(1., p['scale'] * .3), rgb(self.pal['hull']), op=.9, seed=d)
            c.strokes(arcs(np.array([8.5]), np.array([5.5]), np.array([0.]), np.array([max(1.2, p['scale'] * .4)]), 0., K=3), max(.8, p['scale'] * .25), rgb(self.pal['cabin']), op=.9, seed=d + 1)
            x0, y0 = int(p['x'] - 8), int(p['y'] - 7)
            if 0 <= x0 < img.shape[1] - 16 and 0 <= y0 < img.shape[0] - 12:
                img[y0:y0 + 12, x0:x0 + 16] = comp.over(img[y0:y0 + 12, x0:x0 + 16], c.layer())
        else:
            img = boat.draw(img, p['x'], p['y'], p['scale'], p['pitch'], min(.95, .35 + dep) + p['roll'], lantern_swing=swing,
                            palette=self.pal, facing=p['facing'], f=d, fore=p['fore'], lamp=0.0, wet=0.0, cut=True)
        fx_, fy_ = p['x'] - p['facing'] * p['scale'] * .18 * p['fore'], p['y'] - p['scale'] * .36
        for th in self.horns:
            a = t - th
            if 0 <= a < 2.2:
                img = puff(img, fx_, fy_, p['scale'], a, int(th * 10) + self.seed)
        return img


def puff(img, x, y, s, a, seed):
    """a white steam puff rising and thinning, blown downwind: a few round gouache dabs (after The Lighthouse Keeper s9)"""
    r = np.random.default_rng(seed)
    R = max(1.2, s * .05 * (1 + a * 1.4))
    op = smooth(0, .12, a) * math.exp(-a / .9)
    n = 7
    cx = x + r.normal(0, .3, n) * R - a * s * .08
    cy = y - a * s * .12 - r.uniform(0, 1, n) * R
    x0, y0, x1, y1 = int(max(0, cx.min() - R * 2)), int(max(0, cy.min() - R * 2)), int(min(img.shape[1], cx.max() + R * 2)), int(min(img.shape[0], cy.max() + R * 2))
    if x1 <= x0 or y1 <= y0: return img
    cv = Canvas(y1 - y0, x1 - x0, layer=True, color='#fffaf2')
    P = arcs(cx - x0, cy - y0, r.uniform(0, 3, n), R * 1.2, .8, K=4)
    cv.strokes(P, R * r.uniform(.5, .8, n), rgb('#fffaf2'), op=op * r.uniform(.5, .9, n), seed=seed, shape='round', bristle=.03)
    img[y0:y1, x0:x1] = comp.over(img[y0:y1, x0:x1], cv.layer())
    return img


# ------------------------------------------------------------------ the island seen from the sea (s11, s17)
RPAL = {
    'day': dict(rock=['#3e4058', '#50526a', '#64667c', '#7a7a8e', '#90909e', '#a8a6ae', '#c4bfc0', '#e0dad2'],
                wet='#3a3e58', weed='#4e5a56', grass=['#4a5650', '#5c6a5a', '#728262', '#8c9a70', '#aab488'],
                thrift=['#8a5a74', '#a86e88', '#c48ca0', '#dcaab8', '#f0ccd2'], foam='#f4f8ff', lichen='#b8a878'),
    'sunset': dict(rock=['#2e2440', '#3c2e4e', '#4c385a', '#5e4464', '#76546c', '#946a74', '#b8847c', '#dca88c'],
                   wet='#2a2240', weed='#3a3448', grass=['#3a3046', '#4a3e50', '#5e4e5a', '#7a6262', '#9a7c6e'],
                   thrift=['#6a3e5a', '#844c66', '#a06276', '#bc7e88', '#d8a2a0'], foam='#ffe6d0', lichen='#a07a6a'),
}
ISLE_AT = (16.0, 118.0, 5.6)          # the tower foot on the island's plateau (The Lighthouse Keeper s1)


class IslandView:
    """sky, sea, the island with the tower (lamp off, lens parked) seen from out on the water.  The eye is at `eye`
    (world m), looking level along azimuth `look` (deg), the horizon at screen y=hz.  Plates are cached.

      V = IslandView('s17', 'a', 'sunset', eye, look, focal, hz, sun_off, ...); V.build()
      img = V.frame(f, z, (cx, cy))          # the backdrop (sky, sea, island, tower) after a 2-D push of z around (cx, cy)
    """

    def __init__(self, key, name, tod, eye, look, focal, hz, sun_off, sun_alt=None, ver='v1', banks=(), sky_seed=5,
                 caps=1.0, tower_pal=None, glints=9000, glitter=1.0):
        import world
        self.glints, self.glitter = glints, glitter
        self.key, self.name, self.tod, self.ver = key, name, tod, ver
        self.look, self.hz, self.banks, self.sky_seed, self.caps = look, hz, banks, sky_seed, caps
        y = math.radians(look)
        self.cam = Camera3D(np.asarray(eye, float), np.asarray(eye, float) + np.array([math.cos(y), math.sin(y), 0.]), focal=focal, cy=hz)
        alt = world.SUN[key]['alt'] if sun_alt is None else sun_alt
        self.sd = sun_dir(look + sun_off, alt)
        (sx, sy), _ = self.cam.project(self.cam.eye + self.sd * 1e4)
        self.sun = (float(sx), float(sy))
        self.light = self.sd * np.array([1, 1, .6]) + np.array([0, 0, .25 if tod != 'day' else .45])
        self.tower_pal = tower_pal
        self.at = ISLE_AT

    def _cached(self, part, fn):
        import os
        from lp import cache_path
        p = cache_path(f'rs_{self.key}_{self.name}_{part}_{self.ver}.npy')
        if os.path.exists(p): return np.load(p).astype(f32)
        a = np.asarray(fn(), f32)
        np.save(p + '.tmp.npy', a.astype(np.float16)); os.replace(p + '.tmp.npy', p)
        return np.load(p).astype(f32)

    def build(self):
        import island, lighthouse as lh
        cam = self.cam

        def far():
            sky = sky_plate(H, W, self.hz, self.sun, self.tod, seed=self.sky_seed, banks=self.banks, sun_r=34.)
            sea, info = sea_plate(cam, self.tod, self.sd, seed=self.sky_seed + 6, sky=sky)
            return np.dstack([sea, np.minimum(info['D'], 9000.) / 9000., info['ok']])
        F = self._cached('far', far)
        self.base, self.D, self.ok = F[..., :3].copy(), F[..., 3] * 9000., F[..., 4].copy()
        del F

        def mid():
            r = np.random.default_rng(3)
            rocks = island.layout(self.at, r)
            Li, info = island.paint_rocks(cam, rocks, RPAL[self.tod], light=self.light, seed=3, wet=.35)
            Li = island.slabs(Li, RPAL[self.tod], 34, size=.5, side=-1)
            Lt = lh.paint_tower(cam, self.tower_pal, 0.0, self.at, light=self.light, snow=0.0)
            al = Li[..., 3] > .5
            bot = np.where(al.any(0), H - 1 - np.argmax(al[::-1], 0), -1)
            segs = [(P, z) for (P, z) in info['foam'] if bot[int(np.clip(P.mean(0)[0], 0, W - 1))] - P.mean(0)[1] < 8]
            fo = _isle_foam(segs)
            mid = Lt + Li * (1 - Lt[..., 3:4])
            return np.dstack([mid, Lt[..., 3], fo])
        Mx = self._cached('mid', mid)
        self.mid, self.towa, self.foam = Mx[..., :4].copy(), Mx[..., 4].copy(), Mx[..., 5].copy()
        del Mx
        import world
        self.fx = SeaFX(cam, self.tod, self.sd, world.WIND[self.key], seed=self.sky_seed + 11, cap_k=self.caps, glints=self.glints)
        self.top = tuple(float(v) for v in cam.project(lh.top_world(self.at)[None])[0][0])
        self.lamp = tuple(float(v) for v in cam.project(lh.lamp_world(self.at)[None])[0][0])
        self.foot = tuple(float(v) for v in cam.project(np.asarray(self.at, float)[None])[0][0])

    @staticmethod
    def warp(img, z, c, interp=cv2.INTER_LINEAR):
        cx, cy = c
        M = np.float32([[1 / z, 0, cx - cx / z], [0, 1 / z, cy - cy / z]])
        return cv2.warpAffine(img, M, (W, H), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)

    @staticmethod
    def xf(p, z, c):
        return (c[0] + (p[0] - c[0]) * z, c[1] + (p[1] - c[1]) * z)

    def frame(self, f, z=1.0, c=(W / 2, H / 2), zf=None):
        """sky, sea (a slow irregular swell, the glitter, the whitecaps), the island and the tower"""
        t = f / FPS
        base = self.base.copy()
        y0 = max(0, int(self.hz) - 2)
        D = self.D[y0:]
        ph = 2 * np.pi * (D / 52. + t / 9.5) + 1.3 * np.sin(D / 23. + 1.1)
        sw = np.sin(ph) * np.clip(60. / (D + 1e-3), .2, 1)
        base[y0:] *= (1 + .04 * sw * self.ok[y0:])[..., None]
        base = self.fx.draw(base, f, glitter=self.glitter, mask=self.ok)
        img = self.warp(base, zf or z, c)
        img = comp.over(img, self.warp(self.mid, z, c))
        fo = self.warp(self.foam, z, c)
        pulse = .5 + .5 * np.sin(t * 2 * np.pi / 6.5)
        img = img + (fo * (.45 + .4 * pulse))[..., None] * (rgb(RPAL[self.tod]['foam']) - img) * .75
        return img

    def tower_clip(self, z=1.0, c=(W / 2, H / 2)):
        """M['tower_clip'](ox, oy, w, h) -> the tower's alpha in that window of the picture (for a gull passing behind)"""
        T = self.warp(self.towa, z, c)

        def clip(ox, oy, w, h):
            ox, oy, w, h = int(ox), int(oy), int(w), int(h)
            out = np.zeros((h, w), f32)
            x0, y0, x1, y1 = max(ox, 0), max(oy, 0), min(ox + w, W), min(oy + h, H)
            if x1 > x0 and y1 > y0: out[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = T[y0:y1, x0:x1]
            return out
        return clip


def _isle_foam(segs, k=240.):
    """lace of foam where the rock meets the water (after The Lighthouse Keeper s1)"""
    r = np.random.default_rng(17)
    cv = Canvas(H, W, layer=True, color='#ffffff')
    P = []; WD = []; OP = []
    for (Q, z) in segs:
        a, b = Q[0], Q[1]
        L = np.hypot(*(b - a))
        w = max(.7, k / z)
        for i in range(int(L / (w * 3)) + 1):
            u = r.uniform(0, 1); l = r.uniform(2.5, 7) * w
            c = a + (b - a) * u + r.normal(0, w * .4, 2) * [1, .5] + np.array([0, abs(r.normal(0, w * 1.4))])
            d = (b - a) / (L + 1e-6)
            P.append(np.stack([c + d * l * t + [0, r.normal(0, w * .15)] for t in np.linspace(-.5, .5, 4)]))
            WD.append(w * r.uniform(.4, 1.0)); OP.append(r.uniform(.25, .75))
    if P:
        cv.strokes(np.array(P, f32), np.array(WD), np.ones(3, f32), op=np.array(OP), dry=.3, seed=3, shape='round', bristle=.05)
    return cv.a
