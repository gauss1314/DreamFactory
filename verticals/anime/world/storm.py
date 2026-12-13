"""Storm weather for s4, s6, s8: painted storm sky, slanted rain in depth layers, forked lightning, mist, and the
lighthouse beam made visible by the rain and fog.  Owned by the sea lane.

Everything takes the same wind: WIND_SCREEN is the rain's lean on screen (dx per dy, + = to the right),
and the sea uses the matching world wind.

  sky_plate(h, w, hz, seed, ...)          -> rgb plate, cloud coverage                    (setup, cache it)
  Rain(h, w, seed, lean, layers)          .draw(f, light) -> (rgb add, alpha)             (per frame)
  bolt(x0, y0, x1, y1, seed)              -> list of polylines (trunk + branches, width)
  draw_bolt(img, segs, amt)               -> img
  beam_volume(cam, lamp, dirs, depth, t)  -> HxW volumetric beam intensity (quarter res inside)
  flare(img, x, y, amt)                   -> img  (beam sweeping across the lens)
"""
import math, os
import numpy as np, cv2
from numba import njit, prange
from lp import W, H, cache_path, comp, clouds
from lp.paint import f32, rgb, mix, smooth, fbm, _vn, Canvas, arcs, repaint, mottle, ramp, grid

STORM = dict(sky=('#2a2e3e', '#454a5c', '#6b6f7e'), cloud=('#8c90a0', '#5a5e70', '#33374a'), sea=('#1c2a33', '#2f4452'),
             foam='#d8e2e6', rain='#a8b6c4', bolt='#e8f0ff', beam='#fff2d0', lamp='#ffc070')
LEAN = .30           # rain: screen dx per dy (wind blows left -> right)


def cached(name, fn):
    p = cache_path(name)
    if os.path.exists(p):
        return np.load(p).astype(f32)
    a = fn()
    tmp = p + f'.{os.getpid()}.npy'
    np.save(tmp, np.asarray(a).astype(np.float16)); os.replace(tmp, p)
    return np.asarray(a, f32)


# =========================================================================== sky
def sky_plate(h, w, hz, seed=1, light=(-.55, .62, .55), banks=None, break_x=None, moon=None, low=None, scud=True):
    """storm sky: gradient, then hanging cloud masses (banks painted upside down so their lobes droop), a
    low roll of shelf cloud on the horizon, gouache pass.  returns rgb (h,w,3), coverage (h,w)."""
    y = np.arange(h, dtype=f32)[:, None] / max(hz, 1)
    a, b, c = STORM['sky']
    base = ramp(np.clip(y, 0, 1.2), [(0, a), (.55, '#383c4e'), (.85, b), (1.0, c), (1.2, c)])
    base = np.broadcast_to(base, (h, w, 3)).copy()
    x = np.arange(w, dtype=f32)[None]
    r = np.random.default_rng(seed)
    yy = np.arange(h, dtype=f32)[:, None]
    # rifts in the overcast: a few long, ragged openings where paler sky shows (painted before the cloud masses)
    rifts = [(w * r.uniform(.15, .35), hz * r.uniform(.30, .42), w * r.uniform(.20, .30), hz * .06),
             (w * r.uniform(.62, .85), hz * r.uniform(.55, .66), w * r.uniform(.15, .24), hz * .045)]
    if break_x is not None: rifts.append((break_x, hz * .30, w * .26, hz * .08))
    nn = fbm(h, w, (120, 40, 12), (1, .5, .25), seed + 31, aspect=1.6)
    for (rx, ry, rw, rh) in rifts:
        g = np.exp(-((x - rx) / rw) ** 2 * 1.5 - ((yy - ry) / rh) ** 2 + nn * .8)
        g = smooth(.45, .62, g)
        base += g[..., None] * (rgb('#646a7c') - base) * .8
        base += (g * np.exp(-((yy - ry) / (rh * .45)) ** 2))[..., None] * (rgb('#8a90a2') - base) * .4
    ang = fbm(h, w, (260, 90), (1, .4), seed + 3) * .08 - .05
    base = repaint(base, (52, 24), seed=seed + 4, angle=ang, thr=(0, .004), density=.9, aspect=6.0, jit=(.002, .006, .01), op=.6, dry=.2, curve=.15, bristle=.02)
    # cloud masses: a layered Sky painted with light from below, flipped so the lobes hang down
    S = clouds.Sky(h, w, base[::-1].copy(), light=(light[0], -light[1], light[2]), seed=seed, layered=True)
    T1 = clouds.tones('#868a9c', '#5e6274', '#41455a', '#2e3246')
    T2 = clouds.tones('#73778a', '#4b4f63', '#363a4e', '#272b3c')
    T3 = clouds.tones('#949aaa', '#737889', '#575b6d', '#40445a')
    if banks is None:
        banks = []
        # the wall: one huge mass pressing in over the top of the frame, open at the rifts
        banks.append((w * .72, h + 30, w * .72, hz * .58, 'T2', 11, .45))
        banks.append((w * .00, h + 30, w * .30, hz * .40, 'T2', 12, .45))
        # big separate masses under it, each its own size and height
        for k, (fx, fb, fw, fh) in enumerate(((.10, .78, .30, .26), (.47, .70, .42, .30), (.88, .74, .26, .22), (.66, .58, .22, .14), (.30, .55, .16, .10))):
            banks.append((w * fx, h - hz * (1 - fb) * 1.0 + hz * .0 + 0, w * fw, hz * fh, 'T1', 40 + k, .65))
        # far low banks just above the horizon, paler with air
        xx = -100.
        while xx < w + 100:
            wd = r.uniform(240, 640)
            banks.append((xx + wd / 2, h - hz * r.uniform(.80, .88), wd, r.uniform(30, 80), 'T3', int(r.integers(1e6)), .5))
            xx += wd * r.uniform(.7, 1.3)
    TT = dict(T1=T1, T2=T2, T3=T3)
    for (bx, bb, bw, bh, tk, sd, dt) in banks:
        S.bank(bx, bb, bw, bh, TT[tk], '#41455a', seed=int(sd), n=4 if tk != 'T2' else 5, levels=3 if tk != 'T3' else 2, tiers=2, detail=min(1., dt + .2), soft=.3 if tk != 'T3' else 1.0,
               pool=.0, lit=.30, half=.34, lost=.8, foot=.7, contrast=1.25, rim='#aab0c0', rim_amt=.7 if tk != 'T3' else .25)
    out = S.paint(seed + 9, sizes=(18, 9, 4.5))
    L = S.layer(out)[::-1]
    cov = S.A[::-1].copy()
    img = base * (1 - L[..., 3:4]) + L[..., :3]
    # shelf of rain-cloud on the horizon: dark, soft, lost into the rain
    if low is not False:
        yy = np.arange(h, dtype=f32)[:, None]
        n = fbm(h, w, (180, 60), (1, .5), seed + 21, aspect=3.5)
        band = smooth(hz - 120, hz - 20, yy + n * 26) * smooth(hz + 6, hz - 6, yy)
        img += (rgb('#3c4052') - img) * (band * .55)[..., None]
    img = mottle(img, .010, seed + 5, .002)
    return img.astype(f32), cov.astype(f32)


# =========================================================================== rain
class Rain:
    """slanted rain in depth: far curtains (scrolling sheets), mid hair-lines, near long soft streaks.
    Each streak is a straight hand-ruled line with tapered ends; positions are a pure function of f."""

    def __init__(self, h=H, w=W, seed=3, lean=LEAN, dens=1.0, speed=1.0):
        self.h, self.w, self.lean, self.seed = h, w, lean, seed
        r = np.random.default_rng(seed)
        self.layers = []
        # (count, length px, width px, speed px/frame, opacity, blur)
        for k, (n, L, wd, sp, op, bl) in enumerate(((1300, 22, 1, 40, .13, 0), (700, 55, 1, 78, .22, 0), (260, 170, 2, 160, .42, .7), (46, 420, 3, 280, .34, 1.4))):
            n = int(n * dens)
            self.layers.append(dict(x=r.uniform(-.3, 1.3, n) * w, y=r.uniform(0, 1, n) * (h + L * 2), L=L * r.uniform(.6, 1.3, n), wd=wd,
                                    sp=sp * speed * r.uniform(.85, 1.15, n), op=op * r.uniform(.4, 1, n), bl=bl))
        # far curtains: noise stretched along the fall, rotated by the lean
        g = fbm(h * 2, w * 2, (420, 140, 40), (1, .55, .25), seed + 1, aspect=.12)
        u = (np.arange(h, dtype=f32) / h)[:, None]
        g = g[h:] * (1 - u) + g[:h] * u                      # periodic in y: T(0) = T(h) = g[h]
        v = (np.arange(w, dtype=f32) / w)[None]
        g = g[:, w:] * (1 - v) + g[:, :w] * v                # and in x
        g = g / (g.std() + 1e-6)
        g = np.clip(g * .5 + .5, 0, 1)
        self.sheet = g.astype(f32)

    def curtains(self, f):
        """0..1 sheet density, scrolling down along the lean"""
        h, w = self.h, self.w
        dy = (f * 34.) % (h)
        M = np.float32([[1, -self.lean, 0], [0, 1, -dy]])
        out = cv2.warpAffine(self.sheet, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)
        return out

    def streaks(self, f, which=(0, 1, 2, 3), lit=None, scale=1.0):
        """single-channel streak alpha at full res"""
        h, w = self.h, self.w
        acc = np.zeros((h, w), f32)
        for k in which:
            Lr = self.layers[k]
            buf = np.zeros((h, w), np.uint8)
            y = (Lr['y'] + Lr['sp'] * f) % (h + Lr['L'] * 2) - Lr['L']
            x = Lr['x'] + y * self.lean + Lr['sp'] * f * self.lean * 0
            x = (x % (w * 1.6)) - w * .3
            dx = Lr['L'] * self.lean / math.hypot(1, self.lean); dy = Lr['L'] / math.hypot(1, self.lean)
            op = (Lr['op'] * 255 * scale).astype(np.int32)
            for i in range(len(x)):
                cv2.line(buf, (int(x[i] * 4), int(y[i] * 4)), (int((x[i] + dx[i]) * 4), int((y[i] + dy[i]) * 4)), int(op[i]), Lr['wd'], cv2.LINE_AA, 2)
            a = buf.astype(f32) / 255.
            if Lr['bl'] > 0:
                a = cv2.GaussianBlur(a, (0, 0), Lr['bl'])
            acc = 1 - (1 - acc) * (1 - a)
        return acc


# ====================================================================== lightning
def bolt(x0, y0, x1, y1, seed=0, depth=6, rough=.22, branch=.55):
    """forked lightning by midpoint displacement: [(polyline Nx2, width), ...] trunk first"""
    r = np.random.default_rng(seed)

    def mid(P, rough, lev):
        if lev == 0: return P
        out = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            L = np.hypot(*(b - a)); nrm = np.array([-(b - a)[1], (b - a)[0]]) / (L + 1e-6)
            m = (a + b) / 2 + nrm * r.normal(0, rough * L)
            out += [m, b]
        return mid(np.array(out), rough * .92, lev - 1)

    trunk = mid(np.array([[x0, y0], [x1, y1]], float), rough, depth)
    segs = [(trunk, 3.4)]

    def grow(P, wd, lev):
        n = len(P)
        for _ in range(int(2 + 2 * lev)):
            if r.random() > branch: continue
            i = r.integers(int(n * .1), int(n * .8))
            a = P[i]; d = P[min(n - 1, i + 3)] - P[i]
            ang = math.atan2(d[1], d[0]) + r.choice([-1, 1]) * r.uniform(.35, .9)
            L = np.hypot(*(P[-1] - P[0])) * r.uniform(.18, .42)
            b = a + L * np.array([math.cos(ang), math.sin(ang)])
            Q = mid(np.array([a, b]), rough * 1.1, max(3, depth - 2))
            segs.append((Q, wd * .5))
            if lev > 0: grow(Q, wd * .5, lev - 1)
    grow(trunk, 3.4, 1)
    return segs


def draw_bolt(img, segs, amt=1.0, col=STORM['bolt'], glow=1.0):
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for P, wd in segs:
        pts = (np.asarray(P) * 4).astype(np.int32)
        cv2.polylines(m, [pts], False, 255, max(1, int(round(wd))), cv2.LINE_AA, 2)
    a = m.astype(f32) / 255.
    core = cv2.GaussianBlur(a, (0, 0), .6)
    g = comp.blur(a, 10) * 1.6 + comp.blur(a, 40) * 1.2
    c = rgb(col)
    img = img + (c * 1.2 - img) * np.clip(core * amt, 0, 1)[..., None]
    img = comp.screen(img, (g * amt * .35 * glow)[..., None] * c)
    return img


# ===================================================================== the beam
@njit(cache=True, fastmath=True, parallel=True)
def _beam(ex, ey, ez, R, foc, cx, cy, h, w, LX, LY, LZ, D, half, r0, reach, depth, tmax, t, seed, lean, f0, f1, out):
    nb = D.shape[0]
    for j in prange(h):
        for i in range(w):
            ux = (i + .5 - cx) / foc; uy = (j + .5 - cy) / foc
            dx = ux * R[0, 0] + uy * R[1, 0] + R[2, 0]
            dy = ux * R[0, 1] + uy * R[1, 1] + R[2, 1]
            dz = ux * R[0, 2] + uy * R[1, 2] + R[2, 2]
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            tm = depth[j, i]
            if tm <= 0: tm = tmax
            acc = 0.0
            for b in range(nb):
                ax = D[b, 0]; ay = D[b, 1]; az = D[b, 2]
                # closest approach of the view ray (param t = z_cam) to the beam axis
                wx = ex - LX; wy = ey - LY; wz = ez - LZ
                aa = dx * dx + dy * dy + dz * dz
                bb = dx * ax + dy * ay + dz * az
                cc = 1.0
                dd = dx * wx + dy * wy + dz * wz
                ee = ax * wx + ay * wy + az * wz
                den = aa * cc - bb * bb
                if den < 1e-9: den = 1e-9
                tc = (bb * ee - cc * dd) / den
                sc = (aa * ee - bb * dd) / den
                if sc < 0: sc = 0.0
                Rc = r0 + sc * half * 1.6
                sinang = math.sqrt(max(1e-6, den / aa))
                win = Rc * 3.0 / (sinang * dl) + 2.0
                ta = max(.3, tc - win); tb = min(tm, tc + win)
                if tb <= ta: continue
                n = 22
                dt = (tb - ta) / n
                ab = 0.0
                for k in range(n):
                    tt = ta + (k + .5) * dt
                    px = ex + dx * tt; py = ey + dy * tt; pz = ez + dz * tt
                    vx = px - LX; vy = py - LY; vz = pz - LZ
                    al = vx * ax + vy * ay + vz * az
                    if al <= 0: continue
                    op = 0.0
                    if f1 > 0 and al > f0:
                        u = min(1.0, (al - f0) / (f1 - f0))
                        op = u * u * (3 - 2 * u)
                    rx = vx - al * ax; ry = vy - al * ay; rz = vz - al * az
                    rr = math.sqrt(rx * rx + ry * ry + rz * rz)
                    Rb = r0 + al * half * (1 + .6 * op)
                    q = rr / Rb
                    if q > 1.6: continue
                    prof = math.exp(-q * q * 2.2)
                    # rain and drifting mist inside the beam: streaks along the fall, slanted by the wind
                    s1 = _vn((px - pz * lean) * .12 + t * .6, py * .12, seed)
                    s2 = _vn(px * .03 + t * .2, (py + pz * .3) * .03, seed + 2)
                    dens = .45 + .55 * s1 * (.4 + s2)
                    ab += prof * dens * dt * dl * math.exp(-al / reach) / (Rb * .9 + 1.0)
                acc += ab
            out[j, i] = acc


def beam_volume(cam, lamp, dirs, depth=None, t=0., half=.055, r0=1.2, reach=500., tmax=3000., q=4, seed=5, lean=LEAN, amt=1.0, gain=1.2, fade=None, tail0=.58):
    """visible beam: line integral through two cones.  depth: HxW z_cam of the nearest surface (0 = open sky).
    fade=(a0, a1): metres along the beam over which it thins out to nothing (default 0.6..1.0 x 2.5 reach)."""
    h, w = cam.h // q, cam.w // q
    foc = cam.f / q
    dep = np.zeros((h, w), np.float32) if depth is None else cv2.resize(depth, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    out = np.zeros((h, w), np.float32)
    fd = (1.5 * reach, 2.5 * reach) if fade is None else fade
    D = np.asarray(dirs, np.float64).reshape(-1, 3)
    D = D / np.linalg.norm(D, axis=1, keepdims=True)
    # toward its far end the beam thins out in the rain: it fades to nothing (and opens a little, inside _beam), so
    # it never ends in a bright cap where it converges on the horizon.  The fade runs along the beam as drawn on the
    # screen: over the last (1 - tail0) of the stretch from the lamp to the projection of fade[1].  Seen almost
    # end-on a ray's chord crosses hundreds of metres of beam, so a fade along the beam in metres would not reach
    # the picture.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx = (xx + .5) * q; yy = (yy + .5) * q
    L = np.asarray(lamp, float)
    for d_ in D:
        ob = np.zeros((h, w), np.float32)
        _beam(*map(float, cam.eye), cam.R.astype(np.float64), float(foc), cam.cx / q, cam.cy / q, h, w, float(L[0]), float(L[1]), float(L[2]), d_[None].copy(),
              half, r0, reach, dep, tmax, float(t), seed, lean, float(fd[0]), float(fd[1]), ob)
        ob = 1 - np.exp(-np.maximum(ob, 0) * gain)            # a long chord through the cone saturates softly, never clips
        P, z = cam.project(np.array([L, L + d_ * fd[1]]))
        if z[1] > 1.0 and z[0] > 1.0:
            p0, p1 = P[0], P[1]
            v = p1 - p0; vv = float(v @ v)
            if vv > 4.0:
                u = ((xx - p0[0]) * v[0] + (yy - p0[1]) * v[1]) / vv
                u = np.clip((u - tail0) / (1 - tail0), 0, 1)
                ob *= 1 - u * u * (3 - 2 * u)
        out = 1 - (1 - out) * (1 - ob)                         # the fade goes after the saturation, or the end stays lit
    out = cv2.resize(out, (cam.w, cam.h), interpolation=cv2.INTER_CUBIC)
    return np.maximum(out, 0) * amt


def flare(img, x, y, amt, col=STORM['beam'], r=900, seed=3, toward=None):
    """the beam swinging across the lens: the lamp blooms into a wide hot core with rays, a halation ring and a
    line of soft lens ghosts through the frame centre.  Added light only: the dark of the picture stays dark."""
    if amt <= 1e-3: return img
    H0, W0 = img.shape[:2]
    q = 4
    h, w = H0 // q, W0 // q
    c = rgb(col)
    yy, xx = np.mgrid[0:h, 0:w].astype(f32)
    xx = xx * q + q / 2; yy = yy * q + q / 2
    w, h = W0, H0
    dx, dy = xx - x, yy - y
    d = np.sqrt(dx * dx + dy * dy)
    th = np.arctan2(dy, dx)
    rr = np.random.default_rng(seed)
    ph = rr.uniform(0, 6.28, 3)
    rays = .75 + .15 * np.sin(th * 5 + ph[0]) * np.sin(th * 3 + ph[1]) + .1 * np.sin(th * 11 + ph[2])
    core = np.exp(-(d / (40 + 170 * amt)) ** 1.2) * .9
    halo = np.exp(-(d / (r * (.45 + .55 * amt))) ** 1.6)
    ring = np.exp(-((d - 330 * (.7 + .3 * amt)) / 120.) ** 2) * .13
    add = (core * 1.2 + halo * .20 * rays + ring) * amt
    if toward is not None:      # the beam itself, swung round at us: a broad fan opening from the lamp
        a0 = math.atan2(toward[1], toward[0])
        da = np.angle(np.exp(1j * (th - a0))).astype(f32)
        wd = .18 + .55 * amt
        add = add + np.exp(-(da / wd) ** 2) * np.exp(-d / 900.) * .35 * amt * smooth(0, 120, d)
    acc = np.clip(add, 0, 1.2)[..., None] * c
    # ghosts along the line from the lamp through the centre
    cx, cy = w / 2, h / 2
    for s_, rad, op, gc in ((.45, 46, .18, '#ffe6bc'), (.95, 90, .12, '#e9e4d0'), (1.45, 150, .15, '#d9e2dc'), (1.9, 60, .14, '#ffdcb0')):
        gx, gy = cx + (cx - x) * s_, cy + (cy - y) * s_
        rad = rad * (.6 + .4 * amt)
        g = np.clip((rad - np.sqrt((xx - gx) ** 2 + (yy - gy) ** 2)) / (rad * .35), 0, 1) * (1 - .4 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (rad * .5) ** 2))
        acc = 1 - (1 - acc) * (1 - (g * op * amt)[..., None] * rgb(gc))
    acc = cv2.resize(acc.astype(f32), (W0, H0), interpolation=cv2.INTER_LINEAR)
    return comp.screen(img, acc)


def beam_dirs(az, tilt=-.012):
    """two opposite beams at azimuth az (radians, world, 0 = +X, counter-clockwise)"""
    out = []
    for a in (az, az + math.pi):
        out.append((math.cos(a) * math.cos(tilt), math.sin(a) * math.cos(tilt), math.sin(tilt)))
    return out


# ========================================================================= mist
def mist_band(h, w, y, thick, seed, amt=.5, aspect=5.0):
    """a soft horizontal pool of mist: alpha map"""
    yy = np.arange(h, dtype=f32)[:, None]
    n = fbm(h, w, (thick * 2 + 20, thick * .8 + 8), (1, .5), seed, aspect=aspect)
    g = np.exp(-(((yy - y) / thick) + n * .35) ** 2)
    return np.clip(g * amt * (1 + .25 * n), 0, 1).astype(f32)



def dolly_warp(layer, depth, d, cx=W / 2, cy=H / 2, interp=cv2.INTER_LINEAR):
    """a layer painted from the reference camera, seen after the camera dollied `d` metres along its axis:
    every point at camera depth `depth` moves away from the principal point by depth / (depth - d)."""
    k = depth / max(depth - d, 1e-3)
    if abs(k - 1) < 1e-5: return layer
    M = np.float32([[k, 0, cx - k * cx], [0, k, cy - k * cy]])
    return cv2.warpAffine(layer, M, (layer.shape[1], layer.shape[0]), flags=interp, borderMode=cv2.BORDER_CONSTANT)


def over(base, layer, op=1.0):
    a = layer[..., 3:4] * op
    return base * (1 - a) + layer[..., :3] * op


class Sprite:
    """a painted layer kept only inside its bounding box; placed per frame after a dolly of d metres"""

    def __init__(self, rgba, depth, extra=None, pad=6):
        a = rgba[..., 3]
        ys, xs = np.nonzero(a > .003)
        if len(xs) == 0:
            self.empty = True; return
        self.empty = False
        y0, y1, x0, x1 = max(0, ys.min() - pad), min(rgba.shape[0], ys.max() + pad + 1), max(0, xs.min() - pad), min(rgba.shape[1], xs.max() + pad + 1)
        self.x0, self.y0 = x0, y0
        self.L = np.ascontiguousarray(rgba[y0:y1, x0:x1])
        self.E = None if extra is None else np.ascontiguousarray(extra[y0:y1, x0:x1])
        self.depth = depth

    def roi(self, d, cx=W / 2, cy=H / 2, h=H, w=W):
        """-> (X0, Y0, layer, extra) warped and clipped to the frame"""
        k = self.depth / max(self.depth - d, 1e-3)
        hh, ww = self.L.shape[:2]
        ox = cx + k * (self.x0 - cx); oy = cy + k * (self.y0 - cy)
        X0, Y0 = int(math.floor(ox)), int(math.floor(oy))
        X1, Y1 = int(math.ceil(ox + ww * k)) + 1, int(math.ceil(oy + hh * k)) + 1
        X0c, Y0c, X1c, Y1c = max(0, X0), max(0, Y0), min(w, X1), min(h, Y1)
        if X1c <= X0c or Y1c <= Y0c: return None
        M = np.float32([[k, 0, ox - X0c], [0, k, oy - Y0c]])
        L = cv2.warpAffine(self.L, M, (X1c - X0c, Y1c - Y0c), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        E = None if self.E is None else cv2.warpAffine(self.E, M, (X1c - X0c, Y1c - Y0c), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        return X0c, Y0c, L, E
