"""s19 A shadow in the light (360 f).  Interior lane (the room, the lamp, the beams in the room and out over the
night); the otter and gull lanes act.

The lamp room on a clear night, from beside the crates, looking past the lens at the windows: the otter alone on
the service ring wipes the glass with the corner of its scarf.  The two beams go round (one turn in 8 s) and out
over the sea; at 7.5 s (`glimpse`) one of them goes straight out through the window on the left of the frame,
and a gull's shape slides through it and is gone.  The last 2.5 s fade out (the film does that).
"""
import math
import numpy as np, cv2
import os
from lp import W, H, comp, cache_path
from lp.paint import rgb, f32, fbm, ramp, repaint
import world
import lamproom as LR

cv2.setNumThreads(2)
KEY = 's19'
CK = 'rs19'
_CAM = LR.camera(CK)
_A = math.radians(-45)
OTTER_AT = np.array([.37 * math.cos(_A), .37 * math.sin(_A), LR.LEDGE[1]])       # on the brass service ring
_L = math.radians(-30)
LENS_PT = (.255 * math.cos(_L), .255 * math.sin(_L), .56)                       # the glass it wipes, within reach
GL = world.ev(KEY, 'glimpse')
Z_BEAM = float(LR.FLAME[2])


def _px(p):
    q = _CAM.project(np.array([p], float))[0][0]
    return (round(float(q[0]), 1), round(float(q[1]), 1))


def _sc(p):
    return float(np.ravel(_CAM.scale(np.array([p], float)))[0])


def beam_axis(f):
    """azimuth of the first beam's axis at frame f (the second is opposite): the lens angle + 90 deg"""
    return world.lens_angle(KEY, f) + math.pi / 2


def _beam_pt(t, D, z):
    az = beam_axis(t * 24)
    # of the two beams, the one going out on the left of the frame (towards az 222 deg)
    if math.cos(az - math.radians(222.6)) < 0: az += math.pi
    return np.array(_px((D * math.cos(az), D * math.sin(az), z)))


def _glimpse_path(D=3.0, z=None, ride=.6):
    """the gull, out over the sea (D m from the lamp) at the beam's own height, flying the way the beam turns but
    slower than it (ride x its speed on screen): at 7.5 s it is in the beam's middle, dark against the lit air, the
    beam overtakes it and it is gone.  -> two frame points (glimpse - .5 s, right; glimpse + .5 s, left)"""
    z = Z_BEAM + .13 if z is None else z           # just above the axis: the whole shape clears the sill, still in the bright core
    mid = _beam_pt(GL, D, z)
    v = (_beam_pt(GL + .1, D, z) - _beam_pt(GL - .1, D, z)) / .2 * ride
    return [tuple(float(c) for c in np.round(mid - v * .5, 1)), tuple(float(c) for c in np.round(mid + v * .5, 1))]


def flicker(f, amt=.03):
    d = f / 3.0
    k = int(d); t = d - k
    a = np.random.default_rng(1910 + k).normal(0, 1); b = np.random.default_rng(1911 + k).normal(0, 1)
    t = t * t * (3 - 2 * t)
    return 1 + amt * (a * (1 - t) + b * t)


_gp = _glimpse_path()
_win_az = math.radians(222.6)


def clear_night():
    """a clear night over the sea, painted: deep blue overhead, paler at the horizon, stars, the moon high on the
    right with a soft ring, its road on the water; a few thin bands of cloud low down.  Cached."""
    path = cache_path(f'rs_s19_sky_v2_{LR.layout_tag(CK)}.npy')
    if os.path.exists(path): return np.load(path).astype(f32)
    d = _CAM.rays(); d = d / np.linalg.norm(d, axis=-1, keepdims=True)
    az = np.arctan2(d[..., 1], d[..., 0]); el = np.arcsin(np.clip(d[..., 2], -1, 1))
    g = ramp(np.clip(el / .7, 0, 1), [(0, '#3c4a80'), (.15, '#2a3466'), (.5, '#1c2452'), (1, '#121838')])
    mo_az, mo_el = math.radians(165), .30
    dm = np.hypot(((az - mo_az + math.pi) % (2 * math.pi) - math.pi) * np.cos(el), el - mo_el)
    g = g + (np.exp(-(dm / .30) ** 2) * .55 + np.exp(-(dm / .09) ** 2) * .5)[..., None] * rgb('#4a5a98')
    n1 = fbm(H, W, (220, 70, 25), (1, .5, .25), 191, aspect=4.0)
    band = np.clip(1 - np.abs(el - .07 - .03 * n1) / .035, 0, 1) * np.clip(n1 + .2, 0, 1)
    g = g * (1 - .6 * band[..., None]) + band[..., None] * rgb('#2e3868') * .6
    g = np.where((dm < .022)[..., None], rgb('#eef0ff'), g)
    r = np.random.default_rng(1913)
    st = np.zeros((H, W), f32)
    for x_, y_, b_ in zip(r.uniform(0, W, 700), r.uniform(0, H * .75, 700), r.uniform(.2, 1, 700) ** 2):
        st[int(y_), int(x_)] = b_
    st = cv2.GaussianBlur(st, (0, 0), .8) * 3 * (el > .04) * (1 - band) * np.clip(dm / .25, 0, 1)
    g = g + st[..., None] * rgb('#dfe6ff')
    sea = ramp(np.clip(-el / .12, 0, 1), [(0, '#202c5a'), (1, '#0e1534')])
    road = np.exp(-(((az - mo_az + math.pi) % (2 * math.pi) - math.pi) / .05) ** 2) * (fbm(H, W, (30, 10), (1, .5), 192, aspect=6) > .5)
    sea = sea + road[..., None] * rgb('#b8c4f0') * .5
    g = np.where((el < -.012)[..., None], sea, g)
    img = repaint(g, sizes=(14, 7), seed=193, angle=np.full((H, W), .02, f32), thr=(0, .012),
                  jit=(.005, .015, .015), op=.85, dry=.2, aspect=5.0, curve=.3)
    np.save(path, img.astype(np.float16))
    return img


class Shot:
    n = 360
    finish = dict(hal_amt=.24, vig=.16)
    # Marks (frame px; the camera does not move).
    #   ground / x0 / x1 / scale: the otter on the lamp's brass service ring (feet 30 cm up), the lens to its right;
    #   lens: the lowest glass ring on our side, where the scarf wipes; wick: the flame.
    #   window: the pane on the left that the beam goes out through at 7.5 s (where the otter looks at 4.0 s);
    #   glimpse_path: the gull's shape, right to left, 7.0 -> 8.0 s, 7 m out and kept inside the turning beam;
    #   glimpse_scale: its size there; glimpse_col: its colour (a dark shape against the lit air).
    #   beam: f -> azimuth (rad) of the first beam's axis (the second is opposite).
    M = dict(ground=_px(OTTER_AT)[1], x0=_px(OTTER_AT)[0], x1=_px(OTTER_AT)[0], scale=round(.40 * _sc(OTTER_AT)),
             lens=_px(LENS_PT), wick=_px(LR.FLAME), step=_px((.33 * math.cos(-.35), .33 * math.sin(-.35), LR.PLINTH[2])),
             window=_px((2.4 * math.cos(_win_az), 2.4 * math.sin(_win_az), .85)),
             glimpse_path=_gp, glimpse_scale=round(.28 * _sc((3.0 * math.cos(_win_az), 3.0 * math.sin(_win_az), Z_BEAM))),
             glimpse_col='#2a2638',
             order=('otter', 'gull'),
             light=dict(dir=(.95, -.30), color='#ffb458', amt=.85),
             fill=dict(dir=(-.6, -.8), color='#4a5aa0', amt=.35),
             beam=beam_axis)

    def setup(self):
        self.room = LR.Room(CK, 'night')
        R = self.room
        R.sky = clear_night()
        # quarter-size ray buffers for the beams in the air
        q = 4
        d = _CAM.rays()[::q, ::q].astype(np.float64)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        self.rd = d
        P = R.P[::q, ::q].astype(np.float64)
        self.rlen = np.linalg.norm(P - np.asarray(_CAM.eye, float), axis=-1)
        g = (R.mat[::q, ::q] == LR.M_GLASS)
        self.rlen = np.where(g, 1e4, self.rlen)          # through the glass: the beam goes on over the sea
        self.glass_q = g
        # one gouache pass over the lit room (frame 0, the lamp drawn after it), kept as a fixed brush layer
        self.brush = LR.gouache_layer(R, R.render(self.lights(0)[2]), f'{KEY}_{LR.layout_tag(CK)}', seed=191)
        r = np.random.default_rng(1919)
        n = 50
        wx, wy = self.M['wick']
        self.motes = np.c_[r.normal(wx - 150, 360, n), r.normal(wy + 20, 220, n), r.choice([.6, .9, 1.3, 1.8, 3.0], n, p=[.34, .3, .2, .1, .06]),
                           r.normal(.05, .12, n), r.normal(-.06, .07, n), r.uniform(0, 6.28, n), r.uniform(.35, 1., n)]

    def lights(self, f):
        fl = flicker(f)
        rot = world.lens_angle(KEY, f)
        return fl, rot, self.room.light(lamp=.85 * fl, rot=rot, amb=.42, amb_col='#262440', moon=.35, moon_col='#7080c0', beams=.45)

    def frame(self, f):
        R = self.room
        fl, rot, Lt = self.lights(f)
        img = R.render(Lt)
        img = img * self.brush                 # the room painted again in gouache: the brushwork stays, the light moves
        self.shadow(img, f)
        R.lamp.draw(img, f, rot=rot, lit=.95 * fl, flame=1.0, glow=fl)
        cx, cy = self.M['wick']
        img = comp.glow(img, cx, cy - 20, 480, '#ff9e48', .13 * fl, 2.2)
        img = comp.glow(img, cx, cy - 20, 170, '#ffc878', .14 * fl, 1.8)
        img = comp.screen(img, self.beams(f)[..., None] * rgb('#ffe2ac') * .5)
        for who in self.M['order']:
            img = self.act(img, who, f)
        self.dust(img, f)
        return img.astype(f32)

    def beams(self, f):
        """both beams as soft cones in the air: in the room up to the first thing a ray meets, and out over the
        night through the glass (closest approach of each view ray to the beam's axis)"""
        e = np.asarray(_CAM.eye, float); O = np.array([0., 0., Z_BEAM])
        d = self.rd
        w0 = e - O
        out = np.zeros(d.shape[:2])
        for az in (beam_axis(f), beam_axis(f) + math.pi):
            u = np.array([math.cos(az), math.sin(az), 0.])
            b = d @ u
            dd = d @ w0; ee = float(u @ w0)
            den = np.maximum(1 - b * b, 1e-6)
            sc = (b * ee - dd) / den                 # along the view ray
            tc = (ee - b * dd) / den                 # along the beam
            pr = e + d * sc[..., None]; pb = O + u * tc[..., None]
            dist = np.linalg.norm(pr - pb, axis=-1)
            wid = .05 + .035 * np.maximum(tc, 0)
            core = np.exp(-(dist / wid) ** 2)
            ok = (tc > .30) & (sc > .05) & (sc < self.rlen)
            fade = np.clip((tc - .30) / .4, 0, 1) / (1 + (np.maximum(tc, 0) / 25.) ** 2)
            out = np.maximum(out, core * ok * fade)
        m = cv2.resize(out.astype(f32), (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.GaussianBlur(m, (0, 0), 2.0)

    def act(self, img, who, f):
        import otteract, gullact
        if who == 'gull':
            t = f / 24.0
            if not (GL - .6 <= t <= GL + .6):
                return img
            before = img.copy()
            img = gullact.draw(img, KEY, f, self.M)
            # a shape far out over the sea: only through the glass, and only where the beam lights the air behind it
            g = self.room.glass[..., 0]
            # it comes out of the dark and goes back into it: eased in and out at the ends of its second, so the
            # shape never pops on or off
            env = min(1., (t - (GL - .5)) / .2, ((GL + .5) - t) / .3)
            env = max(0., env) ** 1.5
            k = np.clip(g * (.18 + 1.5 * self.beams(f)) * env, 0, 1)[..., None]
            return before * (1 - k) + img * k
        return otteract.draw(img, KEY, f, self.M)

    def shadow(self, img, f):
        m = np.zeros((H, W), f32)
        try:
            import otteract
            s = self.M['scale']
            for q in otteract.actors(KEY, f, self.M):
                if q.get('prop'): continue
                cv2.ellipse(m, (int(q['x']), int(q['y'] + 2)), (int(s * .20), int(s * .04)), 0, 0, 360, .9, -1, cv2.LINE_AA)
                break
        except Exception:
            pass
        m = cv2.GaussianBlur(m, (0, 0), 4)
        img *= 1 - np.clip(m * .6, 0, .6)[..., None] * (1 - rgb('#2a2040'))

    def dust(self, img, f):
        d = f // 2
        cx, cy = self.M['wick']
        for (x, y, s, vx, vy, ph, a) in self.motes:
            X = x + vx * 2 * d + 6 * math.sin(ph + d * .05); Y = y + vy * 2 * d + 3 * math.sin(ph * 2 + d * .07)
            ix, iy = int(X), int(Y)
            if not (6 < ix < W - 6 and 6 < iy < H - 6): continue
            near = math.exp(-((X - cx) ** 2 + ((Y - cy) * 1.3) ** 2) / (2 * 380 ** 2))
            br = a * near * (.7 + .3 * math.sin(ph * 3 + d * .3))
            if br < .04: continue
            Rr = int(s * 2 + 3); yy, xx = np.mgrid[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1].astype(f32)
            q = np.hypot(xx - X, yy - Y)
            g = np.clip(s + .6 - q, 0, 1) if s < 3 else np.clip((s + 1.2 - q) / 2.2, 0, 1) * .35
            img[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1] += g[..., None] * rgb('#ffd9a0') * min(.5, .45 * br)

    def actors(self, f):
        import otteract, gullact
        out = [dict(a) for a in otteract.actors(KEY, f, self.M)] + [dict(a) for a in gullact.actors(KEY, f, self.M)]
        lx, ly = self.M['lens']
        out.append(dict(name='透镜', prop=True, x=float(lx), y=float(ly), s=1.0, points=dict(glass=[float(lx), float(ly)])))
        return out
