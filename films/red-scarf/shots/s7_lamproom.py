"""s7 The lamp room at night (216 f).  Interior lane (the room, the lamp and the beams); the gull and otter lanes act.

The Lighthouse Keeper's lamp room, the same props, seen from the right of the lamp: the otter stands on the brass
service ring and pours oil into the filler; the young gull, wrapped in the scarf, squats on the red drum and
watches the lens turn.  Two bull's-eye beams go round once in 8 s, so a beam passes over the drum every 4 s: it
lights the drum and the gull as it goes by (the gull ducks, `duck`).
"""
import math
import numpy as np, cv2
from lp import W, H, comp
from lp.paint import rgb, f32
import world
import lamproom as LR

cv2.setNumThreads(2)
KEY = 's7'
CK = 'rs7'                                      # this film's camera on the lamp room
_CAM = LR.camera(CK)
DRUM = (1.90, .42, .20, .62)                    # the red drum (lamproom.PROPS): x, y, radius, top
_A = math.radians(-140)
OTTER_AT = np.array([.37 * math.cos(_A), .37 * math.sin(_A), LR.LEDGE[1]])     # standing on the service ring
# the room's light (s7's colour script is #5b4752) and how the lens glass sits in it (see Shot.glass)
ROOM_AMB, ROOM_MOON = .88, .66
GLASS_ROOM, GLASS_GAIN = .45, .75
DRUM_AZ = math.atan2(DRUM[1], DRUM[0])          # the drum's bearing from the flame
EYE_AZ = math.atan2(_CAM.eye[1], _CAM.eye[0])   # the camera's bearing from the flame


def _px(p):
    q = _CAM.project(np.array([p], float))[0][0]
    return (round(float(q[0]), 1), round(float(q[1]), 1))


def _sc(p):
    return float(np.ravel(_CAM.scale(np.array([p], float)))[0])


def flicker(f, amt=.035):
    """slow breathing of the oil flame, changed on threes so it never pops"""
    d = f / 3.0
    k = int(d); t = d - k
    a = np.random.default_rng(710 + k).normal(0, 1); b = np.random.default_rng(711 + k).normal(0, 1)
    t = t * t * (3 - 2 * t)
    return 1 + amt * (a * (1 - t) + b * t)


def beam_on_drum(f):
    """0..1: how much of a beam is on the drum at frame f (the beam axis is at the lens angle + 90 deg, mod 180)"""
    rot = world.lens_angle(KEY, f)
    dp = (DRUM_AZ - rot) % math.pi - math.pi / 2
    return math.exp(-(dp / .16) ** 2)


def sweep_times():
    """the seconds in this shot at which a beam's axis crosses the drum"""
    out = []
    for f in range(0, 24 * 9):
        a, b, c = (((DRUM_AZ - world.lens_angle(KEY, g)) % math.pi - math.pi / 2) for g in (f - 1, f, f + 1))
        if abs(b) <= abs(a) and abs(b) < abs(c) and abs(b) < .05:
            out.append(round(f / 24, 2))
    return out


class Shot:
    n = 216
    finish = dict(hal_amt=.24, vig=.14)
    # Marks (frame px; the camera does not move).
    #   drum_top: the centre of the red drum's lid, where the gull squats (油桶.top); gull_scale: the gull there.
    #   ground / x0 / x1 / scale: the otter standing on the lamp's brass service ring (its feet at ring height,
    #   30 cm), just left of the filler, facing it; filler: the funnel's mouth to pour into; lamp: a little above it;
    #   wick: the flame in the glass; lens: the lowest glass ring on our side; step: the plinth's top.
    #   light: the flame, left of the gull and behind the otter's right; fill: the cold night in the windows.
    #   beam: a function f -> 0..1, how much of a beam lies on the drum (and on the gull) at frame f.
    M = dict(ground=_px(OTTER_AT)[1], x0=_px(OTTER_AT)[0], x1=_px(OTTER_AT)[0], scale=round(.40 * _sc(OTTER_AT)),
             gull_scale=round(.28 * _sc((DRUM[0], DRUM[1], DRUM[3]))),
             drum_top=_px((DRUM[0], DRUM[1], DRUM[3])),
             filler=_px(LR.FILLER + [0, 0, .005]), lamp=_px(LR.FILLER + [0, 0, .09]), wick=_px(LR.FLAME),
             lens=_px((.27 * math.cos(-1.4), .27 * math.sin(-1.4), .52)), step=_px((0, -LR.PLINTH[0] + .02, LR.PLINTH[2])),
             order=('gull', 'otter'),
             light=dict(dir=(-.85, -.53), color='#ffb458', amt=.85),
             fill=dict(dir=(.3, -.95), color='#5a6aa8', amt=.3),
             beam=beam_on_drum)

    def setup(self):
        self.room = LR.Room(CK, 'night')
        r = np.random.default_rng(707)
        n = 60
        wx, wy = self.M['wick']
        self.motes = np.c_[r.normal(wx + 300, 380, n), r.normal(wy + 40, 220, n), r.choice([.6, .9, 1.3, 1.8, 3.0], n, p=[.34, .3, .2, .1, .06]),
                           r.normal(.05, .12, n), r.normal(-.06, .07, n), r.uniform(0, 6.28, n), r.uniform(.35, 1., n)]
        # where the drum is on screen (for the beam's glow on it)
        dm = np.zeros((H, W), f32)
        ang = np.linspace(0, 2 * math.pi, 40)
        ring = lambda z: [(DRUM[0] + DRUM[2] * math.cos(a), DRUM[1] + DRUM[2] * math.sin(a), z) for a in ang]
        q = _CAM.project(np.array(ring(0.) + ring(DRUM[3]), float))[0]
        cv2.fillPoly(dm, [cv2.convexHull(np.round(q).astype(np.int32))], 1.0, cv2.LINE_AA)
        self.drum_m = cv2.GaussianBlur(dm, (0, 0), 1.0)
        # quarter-size ray buffers for the beams in the air (as in s19): view directions, and how far each ray goes
        # before it meets the room; through the glass it goes on over the sea
        q = 4
        d = _CAM.rays()[::q, ::q].astype(np.float64)
        self.rd = d / np.linalg.norm(d, axis=-1, keepdims=True)
        P = self.room.P[::q, ::q].astype(np.float64)
        self.rlen = np.where(self.room.mat[::q, ::q] == LR.M_GLASS, 1e4, np.linalg.norm(P - np.asarray(_CAM.eye, float), axis=-1))
        # one gouache pass over the lit room (frame 0, before the lamp and the characters), kept as a fixed brush layer
        Lt0 = self.room.light(lamp=flicker(0), rot=world.lens_angle(KEY, 0), amb=1.0, moon=.75, moon_col='#8090d0', beams=.55)
        self.brush = LR.gouache_layer(self.room, self.room.render(Lt0), f'{KEY}_{LR.layout_tag(CK)}', seed=71)

    def frame(self, f):
        R = self.room
        fl = flicker(f)
        rot = world.lens_angle(KEY, f)
        Lt = R.light(lamp=fl, rot=rot, amb=ROOM_AMB, moon=ROOM_MOON, moon_col='#8090d0', beams=.55)
        img = R.render(Lt) * self.brush        # the room painted again in gouache: the brushwork stays, the light moves
        self.shadow(img, f, fl)
        self.glass(img, f, fl, rot)
        img = self.air(img, f, fl)
        for who in self.M['order']:
            img = self.act(img, who, f)
        self.dust(img, f)
        return img.astype(f32)

    def act(self, img, who, f):
        import otteract, gullact
        if who == 'gull':
            before = img.copy()
            img = gullact.draw(img, KEY, f, self.M)
            b = beam_on_drum(f)
            if b > .02:
                # the beam goes over the drum and the gull on it: a warm wash, brightest on the drum
                diff = (np.abs(img - before).sum(-1) > .004).astype(f32)
                # (a gain, not a screen: the red stays red, it only burns brighter)
                k = (np.clip(diff * .7 + self.drum_m * .4, 0, 1) * b)[..., None]
                img = img * (1 + k * rgb('#ffcf88') * .9) + k * rgb('#ffb060') * .04
            return img
        return otteract.draw(img, KEY, f, self.M)

    def shadow(self, img, f, fl):
        """the gull's small shadow on the drum lid, the otter's on the brass ring"""
        m = np.zeros((H, W), f32)
        try:
            import gullact
            gs = self.M['gull_scale']
            for q in gullact.actors(KEY, f, self.M):
                if q.get('prop'): continue
                fx, fy = q['points']['feet']
                cv2.ellipse(m, (int(fx), int(fy + 1)), (int(gs * .36), int(gs * .07)), 0, 0, 360, .9, -1, cv2.LINE_AA)
        except Exception:
            pass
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
        k = np.clip(m * .6, 0, .6)[..., None]
        img *= 1 - k * (1 - rgb('#3a2a48'))

    def glass(self, img, f, fl, rot):
        """The lens, painted as in s19 so the two read as one lit lens.  The same Lamp.draw as s19; but this room is
        lit about twice as bright, so the glass (which mixes in the room behind it) would read as a dull grey drum.
        The room seen through the glass is held to s19's level, and the lamp light the glass holds is raised round
        the flame's height, so the lit lens stands out from its room about as much as it does in s19."""
        L = self.room.lamp
        if L.box is None:
            return
        x0, y0, x1, y1 = L.box
        m = L.mask[..., None]
        sub = img[y0:y1, x0:x1]
        sub *= 1 - m * (1 - GLASS_ROOM)
        # facing us, the bull's-eye blazes (the same smooth bump as the air round it)
        L.draw(img, f, rot=rot, lit=.95 * fl, flame=1.0, glow=fl, bloom=.6 * self.facing(f))
        v = L.z - LR.FLAME[2]
        g = np.exp(-(v / .20) ** 2) * (.4 + .6 * L.facing) * (GLASS_GAIN * fl)
        # (not on what is already bright: the flame keeps its shape, as in s19)
        lm = sub @ np.array([.2126, .7152, .0722], f32)
        g = g * L.mask * (1 - np.clip((lm - .5) / .4, 0, 1))
        sub *= 1 + g[..., None] * rgb('#ffd29a')

    def air(self, img, f, fl):
        """warm light hanging in the air round the glass; when a beam faces the drum the air on its way glows"""
        cx, cy = self.M['wick']
        img = comp.glow(img, cx, cy - 20, 520, '#ff9e48', .15 * fl, 2.2)
        img = comp.glow(img, cx, cy - 20, 190, '#ffc878', .15 * fl, 1.8)
        img = comp.screen(img, self.shafts(f)[..., None] * rgb('#ffe2ac') * .5)
        return img

    def facing(self, f):
        """0..1, a smooth bump in angle: how squarely a bull's-eye looks at the camera at frame f.
        Gaussian in the angle between the nearer beam's axis and the camera (sigma .16 rad, about 5 frames),
        so the flash rises and falls over some ten frames like a real lighthouse flash."""
        rot = world.lens_angle(KEY, f)
        dd = (rot + math.pi / 2 - EYE_AZ + math.pi / 2) % math.pi - math.pi / 2
        return math.exp(-(dd / .16) ** 2)

    def shafts(self, f):
        """the two beams in the air, drawn the way s19 draws them: for each view ray, its closest approach to a beam's
        axis gives a soft cone that runs in the room up to the first thing the ray meets, and on through the glass out
        over the night.  A beam fades smoothly as it swings round to look at us (then the camera stands in it and the
        air round the lens glows instead, self.facing), so nothing floods the frame when it passes over the camera."""
        rot = world.lens_angle(KEY, f)
        e = np.asarray(_CAM.eye, float); O = np.array([0., 0., float(LR.FLAME[2])])
        d = self.rd
        w0 = e - O
        out = np.zeros(d.shape[:2])
        for az in (rot + math.pi / 2, rot + 3 * math.pi / 2):
            da = abs((az - EYE_AZ + math.pi) % (2 * math.pi) - math.pi)
            wc = 1 - math.exp(-(da / .45) ** 2)
            if wc < .01: continue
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
            ok = (tc > .30) & (sc > .30) & (sc < self.rlen)
            fade = np.clip((tc - .30) / .4, 0, 1) / (1 + (np.maximum(tc, 0) / 25.) ** 2)
            out = np.maximum(out, core * ok * fade * wc)
        m = cv2.resize(out.astype(f32), (W, H), interpolation=cv2.INTER_LINEAR)
        m = cv2.GaussianBlur(m, (0, 0), 2.0)
        k = self.facing(f)
        if k > .005:
            # the camera in the beam: the air round the lens glows, a wide soft disc centred on the glass
            wx, wy = self.M['wick']
            yy, xx = np.ogrid[:H, :W]
            r2 = ((xx - wx) / 820.) ** 2 + ((yy - wy + 30) / 680.) ** 2
            m = np.maximum(m, (.55 * k * np.exp(-r2)).astype(f32))
        return m.astype(f32)

    def dust(self, img, f):
        d = f // 2
        cx, cy = self.M['wick']
        for (x, y, s, vx, vy, ph, a) in self.motes:
            X = x + vx * 2 * d + 6 * math.sin(ph + d * .05); Y = y + vy * 2 * d + 3 * math.sin(ph * 2 + d * .07)
            ix, iy = int(X), int(Y)
            if not (6 < ix < W - 6 and 6 < iy < H - 6): continue
            near = math.exp(-((X - cx) ** 2 + ((Y - cy) * 1.3) ** 2) / (2 * 420 ** 2))
            br = a * near * (.7 + .3 * math.sin(ph * 3 + d * .3))
            if br < .04: continue
            Rr = int(s * 2 + 3); yy, xx = np.mgrid[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1].astype(f32)
            e = 1 + .3 * math.sin(ph)
            q = np.hypot((xx - X) * e, (yy - Y) / e)
            g = np.clip(s + .6 - q, 0, 1) if s < 3 else np.clip((s + 1.2 - q) / 2.2, 0, 1) * .35
            img[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1] += g[..., None] * rgb('#ffd9a0') * min(.6, .55 * br)

    def actors(self, f):
        import otteract, gullact
        out = [dict(a) for a in otteract.actors(KEY, f, self.M)] + [dict(a) for a in gullact.actors(KEY, f, self.M)]
        tx, ty = self.M['drum_top']
        out.append(dict(name='油桶', prop=True, x=float(tx), y=float(ty), s=1.0, points=dict(top=[float(tx), float(ty)])))
        return out
