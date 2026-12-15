"""s6 By the stove (216 f).  Interior lane (the set and the light); the otter and gull lanes act.

The cottage at night.  The iron stove on the left with its door open, the fire in it throwing a warm,
gently breathing light over the boards, the stones, the basket and both characters; the rest of the room
sinks into violet; snow falls past the window.  The gull sits wrapped in the scarf in the basket right of the
stove; the otter sits on the rug and holds out a fish (2.5 s the gull turns back to it, 6.0 s gulps it).
"""
import math
import numpy as np, cv2
from lp import W, H, comp, cache_path
from lp.paint import rgb, f32, fbm, smooth
from lp.ink import Cel, spl, over_roi
import os
import world
import cottage as CT

cv2.setNumThreads(2)
KEY = 's6'
_CAM = CT.camera(KEY)
OTTER_AT = np.array([-.30, .62, 0.])        # where the otter sits on the rug (world)


def _px(p):
    q = _CAM.project(np.array([p], float))[0][0]
    return (round(float(q[0]), 1), round(float(q[1]), 1))


def flicker(f, amt=.07):
    """the fire breathes: slow noise changed on threes, eased between (never a pop), and a small lick on twos
    that moves with the flames (they are drawn on twos), so the light in the room jumps with them"""
    d = f / 3.0
    k = int(d); t = d - k
    t = t * t * (3 - 2 * t)
    a = np.random.default_rng(610 + k).normal(0, 1); b = np.random.default_rng(611 + k).normal(0, 1)
    slow = math.sin(f * .11) * .4 + math.sin(f * .037 + 1.3) * .6
    lick = float(np.clip(np.random.default_rng(612 + f // 2).normal(0, 1), -2, 2))
    return 1 + amt * (.6 * (a * (1 - t) + b * t) + .4 * slow + .4 * lick)


_bx, _by, _br = CT.BASKET[:3]
_door = _px((CT.STOVE[1], (CT.STOVE_DOOR[0] + CT.STOVE_DOOR[1]) / 2, (CT.STOVE_DOOR[2] + CT.STOVE_DOOR[3]) / 2))
_sc_o = float(_CAM.scale(OTTER_AT))
_sc_b = float(_CAM.scale(np.array([_bx, _by, CT.BED_Z])))


class Shot:
    n = 216
    finish = dict(hal_amt=.22, vig=.16)
    # Marks (frame px; the camera does not move in this shot).
    #   basket: the gull's seat, the middle of the folded blanket in the basket (篮子.bed); basket_floor: the
    #   basket's foot on the boards; basket_rim: the front of its rim (left, middle, right): the shot paints the
    #   basket's outer wall back over the gull, so its lower body sits inside.
    #   stove: the open firebox door, the fire's light comes from here (light.dir points from the otter to it).
    #   flicker(f): the fire's breathing (about 1 +- .05), for any light a lane paints itself.
    M = dict(ground=_px(OTTER_AT)[1], x0=_px(OTTER_AT)[0], x1=_px(OTTER_AT)[0], scale=round(.40 * _sc_o),
             gull_scale=round(.28 * _sc_b),
             basket=_px((_bx, _by, CT.BED_Z)), basket_bed=_px((_bx, _by, CT.BED_Z)), basket_floor=_px((_bx, _by, 0.)),
             basket_rim=(_px((_bx - _br, _by, CT.BASKET[4])), _px((_bx + _br * .5, _by - _br * .87, CT.BASKET[4])), _px((_bx + _br, _by, CT.BASKET[4]))),
             stove=_door, order=('gull', 'otter'), wind=(0., 0., 0.), flicker=flicker,
             light=dict(dir=(-.93, -.36), color='#ff9a4a', amt=.85),
             fill=dict(dir=(.55, -.83), color='#6a78b8', amt=.25),
             window=_px(((CT.WIN[0] + CT.WIN[1]) / 2, CT.Y1, (CT.WIN[2] + CT.WIN[3]) / 2)))

    def setup(self):
        S = CT.Set(KEY)
        path = cache_path(f'rs_s6_plates_v8_{CT.layout_tag(KEY)}.npz')
        if os.path.exists(path):
            z = np.load(path); self.base, self.fire, self.out = (z[k].astype(f32) for k in ('base', 'fire', 'out'))
        else:
            self.base, self.fire = CT.night_plates(S)
            self.out = CT.outside(_CAM, 'night')
            np.savez(path, base=self.base.astype(np.float16), fire=self.fire.astype(np.float16), out=self.out.astype(np.float16))
        self.glass, self.hole, self.bas = CT.masks(S)
        ys, xs = np.nonzero(self.glass > .5)
        self.gbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        self.drift = self.snowdrift()
        self.wcam = CT.world_cam(KEY)
        self.streak = fbm(H, W, (90, 25, 8), (1, .5, .3), 68, aspect=.35).astype(f32)
        ys, xs = np.nonzero(self.hole > .5)
        self.hbox = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
        # snow outside the window: flakes on a slow slant, each its own size and depth
        r = np.random.default_rng(66)
        n = int(160 * world.SNOWFALL[KEY])
        self.flakes = np.c_[r.uniform(0, 1, n), r.uniform(0, 1, n), r.uniform(1.2, 3.6, n), r.uniform(.6, 1.4, n), r.uniform(0, 6.3, n)]
        x0, x1, y0, y1, z0, z1 = CT.STOVE
        d0, d1, dz0, dz1 = CT.STOVE_DOOR
        self.hole_q = _CAM.project(np.array([[x1, d0, dz0], [x1, d1, dz0], [x1, d1, dz1], [x1, d0, dz1]]))[0]
        # the door leaf swung open on whichever hinge leaves the fire in view
        best = None
        for hy, sg in ((d0, -1), (d1, 1)):
            a = math.radians(115)
            dv = np.array([math.sin(a), sg * math.cos(a) * -1, 0.]) * (d1 - d0)
            hb, ht = np.array([x1, hy, dz0]), np.array([x1, hy, dz1])
            L = _CAM.project(np.array([hb, hb + dv, ht + dv, ht]))[0]
            ov = abs(L[:, 0].mean() - self.hole_q[:, 0].mean())
            if best is None or ov > best[0]: best = (ov, L)
        self.leaf = best[1]

    # ----------------------------------------------------------------
    def frame(self, f):
        k = flicker(f)
        img = self.base + self.fire * k
        g = self.glass[..., None]
        img = img * (1 - g) + (self.out * .92 + rgb('#2e2c50') * .06) * g
        B = self.beam(f)
        if B is not None:
            # the lamp up on the tower: a pale shaft sweeps the snowy sky beyond the glass every 4 s
            core = smooth(.75, 1.45, B) * (1 + .18 * np.roll(self.streak, int(f * 5), 0))   # the shaft, streaky with falling snow
            lay = np.clip(B, 0, 2)[..., None] * .10 * rgb('#b8b8dc') + core[..., None] * .42 * rgb('#ffe8b8')
            img = comp.screen(img, np.clip(lay, 0, .75) * self.glass[..., None])
        self.snow(img, f, B)
        d = self.drift
        img = img * (1 - d[..., 3:4]) + d[..., :3]
        self.flames(img, f, k)
        img = self.air(img, k)
        self.shadow(img, f)
        for who in self.order(f):
            img = self.act(img, who, f, k)
        return img.astype(f32)

    def order(self, f):
        o = self.M['order']
        return o(f) if callable(o) else o

    def act(self, img, who, f, k):
        import otteract, gullact
        before = img.copy()
        if who == 'gull':
            img = gullact.draw(img, KEY, f, self.M)
            # the basket's outer wall stays in front of the gull's lower body
            b = self.bas[..., None]
            img = img * (1 - b) + before * b
            acts = gullact.actors(KEY, f, self.M)
        else:
            img = otteract.draw(img, KEY, f, self.M)
            acts = otteract.actors(KEY, f, self.M)
        return self.firelit(img, before, acts, k)

    def firelit(self, img, before, acts, k):
        """the fire warms the side of a character that faces the stove, breathing with it"""
        diff = np.abs(img - before).sum(-1)
        ys, xs = np.nonzero(diff > .004)
        if len(xs) < 10: return img
        x0, x1, y0, y1 = max(0, xs.min() - 4), min(W, xs.max() + 5), max(0, ys.min() - 4), min(H, ys.max() + 5)
        m = cv2.GaussianBlur((diff[y0:y1, x0:x1] > .004).astype(f32), (0, 0), .8)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        R = max(x1 - x0, y1 - y0) * .5 + 1
        dx, dy = self.M['light']['dir']
        side = np.clip(((xx - cx) * dx + (yy - cy) * dy) / R * 1.4 + .15, 0, 1) ** 1.4
        dist = math.hypot(cx - self.M['stove'][0], cy - self.M['stove'][1])
        amt = .30 * k * min(1.4, 700 / (dist + 250))
        t = img[y0:y1, x0:x1]
        warm = rgb('#ff9a4a')
        t[:] = t + (m * side * amt)[..., None] * warm * (.35 + .65 * t)
        cool = (m * (1 - side) * .10)[..., None]
        t[:] = t * (1 - cool) + t * rgb('#8a7ab0') * cool
        return img

    def shadow(self, img, f):
        """contact shadow under the sitting otter, thrown a little away from the fire"""
        x, y, s = self.M['x0'], self.M['ground'], self.M['scale']
        try:
            import otteract
            a = [q for q in otteract.actors(KEY, f, self.M) if not q.get('prop')]
            if a: x, y = a[0]['x'], a[0]['y']
        except Exception:
            pass
        m = np.zeros((H, W), f32)
        cv2.ellipse(m, (int(x + s * .12), int(y + 2)), (int(s * .42), int(s * .07)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        cv2.ellipse(m, (int(x), int(y)), (int(s * .22), int(s * .04)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 7)
        k = np.clip(m * .55, 0, .6)[..., None]
        img *= 1 - k * (1 - rgb('#3a2840'))

    def snowdrift(self):
        """snow piled on the outer sill against the lower panes (world metres, projected): a soft lit crest,
        bluish below, deepest in the corners; the mullion and frame stand in front of it"""
        r = np.random.default_rng(67)
        c = Cel(W, H)
        z0 = CT.WIN[2] + .05
        y = CT.GLASS_Y + .03
        n = 24
        xs = np.linspace(CT.WIN[0] + .02, CT.WIN[1] - .02, n)
        u = (xs - xs[0]) / (xs[-1] - xs[0])
        h = .045 + .018 * np.sin(u * 7.0 + .5) + .035 * (np.exp(-u / .08) + np.exp(-(1 - u) / .08)) + r.normal(0, .004, n)
        top = _CAM.project(np.c_[xs, np.full(n, y), z0 + h])[0]
        base = _CAM.project(np.c_[xs[::-1], np.full(n, y), np.full(n, z0 - .02)])[0]
        c.fill(spl(np.vstack([top, base]), closed=True), '#7a80b8')
        crest = _CAM.project(np.c_[xs, np.full(n, y - .002), z0 + h - .012])[0]
        c.fill(spl(np.vstack([top + [0, -1], crest[::-1]]), closed=True), '#aeb4e0', .9)
        for j in range(10):
            k = r.integers(1, n - 1)
            q = crest[k] * .5 + top[k] * .5 + [r.normal(0, 3), 1]
            c.fill(np.array([[q[0] + 2.0 * math.cos(a_), q[1] + 1.4 * math.sin(a_)] for a_ in np.linspace(0, 6.3, 7)]), '#e2e6f8', .8)
        lay = c.rgba()
        return (lay * self.glass[..., None]).astype(f32)

    def beam(self, f):
        """the two beams in the air outside (world.beam_az on this film's clock), or None while both point away"""
        if world.lamp_on(KEY, f) <= 0: return None
        B = CT.beams_outside(self.wcam, world.beam_az(KEY, f)) * world.lamp_on(KEY, f)
        x0, y0, x1, y1 = self.gbox
        if B[y0:y1, x0:x1].max() < .02: return None
        return B

    def snow(self, img, f, B=None):
        x0, y0, x1, y1 = self.gbox
        w, h = x1 - x0, y1 - y0
        t = f / 24.0
        wx = -.25
        for (u, v, s, sp, ph) in self.flakes:
            X = x0 + ((u * w + (wx * 40 * sp + 6 * math.sin(ph + t * 1.3)) * t) % w)
            Y = y0 + ((v * h + 55 * sp * t) % h)
            ix, iy = int(X), int(Y)
            Rr = int(s + 2)
            if ix - Rr < 0 or iy - Rr < 0 or ix + Rr >= W or iy + Rr >= H: continue
            yy, xx = np.mgrid[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1].astype(f32)
            soft = 1 + (s > 2.6) * 1.6
            a = np.clip((s + .5 - np.hypot(xx - X, (yy - Y) * 1.15)) / soft, 0, 1) * (.8 - .25 * (s > 2.6)) * self.glass[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1]
            col = rgb('#c8cce8')
            if B is not None:
                lit = min(1., float(B[iy, ix]) * .8)          # a flake crossing the shaft catches the light
                col = col * (1 - lit) + rgb('#fff4d8') * lit
                a = np.clip(a * (1 + .4 * lit), 0, 1)
            img[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1] += a[..., None] * (col - img[iy - Rr:iy + Rr + 1, ix - Rr:ix + Rr + 1])

    def flames(self, img, f, k):
        """inside the open door: the glowing bed of embers and tongues of flame (drawn on twos), the door leaf open"""
        x0, y0, x1, y1 = self.hbox
        pad = 30
        X0, Y0 = int(x0 - pad), int(y0 - pad)
        c = Cel(int(x1 - x0 + 2 * pad), int(y1 - y0 + 2 * pad), X0, Y0)
        q = self.hole_q
        c.clip(q)
        w, h = x1 - x0, y1 - y0
        d = f // 2
        r = np.random.default_rng(6000 + d)
        # the back of the firebox: soot-dark at the top, hot at the bottom where the bed glows
        for (u0, u1, col) in ((0, .45, '#3a161c'), (.35, .75, '#6a2420'), (.62, 1.0, '#a83a24')):
            c.fill(np.array([[x0 - 2, y0 + h * u0], [x1 + 2, y0 + h * u0], [x1 + 2, y1 + 2], [x0 - 2, y1 + 2]]), col, .85)
        ey = y1 - h * .20                                   # top of the ember bed
        # tongues of flame rising from behind the logs: each a curved centre line, a width that swells and tapers,
        # a tip that licks sideways; three nested colours, the hottest low and in the middle
        def tongue(fx, fh, fw, ph, sd):
            s_ = np.linspace(0, 1, 14)
            sway = (np.sin(s_ * 3.2 + ph) * .10 + np.sin(s_ * 7.1 + ph * 1.7) * .04) * fh * s_ ** 1.4
            cx = fx + sway; cy = ey + 6 - fh * s_
            wd = fw * (1 - s_) ** .75 * (1 + .25 * np.sin(s_ * 5 + sd))
            return np.vstack([np.c_[cx - wd, cy], np.c_[cx[::-1] + wd[::-1], cy[::-1]]])
        n_t = 5
        for j in range(n_t):
            fx = x0 + w * (.14 + .72 * j / (n_t - 1)) + r.normal(0, w * .025)
            mid = 1 - abs(j - (n_t - 1) / 2) / ((n_t - 1) / 2) * .45
            fh = h * mid * (.50 + .16 * math.sin(d * .9 + j * 1.7) + r.normal(0, .10)) * (1 + 3.0 * (k - 1))
            fw = w * (.11 + .02 * r.normal())
            ph = d * .8 + j * 2.1
            T = tongue(fx, fh, fw, ph, j)
            c.fill(spl(T, closed=True), '#ff6a2a', .85)
            c.fill(spl(tongue(fx, fh * .72, fw * .62, ph + .3, j + 1), closed=True), '#ffb04a', .92)
            c.fill(spl(tongue(fx, fh * .40, fw * .34, ph + .5, j + 2), closed=True), '#fff0c0', .95)
        # two split logs across the bed, dark, with a glowing underside and cracks of fire along them
        for (a, b, th, sd) in (((x0 + w * .05, ey + h * .02), (x1 - w * .12, ey - h * .06), h * .10, 1),
                               ((x0 + w * .30, ey - h * .07), (x1 - w * .02, ey + h * .03), h * .085, 2)):
            a, b = np.array(a), np.array(b)
            dv = (b - a) / np.linalg.norm(b - a); nv = np.array([-dv[1], dv[0]])
            Lg = np.array([a + nv * th * .5, b + nv * th * .5, b - nv * th * .5, a - nv * th * .5])
            c.fill(Lg, '#2a1a1e')
            c.fill(np.array([a + nv * th * .5, b + nv * th * .5, b + nv * th * .15, a + nv * th * .15]), '#c8502a', .8)
            for m in range(3):
                t0 = r.uniform(.15, .7); t1 = t0 + r.uniform(.08, .2)
                c.line(np.array([a + (b - a) * t0 - nv * th * r.uniform(-.1, .2), a + (b - a) * t1 - nv * th * r.uniform(-.1, .2)]), 1.6, '#ff9a40', taper=(.3, .3), seed=sd * 10 + m, alpha=.8)
            c.fill(np.array([b + nv * th * .5 * math.cos(t) + dv * th * .22 * math.sin(t) for t in np.linspace(0, 6.3, 10)]), '#5a3428')
        # the ember bed in front: a glowing heap, broken into lumps, brightest in the cracks
        c.fill(np.array([[x0, y1 + 2], [x0, ey + h * .08], [x0 + w * .3, ey + h * .03], [x0 + w * .6, ey + h * .07], [x1, ey + h * .04], [x1, y1 + 2]]), '#9a2e22')
        for j in range(11):
            ex, eyy = x0 + w * (j + r.uniform(.1, .9)) / 11, ey + h * .07 + r.uniform(0, h * .10)
            col = ['#ff8a3a', '#ffc060', '#e05a2a'][j % 3]
            rx = r.uniform(2.5, 7.); ry = rx * r.uniform(.35, .6)
            c.fill(np.array([[ex + rx * math.cos(a), eyy + ry * math.sin(a) * (1 + .3 * math.sin(3 * a + j))] for a in np.linspace(0, 6.3, 9)]), col, (.3 + .35 * k) * r.uniform(.5, 1))
        c.unclip()
        # the door leaf, swung open on its hinge: iron outside, its inside face lit by the fire
        L = self.leaf
        c.fill(L, '#2a2430')
        inner = np.array([L[0] * .85 + L[1] * .15, L[1], L[2], L[3] * .85 + L[2] * .15])
        c.fill(inner, np.clip(rgb('#8a3a26') * (.8 + .25 * k), 0, 1), .8)
        c.line(np.vstack([L, L[:1]]), 1.8, '#1e1420', taper=(.05, .05), seed=d % 3, alpha=.85)
        mid = (L[0] + L[3]) * .5 * .35 + (L[1] + L[2]) * .5 * .65
        c.fill(np.array([mid + [-3, -3], mid + [3, -3], mid + [3, 3], mid + [-3, 3]]), '#2a1e22')
        lay = cv2.GaussianBlur(c.rgba(), (0, 0), .7)
        over_roi(img, lay, X0, Y0)

    def air(self, img, k):
        cx, cy = self.M['stove']
        kf = 1 + 2.0 * (k - 1)                  # the air by the door breathes harder than the room's light
        img = comp.glow(img, cx + 60, cy, 520, '#ff8a40', .10 * kf, 2.2)
        img = comp.glow(img, cx + 10, cy, 220, '#ffb860', .12 * kf, 1.6)
        return img

    def actors(self, f):
        import otteract, gullact
        out = [dict(a) for a in gullact.actors(KEY, f, self.M)] + [dict(a) for a in otteract.actors(KEY, f, self.M)]
        bx, by = self.M['basket']
        out.append(dict(name='篮子', prop=True, x=float(self.M['basket_floor'][0]), y=float(self.M['basket_floor'][1]), s=1.0,
                        points=dict(bed=[float(bx), float(by)])))
        return out
