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


def flicker(f, amt=.045):
    """the fire breathes: slow noise changed on threes, eased between (never a pop)"""
    d = f / 3.0
    k = int(d); t = d - k
    t = t * t * (3 - 2 * t)
    a = np.random.default_rng(610 + k).normal(0, 1); b = np.random.default_rng(611 + k).normal(0, 1)
    slow = math.sin(f * .11) * .4 + math.sin(f * .037 + 1.3) * .6
    return 1 + amt * (.65 * (a * (1 - t) + b * t) + .45 * slow)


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
        c.fill(q, '#4a1e22')
        w, h = x1 - x0, y1 - y0
        d = f // 2
        r = np.random.default_rng(6000 + d)
        # embers
        ey = y1 - h * .16
        c.fill(np.array([[x0, y1], [x0, ey + r.normal(0, 2)], [x0 + w * .3, ey - h * .05], [x0 + w * .6, ey + 2], [x1, ey - h * .04], [x1, y1]]), '#c8442a')
        for j in range(7):
            ex, eyy = x0 + w * (j + r.uniform(.1, .9)) / 7, ey + r.uniform(0, h * .12)
            c.fill(np.array([[ex + 5 * math.cos(a), eyy + 3 * math.sin(a)] for a in np.linspace(0, 6.3, 8)]), '#ffb050', .8)
        # flames: three to four tongues, each re-drawn on twos
        for j in range(4):
            fx = x0 + w * (.18 + .22 * j) + r.normal(0, w * .03)
            fh = h * (.55 + .25 * math.sin(d * .9 + j * 1.7) + r.normal(0, .06)) * k
            fw = w * (.16 + .03 * r.normal())
            lean = r.normal(0, .12)
            P = np.array([[fx - fw, ey + 4], [fx - fw * .7, ey - fh * .35], [fx + lean * fh * .4 - fw * .2, ey - fh * .75],
                          [fx + lean * fh, ey - fh], [fx + lean * fh * .4 + fw * .3, ey - fh * .7], [fx + fw * .8, ey - fh * .3], [fx + fw, ey + 4]])
            c.fill(spl(P, closed=True), '#ff7a30', .9)
            Pm = (P - P.mean(0)) * .62 + P.mean(0) + [0, fh * .1]
            c.fill(spl(Pm, closed=True), '#ffc060', .95)
            Pi = (P - P.mean(0)) * .32 + P.mean(0) + [0, fh * .2]
            c.fill(spl(Pi, closed=True), '#fff0c0', .95)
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
        img = comp.glow(img, cx + 60, cy, 520, '#ff8a40', .10 * k, 2.2)
        img = comp.glow(img, cx + 10, cy, 220, '#ffb860', .12 * k, 1.6)
        return img

    def actors(self, f):
        import otteract, gullact
        out = [dict(a) for a in gullact.actors(KEY, f, self.M)] + [dict(a) for a in otteract.actors(KEY, f, self.M)]
        bx, by = self.M['basket']
        out.append(dict(name='篮子', prop=True, x=float(self.M['basket_floor'][0]), y=float(self.M['basket_floor'][1]), s=1.0,
                        points=dict(bed=[float(bx), float(by)])))
        return out
