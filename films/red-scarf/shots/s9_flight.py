"""s9 Learning to fly (216 f).  Interior lane (the set and the light); the gull and otter lanes act.

The cottage on a winter morning, no snow outside any more.  The low sun comes in through the window in a
slanting beam, lays a bright crooked patch on the boards, and dust turns slowly in it.  The young gull stands
on the crates under the window (2.0 s flaps, 4.0 s jumps, 6.0 s lands on the head of the otter sitting on the
floor); the scarf slides over the otter's eyes.
"""
import math, os
import numpy as np, cv2
from lp import W, H, comp, cache_path
from lp.paint import rgb, f32, fbm
import world
import cottage as CT

cv2.setNumThreads(2)
KEY = 's9'
_CAM = CT.camera(KEY)
OTTER_AT = np.array([-.42, 1.18, 0.])        # where the otter sits (world)
_C = CT.CRATES[1]
CRATE_TOP = np.array([(_C[0] + _C[1]) / 2 - .06, (_C[2] + _C[3]) / 2 - .02, _C[5]])
assert world.SNOW_DEPTH[KEY] == 0.0          # nothing lies outside the window any more


def _px(p):
    q = _CAM.project(np.array([p], float))[0][0]
    return (round(float(q[0]), 1), round(float(q[1]), 1))


_sc_o = float(_CAM.scale(OTTER_AT))
_sc_c = float(_CAM.scale(CRATE_TOP))
_c0 = _px((_C[0] + .03, CRATE_TOP[1], _C[5])); _c1 = _px((_C[1] - .03, CRATE_TOP[1], _C[5]))


class Shot:
    n = 216
    finish = dict(hal_amt=.24, vig=.12)
    # Marks (frame px; the camera does not move).
    #   crate_top: where the gull stands on the upper crate (木箱.top); crate_edge: the front edge of its lid
    #   (left, right) at the same height.  ground / x0 / scale: the otter sitting on the boards.
    #   sun: dict(dir, color, amt) -- the low sun from the window, upper left; fill: the cool sky from the glass.
    #   beam: the sunbeam's outline on screen (glass corners, then the floor patch corners) for anyone who needs to
    #   know whether a point stands in it.
    M = dict(ground=_px(OTTER_AT)[1], x0=_px(OTTER_AT)[0], x1=_px(OTTER_AT)[0], scale=round(.40 * _sc_o),
             gull_scale=round(.28 * _sc_c), crate_top=_px(CRATE_TOP), crate_edge=(_c0, _c1),
             order=('otter', 'gull'), wind=(0., 0., 0.),
             light=dict(dir=(.45, -.89), color='#ffe2b0', amt=.85),
             fill=dict(dir=(.35, -.94), color='#a8b8dc', amt=.35),
             window=_px(((CT.WIN[0] + CT.WIN[1]) / 2, CT.Y1, (CT.WIN[2] + CT.WIN[3]) / 2)))

    def setup(self):
        S = CT.Set(KEY)
        path = cache_path(f'rs_s9_plates_v9_{CT.layout_tag(KEY)}.npz')
        if os.path.exists(path):
            z = np.load(path); self.plate, self.sun, self.out = (z[k].astype(f32) for k in ('plate', 'sun', 'out'))
        else:
            self.plate, self.sun = CT.day_plates(S)
            self.out = CT.outside(_CAM, 'day')
            np.savez(path, plate=self.plate.astype(np.float16), sun=self.sun.astype(np.float16), out=self.out.astype(np.float16))
        self.glass = CT.masks(S)[0]
        g = self.glass[..., None]
        self.bg = (self.plate * (1 - g) + (self.out * .95 + .03) * g).astype(f32)
        # the crates sit on the boards: a soft dark where they meet them, deepest at the corners
        m = np.zeros((H, W), f32)
        c = CT.CRATES[0]
        q = _CAM.project(np.array([(c[0] - .02, c[2] - .03, 0), (c[1] + .02, c[2] - .03, 0),
                                   (c[1] + .02, c[2] + .05, 0), (c[0] - .02, c[2] + .05, 0)], float))[0]
        cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 7)
        self.bg *= 1 - (np.clip(m, 0, 1) * .45)[..., None] * (1 - rgb('#5a4660'))
        gq, fq, _ = CT.sun_quad(_CAM)
        self.M = dict(self.M, beam=(tuple(map(tuple, np.round(gq, 1))), tuple(map(tuple, np.round(fq, 1)))))
        # the beam in the air: the hull of the glass and its patch, soft, streaked along the light
        hull = cv2.convexHull(np.vstack([gq, fq]).astype(np.float32)).reshape(-1, 2)
        m = np.zeros((H, W), f32)
        cv2.fillPoly(m, [np.round(hull).astype(np.int32)], 1.0, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 22)
        d = fq.mean(0) - gq.mean(0); ang = math.atan2(d[1], d[0])
        x, y = np.meshgrid(np.arange(W, dtype=f32), np.arange(H, dtype=f32))
        u = -(x * math.sin(ang)) + y * math.cos(ang)            # across the beam
        r = np.random.default_rng(91)
        st = np.interp(u, np.linspace(u.min(), u.max(), 400), np.convolve(r.uniform(0, 1, 400) ** 2, np.hanning(9) / 4.5, 'same'))
        along = np.clip(((x - gq.mean(0)[0]) * math.cos(ang) + (y - gq.mean(0)[1]) * math.sin(ang)) / (np.hypot(*d) + 1), 0, 1)
        self.shaft = (m * (.55 + .45 * st) * (1 - .55 * along)).astype(f32)
        self.hull = hull
        n = 120
        self.motes = np.c_[r.uniform(0, 1, n), r.uniform(0, 1, n), r.choice([.7, 1.0, 1.4, 2.2], n, p=[.35, .3, .25, .1]),
                           r.normal(0, .5, n), r.normal(-.3, .4, n), r.uniform(0, 6.3, n)]
        self.bbox = (hull[:, 0].min(), hull[:, 1].min(), hull[:, 0].max(), hull[:, 1].max())

    def frame(self, f):
        img = self.bg.copy()
        self.shadow(img, f)
        img = comp.screen(img, self.shaft[..., None] * rgb('#ffe2b0') * .34)
        for who in self.order(f):
            img = self.act(img, who, f)
        self.dust(img, f)
        return img.astype(f32)

    def order(self, f):
        o = self.M['order']
        return o(f) if callable(o) else o

    def act(self, img, who, f):
        import otteract, gullact
        before = img.copy()
        if who == 'gull':
            img = gullact.draw(img, KEY, f, self.M)
        else:
            img = otteract.draw(img, KEY, f, self.M)
        return self.sunlit(img, before)

    def sunlit(self, img, before):
        """where a character stands in the beam, the sun warms it (the patch mask on the set tells where)"""
        diff = np.abs(img - before).sum(-1)
        ys, xs = np.nonzero(diff > .004)
        if len(xs) < 10: return img
        x0, x1, y0, y1 = max(0, xs.min() - 2), min(W, xs.max() + 3), max(0, ys.min() - 2), min(H, ys.max() + 3)
        m = (diff[y0:y1, x0:x1] > .004).astype(f32)
        sh = self.shaft[y0:y1, x0:x1]
        t = img[y0:y1, x0:x1]
        t[:] = comp.screen(t, (m * sh * .35)[..., None] * rgb('#ffd8a0'))
        return img

    def shadow(self, img, f):
        """contact shadow of the sitting otter, and of the gull on the crate lid"""
        m = np.zeros((H, W), f32)
        x, y, s = self.M['x0'], self.M['ground'], self.M['scale']
        try:
            import otteract
            a = [q for q in otteract.actors(KEY, f, self.M) if not q.get('prop')]
            if a: x, y = a[0]['x'], a[0]['y']
        except Exception:
            pass
        cv2.ellipse(m, (int(x + s * .06), int(y + 2)), (int(s * .40), int(s * .07)), 0, 0, 360, .9, -1, cv2.LINE_AA)
        try:
            import gullact
            for q in gullact.actors(KEY, f, self.M):
                if q.get('air', 0) < 3:
                    fx, fy = q['points']['feet']
                    gs = self.M['gull_scale']
                    cv2.ellipse(m, (int(fx), int(fy + 1)), (int(gs * .28), int(gs * .045)), 0, 0, 360, .8, -1, cv2.LINE_AA)
        except Exception:
            pass
        m = cv2.GaussianBlur(m, (0, 0), 6)
        k = np.clip(m * .5, 0, .55)[..., None]
        img *= 1 - k * (1 - rgb('#4a3e5a'))

    def dust(self, img, f):
        """motes turning slowly in the beam, catching the light only inside it (on twos)"""
        d = f // 2
        x0, y0, x1, y1 = self.bbox
        for (u, v, s, vx, vy, ph) in self.motes:
            X = x0 + (u * (x1 - x0) + vx * 2 * d + 9 * math.sin(ph + d * .045)) % (x1 - x0)
            Y = y0 + (v * (y1 - y0) + vy * 2 * d + 6 * math.sin(ph * 1.7 + d * .06)) % (y1 - y0)
            ix, iy = int(X), int(Y)
            if not (4 < ix < W - 4 and 4 < iy < H - 4): continue
            b = float(self.shaft[iy, ix])
            if b < .08: continue
            b *= .6 + .4 * math.sin(ph * 3 + d * .25)
            R = int(s + 2)
            yy, xx = np.mgrid[iy - R:iy + R + 1, ix - R:ix + R + 1].astype(f32)
            a = np.clip(s + .4 - np.hypot(xx - X, yy - Y), 0, 1) * min(.8, b * .9)
            t = img[iy - R:iy + R + 1, ix - R:ix + R + 1]
            t += a[..., None] * (rgb('#fff0d0') - t) * .8

    def actors(self, f):
        import otteract, gullact
        out = [dict(a) for a in otteract.actors(KEY, f, self.M)] + [dict(a) for a in gullact.actors(KEY, f, self.M)]
        cx, cy = self.M['crate_top']
        out.append(dict(name='木箱', prop=True, x=float(cx), y=float(cy), s=1.0, points=dict(top=[float(cx), float(cy)])))
        return out
