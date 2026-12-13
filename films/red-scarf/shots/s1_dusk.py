"""s1 雪暮·孤岛.  A winter dusk, fine snow falling.  The island and the lighthouse of The Lighthouse Keeper's s1 (the same
camera, the same rocks and tower), under snow: snow on the rocks, the cottage roof, the gallery and the dome; the
cottage window warm.  At `lampon` the lamp comes up (a warm bloom first, the beams formed 0.6 s later) and the two beams
start to turn, 8 s a turn, lighting the falling snow.  Snowy shore rocks in the foreground.  The camera creeps in."""
import math
import numpy as np
import cv2
from lp import W, H, FPS, comp
from lp.paint import f32, rgb, mix, smooth, fbm, grid
import lighthouse as lh
import island
import seascape
import shore
import snow
import world

VER = 'v7'
LK = shore.lk_shot('s1_island')            # the island's camera and place: the same as The Lighthouse Keeper s1
HZ, AT = LK.HZ, LK.AT
LIGHT = np.array([-.70, .30, .62])         # the afterglow, low in the west (screen left), and the sky above
SUN_X = 260.


def fg_rocks():
    """the snowy shore rocks in front of us (shore rocks seen from the island's camera), lower left and right"""
    r = np.random.default_rng(57)
    P = island.prism
    return [P(-2.7, 7.4, 1.5, 1.0, -.08, 1.15, r, k=10, tilt=(.06, .05)),
            P(-1.7, 9.4, 1.2, 1.0, -.08, .75, r, k=9, tilt=(.05, .02)),
            P(-3.7, 6.0, 1.4, 1.1, -.08, 1.45, r, k=9, tilt=(.1, 0)),
            P(-.85, 8.0, .8, .6, -.08, .36, r, k=8),
            P(2.55, 6.6, .9, .7, -.08, .55, r, k=9, tilt=(-.08, .02)),
            P(3.4, 7.8, 1.0, .8, -.08, .85, r, k=9, tilt=(-.05, .03))]


class Shot:
    n = 264
    finish = dict(hal_amt=.12, vig=.10)
    CX, CY = 1330., 430.
    M = dict(ground=None, x0=None, x1=None, scale=None, gull_scale=None, light=dict(dir=(-.8, -.5), color='#e0b0a8', amt=.5),
             wind=world.WIND['s1'], lamp=None)

    def setup(self):
        cv2.setNumThreads(2)
        self.cam = cam = LK.CAM()
        self.sky = shore.cached(f'rs_s1_sky_{VER}.npy', lambda: shore.sky_plate(H, W, HZ, seed=21, sun_x=SUN_X) * np.array([.89, .955, 1.0], f32))
        sd = shore.sun_dir('s1')

        def sea():
            s, info = seascape.sea_plate(cam, shore.SEA, sd, seed=17, sky=self.sky)
            return np.dstack([s, np.minimum(info['D'], 9000.) / 9000., info['ok']])
        S = shore.cached(f'rs_s1_sea_{VER}.npy', sea)
        self.base, self.D, self.ok = S[..., :3].copy(), S[..., 3] * 9000., S[..., 4].copy()
        del S

        def mid():
            r = np.random.default_rng(3)
            rocks = island.layout(AT, r)
            Li, info = island.paint_rocks(cam, rocks, shore.ROCK, light=LIGHT, seed=3, wet=.45)
            Li = island.slabs(Li, shore.ROCK, 34, size=.5, side=-1)
            C = snow.caps(cam, rocks, LIGHT, key='s1', seed=5, sizes=(2.4, 1.2), thick=3.0, grain=.3)
            Li = C + Li * (1 - C[..., 3:4])
            Lt1, m = lh.paint_tower(cam, shore.TOWER, 1.0, AT, light=LIGHT * np.array([1, 1, .6]) + np.array([0, 0, .25]), masks=True, snow=1.0)
            Lt0 = lh.paint_tower(cam, shore.TOWER, 0.0, AT, light=LIGHT * np.array([1, 1, .6]) + np.array([0, 0, .25]), snow=1.0)
            al = Li[..., 3] > .5
            bot = np.where(al.any(0), H - 1 - np.argmax(al[::-1], 0), -1)
            segs = [(P, z) for (P, z) in info['foam'] if bot[int(np.clip(P.mean(0)[0], 0, W - 1))] - P.mean(0)[1] < 8]
            fo = LK._foam(segs)
            gm = cv2.dilate(m['glass'], np.ones((5, 5), np.uint8))
            return np.dstack([Lt1, Lt0, Li, gm, fo])
        Mx = shore.cached(f'rs_s1_mid_{VER}.npy', mid)
        self.t1, self.t0, self.isle = Mx[..., :4].copy(), Mx[..., 4:8].copy(), Mx[..., 8:12].copy()
        self.glass, self.foam = Mx[..., 12].copy(), Mx[..., 13].copy()
        del Mx
        self.fg = shore.cached(f'rs_s1_fg_{VER}.npy', lambda: shore.paint_set(cam, fg_rocks(), 's1', seed=8, light=LIGHT, slab=3.2,
                                                                              sizes=(10, 5, 2.5), tex=.06, cap_sizes=(9., 4.5), keep=.15, drape=(.05, .24)))
        self.towa = np.clip(self.t1[..., 3], 0, 1)
        self.lr = LK.lamp_reflection(cam)
        self.fall = snow.Fall('s1', seed=11, n=1900)
        x, y = grid()
        n = fbm(H, W, (220, 70), (1, .45), 41, aspect=3.5)
        band = np.exp(-((y - (HZ - 70)) / 170.) ** 2) + .6 * np.exp(-((y - (HZ - 280)) / 240.) ** 2)
        self.fog = np.clip((.40 + .7 * band) * (1 + .5 * n), 0, 1.7).astype(f32)
        self.seam = smooth(HZ - .5, HZ + 1.0, np.arange(H, dtype=f32))[:, None] * np.ones((1, W), f32)

    def frame(self, f):
        t = f / FPS
        z = 1 + .045 * comp.ease(f / (self.n - 1.)) ** 1.1
        zf = 1 + (z - 1) * 1.5
        lamp = world.lamp_on('s1', f)
        beams = smooth(.35, 1.0, lamp)

        def warp(img, zz, interp=cv2.INTER_LINEAR):
            M = np.float32([[1 / zz, 0, self.CX - self.CX / zz], [0, 1 / zz, self.CY - self.CY / zz]])
            return cv2.warpAffine(img, M, (W, H), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)

        # the sea: a slow swell breathing under the strokes (an irregular phase, never stripes)
        base = self.base.copy()
        y0 = int(HZ) - 2
        D = self.D[y0:]
        ph = 2 * np.pi * (D / 52. + t / 9.5) + 1.3 * np.sin(D / 23. + 1.1)
        sw = np.sin(ph) * np.clip(60. / (D + 1e-3), .2, 1)
        base[y0:] *= (1 + .05 * sw * self.ok[y0:])[..., None]
        if lamp > 0:          # the lamp's broken warm column on the water
            base = LK.Shot._glitter(self, base, f, dict(self.lr, b=self.lr['b'] * lamp), shore.WARM)
        img = warp(base, z)
        # the island under snow, the tower: the lantern's glass goes from dark to lit
        tw = self.t1.copy()
        g = self.glass[..., None] * (1 - lamp)
        tw = tw * (1 - g) + self.t0 * g
        mid = tw + self.isle * (1 - tw[..., 3:4])
        img = comp.over(img, warp(mid, z))
        fo = warp(self.foam, z)
        pulse = .5 + .5 * np.sin(t * 2 * np.pi / 6.5)
        img = img + (fo * (.45 + .4 * pulse))[..., None] * (rgb('#c8cce8') - img) * .7
        # the beams in the snowy air, hidden behind the tower when they point away
        cam = LK.CAM(z, self.CX, self.CY)
        B = np.zeros((H, W), f32)
        flare = 0.
        if beams > 0:
            az = world.beam_az('s1', f)
            towa = warp(self.towa, z)
            tdep = np.linalg.norm(np.array(AT[:2]) - cam.eye[:2])
            for k in range(2):
                a = az + k * math.pi
                I, dpt = lh.beam_field(cam, a, AT, spread=.06, r0=.5, fade=240., cap=2.0, dip=.11)
                B += I * (1 - towa * (dpt > tdep))
                v = np.array([math.cos(a), math.sin(a)]); tc = cam.eye[:2] - np.array(AT[:2]); tc /= np.linalg.norm(tc)
                flare = max(flare, float(v @ tc))
            fog = warp(self.fog, z)
            sky_part = smooth(HZ + 30, HZ - 40, np.arange(H, dtype=f32))[:, None]
            B = B * (fog * .6 + .15) * (.55 + .45 * sky_part) * beams
            img = comp.screen(img, (B * .30)[..., None] * rgb(shore.BEAM))
        fl = max(0., flare) ** 10 * beams
        img = img + (warp(self.glass, z) * (.10 + .35 * fl) * lamp)[..., None] * rgb(shore.WARM)
        lx, ly = lh.lamp_px(cam, AT)
        if lamp > 0:
            img = LK._glow(img, lx, ly, lh.lamp_radius_px(cam, AT), (.30 + .25 * lamp + .35 * fl) * lamp, shore.WARM)
        wx, wy = lh.house_window_px(cam, AT)
        img = LK._glow(img, wx, wy, 7.0 * z, .32, '#ffb458', spread=1.5)
        # foreground: the snowy shore rocks
        fg = warp(self.fg, zf)
        img = comp.over(img, fg)
        # the falling snow, lit where it crosses a beam or passes near the lamp
        glow = (B * .55)[..., None] * rgb(shore.BEAM)[None, None] if beams > 0 else None
        img = self.fall.draw(img, f, glow=glow, behind=np.clip(fg[..., 3], 0, 1))
        return img

    def actors(self, f):
        return []
