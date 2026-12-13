"""s7 Relit (216 f).  Interior lane (the set and the light); the otter lane acts.

The dark lamp room, the casement banging in the storm.  1.5 s the otter shoulders it shut and latches it;
climbs the lamp; 4.0 s strikes a match (a small warm world moves with it); 5.5 s the wick takes;
7.0 s the lens catches the light: rings of light open out through the room, the lens begins to turn,
and the whole room goes from cold to warm.
"""
import math
import numpy as np, cv2
from lp import W, H, comp
from lp.paint import rgb, f32, mix
import otteract
import lamproom as LR

cv2.setNumThreads(2)


import json, os
_EV = {s_['id']: s_.get('events', {}) for s_ in json.load(open(os.path.join(os.path.dirname(__file__), '..', 'film.json')))['scenes']}
F_SHUT = int(round(_EV['s7'].get('shut', 1.5) * 24))
TH_MAX = 1.25
_CAM = LR.camera('s7')


F_GRAB = 2                      # the otter's paws reach the free edge (contact from 0 s)
F_HOME = F_SHUT - 6             # the sash is home against the frame; the latch turns over the last 6 frames


def theta(f):
    """the casement through 0..shut: held open by the wind and banging, shouldered back against it (a gust
    gains back a little halfway), home against the frame, then latched at shut.  It turns every frame."""
    bang = 1.04 + .10 * math.sin(f * .55) + .05 * math.sin(f * 1.3)
    if f <= F_GRAB: return bang
    if f >= F_HOME: return 0.0
    u = (f - F_GRAB) / float(F_HOME - F_GRAB)
    k = u ** 1.5 - .10 * math.sin(math.pi * min(1., u / .7)) ** 2 * (u < .7)   # slow, a gust pushes back
    k = min(1., max(0., k))
    return (1.04 + .10 * math.sin(f * .55) * (1 - u)) * (1 - k)


def latch(f):
    """0 open .. 1 latched: the lever turned down onto the frame between home and shut"""
    if f < F_HOME: return 0.0
    return float(min(1., (f - F_HOME) / float(F_SHUT - F_HOME)) ** .8)


def casement(f):
    """marks of the casement for the otter: hinge, free edge (mid height, frame px), angle, open 0..1;
    latch: the latch lever's knob (its pivot on the sash, frame px, where a paw takes it and turns it);
    latch_tip: the lever's end; latched 0..1"""
    d = LR.casement(_CAM, theta(f), TH_MAX)
    piv, tip = _CAM.project(np.array(LR.latch_lever(theta(f), latch(f))))[0]
    d.update(latch=(float(piv[0]), float(piv[1])), latch_tip=(float(tip[0]), float(tip[1])), latched=latch(f))
    return d


def _e(t, k):
    return 1 - math.exp(-max(0., t) / k)


class Shot:
    n = 216
    finish = dict(hal_amt=.24, vig=.15)
    # Same camera as s5.  window: centre of the casement the otter shuts (sill top y 567 at x 581);
    # step: top of the lamp plinth; lamp: the oil filler cap; wick: where the match must go.
    # Report the match head as points['match'] in otteract.actors('s7', f, M): its light is drawn here.
    # run_y: floor y of the way round behind the hatch.
    # lamp = wick: the open service door at the foot of the glass (the wick shows in it): where the match goes;
    # the door swings shut 16 frames after catch.  The picture starts pushed in on the window (zoom 1.22)
    # and eases back by 3.3 s; M is in the full-room picture, the push is applied after the otter is drawn.
    # ledge: the brass service ring round the tank (x0, x1, y of its standing surface, front edge);
    # standing on it the paws reach the wick.  casement(f): hinge / free edge of the casement it shuts, and the
    # latch lever's tip ('latch') and how far it is turned ('latched').  The sash is held open by the wind
    # (banging) till f 2, pushed back f 2..30 (a gust wins a little back halfway), home at 30, latched at 36.
    # sill_top: the window ledge under that casement, to stand on: front edge (left, right), back edge (at
    # the glass), z (0.55 m above the floor), depth (0.22 m), floor (the floor y below it).
    # hatch_*, ladder_top: the same hatch as s2 (LR.hatch_M), lid lying open on its left.
    M = dict(ground=900, x0=600, x1=1450, scale=290, run_y=850, ledge=(1260, 1610, 680), casement=casement,
             light=dict(dir=(-.85, -.35), color='#8a9ac8', amt=.75),
             lamp_light=dict(dir=(.6, -.8), color='#ffb458', amt=.9),
             window=(563, 415), sill=(581, 567), sill_top=LR.sill_marks('s7'), **LR.hatch_M('s7'), step=(1499, 801), lamp=(1431, 505), filler=(1497, 618), wick=(1431, 505), lens=(1432, 526))

    def setup(self):
        ev = self.scene.get('events', {}) if hasattr(self, 'scene') else {}
        g = lambda k, d: int(round(ev.get(k, d) * 24))
        self.f_shut, self.f_match, self.f_catch, self.f_bloom = g('shut', 1.5), g('match', 4.0), g('catch', 5.5), g('bloom', 7.0)
        self.room = LR.Room('s7', 'storm')
        gm = np.zeros((H, W), f32)
        wx, wy = self.M['window']
        cv2.fillPoly(gm, [np.array([[wx - 60, wy - 170], [wx + 120, wy - 160], [1500, 520], [1500, 1000], [wx + 60, 980], [wx - 80, 700]], np.int32)], 1.0, cv2.LINE_AA)
        self.inside = cv2.GaussianBlur(gm, (0, 0), 60)[..., None]
        # depth of the lamp from the camera, to put a screen point back into the room
        c = self.room.cam
        self.zl = float(c.cam(LR.FLAME)[2])
        wm = np.zeros((H, W), f32); wx, wy = self.M['window']
        cv2.circle(wm, (int(wx), int(wy)), 420, 1.0, -1); self.winmask = cv2.GaussianBlur(wm, (0, 0), 120)[..., None]
        x, y = np.meshgrid(np.arange(W, dtype=f32), np.arange(H, dtype=f32))
        cx, cy = self.M['wick']
        self.ang = np.arctan2((y - cy) * 2.2, x - cx).astype(f32)
        self.rad = np.hypot(x - cx, (y - cy) * 2.2).astype(f32)
        g = np.clip(1 - np.hypot((x - cx) / 1500., (y - cy) / 900.), 0, 1) ** 1.3
        self.warmwash = (g[..., None] * LR.rgb('#ffb458')).astype(f32)
        r = np.random.default_rng(71)
        self.ray_tab = np.convolve(r.uniform(0, 1, 720) ** 3, np.hanning(7) / 3, 'same').astype(f32)

    # ---------------------------------------------------------------- timing
    def theta(self, f):
        return theta(f)

    def match(self, f):
        """screen position of the match head and its brightness"""
        if f < self.f_match: return None
        pts = None
        for a in otteract.actors('s7', f, self.M):
            pts = (a.get('points') or {}).get('match', pts)
        if pts is None:
            wx, wy = self.M['wick']
            pts = (wx - 70 + 50 * _e(f - self.f_match, 20), wy + 40 - 30 * _e(f - self.f_match, 20))
        u = f - self.f_match
        b = 1.6 * math.exp(-u / 2.5) + .85 + .08 * math.sin(f * 1.7)
        if f >= self.f_catch: b *= math.exp(-(f - self.f_catch) / 6.)
        return pts, b

    def flame(self, f):
        if f < self.f_catch: return 0.0
        u = f - self.f_catch
        r = np.random.default_rng(1700 + f // 2).normal(0, 1)
        s = .18 + .82 * _e(u - 4, 9) + .08 * r * (1 - _e(u, 30))
        if f >= self.f_bloom: s = 1.0 + .04 * r
        return max(.1, s)

    def rot(self, f):
        # The keeper stopped the clockwork to light the lamp: the lens stands with its service door to
        # the camera until the light blooms, then spins up to the speed seen from outside (a turn per
        # lighthouse.BEAM_PERIOD seconds).
        if f < self.f_bloom: return LR.LENS_ROT0
        import lighthouse
        u = (f - self.f_bloom) / 24.
        w = 2 * math.pi / lighthouse.BEAM_PERIOD
        return LR.LENS_ROT0 + w * (u - 1.2 * (1 - math.exp(-u / 1.2)))

    # ---------------------------------------------------------------- frame
    def frame(self, f):
        R = self.room
        fb = self.f_bloom
        size = self.flame(f)
        ub = f - fb
        warm = _e(ub, 14) if f >= fb else 0.0                    # the room turning from cold to warm
        burst = math.exp(-ub / 7.) if f >= fb else 0.0
        lamp = (.38 * size if f < fb else 1.0 + .45 * burst) * (1 + .02 * math.sin(f * .9))
        amb_col = mix(rgb('#141a2a'), rgb('#2c2a48'), warm)
        beams = (.9 * burst + .35 * warm) if f >= fb else 0.0
        width = (.5 + 1.5 * _e(ub, 6)) if f >= fb else 1.0
        rot = self.rot(f)
        Lt = R.light(lamp=lamp, rot=rot, amb_col=amb_col, amb=1.0, win=.55 * (1 - .6 * warm) + .25 * (f < self.f_shut),
                     win_col='#5a6a8a', beams=beams, beam_w=width)
        m = self.match(f)
        if m is not None:
            Lt = Lt + self.match_light(m[0], m[1])
        sky = R.sky * (1 - .25 * warm)
        early = 1 - _e(f - 40, 14) if f >= 40 else 1.0            # the cold light at the window while it fights the casement
        sky = sky * (1 + .45 * early * self.winmask)
        img = R.render(Lt, sky, hole_open=min(1., theta(f) / .3), wet=1.0, f=f,
                       sheen=rgb('#3a3c5a') * .10 + rgb('#ffb458') * .06 * min(1.2, lamp))
        img = LR.rain(img, f, R.glass, n=320, ang=1.30, speed=70, length=40, col='#a8b6c4', amt=.26, seed=5)
        lit_s = rgb('#3a3c5a') * (1 + .4 * warm) + rgb('#ffb458') * lamp * .35 * (f >= self.f_catch)
        img = LR.draw_sash(img, R.cam, self.theta(f), f, lit_s, seed=8, latch=latch(f))
        if f < self.f_shut:
            img = LR.rain(img, f, self.inside, n=150, ang=.32, speed=55, length=46, col='#b8c4d4', amt=.30, seed=9, region=(450, 300, 1400, 980))
        glass = (.30 * size if f < fb else 1.0 + 1.2 * burst)
        R.lamp.draw(img, f, rot=rot, lit=glass, flame=size, glow=min(1.4, .6 + glass), bloom=burst, door=self.door(f))
        if f >= self.f_catch:
            cx, cy = self.M['wick']
            img = comp.glow(img, cx, cy - 20, 300 + 300 * warm, '#ff9e48', .10 + .12 * warm + .25 * burst, 2.2)
        if f >= fb:
            img = self.rays(img, ub, rot, burst, warm)
            img = self.rings(img, ub)
            img = comp.screen(img, self.warmwash * (.30 * burst))
        wx, wy = self.M['window']
        img = comp.glow(img, wx + 40, wy + 60, 620, '#7a8ac0', .20 * early, 1.6)
        img = otteract.draw(img, 's7', f, self.M)
        if m is not None:
            (mx, my), b = m
            img = comp.glow(img, mx, my, 160, '#ffb060', .35 * b, 2.0)
            img = comp.glow(img, mx, my, 34, '#fff0c0', .7 * min(1.5, b), 1.6)
        z, ox, oy = self.view(f)
        return comp.cam2d(img, ox, oy, z).astype(f32)

    # ---------------------------------------------------------------- camera: close on the window, then back
    CAM_C = (640., 540.)

    def view(self, f):
        """zoom and the painting point at frame centre.  Starts in on the window side (the fight with the
        casement), eases back to the whole room while the otter runs to the lamp."""
        k = comp.ease((f - 40) / 40.) if f > 40 else 0.0
        z = 1.22 + (1.0 - 1.22) * float(k)
        cx, cy = self.CAM_C
        return z, W / 2 + (cx - W / 2) * (1 - 1 / z), H / 2 + (cy - H / 2) * (1 - 1 / z)

    def door(self, f):
        """the lens's service door: open (the wick inside) until the flame has caught, then swung shut"""
        a = self.f_catch + 16
        if f < a: return 1.0
        return max(0.0, 1 - (f - a) / 6.)

    def match_light(self, p, b):
        """a small warm world around the match: short falloff, faces turned toward it lit"""
        R = self.room
        c = R.cam
        rd = np.array([(p[0] - c.cx) / c.f, (p[1] - c.cy) / c.f, 1.]) @ c.R
        P3 = c.eye + rd * (self.zl * .92)
        RX, RY = 1000., 760.                     # the light dies out smoothly inside this ellipse: no edge anywhere
        x0, x1 = int(max(0, p[0] - RX)), int(min(W, p[0] + RX))
        y0, y1 = int(max(0, p[1] - RY)), int(min(H, p[1] + RY))
        out = np.zeros((H, W, 3), f32)
        Pp = R.P[y0:y1, x0:x1].astype(f32); Nn = R.N[y0:y1, x0:x1].astype(f32)
        v = P3.astype(f32) - Pp
        d = np.sqrt((v * v).sum(-1)) + 1e-6
        ndl = np.clip((v * Nn).sum(-1) / d, 0, 1)
        E = (.2 + .8 * ndl) / (1 + (d / .32) ** 2)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(f32)
        E = E * np.clip(1 - ((xx - p[0]) / RX) ** 2 - ((yy - p[1]) / RY) ** 2, 0, 1) ** 2
        E = LR.stepped(E, 0 * E, 1.6)
        out[y0:y1, x0:x1] = E[..., None] * rgb('#ffb060') * (2.2 * b)
        return out

    def rays(self, img, u, rot, burst, warm):
        """shafts of light thrown through the room's air by the turning panels"""
        q = 4
        a = self.ang[::q, ::q]; rr = self.rad[::q, ::q]
        k = ((a + rot * 1.0) / (2 * np.pi) * 720).astype(np.int32) % 720
        st = self.ray_tab[k]
        reach = 250 + 1300 * (1 - math.exp(-u / 8.))
        fall = np.clip(1 - rr / reach, 0, 1) ** 1.5 * np.clip((rr - 60) / 120, 0, 1)
        L = cv2.GaussianBlur(st * fall, (0, 0), 1.5)
        L = cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)
        return comp.screen(img, L[..., None] * LR.rgb('#ffcf8a') * (.55 * burst + .16 * warm))

    def rings(self, img, u):
        """rings of light opening out from the lens, through the room's air"""
        cx, cy = self.M['wick']
        q = 4
        h, w = H // q, W // q
        L = np.zeros((h, w), f32)
        for k, (delay, amp) in enumerate(((0, 1.0), (3, .8), (7, .65), (12, .5), (18, .38))):
            t = u - delay
            if t < 0: continue
            r = 40 + 1500 * _e(t, 16)
            a = amp * math.exp(-t / 22.) * min(1, t / 2.)
            if a < .01: continue
            cv2.ellipse(L, (int(cx / q * 16), int(cy / q * 16)), (int(r / q * 16), int(r * .42 / q * 16)), 0, 0, 360, a, max(1, int((10 + t * 1.4) / q)), cv2.LINE_AA, 4)
        L = cv2.GaussianBlur(L, (0, 0), 4.0)
        L = cv2.resize(L, (W, H), interpolation=cv2.INTER_LINEAR)
        return comp.screen(img, L[..., None] * rgb('#ffcf8a') * .85)

    def actors(self, f):
        z, ox, oy = self.view(f)
        T = lambda x, y: [float((x - ox) * z + W / 2), float((y - oy) * z + H / 2)]
        out = []
        for a in self._actors(f):
            a = dict(a)
            # position and size stay on the set's ground plane, before the camera push (the heading
            # check reads them as the actor's own movement); contact points are where they are drawn
            if a.get('points'): a['points'] = {k_: T(*v) for k_, v in a['points'].items()}
            out.append(a)
        return out

    def _actors(self, f):
        c = self.M['casement'](f)
        edge = [float(v) for v in c['edge']]
        wick = [float(v) for v in self.M['wick']]
        return otteract.actors('s7', f, self.M) + [
            dict(name='窗扇', prop=True, x=float(self.M['sill'][0]), y=float(self.M['sill'][1]), s=1.0, points=dict(edge=edge, latch_tip=[float(v) for v in c['latch_tip']])),
            dict(name='灯芯', prop=True, x=wick[0], y=wick[1], s=1.0, points=dict(wick=wick)),
        ]
