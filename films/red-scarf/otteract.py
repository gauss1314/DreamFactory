"""The otter's acting in every shot of The Red Scarf.  Owned by the otter lane.

  img = draw(img, key, f, M)    # composite the otter for shot `key` at shot frame f, from the shot's marks M
  acts = actors(key, f, M)      # what the checks need: position on the ground, scale, facing, contact points,
                                # plus the props the otter holds (马灯, 围巾) as their own actors with prop=True

Each shot is act_<key>(f, M) -> Perf (view, pose, props in the cel stack, clip, points).  The character is the
shared model (verticals/anime/world/otter.py) with this film's opt-in shoulders and gripping toes; the timing
helpers and the Perf record come from The Lighthouse Keeper's otteract (imported, not copied).  Animation is on
twos (d = f - f % 2), the fastest drawings of s13 on ones; event moments are read from film.json through world.
Who holds the scarf comes from world.scarf_holder: on the neck the model draws it, in the paws or over the eyes
otteract_scarf draws it, on the gull the gull lane draws it and the otter's neck is bare.
"""
import importlib.util
import copy
import math
import os
import numpy as np
import cv2
from lp.ink import Cel, spl, resample
from lp.paint import rgb, mix
from lp.comp import ease
import otter as O
import world
import props
import otteract_scarf as SC

cv2.setNumThreads(2)
f32 = np.float32
HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location('lk_otteract', os.path.join(HERE, '..', 'lighthouse-keeper', 'otteract.py'))
LK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LK)

tw, seg, keys, blink_at = LK.tw, LK.seg, LK.keys, LK.blink_at
lean, shift, stretch, tail_curve = LK.lean, LK.shift, LK.stretch, LK.tail_curve
Perf = LK.Perf
STAND_H = LK.STAND_H
CROWN = LK.CROWN
PI = math.pi
FPS = 24

# ambient (shadow) colour and the cool sky rim, per part of the colour script
AMB = dict(s2='#3a3c70', s3='#3a3c70', s4='#3a3c70', s5='#3a3c70', s6='#4e3240', s7='#2c2a48', s9='#6a5a78',
           s10='#5a6a92', s12='#5a6a92', s13='#5a6a92', s15='#5a6a92', s16='#6a5a88', s18='#5e5a90', s19='#2c2a48')
RIM2 = dict(s2='#8a8ac0', s3='#8a8ac0', s4='#8a8ac0', s5='#8a8ac0', s6='#8a6a8a', s7='#5a6aa8', s9='#c8b8d8',
            s10='#a8c4e0', s12='#a8c4e0', s13='#a8c4e0', s15='#a8c4e0', s16='#f2c890', s18='#e08a78', s19='#4a5aa0')


def ev_f(key, name, k=0):
    return world.ev_f(key, name, k)


def env_for(key, M, **kw):
    L = M.get('light', dict(dir=(1, -.4), color='#ffb458', amt=.8))
    kw.setdefault('amb', AMB.get(key, '#2c2a48'))
    kw.setdefault('rim2col', RIM2.get(key, '#8ea6d6'))
    return world.expose(O.Env(L, **kw), key)


def scale_k(M):
    return float(M['scale']) / CROWN


def H_otter(M):
    return float(M['scale'])


def finish(P, key, f):
    """this film's model options on every pose: grown-in shoulders; the neck bare unless the otter wears the scarf"""
    P['shoulders'] = 1.0
    P['noscarf'] = world.scarf_holder(key, f) != 'otter_neck' and not P.get('_scarf_on', False)
    return P


def near(V, p, ref):
    return LK._screen_near(V, np.asarray(p, float), np.asarray(ref, float))


def reach(P, key, target):
    return tuple(LK._reach(P, key, np.asarray(target, float)))


def paw_tip(V, P, key, out=2.6):
    """screen point at the toe tips of a paw (where it touches things)"""
    side = -1 if key == 'L' else 1
    sh = LK._shoulder(P, side)
    ax = P.get('armx' + key, 1.0)                     # a stretched arm reaches further (as otter.draw builds it)
    el, pw = O.ik2(sh, np.asarray(P['paw' + key], float), O.ARM1 * ax, O.ARM2 * ax, P['elb' + key])
    fa = O.unit(pw - el)
    return V.p(pw + fa * out)[:2]


def crown(V, P):
    """the top of the head (where something can stand on it)"""
    hd = np.asarray(P['head'], float); Rh = O.head_frame(P)
    return V.p(hd + Rh @ np.array([-1.0, 11.8, 0.0]))[:2]


def rail_y(R, x):
    R = np.asarray(R, float)
    return float(np.interp(x, R[:, 0], R[:, 1]))


def wind_of(key, f):
    w = world.WIND.get(key, (0.0, 0.0, 0.0))
    g = world.gust(key, f)
    return (w[0], w[1], min(1.0, w[2] + g * .6))


# ------------------------------------------------------------------ snow caught on the fur (s2-s5)
def snow_layer(V, P, k, env, seed=0):
    """small clumps of snow on the crown, the back of the neck and the tops of the shoulders, riding with the body"""
    hd = np.asarray(P['head'], float); Rh = O.head_frame(P)
    nek, che = np.asarray(P['neck'], float), np.asarray(P['chest'], float)
    spots = [(hd + Rh @ np.array([-1.5, 10.4, -3.0]), 2.3), (hd + Rh @ np.array([2.5, 10.2, 3.5]), 1.6),
             (nek + [-P['rn'] * .80, 2.0, 0], 2.4), (che + [-P['rc'] * .72, 6.0, -5.0], 2.0), (che + [-P['rc'] * .85, -4.0, 2.0], 1.7)]
    lit = mix(rgb('#d8d6ee'), env.col, .25 * env.amt)
    shd = rgb('#9a9ccc')
    r = np.random.default_rng(4400 + seed)
    blobs = []
    for i, (c, rad) in enumerate(spots):
        sp = V.p(c)
        th = np.linspace(0, 2 * PI, 9, endpoint=False)
        rr = rad * k * (1 + .25 * r.standard_normal(9).clip(-1.5, 1.5))
        poly = np.c_[sp[0] + rr * np.cos(th) * 1.35, sp[1] + rr * np.sin(th) * .5]
        blobs.append(spl(poly, closed=True, n=4))

    def fn(cel):
        for b in blobs:
            cel.fill(b, lit, .95)
            cy = b[:, 1].mean()
            cel.shade(np.vstack([b[b[:, 1] > cy], [[b[:, 0].max() + 2, cy + 40], [b[:, 0].min() - 2, cy + 40]]]), shd, within=b, alpha=.8)
            cel.line(b[b[:, 1] > cy - 1], max(.6, k * .2), mix(env.line, shd, .55), (.2, .2), .1, seed=7, alpha=.6)
    return fn


def snow_kick(x, y, t, k, seed, side=1.0):
    """a few lumps of snow thrown up by a foot leaving the snow, t seconds after it lifted"""
    if t < 0 or t > .45:
        return None
    r = np.random.default_rng(seed)
    bits = []
    for i in range(5):
        vx = side * r.uniform(30, 90) * k / 3.0
        vy = -r.uniform(60, 140) * k / 3.0
        px = x + vx * t; py = y + vy * t + .5 * 900 * k / 3.0 * t * t
        rad = r.uniform(.6, 1.4) * k * (1 - t * 1.3)
        if rad > .4: bits.append((px, py, rad))

    def fn(cel):
        for (px, py, rad) in bits:
            cel.fill(np.array([[px + math.cos(a) * rad * 1.2, py + math.sin(a) * rad] for a in np.linspace(0, 6.28, 7)]), rgb('#d0cdec'), .9)
    return fn


def legs_in_snow(G, depth):
    """hide what is under the snow surface (a line at G with a soft lip) on the leg and tail cels"""
    def clip(ox, oy, w, h):
        yy, xx = np.mgrid[oy:oy + h, ox:ox + w].astype(f32)
        lip = G + depth + 2.0 * np.sin(xx * .07) + 1.2 * np.sin(xx * .19 + 1)
        return np.clip(lip - yy + .5, 0, 1)
    c = clip
    return {'legL': c, 'legR': c, 'tail': c}


# ------------------------------------------------------------------ scarf in the paws
def scarf_held_fn(anchor, d0, key, f, M, env, seed=0, droop=.9, flutter=1.0, lift=0.0, length=1.0, twist=None, fringe=(False, True)):
    Hs = H_otter(M)
    t = tw(f) / FPS
    L = SC.SCARF_REL * Hs * length
    w = SC.WIDTH_REL * Hs
    wnd = wind_of(key, f)
    pts = SC.held(anchor, d0, L, w, t, wnd, droop=droop, flutter=flutter, seed=seed, lift=lift)
    # the band turns over as the flutter runs down it (faster in a stronger wind), more toward the free end
    tw_ = twist or (lambda u: (.25 + .45 * wnd[2] * flutter) * u * math.sin(u * 6.5 - t * (2.0 + 4.0 * wnd[2]) + seed) + .2)
    return SC.band_fn(pts, w, env, seed=seed + tw(f) // 2, twist=tw_, fringe=fringe, t=t, wind=wnd), pts


def ripple(path, amp, t, waves=2.2, speed=2.4, ph=0.0):
    """a travelling ripple down a band held at path[0]: each point pushed sideways (along the local normal),
    growing toward the free end, so a long scarf in a wind waves instead of standing out like a plank"""
    Pp = np.asarray(path, float)
    if len(Pp) < 3:
        return Pp
    seglen = np.hypot(*np.diff(Pp, axis=0).T)
    u = np.r_[0.0, np.cumsum(seglen)] / max(seglen.sum(), 1e-6)
    tg = np.gradient(Pp, axis=0)
    tg = tg / (np.hypot(tg[:, 0], tg[:, 1])[:, None] + 1e-9)
    nr = np.c_[-tg[:, 1], tg[:, 0]]
    w = amp * u ** 1.1 * (np.sin(2 * PI * (u * waves - t * speed) + ph) + .35 * np.sin(2 * PI * (u * waves * 2.1 - t * speed * 1.7) + 1.3 * ph))
    return Pp + nr * w[:, None]


# ================================================================== s2: the shore
# right paw carries the lantern, walks right to left in the snow 0-4.3 s; 4.5 s a faint cry: stops dead, ears up,
# the head turns down to the left.
def _snow_walk(ph, step, lift=7.5):
    P = LK._walk(ph, step=step, lift=lift)
    P['tail'] = tail_curve(ang=-.15 + .06 * math.sin(2 * PI * ph + 1), curl=.12, ln=40, side=.2 * math.sin(2 * PI * ph - 1.2))
    return P


def act_s2(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    xa, xb = float(M['x1']), float(M['x0'])            # walks from the right mark to the left one
    t_stop = int(round(4.3 * FPS)); cry = ev_f('s2', 'cry')
    yaw = PI - .38
    sink = 4.0                                           # feet go this many body units into the snow
    step = 13.0
    u = min(d, t_stop) / t_stop
    xs = xa + (xb - xa) * (u - .06 * math.sin(PI * u) * (u > .85))
    dist = abs(xb - xa) / k
    ph = (xa - xs) / k / (2 * step)
    walking = d < t_stop
    if walking:
        P = _snow_walk(ph, step)
    else:
        P = O.pose()
        st = seg(d, t_stop, t_stop + 6)
        P = shift(P, du=-1.5 * (1 - st))                  # the last step settles
        P['footL'] = (5.0, 2.8, -8.5); P['footR'] = (-1.0, 2.8, 8.5)
        P['tail'] = tail_curve(ang=-.1, curl=.15 + .1 * st, ln=40)
    # the lantern arm: held out a little in front, low
    P['pawR'] = (P['chest'][0] + 12.0, P['chest'][1] + 1.0, 9.5); P['elbR'] = (-.2, -1.0, .8)   # held up and out, clear of the snow
    P['gripR'] = 1.0
    # the near arm swings a little against the stride
    sw = math.sin(2 * PI * ph + .6) if walking else 0.0
    P['pawL'] = (P['chest'][0] + 4.0 + 4.0 * sw, P['chest'][1] - 13.0, -10.0); P['elbL'] = (-.4, -.2, -1)
    P['hpitch'] = -.05
    P['whisk'] = 1.0
    P['wph'] = .25 * (d // 6)
    P['blink'] = blink_at(d, [40, 116])
    # the cry: freeze, ears up, a beat, then the head turns down to the left; the body leans after it
    if d >= cry:
        h = seg(d, cry + 6, cry + 16)
        P['ears'] = keys(d, [(cry, 0.0), (cry + 2, -.35), (cry + 30, -.25)])
        P['hpitch'] = -.05 - .42 * h
        P['hyaw'] = .30 * h
        P['look'] = (.6 * seg(d, cry + 2, cry + 6), -.6 * h)
        P = lean(P, .10 * seg(d, cry + 10, cry + 22))
        P['pawR'] = (P['chest'][0] + 12.0, P['chest'][1] + 1.0, 9.5)
        P['scarf'] = (.6 * math.sin((d - cry) / 5.0) * math.exp(-(d - cry) / 30.0), 0.0)
    else:
        P['scarf'] = (1.2 + .5 * math.sin(4 * PI * ph - 1.0), .5 * math.cos(4 * PI * ph - 1.0))
    P = finish(P, 's2', f)
    y = G + sink * k
    V = O.View(xs, y, k, yaw=yaw, tilt=.10)
    env = env_for('s2', M)
    pts, extra = {}, []
    # lantern: hung from the right paw, swinging behind the stride
    swing = (-.10 + .10 * math.sin(4 * PI * ph - 1.4)) if walking else -.10 * math.cos((d - t_stop) / 4.0) * math.exp(-(d - t_stop) / 14.0)
    grip = paw_tip(V, P, 'R', out=.5) + [0, 1.0 * k]
    fn, lp = props.lantern_hung(grip, props.LANTERN_REL * M['scale'], swing=swing, f=f, seed=2, light=M.get('light'), amb=env.amb, snow=1.0)
    extra.append((V.p(P['pawR'])[2] - 2.0 * k, fn))
    pts['lantern'] = lp['flame']; pts['paw'] = grip
    # footprints: a foot reports where it stands only while it is planted
    if walking:
        for key_, p0 in (('L', ph), ('R', ph + .5)):
            if (p0 % 1.0) < .5:
                pts['foot' + key_] = [float(V.p(P['foot' + key_])[0]), G + 2.0]
            else:
                tl = ((p0 % 1.0) - .5) * (2 * step * k) / (abs(xb - xa) / t_stop) / FPS * 2
                kf = snow_kick(float(V.p(P['foot' + key_])[0]) + 4 * k, G, tl, k, seed=int(p0) * 7 + (key_ == 'R'), side=1.0)
                if kf: extra.append(('front', kf))
    else:
        pts['footL'] = [float(V.p(P['footL'])[0]), G + 2.0]; pts['footR'] = [float(V.p(P['footR'])[0]), G + 2.0]
    extra.append(('front', snow_layer(V, P, k, env, seed=2)))
    p = Perf(xs, G, k, yaw, P, tilt=.10, props=extra, clip=legs_in_snow(G, 1.0), points=pts, facing='left' if walking else None, env=env)
    p.y_draw = y
    return p


# ================================================================== s4: the red scarf
# sets the lantern down on the rock (0.8 s), turns to the crevice, creeps up, reaches slowly; 2.5 s pecked: the paw
# snaps back and is shaken; it thinks; unties the scarf (4.2 s it is off), offers it in both paws, 5.5 s wraps the
# gull, sits back and watches it peep out.
S4 = dict(turn=20, creep=28, crouch=46, reach=50, untie=86, off=101, offer=104, drape=118)


def act_s4(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground']); Hs = H_otter(M)
    T = S4
    nest = np.asarray(M.get('nest', (760, 880)), float); gs = float(M.get('gull_scale', 210))
    spot = np.asarray(M.get('lantern_spot', (1460, 940)), float)
    setdown, peck, wrap = ev_f('s4', 'setdown'), ev_f('s4', 'peck'), ev_f('s4', 'wrap')
    # the peck lands on the paw where the reach ended (the gull reads frame peck-1): the paw stays put
    # under the beak for three frames, then snaps back on ones
    held = peck <= f < peck + 3
    if held:
        d = peck - 2
    env = env_for('s4', M)
    x_set = spot[0] - .30 * Hs                         # standing left of the spot, bent over it
    x_c = nest[0] + .74 * Hs                           # crouched within reach of the crevice
    lh = props.LANTERN_REL * Hs
    pts, extra, others = {}, [], []
    facing = None
    if d < T['turn']:
        # ---- setting the lantern down to its right, turned toward it
        x, yaw = x_set, .55
        bend = keys(d, [(0, .35), (setdown - 4, .62), (setdown, .65), (T['turn'], .3)])
        P = O.pose()
        P = lean(P, bend); P = shift(P, du=-7.0 * bend)
        P['footL'] = (4.0, 2.8, -9.0); P['footR'] = (6.0, 2.8, 9.0)
        V = O.View(x, G, k, yaw=yaw, tilt=.10)
        down = seg(d, 0, setdown, e=lambda t: t * t * (3 - 2 * t))
        base = spot + [0, -45.0 * (1 - down)]
        grip = base + np.array([0, -lh * (.80 + props.BAIL_REL)])
        P['pawR'] = reach(P, 'R', near(V, grip + [0, -1.0 * k], LK._shoulder(P, 1) + [8, -14, 2]))
        P['elbR'] = (0, -.2, 1); P['gripR'] = 1.0 if d < setdown else .3
        P['pawL'] = (12.0, 40.0, -9.0); P['elbL'] = (0, -.3, -1)
        P['hpitch'] = -.35 * bend; P['look'] = (.2, -.7)
        if d >= setdown:
            # the paw lets go of the bail and comes back up
            r_ = seg(d, setdown, T['turn'])
            P['pawR'] = tuple(np.asarray(P['pawR']) * (1 - r_) + np.array([12.0, 40.0, 9.0]) * r_)
        if d < setdown:
            fn, lp = props.lantern_fn(base, lh, f=f, seed=4, light=M.get('light'), amb=env.amb, bail=0.0, snow=1.0)
            extra.append((V.p(P['pawR'])[2] + 1.0, fn))
            pts['lantern'] = lp['flame']
            others.append(dict(name='马灯', prop=True, x=float(base[0]), y=float(base[1]), s=lh / STAND_H, points=dict(base=[float(base[0]), float(base[1])])))
        pts['paw'] = paw_tip(V, P, 'R')
        P['tail'] = tail_curve(ang=-.2, curl=.2)
    else:
        # ---- turned to the crevice (it turns a little toward us to untie and offer the scarf)
        yaw = keys(d, [(T['turn'], .55), (T['creep'], PI - .55), (T['untie'], PI - .55), (T['untie'] + 8, PI - 1.05), (T['drape'], PI - 1.05), (wrap - 4, PI - .6)])
        if d < T['creep']:
            x = x_set
            P = O.pose(); P = lean(P, .2)
        elif d < T['crouch']:
            # a low, careful scuttle: two cycles
            u = seg(d, T['creep'], T['crouch'], e=lambda t: t)
            x = x_set + (x_c - x_set) * (u - .08 * math.sin(2 * PI * u))
            ph = (x_set - x) / k / 22.0
            P = LK._walk(ph, step=11.0, lift=4.0)
            P = lean(P, .25); P = shift(P, du=-4.0)
            facing = 'left'
        else:
            x = x_c
            P = O.pose()
        V0 = O.View(x, G, k, yaw=yaw, tilt=.10)
        crouch = seg(d, T['creep'] + 10, T['reach'])
        if d >= T['crouch']:
            # the crouch: low on its haunches, leaning in
            sit = 1.0 - .45 * seg(d, wrap + 6, wrap + 24)          # after the wrap it sits back
            P = lean(P, .42 * sit); P = shift(P, du=-12.0 * sit)
            P['footL'] = (7.0, 2.8, -9.5); P['footR'] = (5.0, 2.8, 9.5); P['fpL'] = P['fpR'] = .15
        P['tail'] = tail_curve(ang=-.1, curl=.25, ln=40)
        P['pawL'] = (12.0, 38.0 - 10 * crouch, -8.0); P['elbL'] = (0, -.3, -1)
        P['pawR'] = (12.0, 38.0 - 10 * crouch, 8.0); P['elbR'] = (0, -.3, 1)
        P['ears'] = keys(d, [(T['turn'], 0.0), (T['crouch'], .15)])
        P['look'] = (.3, -.3); P['hpitch'] = -.12
        beak = nest + np.array([.30 * gs, -.62 * gs])     # where the gull's head pokes out
        if T['reach'] <= d < peck + 2:
            # the slow reach: the far paw goes out, the body leans after it
            r_ = seg(d, T['reach'], peck, e=lambda t: t * (2 - t))
            P = lean(P, .08 * r_)
            P['armxR'] = 1.0 + .22 * r_                       # the arm stretches the last bit of the way
            P['head'] = (P['head'][0] - 3.0 * r_, P['head'][1] + 1.0 * r_, 0.0)   # the head stays back, wary
            tgt = near(V0, beak + [8.0, 4.0], LK._shoulder(P, 1) + [14, -4, 3])
            P['pawR'] = tuple(np.asarray(P['pawR']) * (1 - r_) + np.asarray(reach(P, 'R', tgt)) * r_)
            P['elbR'] = (.2, -.6, 1)
            P['hpitch'] = -.2; P['look'] = (.6, -.4); P['ears'] = .1
        if peck <= d < T['untie']:
            # ouch: snaps back (on ones), squeezes its eyes, then shakes the paw
            sn = seg(f, peck + 2, peck + 4)
            P = lean(P, -.12 * sn * (1 - seg(d, peck + 8, peck + 16)))
            x = x + .10 * Hs * sn * (1 - .6 * seg(d, peck + 10, peck + 30))
            P['pawR'] = (12.0 - 2 * sn, 46.0, 7.0); P['elbR'] = (-.2, -1, 1); P['gripR'] = .8
            P['squint'] = keys(d, [(peck, 0.0), (peck + 2, .9), (peck + 10, .6), (peck + 16, 0.0)])
            P['mouth'] = keys(d, [(peck, 0.0), (peck + 2, .45), (peck + 10, .3), (peck + 14, 0.0)])
            P['ears'] = keys(d, [(peck, .1), (peck + 2, .8), (peck + 18, .5), (T['untie'], .25)])
            if peck + 6 <= d < peck + 20:
                s_ = math.sin((d - peck - 6) / 2.0 * PI)
                P['pawR'] = (13.0 + 1.5 * s_, 47.0 + 3.0 * s_, 8.0)
            if d >= peck + 20:
                # thinks: looks at the sore paw, then at the gull; the head tilts; the eyes soften
                th_ = seg(d, peck + 20, T['untie'])
                P['hroll'] = .16 * seg(d, peck + 26, peck + 34)
                P['look'] = (.2 + .5 * th_, -.5 + .2 * th_)
                P['hpitch'] = -.2 + .1 * th_
                P['squint'] = .25 * th_
        if d >= T['untie']:
            P['ears'] = .2; P['squint'] = .2; P['hroll'] = .08
            P['smile'] = seg(d, wrap + 8, wrap + 16)
            nk = np.asarray(P['neck'], float)
            if d < T['off']:
                # both paws at the knot; the right pulls the end out
                pull = seg(d, T['untie'] + 6, T['off'])
                P['pawL'] = (nk[0] + 7.0, nk[1] - 5.0, 3.0); P['elbL'] = (0, -1, -1); P['gripL'] = .8
                P['pawR'] = (nk[0] + 10.0 + 6 * pull, nk[1] - 7.0 - 6 * pull, 9.0 + 4 * pull); P['elbR'] = (0, -1, 1); P['gripR'] = 1.0
                P['scarf_to'] = P['pawR']; P['_scarf_on'] = True
                P['hpitch'] = -.25; P['look'] = (0.0, -.8)
            else:
                # off: held out in both paws, then over the gull; the ends meet in front of it at the wrap
                gc = nest + np.array([0.0, -.42 * gs])
                o_ = seg(d, T['off'], T['offer'] + 6)
                dr = seg(d, T['drape'], wrap)
                aw = seg(d, wrap, wrap + 14)
                pa_ = keys(d, [(T['off'], (nk[0] + 8, nk[1] - 8, -6)), (T['offer'] + 6, (21.0, 45.0, -11.5))])
                pb_ = keys(d, [(T['off'], (nk[0] + 12, nk[1] - 10, 8)), (T['offer'] + 6, (21.0, 42.0, 11.5))])
                P = lean(P, .18 * dr)
                if dr > 0:
                    ga = near(V0, gc + [-.05 * gs, -.18 * gs], LK._shoulder(P, -1) + [18, -8, 0])
                    gb = near(V0, gc + [.08 * gs, -.16 * gs], LK._shoulder(P, 1) + [18, -8, 0])
                    pa_ = np.asarray(pa_) * (1 - dr) + np.asarray(reach(P, 'L', ga)) * dr
                    pb_ = np.asarray(pb_) * (1 - dr) + np.asarray(reach(P, 'R', gb)) * dr
                if aw > 0:
                    pa_ = np.asarray(pa_) * (1 - aw) + np.array([12.0, 40.0, -7.0]) * aw
                    pb_ = np.asarray(pb_) * (1 - aw) + np.array([12.0, 40.0, 7.0]) * aw
                # 5.5-6.6 s the paws go with the two ends as they come round the gull (the gull lane reports their
                # roots), so it reads as the otter wrapping it; then they let go and come back to the chest
                fw = seg(d, wrap, wrap + 4) * (1 - seg(d, wrap + 18, wrap + 28))
                roots = _gull_points('s4', f, M, ('scarfA', 'scarfB')) if fw > 0 else None
                if roots is not None:
                    # it bends in over the gull to bring the ends round
                    # (only a little: the head stays back, clear of the gull; the arms are drawn long)
                    P = lean(P, .10 * fw)
                    P = shift(P, df=3.0 * fw)
                    P['armxL'] = P['armxR'] = 1.0 + .85 * fw
                    P['hpitch'] = P.get('hpitch', 0.0) - .25 * fw
                    ra, rb = roots
                    # in this view the left paw has the end the gull lane calls A, the right paw B (they cross
                    # on the breast, and the paws cross with them)
                    fa = np.asarray(reach(P, 'L', near(V0, ra + [0, -1.0 * k], LK._shoulder(P, -1) + [14, -8, -2])))
                    fb = np.asarray(reach(P, 'R', near(V0, rb + [0, -1.0 * k], LK._shoulder(P, 1) + [14, -8, 2])))
                    pa_ = np.asarray(pa_) * (1 - fw) + fa * fw
                    pb_ = np.asarray(pb_) * (1 - fw) + fb * fw
                P['pawL'] = tuple(pa_); P['pawR'] = tuple(pb_); P['elbL'] = (0, -.4, -1); P['elbR'] = (0, -.4, 1)
                P['gripL'] = P['gripR'] = 1.0 if d < wrap else .2 + .7 * fw
                P['look'] = keys(d, [(T['off'], (0.0, -.6)), (T['offer'], (.6, -.3)), (wrap, (.7, -.4))])
                P['hpitch'] = -.15
        V0 = O.View(x, G, k, yaw=yaw, tilt=.10)
        pts['paw'] = paw_tip(V0, P, 'R')
        if T['off'] <= d < wrap:
            a_, b_ = paw_tip(V0, P, 'L', 1.0), paw_tip(V0, P, 'R', 1.0)
            dr = seg(d, T['drape'], wrap)
            gc = nest + np.array([0.0, -.42 * gs])
            if dr <= 0:
                # spread across both paws: the middle sags between them, each end hangs from a paw
                hang = .30 * Hs
                sw_ = 6.0 * math.sin(d / 5.0)
                U_ = SC.slung(a_, b_, SC.SCARF_REL * Hs * .30, 0, sag=1.0, t=d / FPS, wind=wind_of('s4', f), seed=4, n=14)
                path = np.vstack([np.array([a_ + [-8 + sw_, hang], a_ + [-5, hang * .55], a_ + [-1, hang * .12]]), U_[1:-1],
                                  np.array([b_ + [2, hang * .1], b_ + [5, hang * .5], b_ + [7 + sw_, hang * .95]])])
                path = spl(path, n=5)
            else:
                # carried round the gull: the band goes from one paw round the front of its body to the other
                lo = gc + np.array([0.0, .35 * gs])
                th = np.linspace(0, 1, 22)
                mid = (a_ + b_) / 2
                ctl = (lo * .6 + mid * .4) * dr + (mid + [0, .5 * Hs]) * (1 - dr)
                arcp = np.array([a_ * (1 - s) ** 2 + 2 * s * (1 - s) * ctl + b_ * s * s for s in th])
                path = arcp
            fn = SC.band_fn(path, SC.WIDTH_REL * Hs * .8, env, seed=4 + d // 2, twist=lambda u: .22 * math.sin(u * 5.0 + 1.0) + .12, fringe=(True, True),
                            t=d / FPS, wind=wind_of('s4', f))
            extra.append(('front', fn))
            pts_a, pts_b = path[0], path[-1]
            others.append(dict(name='围巾', prop=True, x=float(path[:, 0].mean()), y=float(path[:, 1].max()), s=1.0,
                               points={'a': [float(pts_a[0]), float(pts_a[1])], 'b': [float(pts_b[0]), float(pts_b[1])], 'end': [float(pts_b[0]), float(pts_b[1])]}))
        if wrap <= d <= wrap + 2:
            # the hand-over: both ends together in front of the gull's chest (the gull lane starts from here)
            gc = nest + np.array([0.0, -.42 * gs])
            m_ = gc + np.array([.06 * gs, -.17 * gs])
            others.append(dict(name='围巾', prop=True, x=float(m_[0]), y=float(m_[1]), s=1.0,
                               points={'a': [float(m_[0]) - 4.0, float(m_[1])], 'b': [float(m_[0]) + 4.0, float(m_[1])]}))
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 8)
    P['blink'] = max(P.get('blink', 0.0), blink_at(d, [12, 84, 150]))
    if held:
        # the beak is on the paw: the face goes first (eyes squeeze, ears jump), the paw has not moved yet
        h_ = seg(f, peck, peck + 2)
        P['squint'] = .7 * h_; P['mouth'] = .3 * h_; P['ears'] = .1 + .6 * h_
    P = finish(P, 's4', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.10)
    extra.append(('front', snow_layer(V, P, k, env, seed=4)))
    if d >= setdown:
        others.append(dict(name='马灯', prop=True, x=float(spot[0]), y=float(spot[1]), s=lh / STAND_H, points=dict(base=[float(spot[0]), float(spot[1])])))
    p = Perf(x, G, k, yaw, P, tilt=.10, props=extra, clip=legs_in_snow(G, 3.0), points=pts, facing=facing, env=env)
    p.others = others
    p.y_draw = G + 2.0 * k
    return p


# ================================================================== s5: up the steps, the door
# hugs the gull (wrapped in the scarf), the lantern hangs from the left wrist; up the steps right to left; 4.5 s
# shoulders the cottage door open and leans into the warm light.
def _steps(M):
    st = M.get('steps')
    if st is None or len(st) < 2:
        a, b = np.array([1560.0, 980.0]), np.array([820.0, 690.0])
        st = [tuple(a + (b - a) * i / 5.0) for i in range(6)]
    return np.asarray(st, float)


def act_s5(f, M):
    k = scale_k(M); d = tw(f)
    door_f = ev_f('s5', 'door')
    st = _steps(M)
    dx, dy = M.get('door', (660, 560))
    env = env_for('s5', M)
    yaw = PI - .32
    n = len(st)
    t_top = door_f - 14
    # along the flight: each step a beat (lift a foot, rise, settle)
    u = min(d, t_top) / t_top * (n - 1)
    i0 = int(min(math.floor(u), n - 2)); fr = u - i0
    up = ease(np.clip((fr - .25) / .5, 0, 1))
    x = st[i0][0] + (st[i0 + 1][0] - st[i0][0]) * fr
    y = st[i0][1] + (st[i0 + 1][1] - st[i0][1]) * up
    walking = d < t_top
    P = O.pose()
    if walking:
        P = LK._walk(u * .5, step=10.0, lift=6.0)
        P = lean(P, .12)
    # the last two steps to the door, then the shoulder push
    if d >= t_top:
        top = st[-1]
        x_door = dx + .22 * H_otter(M)
        a_ = seg(d, t_top, door_f)
        x = top[0] + (x_door - top[0]) * a_
        y = top[1]
        P = LK._walk(.5 * a_ + (n - 1) * .5, step=10.0, lift=4.0) if d < door_f else O.pose()
        if d >= door_f - 4:
            # the door opens inward: it gives under the shoulder, the body goes in after it (turned a little
            # away from us, into the doorway), and stays leaning in while it steps over the sill
            push = seg(d, door_f - 6, door_f + 2) - .25 * seg(d, door_f + 4, door_f + 16)
            P = lean(P, .50 * push)
            P = shift(P, du=-3.5 * push)
            P['shrugL'] = 4.0 * push
            # the head stays up and back, turned a little to us, over the gull's head (the shoulder does the work)
            P['head'] = (P['head'][0] - 4.0 * push, P['head'][1] + 3.0 * push, P['head'][2])
            P['_door_push'] = push
            P['squint'] = .4 * seg(d, door_f - 2, door_f + 2) * (1 - seg(d, door_f + 10, door_f + 20))
            x = x - 26.0 * seg(d, door_f, door_f + 12) - 50.0 * seg(d, door_f + 12, 143)
    yaw_in = .30 * seg(d, door_f - 6, door_f + 10)
    yaw = yaw + yaw_in
    # the hug: the bundle low against the chest and belly (the otter's chin over the gull's head, so both
    # faces read), the near paw under it, the far paw round it
    # (low enough that the gull's head sits under the otter's chin and both faces read; the head stretched up)
    P = stretch(P, 2.5)
    P['pawL'] = (P['chest'][0] + 12.5, P['chest'][1] - 21.0, -7.5); P['elbL'] = (.3, -.6, -1); P['gripL'] = .6
    P['pawR'] = (P['chest'][0] + 13.0, P['chest'][1] - 17.0, 6.0); P['elbR'] = (.3, -1, 1); P['gripR'] = .6
    P['hpitch'] = -.16; P['look'] = (.3, -.6); P['hyaw'] = -.22
    if P.pop('_door_push', 0.0) > 0:
        pu = seg(d, door_f - 6, door_f + 2)
        P['hpitch'] = -.16 + .22 * pu; P['look'] = (.6, -.1 * pu - .6 * (1 - pu)); P['hyaw'] = -.22 - .08 * pu
    P['ears'] = .35                                       # into the snow, ears back
    P['squint'] = max(P.get('squint', 0.0), .3)
    P['tail'] = tail_curve(ang=-.2, curl=.15, ln=40)
    P['blink'] = blink_at(d, [30, 90])
    P['whisk'] = 1.0
    P = finish(P, 's5', f)
    V = O.View(x, y, k, yaw=yaw, tilt=-.04)
    pts, extra = {}, []
    hug = V.p(np.asarray(P['chest'], float) + [14.0, -25.0, 0.0])[:2]
    pts['arms'] = hug
    pts['shoulder'] = V.p(LK._shoulder(P, -1) + [3.5, 1.0, -2.0])[:2]
    # the lantern hangs from the left wrist
    sw = -.12 + .10 * math.sin(d / 3.2) if walking else -.05
    grip = paw_tip(V, P, 'L', -1.5) + [0, 2.0 * k]
    fn, lp = props.lantern_hung(grip, props.LANTERN_REL * M['scale'], swing=sw, f=f, seed=5, light=M.get('light'), amb=env.amb, snow=1.0)
    # in front of the bundle (the near arm's pass, after the gull): it dangles below the gull from the wrist
    extra.append(('front', fn))
    pts['lantern'] = lp['flame']
    extra.append(('front', snow_layer(V, P, k, env, seed=5)))
    # facing only on the flat: walking the top to the door, and stepping in over the sill after the push;
    # on the steps it climbs (no facing, not a walk), and the push itself is not a walk either
    flat = t_top <= d < door_f - 6 or d >= door_f + 12
    return Perf(x, y, k, yaw, P, tilt=-.04, props=extra, points=pts, facing='left' if flat else None, env=env)


# ================================================================== s6: by the stove
# sits on the floor and holds out a little fish; the gull turns its head away; 2.5 s it turns back and stares;
# the fish creeps nearer; 6.0 s snapped up and gulped; the otter blinks, then laughs.
def act_s6(f, M):
    k = scale_k(M); d = tw(f); Hs = H_otter(M)
    G = float(M['ground'])
    bx, by = M.get('basket', (760, 830)); gs = float(M.get('gull_scale', 230))
    turn, gulp = ev_f('s6', 'turn'), ev_f('s6', 'gulp')
    beak = np.array([bx + .62 * gs, by - .53 * gs])          # where the gull's beak is when it looks at the fish
    # the set's mark, but never further than an arm and a fish from the beak: it shuffles up to the basket
    x = .5 * (float(M['x0']) + float(M['x1'])) if 'x0' in M else beak[0] + .6 * Hs
    x = min(x, beak[0] + .62 * Hs)
    yaw = PI - .62
    env = env_for('s6', M)
    P = O.pose()
    # sitting: rump on the floor, hind feet out in front, the tail round beside it
    P = shift(P, du=-9.0, names=('pelvis', 'chest', 'neck', 'head', 'pawL', 'pawR'))
    P['footL'] = (13.0, 2.6, -9.5); P['footR'] = (12.0, 2.6, 9.5); P['fpL'] = P['fpR'] = .55
    P['tail'] = tail_curve(base=(-10, 8), ang=.1, curl=.45, ln=36)
    br = .4 * math.sin(2 * PI * f / 52.0)
    P = shift(P, du=br, names=('chest', 'neck', 'head'))
    V0 = O.View(x, G, k, yaw=yaw, tilt=.08)
    offer = seg(d, 0, 10)
    near_ = seg(d, turn + 8, gulp - 4, e=lambda t: t * (2 - t))
    wag = math.sin((d - 24) / 3.0) * seg(d, 24, 30) * (1 - seg(d, 44, 50))
    lean_ = .08 + .14 * near_
    P['armxL'] = 1.0 + .18 * near_
    P = lean(P, lean_)
    fl = props.FISH_REL * Hs
    head_tgt = beak + np.array([60.0 * (1 - near_) + 8.0, 24.0 * (1 - near_)])
    if d >= gulp:
        head_tgt = beak + [8.0, 0.0]
    tail_s = head_tgt + np.array([fl * .92, fl * .28])
    paw_s = tail_s + np.array([6.0, 2.0])
    P['pawL'] = reach(P, 'L', near(V0, paw_s, LK._shoulder(P, -1) + [16, -6, -2]))
    P['elbL'] = (0, -.5, -1); P['gripL'] = 1.0
    P['pawR'] = (13.0, 37.0, 7.0); P['elbR'] = (0, -.5, 1)
    if d < 10:
        P['pawL'] = tuple(np.asarray(P['pawL']) * offer + np.array([12.0, 40.0, -7.0]) * (1 - offer))
    if wag:
        P['pawL'] = (P['pawL'][0], P['pawL'][1] + 1.2 * wag, P['pawL'][2])
    # the face: patient, then hopeful when it turns back, eyes on the beak; the gulp: a blink, then the laugh
    P['look'] = (.5, -.3); P['hpitch'] = -.05
    P['hroll'] = keys(d, [(14, 0.0), (22, .14), (turn, .14), (turn + 6, 0.0)])
    P['ears'] = keys(d, [(0, 0.0), (turn, .15), (turn + 4, -.2), (gulp, -.2)])
    hold = gulp + 14
    if d >= gulp:
        P['blink'] = blink_at(d, [gulp + 4], 2, 2, 3)
        P['ears'] = keys(d, [(gulp, -.3), (hold, -.1), (hold + 10, .1)])
        P['pawL'] = P['pawL'] if d < hold else tuple(np.asarray(P['pawL']) * (1 - seg(d, hold, hold + 14)) + np.array([12.0, 42.0, -7.0]) * seg(d, hold, hold + 14))
        P['gripL'] = 1.0 - .8 * seg(d, gulp, gulp + 4)
        lg = seg(d, hold + 4, hold + 12)
        P['squint'] = .8 * lg; P['smile'] = lg; P['mouth'] = .35 * lg * (1 + .3 * math.sin(d / 2.0))
        P['hroll'] = -.10 * lg; P['hpitch'] = .12 * lg
        P = shift(P, du=.8 * lg * math.sin(d / 2.0), names=('chest', 'neck', 'head'))
    else:
        P['blink'] = blink_at(d, [40, 96])
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 6)
    P = finish(P, 's6', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.08)
    pts, extra = {}, []
    tip = paw_tip(V, P, 'L', 1.0)
    if d < gulp + 3:
        tl = tip + [-3.0, -1.0]
        dv = (head_tgt - tl); dv = dv / (np.hypot(*dv) + 1e-9)
        hd_ = tl + dv * fl * .95
        fn, fp = props.fish_fn(hd_, tl, fl * .26, bend=.15 * math.sin(d / 5.0) if d < turn else .05, light=M.get('light'), amb=env.amb, f=f, seed=6)
        if d < gulp: extra.append(('front', fn))           # from `gulp` the fish is in the gull's beak: the gull lane draws it
        pts['fish'] = hd_
    pts['paw'] = tip
    return Perf(x, G, k, yaw, P, tilt=.08, props=extra, points=pts, env=env)


# ================================================================== s7: the lamp room at night
# oils the lamp, the can tipped at the filler; at each beam the gull ducks: the otter glances over; the second
# time it smiles.
def act_s7(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    x = .5 * (float(M['x0']) + float(M['x1']))
    duck1, duck2 = ev_f('s7', 'duck', 0), ev_f('s7', 'duck', 1)
    env = env_for('s7', M)
    fil = M.get('filler')
    yaw = .25
    t_ = keys(d, [(0, .7), (10, 1.0), (200, 1.0)])
    P = LK._pour_pose(t_)
    P['_tilt'] += .08 * seg(d, 10, 200, e=lambda u: u)
    gl = 0.0
    for dk, sm in ((duck1, 0.0), (duck2, 1.0)):
        g_ = seg(d, dk + 2, dk + 8) * (1 - seg(d, dk + 26, dk + 36))
        gl = max(gl, g_)
        if g_ > 0 and sm:
            P['smile'] = g_; P['squint'] = .4 * g_
    P['hyaw'] = P['hyaw'] * (1 - gl) + .75 * gl
    P['hpitch'] = P['hpitch'] * (1 - gl) + .08 * gl
    P['look'] = (P['look'][0] * (1 - gl) + .8 * gl, P['look'][1] * (1 - gl) + .1 * gl)
    P['blink'] = blink_at(d, [60, 170])
    P['whisk'] = 1.0
    P['_scarf_on'] = False
    P = finish(P, 's7', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.08)
    fn, cp = LK.oil_can(V, P['_can'], P['_tilt'], env, k, seed=d // 6)
    extra = [('front', fn)]
    pts = dict(paw=V.p(P['pawR'])[:2], can=cp['grip'])
    if fil is not None:
        extra.append(('front', LK.oil_stream(V, cp['spout'], np.asarray(fil, float), d, env, k)))
    return Perf(x, G, k, yaw, P, tilt=.08, props=extra, points=pts, env=env)


# ================================================================== s9: learning to fly
# sits on the floor watching the gull on the crate; 2.0 s it flaps (the otter perks up); 4.0 s it jumps and flutters
# over; 6.0 s lands on the otter's head; the scarf slides down over its eyes; it laughs and pushes it back up.
def act_s9(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    x = .5 * (float(M['x0']) + float(M['x1']))
    flap, jump, land = ev_f('s9', 'flap'), ev_f('s9', 'jump'), ev_f('s9', 'land')
    cx, cy = M.get('crate_top', (1320, 700))
    env = env_for('s9', M)
    yaw = .62
    P = O.pose()
    P = shift(P, du=-9.0, names=('pelvis', 'chest', 'neck', 'head', 'pawL', 'pawR'))
    P['footL'] = (13.0, 2.6, -9.5); P['footR'] = (12.0, 2.6, 9.5); P['fpL'] = P['fpR'] = .55
    P['tail'] = tail_curve(base=(-10, 8), ang=.1, curl=.45, ln=36)
    P['pawL'] = (11.0, 33.0, -8.0); P['pawR'] = (11.0, 33.0, 8.0); P['elbL'] = (0, -.4, -1); P['elbR'] = (0, -.4, 1)
    br = .4 * math.sin(2 * PI * f / 50.0)
    P = shift(P, du=br, names=('chest', 'neck', 'head'))
    # watching: up at the crate; at the flap a perk and a grin; the jump: the head follows the gull up and over
    P['hpitch'] = .30; P['look'] = (.6, .45)
    P['ears'] = keys(d, [(0, 0.0), (flap, 0.0), (flap + 2, -.3), (flap + 24, -.1)])
    P['smile'] = seg(d, flap + 4, flap + 12)
    fol = seg(d, jump + 4, land - 2)
    P['hpitch'] = .30 + .45 * fol
    P['hyaw'] = .55 * fol
    P['look'] = (.6 - .8 * fol, .45 + .45 * fol)
    P['mouth'] = .25 * seg(d, jump, jump + 6) * (1 - seg(d, land - 6, land))
    hit = seg(d, land, land + 2) * (1 - seg(d, land + 4, land + 12))
    eyes_on = world.scarf_holder('s9', f) == 'otter_eyes'
    ofs = int(round((world.ev('s9', 'land') + .25) * FPS)); ofe = int(round((world.ev('s9', 'land') + 2.2) * FPS))
    if d >= land:
        # the landing squashes it a little; head comes level under the gull's weight
        P['hpitch'] = .10 - .14 * hit; P['hyaw'] = .15; P['look'] = (0.0, .8 * (1 - seg(d, land + 4, land + 8)))
        P = shift(P, du=-2.0 * hit, names=('chest', 'neck', 'head'))
        P['ears'] = .25
    if d >= ofs:
        lg = seg(d, ofs + 4, ofs + 12)
        P['squint'] = .9 * lg; P['smile'] = lg; P['mouth'] = .4 * lg * (1 + .4 * math.sin(d / 2.0))
        P['hroll'] = .06 * math.sin(d / 3.0) * lg
        if d >= ofe - 12:
            # both paws up to push the scarf back off its eyes
            pu = seg(d, ofe - 12, ofe - 2) * (1 - seg(d, ofe + 4, ofe + 18))
            hd = np.asarray(P['head'], float)
            P['pawL'] = tuple(np.asarray(P['pawL']) * (1 - pu) + (hd + [9.0, 4.0, -6.0]) * pu)
            P['pawR'] = tuple(np.asarray(P['pawR']) * (1 - pu) + (hd + [9.0, 4.0, 6.0]) * pu)
            P['gripL'] = P['gripR'] = pu
            P['elbL'] = (.4, -.4, -1); P['elbR'] = (.4, -.4, 1)
    P['blink'] = blink_at(d, [36, 110])
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 6)
    P = finish(P, 's9', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.08)
    pts, extra = {}, []
    pts['head'] = crown(V, P)
    if eyes_on:
        # the scarf slid off the gull's neck: draped over the head, across the eyes, the ends hanging down
        hd = np.asarray(P['head'], float); Rh = O.head_frame(P)
        Hq = lambda q: V.p(hd + Rh @ np.asarray(q, float))
        sl = seg(d, ofs, ofs + 4)
        up_ = seg(d, ofe - 4, ofe)
        yy = 3.2 + 7.0 * (1 - sl) + 6.0 * up_
        sw = 1.6 * math.sin(d / 4.0)      # the hanging end sways a little while it laughs
        # soft: the band rounds over the side of the head (no corner), sags a little across the eyes, and each
        # hanging end swings like a pendulum, lagging more toward its fringe
        sw2 = 1.6 * math.sin(d / 4.0 - .9)
        ring = [[-3.0 + 1.7 * sw, yy - 38, -16.4 - .4 * sw], [-1.6 + 1.0 * sw, yy - 28, -17.2], [.2 + .4 * sw, yy - 18, -17.5], [2.0, yy - 9.5, -17.0],
                [3.8, yy - 3.2, -15.6], [6.4, yy - .2, -13.4], [10.0, yy + .6, -9.8], [13.2, yy, -4.5], [14.0, yy - .7, .5], [13.4, yy - .2, 5.0],
                [10.0, yy + .6, 9.8], [6.4, yy - .2, 13.4], [3.8, yy - 3.2, 15.6], [2.0, yy - 9.5, 17.0], [.2 + .4 * sw2, yy - 18, 17.5],
                [-1.4 + 1.0 * sw2, yy - 27, 17.2], [-2.6 + 1.6 * sw2, yy - 35, 16.6]]
        Q = np.array([Hq(q) for q in ring])
        zc = V.p(hd)[2]
        vis = Q[:, 2] >= zc - 2.0 * k
        # keep the run of the band that is in front of the head (the far side goes round behind it)
        idx = np.where(vis)[0]
        path = Q[idx[0]:idx[-1] + 1, :2] if len(idx) > 1 else Q[4:6, :2]
        cut = (idx[0] > 0 if len(idx) > 1 else True, idx[-1] < len(ring) - 1 if len(idx) > 1 else True)
        fn = SC.band_fn(spl(path, n=6), SC.WIDTH_REL * H_otter(M) * .78, env, seed=9 + d // 2, twist=lambda u: .15 * math.sin(u * 4 + 1),
                        fringe=(not cut[0], not cut[1]))
        extra.append(('front', fn))
    return Perf(x, G, k, yaw, P, tilt=.08, props=extra, points=pts, env=env)


# ================================================================== s10: the flock
# stands on the gallery beside the gull; 1.0 s the flock goes over: it looks up and follows them right to left;
# 3.0 s the gull calls after them: it looks at the gull, and its ears go slowly down.
def act_s10(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    x = .5 * (float(M['x0']) + float(M['x1']))
    flock, call = ev_f('s10', 'flock'), ev_f('s10', 'call')
    env = env_for('s10', M, rim=1.1)
    yaw = PI - .5
    P = O.pose()
    br = .4 * math.sin(2 * PI * f / 56.0)
    P = shift(P, du=br, names=('chest', 'neck', 'head'))
    P['pawL'] = (10.0, 40.0, -8.0); P['pawR'] = (10.0, 40.0, 8.0)
    up = seg(d, flock + 2, flock + 10) * (1 - seg(d, call - 4, call + 6))
    tr = seg(d, flock + 6, call - 2, e=lambda t: t)
    P['hpitch'] = .55 * up
    P['hyaw'] = (-.45 + .9 * tr) * up
    P['look'] = (.3 * up, .7 * up)
    P['mouth'] = .2 * up
    at_g = seg(d, call, call + 8)
    P['hpitch'] += -.10 * at_g
    P['look'] = (P['look'][0] + .3 * at_g, P['look'][1] - .4 * at_g)
    # the ears go down slowly, the eyes drop, a long blink
    sad = seg(d, call + 12, 180, e=lambda t: t * t * (3 - 2 * t))
    P['ears'] = .75 * sad
    P['hpitch'] -= .15 * sad
    P['look'] = (P['look'][0], P['look'][1] - .4 * sad)
    P['squint'] = .25 * sad
    P['blink'] = blink_at(d, [50, 150], 2, 4, 6)
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 8)
    # a paw goes up to its bare neck, where the scarf used to be
    t_ = seg(d, 130, 150)
    P['pawR'] = tuple(np.asarray(P['pawR']) * (1 - t_) + np.array([P['neck'][0] + 8.0, P['neck'][1] - 4.0, 5.0]) * t_)
    P['gripR'] = .5 * t_
    P['tail'] = tail_curve(ang=-.15, curl=.2, ln=40, side=.1 * math.sin(d / 20.0))
    P = finish(P, 's10', f)
    return Perf(x, G, k, yaw, P, tilt=.08, points={}, env=env)


# ================================================================== s12: the wings
# watches the gull edge along the rail; a step, a paw goes out to stop it, stops halfway and comes back; 4.5 s the
# gust: it flinches, then crouches and leans out toward the rail.
def act_s12(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    x0 = .5 * (float(M['x0']) + float(M['x1']))
    gust = ev_f('s12', 'gust')
    env = env_for('s12', M, rim=1.1)
    yaw = PI - .45
    st = seg(d, 40, 56)
    # 2.5 s: one small step toward the gull (left), then held there; it steps back as it draws the paw in
    stp = seg(d, 58, 68) * (1 - seg(d, 90, 104))
    x = x0 - 50.0 * st - .22 * H_otter(M) * stp
    walking = 40 <= d < 56
    stepping = 58 <= d < 68 or 90 <= d < 104
    if walking:
        P = LK._walk(.5 * st, step=8.0, lift=3.0)
    elif stepping:
        P = LK._walk(.5 * (seg(d, 58, 68) if d < 68 else seg(d, 90, 104)), step=9.0, lift=3.0)
    else:
        P = O.pose()
    P['pawL'] = (10.0, 40.0, -8.0); P['pawR'] = (10.0, 40.0, 8.0)
    # the reach that does not happen (review 2: big enough to read in the wide shot): 2.5 s it steps in, the body
    # pitched well forward, and the right arm goes all the way out and up toward the gull; 3.0 s the paw stops
    # short in the air (a hold, the fingers half open, a small tremble); then it draws the paw back to its chest
    re_ = seg(d, 58, 70) * (1 - seg(d, 84, 100))
    hold = seg(d, 70, 74) * (1 - seg(d, 82, 88))
    P = lean(P, .62 * re_)
    P = shift(P, df=7.0 * re_)
    trem = .8 * math.sin(d * 1.9) * hold
    # the near (left) arm reaches, so it shows in front of the body against the sea
    P['armxL'] = 1.0 + .45 * re_                      # a stretched drawing: the reach reads in the wide shot
    P['shrugL'] = 4.0 * re_
    # straight out from the shoulder, under the chin (not up into the head), a little up toward the bird
    reach_to = LK._shoulder(P, -1) + np.array([36.0, 7.0, -5.0])
    P['pawL'] = tuple(np.array([10.0, 40.0, -8.0]) * (1 - re_) + reach_to * re_ - np.array([3.0, 2.0 - trem, 0.0]) * hold)
    P['elbL'] = (.2, -.6, -1); P['gripL'] = .15 * re_ + .5 * hold
    P['pawR'] = tuple(np.array([10.0, 40.0, 8.0]) * (1 - re_) + np.array([16.0, 44.0, 7.0]) * re_)
    P['look'] = (.5 + .3 * re_, .1 + .5 * re_); P['hpitch'] = .05 + .25 * re_
    P['mouth'] = .25 * re_ * (1 - hold)
    P['ears'] = keys(d, [(0, .3), (56, .1), (88, .1), (100, .55), (gust, .55)])
    P['squint'] = keys(d, [(0, .1), (84, .1), (100, .3)])
    if d >= gust:
        g_ = seg(f, gust, gust + 2)
        P['squint'] = keys(d, [(gust, .3), (gust + 2, .9), (gust + 6, .7), (gust + 10, 0.0)])
        P['ears'] = keys(d, [(gust, .55), (gust + 2, 1.0), (gust + 12, .2), (gust + 18, -.1)])
        P['mouth'] = keys(d, [(gust + 8, 0.0), (gust + 14, .55)])
        # the gust hits: the whole body flinches back and down, paws up before its face, then it throws itself
        # forward to look where the gull went
        fl = g_ * (1 - seg(d, gust + 8, gust + 14))
        P = lean(P, -.38 * fl + .35 * seg(d, gust + 12, 167))
        P = shift(P, df=-6.0 * fl, du=-5.0 * fl - 6.0 * seg(d, gust + 12, 167))
        out = seg(d, gust + 14, 167)
        P['pawL'] = (10.0 + 10 * out + 4 * fl, 42.0 + 6 * out + 16 * fl, -8.0 + 2 * fl); P['pawR'] = (10.0 + 12 * out + 5 * fl, 44.0 + 8 * out + 14 * fl, 8.0 - 2 * fl)
        P['look'] = (.8, -.2)
    P['blink'] = blink_at(d, [24, 80])
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 6) + (2.0 * seg(d, gust, gust + 6) if d >= gust else 0)
    P['tail'] = tail_curve(ang=-.15, curl=.2, ln=40, side=-.3 * seg(d, gust, gust + 4) * (1 - seg(d, gust + 4, gust + 20)))
    P = finish(P, 's12', f)
    return Perf(x, G, k, yaw, P, tilt=.08, points={}, facing='left' if (walking or 58 <= d < 68) else None, env=env)   # the step back is a shuffle, not a walk


# ================================================================== s13: only the scarf
# coils (anticipation), 0.6 s throws itself at the rail (stretched drawings, on ones); 1.4 s the paw closes on the
# end of the scarf; the gull slides out of it; half over the rail, the empty scarf streaming in the wind.
def act_s13(f, M):
    k = scale_k(M)
    lunge, grab = ev_f('s13', 'lunge'), ev_f('s13', 'grab')
    d = f if lunge - 4 <= f < grab + 6 else tw(f)          # the fastest drawings on ones
    G = float(M['ground']); Hs = H_otter(M)
    gp = np.asarray(M.get('grab', (840, 690)), float)
    R = np.asarray(M.get('rail_lean', M.get('rail_top', [(300, 680), (1900, 620)])), float)
    x_start = float(M.get('x1', 1520))
    x_rail = float(M.get('x0', 980))
    env = env_for('s13', M, rim=1.1)
    yaw = PI - .2
    hitf = grab - 6
    # the floor at the foot of the rail (the posts stand on it).  It lands in the middle of a bay between two
    # posts (so no post runs through its head where it goes out under the bars), a little in front of the posts:
    # the hind feet on the walkway, the belly over the lowest bar, head and arms out beyond the railing
    posts = M.get('posts')
    x_land = x_rail
    if posts:
        pb = sorted((float(q[0][0]), float(q[0][1])) for q in posts)
        for i in range(len(pb) - 1):
            if pb[i][0] >= x_rail - 40 and pb[i + 1][0] > pb[i][0] + 100:
                x_land = pb[i][0] + .56 * (pb[i + 1][0] - pb[i][0])
                break
        G_r = float(np.interp(x_land, [q[0] for q in pb], [q[1] for q in pb])) + .045 * Hs
    else:
        G_r = G - .10 * Hs
    hz = float(M.get('horizon', G - Hs))
    k_r = k * max(.6, (G_r - hz) / max(G - hz, 1.0))
    pts, extra, others = {}, [], []
    scr = 0.0
    if d < lunge:
        # alarm, then the coil: down low, weight back, both paws drawn in
        x = x_start
        c_ = seg(d, 2, lunge)
        P = O.pose()
        P = shift(P, du=-9.0 * c_); P = lean(P, .45 * c_)
        P['footL'] = (-2.0, 2.8, -9.0); P['footR'] = (2.0, 2.8, 9.0)
        P['pawL'] = (12.0, 36.0, -8.0); P['pawR'] = (12.0, 36.0, 8.0)
        P['ears'] = .6 * c_; P['look'] = (.9, -.1)
        P['blink'] = 0.0
        P['mouth'] = .3 * c_
        facing = None
    elif d < hitf:
        # the throw: long and low, arms out ahead, hind legs trailing (a stretched drawing)
        u = (d - lunge) / float(hitf - lunge)
        x = x_start + (x_land - x_start) * (1 - (1 - u) ** 1.6)
        P = O.pose()
        P = lean(P, .95 + .35 * u)
        P = stretch(P, 6.0 * (1 - abs(2 * u - 1)))
        P['footL'] = (-14.0 - 6 * u, 6.0, -8.0); P['footR'] = (-6.0, 2.8 + 8 * (1 - u), 8.0); P['fpL'] = P['fpR'] = -.6
        # arms flung out ahead of the face (set after the lean, in the tipped body's own space)
        hd_ = np.asarray(P['head'], float)
        P['pawL'] = reach(P, 'L', hd_ + [12.0, -6.0, -6.0]); P['pawR'] = reach(P, 'R', hd_ + [14.0, -10.0, 6.0])
        P['elbL'] = (-.3, -1, -.3); P['elbR'] = (-.3, -1, .3); P['gripL'] = P['gripR'] = 0.0
        P['ears'] = 1.0; P['mouth'] = .7; P['look'] = (1.0, -.2)
        P['tail'] = tail_curve(ang=.35, curl=-.15, ln=44)
        facing = None                                   # a leap, not a walk (and it goes into depth)
    else:
        # at the rail's foot: hind feet dug into the walkway, hips up, the belly over the lowest bar and the
        # chest, head and both arms down through the gap under the 26 cm bar, out beyond the railing
        x = x_land
        hang = seg(d, hitf, grab)
        P = O.pose()
        P = shift(P, du=13.0)
        P = lean(P, 1.10 + .22 * hang)
        # the hind feet scrabble on the walkway as it lands, then dig in
        scr = math.sin(d / 1.5) * (1 - seg(d, grab, grab + 10))
        P['footL'] = (-12.0, 2.8, -8.5); P['footR'] = (-9.0 - 3.0 * scr, 2.8 + 2.0 * max(scr, 0), 8.5); P['fpL'] = P['fpR'] = -.5
        P['ears'] = keys(d, [(hitf, 1.0), (grab + 10, .9), (grab + 40, .6)])
        P['mouth'] = keys(d, [(hitf, .7), (grab + 8, .5), (grab + 30, .25)])
        P['look'] = (.5, -.8); P['hpitch'] = -.30 - .25 * hang; P['hyaw'] = .45 * hang
        P['tail'] = tail_curve(ang=.30, curl=-.10, ln=42)
        if d >= grab:
            ta = (d - grab) / FPS
            tug = math.sin(ta * 7.5) * math.exp(-ta * 1.6)
            P = lean(P, .07 * tug + .02 * math.sin(ta * 2.1))
            P = stretch(P, 1.0 * math.sin(ta * 2 * PI / 1.1))
            P['tail'] = tail_curve(ang=.30 + .10 * tug, curl=-.10, ln=42, side=.1 * math.sin(ta * 1.7))
        facing = None
    # the leap: an arc from the floor where it starts to the floor at the rail's foot, getting a little smaller
    # as it goes away from us
    if d < lunge:
        Gl = G
    elif d < hitf:
        u_ = (d - lunge) / float(hitf - lunge)
        k = k + (k_r - k) * u_
        Gl = G + (G_r - G) * u_ - .16 * Hs * math.sin(PI * u_)
    else:
        k = k_r
        Gl = G_r
    if d >= hitf:
        # over the bar it turns away from us, into the depth beyond the railing, a little to the left (where
        # the gull went)
        yaw = yaw + 1.35 * seg(d, hitf, grab + 4)
    V0 = O.View(x, Gl, k, yaw=yaw, tilt=.08)
    if d >= hitf:
        # the near paw goes out and down past the walkway's edge to the scarf (still a little short until the
        # grab, then the fist closes); the far paw clamps the lowest bar
        rch = seg(d, hitf, grab)
        shL = LK._shoulder(P, -1)
        P['pawL'] = reach(P, 'L', shL + np.array([16.0 + 3 * rch, -3.0 - 4.0 * rch, -15.0]))
        P['elbL'] = (.3, .6, -1)
        shR = LK._shoulder(P, 1)
        P['pawR'] = reach(P, 'R', shL + np.array([12.0 + 3 * rch, -3.0 - 4.0 * rch, 1.0]))
        P['elbR'] = (0, .6, 1)
        P['gripL'] = 1.0 if d >= grab else .2
        P['gripR'] = .9
        # after the grab: wide eyes, the body sags over the rail, then holds dead still
        if d >= grab:
            P['blink'] = 0.0
            P['squint'] = 0.0
    P['whisk'] = 1.0; P['wph'] = .5 * (d // 4)
    P = finish(P, 's13', f)
    V = O.View(x, Gl, k, yaw=yaw, tilt=.08)
    tip = paw_tip(V, P, 'L', 1.0)
    pts['paw'] = tip
    if lunge <= d < hitf:
        # dry-brush speed lines behind the throw
        def speed(cel, x=x, d=d, Gl=Gl):
            r = np.random.default_rng(1300 + d)
            for i in range(7):
                yy = Gl - r.uniform(.15, .75) * Hs
                x0_ = x + r.uniform(.25, .45) * Hs
                ln_ = r.uniform(.3, .8) * Hs
                cel.line(np.array([[x0_, yy], [x0_ + ln_, yy + r.uniform(-6, 6)]]), r.uniform(1.5, 4.0), mix(env.amb, rgb('#f4f2ee'), .6), (.05, .9), .2, seed=i + d, alpha=.55)
        extra.append((-1e9, speed))
    if world.scarf_holder('s13', f) == 'otter_paw':
        # the empty scarf: one end in the fist, the rest unrolling down and away with the wind
        tt = (d - grab) / FPS
        unroll = min(1.0, .45 + tt * 1.4)
        fn, path = scarf_held_fn(tip, (-1.0, .30), 's13', f, M, env, seed=13, droop=.30 - .20 * min(1, tt), flutter=1.6, lift=1.0 * min(1, tt), length=unroll)
        # 1.4-1.65 s the gull is still in the loop: the far end goes where its neck is (it jerks the band
        # taut), then it slips out and the end lets go into the wind over four frames
        rel = grab + int(round(.25 * FPS))
        nk = _gull_neck('s13', f, M) if d < rel + 4 else None
        if nk is not None:
            Hs_ = H_otter(M)
            tied = SC.slung(tip, nk, 1.06 * float(np.hypot(*(nk - tip))), SC.WIDTH_REL * Hs_, sag=.35, t=tt, wind=wind_of('s13', f), n=len(path), seed=13)
            wf = seg(f, rel, rel + 4)
            path = tied * (1 - wf) + path * wf if wf > 0 else tied
            tw_ = lambda u, t_=tt: .35 * math.sin(u * 6.0 + t_ * 3.0 + 13) + .2
            fn = SC.band_fn(path, SC.WIDTH_REL * Hs_, env, seed=13 + tw(f) // 2, twist=tw_, fringe=(False, True))
        beyond = [(-1e9, fn)]
        others.append(dict(name='围巾', prop=True, x=float(path[-1][0]), y=float(path[-1][1]), s=1.0,
                           points={'end': [float(tip[0]), float(tip[1])], 'a': [float(tip[0]), float(tip[1])], 'b': [float(path[-1][0]), float(path[-1][1])]}))
    else:
        beyond = []
    p = Perf(x, Gl, k, yaw, P, tilt=.08, props=extra, points=pts, facing=facing, env=env)
    p.others = others
    p.near_arm = 'armL'
    if d >= hitf:
        # the near arm reaches down the far side of the bar and the scarf hangs outside the railing: they go
        # behind the bars and below the floor's edge (the rest of the otter is on the walkway, in front)
        p.beyond = (('armL', 'armR', 'head') if d >= grab - 2 else ('armL',), beyond, _railing_mask(M))
    return p


def _railing_mask(M):
    """alpha mask (ox, oy, w, h) -> 0 where the railing's lower bars and posts, or the walkway's edge, are in front
    of something beyond the railing.  Thicknesses from the shared gallery's proportions (gallery_lk: rails 36 mm,
    posts 45 mm, top rail 56 mm = M['rail_w'] px); the floor's edge runs through the posts' feet."""
    ppm = float(M.get('rail_w', 52.0)) / .056
    bars = [np.asarray(r, float) for r in (M.get('rails') or [])[:3]]
    posts = M.get('posts') or []
    pb = sorted((float(q[0][0]), float(q[0][1])) for q in posts)

    def mask(ox, oy, w, h):
        yy, xx = np.mgrid[oy:oy + h, ox:ox + w].astype(f32)
        m = np.ones((h, w), f32)
        xs = xx[0]
        if pb:
            edge = np.interp(xs, [q[0] for q in pb], [q[1] for q in pb])
            m *= np.clip(edge[None, :] - yy + .5, 0, 1)
        for R in bars:
            ry = np.interp(xs, R[:, 0], R[:, 1])
            m *= np.clip(np.abs(yy - ry[None, :]) - .036 * ppm * .54 + .5, 0, 1)
        for (b, t) in posts:
            px = np.interp(yy[:, 0], [min(b[1], t[1]), max(b[1], t[1])], [t[0], b[0]] if t[1] < b[1] else [b[0], t[0]])
            m *= np.clip(np.abs(xx - px[:, None]) - .045 * ppm * .54 + .5, 0, 1)
        return m
    return mask


_GULL_BUSY = [False]


def _gull_neck(key, f, M):
    """the gull lane's reported neck (where the scarf's loop is) this frame, or None.  The gull reads the otter's
    paw at the grab, so a call from inside that read must not ask the gull again (re-entrancy guard only: no
    state is kept between frames)."""
    if _GULL_BUSY[0]:
        return None
    _GULL_BUSY[0] = True
    try:
        import gullact
        for a in gullact.actors(key, f, M):
            if a.get('name') == '海鸥' and 'neck' in (a.get('points') or {}):
                return np.asarray(a['points']['neck'], float)
    except Exception:
        return None
    finally:
        _GULL_BUSY[0] = False
    return None


def _gull_points(key, f, M, names):
    """the gull lane's reported points (screen px) by name this frame, or None if any is missing (same guard as
    _gull_neck: the gull reads the otter's points, so a read from inside that read returns None)"""
    if _GULL_BUSY[0]:
        return None
    _GULL_BUSY[0] = True
    try:
        import gullact
        for a in gullact.actors(key, f, M):
            pp = a.get('points') or {}
            if a.get('name') == '海鸥' and all(n in pp for n in names):
                return [np.asarray(pp[n], float) for n in names]
    except Exception:
        return None
    finally:
        _GULL_BUSY[0] = False
    return None


# ================================================================== s15: empty
# a close three-quarter: the scarf clutched to its chest, eyes wide and unblinking, nothing moves but the whiskers
# and the scarf's fringe in the wind; 3.5 s a bird's shadow crosses its face and it looks up.
def act_s15(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    x = .5 * (float(M['x0']) + float(M['x1']))
    sh = ev_f('s15', 'shadow')
    env = env_for('s15', M, rim=1.0, rim2=.0)  # close up the cool sky rim ran outside the ink line (review 1)
    yaw = PI - .78
    P = O.pose()
    P = lean(P, .06)
    P['pawL'] = (13.0, 50.0, -4.0); P['pawR'] = (12.5, 47.0, 5.0)
    P['elbL'] = (.2, -1, -1); P['elbR'] = (.2, -1, 1)
    P['gripL'] = P['gripR'] = 1.0
    P['look'] = (.35, -.35); P['hpitch'] = -.12
    P['ears'] = .35
    P['blink'] = 0.0
    up = seg(f, sh + 4, sh + 18)                      # on ones: a slow, small lift of the head
    P['hpitch'] = -.12 + .42 * up
    P['look'] = (.35 - .15 * up, -.35 + 1.05 * up)
    P['ears'] = .35 - .4 * up
    P['mouth'] = .14 * seg(f, sh + 10, sh + 20)
    P['whisk'] = 1.0
    P['wph'] = f * .09                                # the whiskers stir in the wind, on ones
    P['zo'] = dict(armL=6.0, armR=6.0)               # the paws close over the wad, in front of it
    P['eye_occl'] = 1.0                               # the far eye goes behind the muzzle as the head lifts (review 2)
    P = finish(P, 's15', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.05)
    # the scarf: crushed between the paws, one end hanging out and stirring
    a_ = paw_tip(V, P, 'L', -1.0); b_ = paw_tip(V, P, 'R', -1.0)
    mid = .5 * (a_ + b_) + np.array([0, 1.5 * k])
    span = max(abs(b_[0] - a_[0]), 8 * k)
    # a soft crumpled bunch, not a roll: rounder, lumpy, creases every way (review 2)
    fn1 = SC.bunch_fn(mid + np.array([0, -1.0 * k]), .50 * span + 4 * k, 8.5 * k, env, seed=15, rot=.35, folds=6, crumple=1.0)
    # one end hangs out of the fist and stirs in the wind, short enough that its fringe is in the picture
    fn2, tail = scarf_held_fn(b_ + [-2 * k, 3 * k], (-1.0, .15), 's15', f, M, env, seed=151, droop=.28, flutter=.45, length=.09,
                              twist=lambda u: .3 + .3 * u)
    extra = [('front', fn2), ('front', fn1)]
    return Perf(x, G, k, yaw, P, tilt=.05, props=extra, points=dict(paw=b_), env=env,
                parts=('torso', 'head', 'scarf', 'armL', 'armR'))


# ================================================================== s16: it flies
# runs to the rail with the scarf in its fist, paws on the bar; 1.0 s the gull comes up past the rail and climbs:
# the otter's head follows it up, mouth open, light in its eyes; 4.0 s the long cry.
def act_s16(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground']); Hs = H_otter(M)
    rise, cry = ev_f('s16', 'rise'), ev_f('s16', 'cry')
    R = np.asarray(M.get('rail_lean', M.get('rail_top', [(300, 790), (1900, 760)])), float)
    x0 = .5 * (float(M['x0']) + float(M['x1']))
    x_r = x0 - .45 * Hs
    env = env_for('s16', M, rim=1.3, glint='#fff8e8')
    yaw = -2.35                  # from behind, three-quarter: it faces out to sea and up after the gull
    run = seg(d, 4, 20)
    x = x0 + (x_r - x0) * run
    walking = 4 <= d < 20
    P = LK._walk(run * 1.0, step=12.0, lift=4.0) if walking else O.pose()
    V0 = O.View(x, G, k, yaw=yaw, tilt=.0)
    if d >= 18:
        # at the rail: both paws on the bar
        for kk, dx_ in (('L', -.06 * Hs), ('R', .02 * Hs)):
            px = x + dx_ - .12 * Hs
            P['paw' + kk] = reach(P, kk, near(V0, np.array([px, rail_y(R, px) - 1.5]), LK._shoulder(P, -1 if kk == 'L' else 1) + [10, -6, 0]))
        P['elbL'] = (0, -.6, -1); P['elbR'] = (0, -.6, 1); P['gripL'] = P['gripR'] = .9
    else:
        P['pawL'] = (12.0, 44.0, -7.0); P['pawR'] = (12.0, 44.0, 7.0); P['gripR'] = 1.0
    # the look up: follows the climb (the gull goes up and out of the top of the frame)
    lk = seg(d, rise - 6, rise + 4) * .3 + .7 * seg(d, rise + 4, 110, e=lambda t: t * (2 - t))
    P['hpitch'] = -.1 + .95 * lk
    P['hyaw'] = .25 + .65 * lk         # the head turns back toward us as it looks up, so the light finds its eyes
    P['look'] = (.2, -.2 + 1.2 * lk)
    P['mouth'] = .3 * seg(d, rise, rise + 8) + .15 * seg(d, cry - 4, cry + 4) * (1 - seg(d, cry + 30, cry + 50))
    P['ears'] = keys(d, [(0, .5), (rise, .5), (rise + 8, -.2)])
    P['smile'] = seg(d, cry + 20, cry + 50)
    P['squint'] = .25 * seg(d, cry + 30, cry + 60)
    P['blink'] = blink_at(d, [150, 210], 2, 3, 4)
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 6)
    P['tail'] = tail_curve(ang=-.1, curl=.2, ln=40, side=.15 * math.sin(d / 16.0))
    P = finish(P, 's16', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.0)
    tip = paw_tip(V, P, 'R', .5)
    fn, path = scarf_held_fn(tip, (-.5, .8), 's16', f, M, env, seed=16, droop=.35, flutter=1.4, lift=.2, length=1.0)
    p = Perf(x, G, k, yaw, P, tilt=.0, props=[('front', fn)], points=dict(paw=tip), env=env)
    p.others = [dict(name='围巾', prop=True, x=float(path[-1][0]), y=float(path[-1][1]), s=1.0, points={'end': [float(tip[0]), float(tip[1])]})]
    return p


# ================================================================== s18: the scarf back on
# the scarf up over its head in one paw; 1.0 s it waves it in the wind, the whole length flying; 5.0 s it brings it
# down and ties it slowly round its neck.
def act_s18(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground']); Hs = H_otter(M)
    wave, tie = ev_f('s18', 'wave'), ev_f('s18', 'tie')
    on_neck = int(round((world.ev('s18', 'tie') + 1.2) * FPS))
    x = .5 * (float(M['x0']) + float(M['x1']))
    # against the sun (low on the left): the face and front fall into a cool shade, a hot rim runs down the
    # sun-side edge, and the scarf glows where the light comes through it
    env = env_for('s18', M, rim=1.8, front=-.55, dark=.24, rim2=.35)
    yaw = PI - .95
    P = O.pose()
    br = .4 * math.sin(2 * PI * f / 54.0)
    P = shift(P, du=br, names=('chest', 'neck', 'head'))
    # up (the far paw, so it shows beside the head with the scarf flying over it): a dip to wind up, the paw goes high, then sways side to side over its head
    ant = seg(d, 4, 12) * (1 - seg(d, 12, 18))
    up = seg(d, 12, wave + 2) * (1 - seg(d, tie, tie + 12))
    sw = math.sin((d - wave) / 18.0 * 2 * PI) * seg(d, wave, wave + 10) * (1 - seg(d, tie - 12, tie)) if d >= wave else 0.0
    P = stretch(P, 5.0 * up)
    P = lean(P, -.12 * up)                             # leans back a little to get the paw up high
    P['footL'] = (2.5, 3.0 + 1.5 * up, -8.5); P['footR'] = (2.5, 3.0 + 1.5 * up, 8.5); P['fpL'] = P['fpR'] = .5 * up   # up on its toes
    sh = LK._shoulder(P, -1)
    P['armxL'] = 1.0 + .58 * up                         # the arm stretches up (a stretched drawing of a happy reach)
    # the fist well up above and out beside the head, clear of it against the sky, so the scarf leaves the fist (review 2)
    top = sh + np.array([3.0 + 5.0 * sw, 44.0, -13.0 - 8.0 * sw])
    P['shrugL'] = 6.0 * up
    P['pawL'] = tuple(np.array([12.0, 44.0, -7.0]) * (1 - up) + np.asarray(top) * up + np.array([0, -3.0 * ant, 0]))
    P['elbL'] = (.2, .3, -1); P['gripL'] = 1.0
    P['pawR'] = (11.0, 41.0, 8.0)
    P['hpitch'] = .25 * up; P['look'] = (.3, .5 * up)
    P['hroll'] = .06 * sw; P['hyaw'] = -.25 * up      # glances up at the flying scarf
    P['smile'] = .6 + .4 * up; P['squint'] = .35
    P['ears'] = -.1
    tie_t = seg(d, tie, on_neck)
    if d >= tie:
        # both paws at the neck, the band round it; then the right paw pulls the knot snug and lets go
        nk = np.asarray(P['neck'], float)
        P['pawL'] = tuple(np.asarray(P['pawL']) * (1 - tie_t) + (nk + [8.0, -3.0, -5.0]) * tie_t)
        P['pawR'] = tuple(np.array([11.0, 41.0, 8.0]) * (1 - tie_t) + (nk + [9.0, -4.0, 6.0]) * tie_t)
        P['armxL'] = 1.0 + (P.get('armxL', 1.0) - 1.0) * (1 - tie_t); P['shrugL'] = P.get('shrugL', 0) * (1 - tie_t)
        P['elbL'] = (0, -1, -1); P['elbR'] = (0, -1, 1); P['gripR'] = tie_t
        P['hpitch'] = -.2 * tie_t + .1 * seg(d, on_neck + 10, on_neck + 24); P['look'] = (.2, -.4 * tie_t)
        P['squint'] = .35 + .3 * seg(d, on_neck + 10, on_neck + 20); P['smile'] = 1.0
        if d >= on_neck:
            pull = seg(d, on_neck, on_neck + 8) * (1 - seg(d, on_neck + 10, on_neck + 22))
            P['pawR'] = tuple(nk + [9.0 + 4 * pull, -5.0 - 6 * pull, 6.0 + 3 * pull])
            P['scarf_to'] = P['pawR'] if pull > .05 else None
            rel = seg(d, on_neck + 10, on_neck + 24)
            P['pawL'] = tuple(np.asarray(P['pawL']) * (1 - rel) + np.array([11.0, 41.0, -8.0]) * rel)
            P['pawR'] = tuple(np.asarray(P['pawR']) * (1 - rel) + np.array([11.0, 42.0, 8.0]) * rel)
            P['scarf'] = (-1.2 - .4 * math.sin(d / 4.0), .4)
    P['blink'] = blink_at(d, [70, 160])
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 6)
    P['tail'] = tail_curve(ang=-.15, curl=.25, ln=40, side=.15 * math.sin(d / 14.0))
    P = finish(P, 's18', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.06)
    pts, extra, others = {}, [], []
    tip = paw_tip(V, P, 'R', .5)
    tipL = paw_tip(V, P, 'L', -.6)                    # inside the closed fist: the fingers wrap the scarf's end
    pts['paw'] = tipL if d < tie else tip
    if world.scarf_holder('s18', f) == 'otter_paw':
        if d < tie:
            # flying from the fist, the whole length out in the wind
            fl = .4 + .6 * up
            fn, path = scarf_held_fn(tipL, (-.6, -.8), 's18', f, M, env, seed=18, droop=1.0 - .85 * up, flutter=1.0 + .8 * up, length=1.0,
                                     lift=.55 * up, twist=lambda u, t_=d / FPS: .55 * math.sin(u * 7.0 - t_ * 9.0) + .15)
            # flying out in the wind: ripples run down it from the fist to the fringe (on twos)
            path = ripple(path, .03 * SC.SCARF_REL * Hs * (.3 + .7 * up), d / FPS, ph=1.1)
            fn = SC.band_fn(path, SC.WIDTH_REL * Hs * .95, env, seed=18 + d // 2, twist=lambda u, t_=d / FPS: .55 * u * math.sin(u * 7.0 - t_ * 9.0) + .15,
                            fringe=(False, True), t=d / FPS, wind=wind_of('s18', f))
        else:
            # round the neck: from the right paw behind the neck to the left paw, the ends hanging
            nk = np.asarray(P['neck'], float)
            a_ = paw_tip(V, P, 'L', -.5)
            back = V.p(nk + [-4.0, 2.0, 0.0])[:2]
            sag = (1 - tie_t)
            path = np.array([tip + [0, 30 * sag], tip, back + [0, -6], a_, a_ + [0, 40 * sag + 6]])
            path = spl(path, n=6)
            bl = seg(d, tie, tie + 16)
            # round 3: the scarf keeps its length while it comes down; what the loop round the neck does not use yet
            # hangs from the right paw's end and is taken up as the paw winds it round (it used to shrink to the
            # short loop in a few drawings, a jump at 124-128)
            take = seg(d, tie, on_neck + 6)
            fly = None
            if take < 1:
                _, fly = scarf_held_fn(tipL, (-.6, -.8), 's18', f, M, env, seed=18, droop=1.0 - .85 * up, flutter=1.0 + .8 * up, length=1.0, lift=.55 * up)
                Lf = float(np.hypot(*np.diff(fly, axis=0).T).sum()); Lb = float(np.hypot(*np.diff(path, axis=0).T).sum())
                E = .7 * max(0.0, Lf - Lb) * (1 - take)
                if E > 2.0:
                    s0 = path[0]; dn = np.array([-.8, .6])             # streaming downwind, not down to the floor
                    sway = np.array([1.0, .42]) * 10.0 * math.sin(d / 5.0)
                    ext = np.array([s0 + dn * E * u + sway * u * u for u in (1.0, .75, .5, .25)])
                    path = np.vstack([ext, path])
            if bl < 1:
                # coming down out of the wind: the flying shape eases into the loop round the neck
                A = resample(fly, max(2.0, Hs * .01)); B = resample(path, max(2.0, Hs * .01))
                m_ = 40
                ia = np.linspace(0, len(A) - 1, m_); ib = np.linspace(0, len(B) - 1, m_)
                A = np.c_[np.interp(ia, np.arange(len(A)), A[:, 0]), np.interp(ia, np.arange(len(A)), A[:, 1])]
                B = np.c_[np.interp(ib, np.arange(len(B)), B[:, 0]), np.interp(ib, np.arange(len(B)), B[:, 1])]
                e_ = bl * bl * (3 - 2 * bl)
                path = A[::-1] * (1 - e_) + B * e_     # the fringe end of the flying scarf becomes the hanging end
            fn = SC.band_fn(path, SC.WIDTH_REL * Hs, env, seed=181 + d // 2, fringe=(True, True))
        if d < tie:
            # behind the whole otter: the fist closes over its end and it flies away from the head
            extra.append((-1e9, fn))
        elif d < tie + 8:
            # just behind the head (the far paw holds it up behind the head), in front of the far arm
            zs = V.p(np.asarray(P['head'], float))[2] + 2.0 * k
            extra.append((zs, fn))
        else:
            extra.append(('front', fn))
        others.append(dict(name='围巾', prop=True, x=float(path[-1][0]), y=float(path[-1][1]), s=1.0, points={'end': [float(pts['paw'][0]), float(pts['paw'][1])]}))
    p = Perf(x, G, k, yaw, P, tilt=.06, props=extra, points=pts, env=env)
    p.others = others
    return p


# ================================================================== s19: the shadow in the light
# alone at the lens, wiping it with the corner of the scarf; 4.0 s a far gull's cry: it stops, looks out of the
# window; 7.5 s a gull's shape slides through the beam; it smiles and gives the scarf a little tug.
def act_s19(f, M):
    k = scale_k(M); d = tw(f)
    G = float(M['ground'])
    x = .5 * (float(M['x0']) + float(M['x1']))
    call, glimpse = ev_f('s19', 'call'), ev_f('s19', 'glimpse')
    env = env_for('s19', M)
    lens = np.asarray(M.get('lens', (x + .35 * M['scale'], G - .80 * M['scale'])), float)
    # the turn: the head goes first (to the cry, on the left), the body comes round after it, a little
    # dip in the middle; at the end it stands three-quarter to us, facing the window on the left
    yaw0, yaw1 = .30, PI - .55
    tb_ = seg(d, call + 6, call + 26)
    yaw = yaw0 + (yaw1 - yaw0) * tb_
    head_abs = yaw0 + (yaw1 - .10 - yaw0) * seg(d, call + 2, call + 16)
    # 7.5 s: the head follows the shape through the beam, right to left, a little further round and up
    trk = seg(d, glimpse, glimpse + 22, e=lambda t: t)
    head_abs += .22 * trk
    # then, smiling, the face comes back round toward us a little (so the smile reads), still looking out
    back_ = seg(d, glimpse + 24, glimpse + 46)
    head_abs -= .50 * back_
    P = O.pose()
    P = shift(P, du=-1.6 * math.sin(PI * tb_))
    # wiping: small slow circles on the glass with the scarf's corner, the head down over the paw
    wipe = 1.0 - seg(d, call + 2, call + 10)
    hold = 1.0 - seg(d, call, call + 2)                   # the cry: the paw stops dead on the glass
    ph = (min(d, call) / 9.0) * 2 * PI
    V0 = O.View(x, G, k, yaw=yaw0, tilt=.08)
    tgt_s = lens + np.array([16.0 * math.cos(ph) - 4.0, 11.0 * math.sin(ph)])
    P = stretch(P, 2.0 * wipe)
    P['shrugR'] = 2.5 * wipe
    if wipe > 0:
        tb = near(V0, tgt_s, LK._shoulder(P, 1) + [14, 10, 4])
        P['pawR'] = tuple(np.asarray(reach(P, 'R', tb)) * wipe + np.array([12.0, 42.0, 8.0]) * (1 - wipe))
    else:
        P['pawR'] = (12.0, 42.0, 8.0)
    P['elbR'] = (-.2, -1, 1); P['gripR'] = 1.0 * wipe + .3 * (1 - wipe)
    P['scarf_to'] = P['pawR'] if wipe > .2 else None
    P['zo'] = {'scarf': 12.0} if wipe > .2 else {}
    P['pawL'] = (11.0, 42.0, -8.0); P['elbL'] = (0, -.5, -1)
    # the look: down at the paw while it wipes (eyes following the circles), then out of the window
    lw_ = seg(d, call + 2, call + 14)
    P['hpitch'] = -.26 * (1 - lw_) + .06 * lw_ + .07 * trk - .05 * back_
    P['look'] = ((.5 + .1 * math.cos(ph) * hold) * (1 - lw_) + (.75 + .25 * back_) * lw_, -.6 * (1 - lw_) + (.05 + .12 * trk) * lw_)
    P['hyaw'] = float(np.clip(yaw - head_abs, -1.3, 1.3))
    P['hroll'] = .05 * (1 - lw_)
    P['ears'] = keys(d, [(0, 0.0), (call, 0.0), (call + 2, -.35), (call + 30, -.15), (glimpse, -.15), (glimpse + 2, -.4), (glimpse + 40, -.1), (glimpse + 60, .05)])
    # the shape in the light: the eyes open, the mouth a little; then the smile spreads
    oh = seg(d, glimpse, glimpse + 4) * (1 - seg(d, glimpse + 14, glimpse + 22))
    P['mouth'] = .22 * oh
    sm = seg(d, glimpse + 12, glimpse + 30)
    P['smile'] = sm; P['squint'] = .5 * sm
    P['mouth'] = max(P['mouth'], .12 * sm)
    P = lean(P, .04 * seg(d, call + 20, glimpse) + .04 * oh)
    # the tug: the near paw comes up to the scarf at the neck and pulls its end down a little, twice
    tg = seg(d, glimpse + 36, glimpse + 46) * (1 - seg(d, glimpse + 76, glimpse + 90))
    if tg > 0:
        nk = np.asarray(P['neck'], float)
        P['pawL'] = tuple(np.array([11.0, 42.0, -8.0]) * (1 - tg) + (nk + [9.0, -5.0 - 3.0 * max(0.0, math.sin((d - glimpse - 40) / 5.0)), -4.0]) * tg)
        P['gripL'] = tg
        P['elbL'] = (.2, -.8, -1)
        P['scarf'] = (.2, -1.0 * tg)
    P['blink'] = blink_at(d, [50, call + 26, glimpse - 30, glimpse + 64, 320], 2, 3, 4)
    P['whisk'] = 1.0; P['wph'] = .3 * (d // 6)
    P['tail'] = tail_curve(ang=-.3, curl=.25, ln=40, side=.15 * tb_)
    P = finish(P, 's19', f)
    V = O.View(x, G, k, yaw=yaw, tilt=.08)
    cl = V.p(np.asarray(P['pawR'], float) + [1.8, 2.4, 0])[:2] if wipe > .2 else None
    pts = dict(paw=paw_tip(V, P, 'R') if wipe > 0 or tg <= 0 else paw_tip(V, P, 'L'))
    if cl is not None: pts['cloth'] = cl
    return Perf(x, G, k, yaw, P, tilt=.08, points=pts, env=env)


# ================================================================== dispatch
ACTS = {'s2': act_s2, 's4': act_s4, 's5': act_s5, 's6': act_s6, 's7': act_s7, 's9': act_s9, 's10': act_s10, 's12': act_s12,
        's13': act_s13, 's15': act_s15, 's16': act_s16, 's18': act_s18, 's19': act_s19}


def perf(key, f, M):
    fn = ACTS.get(key)
    if fn is None:
        return None
    return fn(f, M)


def draw(img, key, f, M):
    p = perf(key, f, M)
    if p is None:
        return img
    env = p.env or env_for(key, M)
    sd = (tw(f) // 2) + 17 * (sum(map(ord, key)) % 101)
    y = getattr(p, 'y_draw', p.y)
    V = O.View(p.x, y, p.k, yaw=p.yaw, tilt=p.tilt, roll=p.roll)
    between = M.get('between')
    if getattr(p, 'beyond', None):
        bparts, bprops, bmask = p.beyond
        bb_ = [getattr(e[1], 'bb', None) for e in bprops]
        bb_ = [b for b in bb_ if b is not None]
        broi = (min(b[0] for b in bb_), min(b[1] for b in bb_), max(b[2] for b in bb_), max(b[3] for b in bb_)) if bb_ else None
        buf, X0, Y0 = O.draw(img, V, p.P, env, seed=sd, lw=p.lw, extra=bprops, parts=bparts, roi=broi, ret_layer=True)
        hb, wb = buf.shape[:2]
        buf = buf * bmask(X0, Y0, wb, hb)[..., None]
        Hh, Ww = img.shape[:2]
        x0, y0, x1, y1 = max(0, X0), max(0, Y0), min(Ww, X0 + wb), min(Hh, Y0 + hb)
        if x1 > x0 and y1 > y0:
            s_ = buf[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - s_[..., 3:4]) + s_[..., :3]
        p = copy.copy(p)
        p.parts = tuple(q for q in (p.parts or ('torso', 'head', 'scarf', 'armL', 'armR', 'legL', 'legR', 'tail')) if q not in bparts)
    # props that reach far from the body (the scarf in the wind) widen the otter's drawing box
    bbs = [getattr(e[1], 'bb', None) for e in p.props]
    bbs = [b for b in bbs if b is not None]
    roi = (min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs)) if bbs else None
    if callable(between):
        # body, far arm, head, tail -> whatever the set puts between (a rail) -> the near arm over it
        nr = getattr(p, 'near_arm', 'armL')
        allp = ('torso', 'head', 'scarf', 'armL', 'armR', 'legL', 'legR', 'tail')
        base = tuple(q for q in (p.parts or allp) if q != nr)
        O.draw(img, V, p.P, env, seed=sd, lw=p.lw, clip=p.clip, extra=[e for e in p.props if e[0] != 'front'], parts=base, roi=roi)
        img = between(img, f)
        O.draw(img, V, p.P, env, seed=sd, lw=p.lw, clip=p.clip, extra=[e for e in p.props if e[0] == 'front'], parts=(nr,), roi=roi)
        return img
    O.draw(img, V, p.P, env, seed=sd, lw=p.lw, clip=p.clip, extra=p.props, parts=p.parts, roi=roi)
    return img


def actors(key, f, M):
    p = perf(key, f, M)
    if p is None:
        return []
    a = dict(name='水獭', x=float(p.x), y=float(p.y), s=float(p.k * CROWN / STAND_H))
    if p.facing:
        a['facing'] = p.facing
    if p.points:
        a['points'] = {k_: [float(v[0]), float(v[1])] for k_, v in p.points.items()}
    return [a] + list(getattr(p, 'others', []))
