"""The young gull's acting in every shot of The Red Scarf.  Owned by the gull lane.

  img = draw(img, key, f, M)    # composite the gull for shot `key` at shot frame f, from the shot's marks M
  acts = actors(key, f, M)      # position, scale, contact points (feet, beak, body, seat), air

Every shot is a function act_<key>(f, M) -> Perf (where and how big, the pose, the scarf, props, points).
Character animation is on twos (d = f - f % 2); the fastest wingbeats go on ones and use stretched
drawings.  Key poses, holds, anticipation and overshoot are written out per shot; follow-through (scarf
ends, tail, crown down) lags behind the body.  Event moments come from film.json through world.ev.
Only this lane reads the otter: otteract.actors() gives the paw, arms, fish and head the gull acts on.
"""
import math
import numpy as np, cv2
from lp.paint import rgb, mix
from lp.comp import ease
import otter as O
import gull as G
import world

cv2.setNumThreads(2)
f32 = np.float32
FPS = 24


# ------------------------------------------------------------------ timing helpers
def tw(f, n=2):
    return f - f % n


def seg(t, a, b, e=ease):
    """eased 0..1 over seconds [a, b]"""
    if t <= a: return 0.0
    if t >= b: return 1.0
    return float(e((t - a) / float(b - a)))


def out_(t, p=2.0):
    return 1 - (1 - t) ** p


def in_(t, p=2.0):
    return t ** p


def keys(t, ks, e=ease):
    """[(sec, value)] -> eased value; scalars, tuples or pose dicts"""
    if t <= ks[0][0]: return ks[0][1]
    for (a, va), (b, vb) in zip(ks[:-1], ks[1:]):
        if t < b:
            u = float(e((t - a) / float(b - a)))
            if isinstance(va, dict): return G.lerp(va, vb, u)
            return tuple(np.asarray(va, float) * (1 - u) + np.asarray(vb, float) * u) if np.ndim(va) else va + (vb - va) * u
    return ks[-1][1]


def blink_at(t, starts, close=.08, hold=.08, open_=.16):
    b = 0.0
    for s in starts:
        if s <= t < s + close: b = max(b, (t - s) / close)
        elif s + close <= t < s + close + hold: b = 1.0
        elif s + close + hold <= t < s + close + hold + open_: b = max(b, 1 - (t - s - close - hold) / open_)
    return b


def shiver(d, amp=1.0):
    """a cold shiver on twos: alternating small offsets"""
    s = 1.0 if (d // 2) % 2 else -1.0
    return amp * s * (.65 + .35 * math.sin(d * .37))


def flap(ph, power=1.0):
    """wing parameters through one wingbeat, ph 0..1: a downstroke (0 .. .45) with the tips bent up under load,
    then an upstroke with the hand half folded.  Returns (wing dict, body lift in units)"""
    ph = ph % 1.0
    if ph < .45:
        t = ph / .45
        u = ease(t)
        w = dict(spread=1.0, roll=.95 - 1.65 * u * power, bend=.65 * math.sin(math.pi * t) * power,
                 sweep=.18 * math.sin(math.pi * t), twist=0.0)
        lift = 3.0 * math.sin(math.pi * t) * power
    else:
        t = (ph - .45) / .55
        u = ease(t)
        w = dict(spread=1.0 - .42 * math.sin(math.pi * t) * power, roll=-.70 * power + (.95 + .70 * power) * u,
                 bend=-.30 * math.sin(math.pi * t), sweep=-.12 * math.sin(math.pi * t), twist=0.0)
        lift = -1.6 * math.sin(math.pi * t) * power
    return w, lift


def with_wings(P, w, sides='LR'):
    Q = dict(P)
    for s in sides:
        for k_, v in w.items(): Q['w' + s + '_' + k_] = v
    return Q


def flap_at(f, hz, ph0=0.0, power=1.0, ones=True):
    """the wingbeat phase of frame f: on ones (fast), or on twos"""
    ff = f if ones else tw(f)
    return flap(ph0 + ff / FPS * hz, power)


def rail_y(M, x, key='rail_top'):
    R = np.asarray([p[:2] for p in M[key]], float)
    return float(np.interp(x, R[:, 0], R[:, 1]))


def wind_body(key, yaw, extra=0.0):
    """world.WIND (screen dx, dy, strength) as a push on the scarf ends in body space (f, u)"""
    dx, dy, st = world.WIND.get(key, (0.0, 0.0, 0.0))
    st = st + extra
    return (dx * math.cos(yaw) * st, -dy * st * .3)


def scarf_wind(key, extra=0.0):
    """world.WIND as the screen (dx, dy, strength) the scarf bands take; extra: a gust's added strength"""
    dx, dy, st = world.WIND.get(key, (0.0, 0.0, 0.0))
    return (dx, dy, float(min(1.0, st + extra)))


def otter_points(key, f, M):
    """the otter's reported points this frame ({} if the otter lane has not reported them yet)"""
    try:
        import otteract
        for a in otteract.actors(key, f, M):
            if a.get('name') == '水獭':
                return {k_: np.asarray(v, float) for k_, v in (a.get('points') or {}).items()}, a
    except Exception:
        pass
    return {}, None


# ------------------------------------------------------------------ performance record
class Perf:
    def __init__(self, V, P, scarf=None, env=None, points=None, gx=None, gy=None, air=None, ballistic=False, facing=None,
                 extra=(), seed=None, clip=None, visible=True, sil=None, lw=None):
        self.V, self.P, self.scarf, self.env = V, P, scarf, env
        self.points = dict(points or {})
        self.gx, self.gy, self.air, self.ballistic, self.facing = gx, gy, air, ballistic, facing
        self.extra, self.seed, self.clip, self.visible, self.sil, self.lw = list(extra), seed, clip, visible, sil, lw


AMB = dict(s3='#55588e', s4='#55588e', s5='#55588e', s6='#5a4658', s7='#2c2a48', s9='#6a5a78', s10='#7a86b0', s12='#7a86b0',
           s13='#7a86b0', s14='#6a7aa8', s16='#8a7098', s17='#5e5a90', s19='#1c1a30')
RIM2 = dict(s3='#8a8cc8', s4='#8a8cc8', s5='#8a8cc8', s6='#8a6a8a', s7='#6070b0', s9='#9a8ab0', s16='#f2c890', s17='#e8a87a')


# s5-s7: the key (lantern, stove, lamp) comes from the side, not from the lens: lit frontally the pale head went flat
# cream and read as a white mask; with the light grazing it, its far side turns into the cool half-tone, the same
# shaded grey-brown head as in s3/s4/s9/s10 (the palette is untouched; only the light's angle changes)
SIDE_LIT = dict(s5=dict(front=.05), s6=dict(front=.05), s7=dict(front=.05))


def env_for(key, M, **kw):
    L = dict(M.get('light') or dict(dir=(.6, -.8), color='#ffc46b', amt=.8))
    a = dict(amb=AMB.get(key, '#6a6a90'), rim2col=RIM2.get(key, '#8ea6d6'))
    if M.get('backlit'):
        # against the low sun: the body goes into a soft violet half-tone, the outline burns gold
        a.update(dark=.32, front=-.25, rim=1.5)
    a.update(kw)
    return world.expose(G.GEnv(L, **a), key)


def k_of(M, mul=1.0):
    gs = M.get('gull_scale') or .7 * M.get('scale', 300)
    return float(gs) * mul / G.STAND_U


def juvenile_backlit(key, M):
    """against a low sun (s16, s17) the half-tone goes a deep warm brown, so the young gull stays dark and mottled and
    never reads as one of the white adults; the gold stays on its edges"""
    return env_for(key, M, dark=.55, front=-.25, rim=1.6, amb='#5a4040')


# ================================================================== s3: in the crevice
# the hurt left wing (s3-s7): half out from the body and hanging, the hand trailing so the primaries lie on the
# ground beside it, feathers out of place; it reads at a glance as the wing that won't fold
HURT = dict(wL_droop=1.0, wL_spread=.32, wL_roll=-.12, wL_sweep=-.6, wL_bend=.25, wL_mess=1.0)


def act_s3(f, M):
    d = tw(f); t = d / FPS
    hiss = world.ev('s3', 'hiss')
    tx, ty = M.get('gull', (900, 860))
    k = k_of(M)
    # cowering: sunk down on its legs into a fluffed ball, the head pulled into the shoulders, eyes half shut, the
    # hurt left wing hanging loose.  The lantern's light comes in from the right
    cower = G.pose(**HURT, puff=1.0, body=(0.0, 16.5, 0.0), head=(12.0, 37.5, 0.0), pitch=.06, hyaw=-.25, hpitch=-.14,
                   squint=.55, snow=1.0, blink=.25, tail=-.12, tuck=1.0)   # legs folded under the belly
    back = G.pose(cower, head=(9.0, 37.0, 0.0), pitch=.0, hyaw=.85, hpitch=-.05, squint=.15, blink=0.0, puff=1.1)
    # the hiss: it does not stand up; it thrusts the head out low at the light with the beak wide, every feather on
    # end, and half opens the good wing out to the side (low, not raised), the bad one sagging open
    # the good (far) wing comes up half open over the back: the arm raised, the wrist bent forward, the hand swept
    # back with the primaries fanned apart, its upper surface turned to us; the head turns three-quarters to the light
    # (round 2: the neck pulled in, not thrust out, the beak gaping up at the light; only the good right wing
    # comes up, the hurt left one stays hanging on the ground)
    threat = G.pose(cower, body=(0.0, 17.0, 0.0), head=(15.0, 41.0, 0.0), pitch=.08, hyaw=1.1, hpitch=.32, gape=1.0,
                    squint=0.0, blink=0.0, puff=1.5, wR_spread=.66, wR_roll=.9, wR_sweep=.6, wR_bend=.35, wR_twist=.3,
                    wR_crook=.7, wR_fan=1.6, tail=.08, tailfan=.7)
    wary = G.pose(cower, head=(13.0, 38.5, 0.0), hyaw=.8, hpitch=-.06, squint=.2, blink=0.0, puff=1.15)
    P = keys(t, [(0.0, cower), (1.3, cower), (1.75, back), (1.92, back), (2.0, threat), (2.55, threat), (3.2, wary), (6.0, wary)])
    if 2.0 <= t < 2.6:
        P = dict(P); P['gape'] = P['gape'] * (.85 + .15 * (1 if (d // 2) % 2 else 0))   # the hiss trembles
    if t < 1.3:
        P = dict(P); P['blink'] = max(P['blink'], blink_at(t, [.6]))
    elif t >= 3.4:
        P = dict(P); P['blink'] = blink_at(t, [4.1, 5.4])
    amp = 1.0 if t < 1.7 else (.0 if t < 3.0 else .8)
    sv = shiver(d, amp)
    P = dict(P); P['roll'] = P['roll'] + .025 * sv
    yaw = math.pi / 2 + .45
    # it sits back inside the gap, not on the open snow in front of it: a little deeper (higher on screen, smaller),
    # its rear under the right-hand jaw (the shot hands that jaw over as M['gull_clip']), only the front half and the
    # hanging left wing out in the mouth of the gap
    gs = float(M.get('gull_scale', 420))
    tx, ty = tx + S3_IN[0] * gs, ty + S3_IN[1] * gs
    k = k * S3_IN[2]
    V = G.view_at(G.feet_body(P), tx + 1.2 * sv, ty, k, yaw=yaw, tilt=.12)
    pf = Perf(V, P, gx=tx, gy=ty)
    pf.post = gap_shade
    return pf


S3_IN = (.42, -.03, .82)    # the gull's seat in the gap: dx, dy (x gull_scale) and size, from the mark M['gull']


def gap_shade(buf, X0, Y0, M):
    """down in the crevice the gull is in the gap's shade: only the lantern, low from the right, reaches it, so it
    falls off toward the left (the head side, deeper in) and toward the top (under the overhang); cool, not grey"""
    h, w = buf.shape[:2]
    a = buf[..., 3]
    ys, xs = np.nonzero(a > .05)
    if xs.size == 0: return buf
    xl, xr, yt, yb = xs.min(), xs.max(), ys.min(), ys.max()
    u = np.clip((np.arange(w, dtype=f32) - xl) / max(1, xr - xl), 0, 1)[None, :]
    v = np.clip((np.arange(h, dtype=f32) - yt) / max(1, yb - yt), 0, 1)[:, None]
    m = (.70 + .26 * u) * (.88 + .12 * v)
    dark = rgb('#2a2a52')
    out = buf.copy()
    out[..., :3] = buf[..., :3] * m[..., None] + (1 - m)[..., None] * .35 * dark[None, None] * a[..., None]
    return out


# ================================================================== s4: the red scarf
def act_s4(f, M):
    d = tw(f); t = d / FPS
    peck, wrap = world.ev('s4', 'peck'), world.ev('s4', 'wrap')
    tx, ty = M.get('nest', (760, 880))
    k = k_of(M)
    yaw = .85
    # it starts as s3 left it, sunk into a ball on folded legs; as the otter crouches and reaches it gets up on
    # its feet to face the paw
    # facing right, the hurt left wing is on the far side: swept further back so its hand trails out behind the tail
    # on the snow (hanging straight down it read as a third leg)
    hurt = dict(HURT, wL_spread=.42, wL_roll=-.02, wL_sweep=-1.05)
    sit = G.pose(**hurt, puff=1.1, body=(0.0, 17.0, 0.0), head=(12.0, 38.5, 0.0), pitch=.06, hyaw=.1, hpitch=-.06,
                 squint=.25, snow=1.0, tail=-.12, tuck=1.0)
    base = G.pose(**hurt, puff=.7, head=(13.0, 55.0, 0.0), pitch=.12, hyaw=.1, hpitch=-.05, squint=.3, snow=1.0, tail=-.1)
    wary = G.pose(base, head=(6.0, 53.0, 0.0), pitch=.02, hyaw=.0, hpitch=.10, squint=0.0, puff=.95, wR_spread=.2, wR_roll=.2)
    cock = G.pose(wary, head=(2.0, 54.0, 0.0), pitch=-.05, hpitch=.2, gape=.25)
    strike = G.pose(wary, head=(26.0, 54.0, 0.0), pitch=.22, hpitch=-.18, gape=0.0, squint=.2, tail=.2)
    after = G.pose(wary, head=(10.0, 56.0, 0.0), hpitch=.05, gape=.0)
    calm = G.pose(base, wL_droop=1.0, wL_spread=.0, wR_spread=0.0, puff=.4, squint=0.0, head=(15.0, 60.0, 0.0), hyaw=.15,
                  hpitch=.12, snow=.6)
    curious = G.pose(calm, hroll=.32, hpitch=.22, head=(16.0, 63.0, 0.0))
    P = keys(t, [(0.0, sit), (1.0, sit), (1.6, wary), (2.15, wary), (2.38, cock), (2.5, strike), (2.62, strike), (2.95, after),
                 (4.0, after), (5.0, wary), (5.5, wary), (6.2, calm), (6.9, calm), (7.3, curious), (8.0, curious)])
    P = dict(P)
    pts = {}
    # the peck: the beak lands on the otter's paw (the otter reports it); without it, on the mark in front
    op, _ = otter_points('s4', f, M)
    if 2.38 <= t < 2.95:
        V0 = G.view_at(G.feet_body(P), tx, ty, k, yaw=yaw, tilt=.1)
        # the beak follows the otter's paw this frame through the strike (the otter holds it there, pecked, to 2.62 s)
        op2, _ = otter_points('s4', min(f, int((peck + .12) * FPS)), M)
        paw = op2.get('paw', np.array([tx + 2.1 * k * G.STAND_U * .55, ty - k * G.STAND_U * .55]))
        w_ = seg(t, 2.38, 2.5) * (1 - seg(t, 2.62, 2.95))
        P2 = G.reach_head(P, V0, G.beak_body, paw, maxd=22.0)
        P['head'] = tuple(np.asarray(P['head']) * (1 - w_) + np.asarray(P2['head']) * w_)
    sv = shiver(d, 1.0 if t < wrap else max(0.0, 1 - (t - wrap) / .4) * .6)
    P['roll'] += .02 * sv
    P['blink'] = max(P.get('blink', 0.0), blink_at(t, [.7, 3.4, 6.6]))
    scarf = None
    if world.scarf_holder('s4', f) == 'gull':
        # wrapped on over 1.3 s: the loose loop of the hand-over gathers up round it, tightens, the ends cross and drop
        scarf = ('wrap', seg(t, wrap, wrap + 1.3), t, scarf_wind('s4'), M.get('scale'))
        P['snow'] = .35
    V = G.view_at(G.feet_body(P), tx + 1.0 * sv, ty, k, yaw=yaw, tilt=.1)
    perf = Perf(V, P, scarf=scarf, gx=tx, gy=ty)
    return perf


# ================================================================== s5: carried home
def act_s5(f, M):
    d = tw(f); t = d / FPS
    door = world.ev('s5', 'door')
    op, oa = otter_points('s5', f, M)
    k = k_of(M) if 'gull_scale' in M else float(M.get('scale', 260)) * .7 / G.STAND_U
    if 'arms' in op:
        ax, ay = op['arms']
    elif oa is not None:
        ax, ay = oa['x'] - .08 * M.get('scale', 260), oa['y'] - .5 * M.get('scale', 260)
    else:
        ax, ay = 1200.0 - 90 * t, M.get('ground', 980) - .5 * M.get('scale', 260)
    yaw = math.pi - .55
    P = G.pose(**HURT, puff=.3, head=(15.0, 61.0, 0.0), hyaw=-.1, hpitch=.06, snow=.5, pitch=.25,
               footL=(-4.0, 10.0, -5.0), footR=(-4.0, 10.0, 5.0))
    look = keys(t, [(0, 0.0), (1.4, 0.0), (1.9, -.55), (2.8, -.55), (3.3, .1), (4.3, .1), (4.6, .35), (6.0, .35)])
    P['hyaw'] = look
    P['hpitch'] = .06 + .2 * seg(t, 4.4, 4.9)
    P['blink'] = blink_at(t, [1.0, 3.6])
    P['squint'] = .25 * seg(t, 4.5, 4.9)            # the warm light from the door
    V = G.view_at(np.array(P['body']), ax, ay, k, yaw=yaw, tilt=.0)
    return Perf(V, P, scarf=('wrap', 1.0, t, scarf_wind('s5'), M.get('scale')), gx=ax, gy=ay)


# ================================================================== s6: by the stove
def act_s6(f, M):
    d = tw(f); t = d / FPS
    turn, gulp = world.ev('s6', 'turn'), world.ev('s6', 'gulp')
    bed = M.get('basket_bed', M.get('basket', (760, 830)))
    k = k_of(M)
    yaw = .7
    sit = G.pose(**HURT, puff=.35, body=(0.0, 21.0, 0.0), pitch=.15, tuck=1.0,                     # sitting in the blanket: the feet are under it
                 head=(16.0, 53.0, 0.0), hpitch=.05)
    away = G.pose(sit, hyaw=-1.05, hpitch=.22, squint=.45, head=(13.0, 54.0, 0.0))            # nose up, turned away
    peek = G.pose(away, hyaw=-.55, squint=.1)
    stare = G.pose(sit, hyaw=.05, hpitch=-.08, squint=0.0, head=(19.0, 53.0, 0.0), look=(.4, -.1))
    dip = G.pose(stare, head=(12.0, 49.0, 0.0), hpitch=-.15, pitch=.05)
    snap = G.pose(stare, head=(30.0, 52.0, 0.0), pitch=.35, hpitch=-.1)
    gulp_up = G.pose(sit, head=(13.0, 60.0, 0.0), hpitch=.95, pitch=.3, squint=.6)
    content = G.pose(sit, hpitch=.05, squint=.7, puff=.55, head=(15.0, 54.0, 0.0), hroll=.12)
    P = keys(t, [(0.0, stare), (0.6, stare), (1.0, away), (1.9, away), (2.2, peek), (2.5, stare), (4.6, stare), (5.3, stare),
                 (5.75, dip), (5.92, dip), (6.0, snap), (6.12, snap), (6.5, gulp_up), (7.5, gulp_up), (8.0, content), (9.0, content)])
    P = dict(P)
    op, _ = otter_points('s6', f, M)
    fish = op.get('fish')
    # the eyes follow the fish while it moves; the beak meets it at the gulp
    if 2.5 <= t < 6.0 and fish is not None:
        V0 = G.view_at(G.seat_body(P), bed[0], bed[1], k, yaw=yaw, tilt=.1)
        hp = V0.p(np.array(P['head']))[:2]
        dv = fish - hp
        P['hpitch'] = P['hpitch'] - .25 * float(np.clip(dv[1] / (40 * k), -1, 1))
    if 5.92 <= t < 6.4:
        V0 = G.view_at(G.seat_body(P), bed[0], bed[1], k, yaw=yaw, tilt=.1)
        tgt = fish if fish is not None else V0.p(G.beak_body(snap))[:2]
        w_ = seg(t, 5.92, 6.0) * (1 - seg(t, 6.12, 6.4))
        P2 = G.reach_head(P, V0, G.beak_body, tgt, maxd=34.0)
        P2 = G.reach_head(P2, V0, G.beak_body, tgt, maxd=34.0)      # the head's pitch moves the beak too: once more
        P['head'] = tuple(np.asarray(P['head']) * (1 - w_) + np.asarray(P2['head']) * w_)
    P['gulp'] = seg(t, 6.55, 7.5) if 6.55 <= t < 7.6 else -1.0
    P['gape'] = .35 * seg(t, 5.8, 5.95) * (1 - seg(t, 5.98, 6.02)) + .25 * (6.12 <= t < 6.5)
    P['blink'] = max(blink_at(t, [3.4, 8.4]), 0.0)
    V = G.view_at(G.seat_body(P), bed[0], bed[1], k, yaw=yaw, tilt=.1)
    perf = Perf(V, P, scarf=('wrap', 1.0, t, None, M.get('scale')), gx=bed[0], gy=bed[1])
    # the fish in the beak: from the snatch until it is gone down the throat (drawn here, the otter lets go at the gulp)
    if gulp <= t < 6.55:
        q = seg(t, 6.12, 6.5)
        b = V.p(G.beak_body(P))[:2]
        hd = V.p(np.array(P['head']))[:2]
        dv = (b - hd) / (np.hypot(*(b - hd)) + 1e-6)
        try:
            import props
            ln = getattr(props, 'FISH_REL', .3) * M.get('scale', 440) * (1 - .8 * q)
            head = b - dv * ln * .25 - np.array([0, 0]) * 0
            tail = b + dv * ln * .75 * (1 - q) + np.array([0, ln * .2 * (1 - q)])
            fn, _ = props.fish_fn(head, tail, ln * .22, bend=.3 * math.sin(t * 30), light=M.get('light'), f=f)
            perf.extra.append(('front', fn))
        except Exception:
            pass
    return perf


# ================================================================== s7: the lamp room at night
def act_s7(f, M):
    d = tw(f); t = d / FPS
    ducks = world.EVENTS['s7']['duck']
    tx, ty = M.get('drum_top', (1500, 640))
    k = k_of(M)
    yaw = math.pi - .5
    perch = G.pose(**HURT, puff=.45, body=(0.0, 27.0, 0.0), head=(15.0, 59.0, 0.0), hpitch=.12, hyaw=-.15)
    duck = G.pose(perch, head=(10.0, 45.0, 0.0), hpitch=-.15, puff=.9, squint=.9, blink=.6, pitch=.05)
    P = perch
    for dt in ducks:
        u = seg(t, dt - .12, dt) * (1 - seg(t, dt + .35, dt + 1.4))
        if u > 0: P = G.lerp(P, duck, u)
    P = dict(P)
    P['look'] = (.3 * math.sin(t * 2 * math.pi / 8.0 + 1.0), .2)         # following the turning lens
    P['blink'] = max(P['blink'], blink_at(t, [3.3, 7.6]))
    V = G.view_at(G.feet_body(P), tx, ty, k, yaw=yaw, tilt=.12)
    return Perf(V, P, scarf=('wrap', 1.0, t, None, M.get('scale')), gx=tx, gy=ty)


# ================================================================== s9: practice flight, landing on the otter's head
def act_s9(f, M):
    t_ = f / FPS; d = tw(f); t = d / FPS
    flp, jump, land = world.ev('s9', 'flap'), world.ev('s9', 'jump'), world.ev('s9', 'land')
    cx, cy = M.get('crate_top', (1320, 700))
    ground = M.get('ground', 950)
    k = k_of(M)
    yaw = math.pi - .35
    op, oa = otter_points('s9', f, M)
    head_pt = op.get('head')
    if head_pt is None:
        head_pt = np.array([M.get('x0', 860), ground - M.get('scale', 450) * .72])
    stand = G.pose(head=(17.0, 63.0, 0.0), hyaw=-.1, hpitch=.08)
    crouch = G.pose(stand, body=(0.0, 25.0, 0.0), pitch=.4, head=(19.0, 54.0, 0.0), hpitch=-.1, tail=.2)
    air = 0.0
    tilt = .06
    if t_ < flp - .35:
        P = G.pose(stand, look=(.2, 0.0)); P['blink'] = blink_at(t, [.8])
        P['hroll'] = .2 * seg(t, .9, 1.2) * (1 - seg(t, 1.3, 1.5))
        gx, gy = cx, cy
        V = G.view_at(G.feet_body(P), cx, cy, k, yaw=yaw, tilt=tilt)
    elif t_ < jump - .4:
        # flap practice on the crate: three beats on ones, a hop on the last
        P = G.lerp(stand, crouch, seg(t_, flp - .35, flp - .05) * (1 - seg(t_, flp, flp + .2)))
        if t_ >= flp - .05:
            w, lift = flap_at(f - int((flp - .05) * FPS), 3.2)
            P = with_wings(P, w)
            P['tail'] = .15; P['tailfan'] = .5
        hop = max(0.0, math.sin(math.pi * np.clip((t_ - (flp + .9)) / .45, 0, 1))) * 5.5   # a little hop: the feet stay over the crate
        gx, gy = cx, cy
        V = G.view_at(G.feet_body(P), cx, cy - hop * k, k, yaw=yaw, tilt=tilt)
        air = hop * k
    elif t_ < jump:
        P = G.lerp(stand, crouch, seg(t_, jump - .4, jump - .1))
        gx, gy = cx, cy
        V = G.view_at(G.feet_body(P), cx, cy, k, yaw=yaw, tilt=tilt)
    elif t_ < land:
        # the flight: an arc from the crate to the otter's head, flapping hard (powered, not thrown)
        u = (t_ - jump) / (land - jump)
        p0 = np.array([cx, cy], float); p1 = np.asarray(head_pt, float)
        mid = (p0 + p1) / 2 + np.array([0, -1.2 * k * G.STAND_U])
        q = u
        pos = (1 - q) ** 2 * p0 + 2 * (1 - q) * q * mid + q * q * p1
        w, lift = flap_at(f, 3.6, power=1.0 - .25 * seg(u, .7, 1.0))
        P = G.pose(stand, body=(0.0, 30.0, 0.0), pitch=.25 - .35 * seg(u, .7, 1.0), tuck=.8 * (1 - seg(u, .75, .95)),
                   head=(18.0, 60.0, 0.0), hpitch=.1, tail=.1, tailfan=.6 + .4 * seg(u, .7, 1.0))
        P = with_wings(P, w)
        if u > .82:   # brake: wings forward, feet down
            P = with_wings(P, dict(sweep=.35, roll=.2 + .4 * math.sin(f * .9), spread=1.0, bend=.4))
        gx, gy = pos[0], ground
        V = G.view_at(G.feet_body(P), pos[0], pos[1] - lift * k, k, yaw=yaw, tilt=tilt)
        air = ground - (pos[1] - lift * k)
    else:
        # landed on the otter's head: balance, flap, settle, then a head tilt
        tl = t_ - land
        P = G.pose(stand, body=(0.0, 27.0, 0.0), pitch=.15)
        if tl < .7:
            w, lift = flap_at(f, 3.8, power=1.0 - tl / .8)
            P = with_wings(P, w)
            P['pitch'] = .15 + .2 * math.sin(tl * 14) * (1 - tl / .7)
        else:
            sp = max(0.0, 1 - (tl - .7) / .4)
            P = with_wings(P, dict(spread=.6 * sp, roll=.3 * sp, sweep=0.0, bend=0.0))
        P['hroll'] = .35 * seg(tl, 1.2, 1.5)
        P['hyaw'] = .5 * seg(tl, 1.0, 1.4)
        P['blink'] = blink_at(t, [land + 1.8])
        gx, gy = head_pt[0], ground
        V = G.view_at(G.feet_body(P), head_pt[0], head_pt[1], k, yaw=yaw, tilt=tilt)
        air = ground - head_pt[1]
    holder = world.scarf_holder('s9', f)
    # indoors: still air, except the rush of its own flight (it flies left, so the ends stream back to the right)
    fly = seg(t_, jump, jump + .3) * (1 - seg(t_, land - .2, land + .2))
    scarf = ('loose', (1.0, 0.0, .55 * fly), t_, None, 0.0, M.get('scale')) if holder == 'gull_loose' else None
    return Perf(V, P, scarf=scarf, gx=gx, gy=gy, air=air)


# ================================================================== the gallery: s10, s12, s13
def act_s10(f, M):
    t_ = f / FPS; d = tw(f); t = d / FPS
    fl, call = world.ev('s10', 'flock'), world.ev('s10', 'call')
    x = 1150.0
    y = rail_y(M, x)
    k = k_of(M)
    yaw = math.pi - .3
    st = G.pose(head=(16.0, 63.0, 0.0), hyaw=.0, hpitch=.05)
    watch = G.pose(st, hpitch=.55, hyaw=-.25, head=(14.0, 66.0, 0.0), look=(-.3, .5))
    follow = G.pose(watch, hpitch=.5, hyaw=.35)
    pre = G.pose(follow, head=(13.0, 58.0, 0.0), hpitch=.2, body=(0.0, 28.0, 0.0), pitch=.15)
    cry = G.pose(st, head=(20.0, 70.0, 0.0), hpitch=.95, hyaw=.2, gape=1.0, pitch=.38, body=(0.0, 31.0, 0.0),
                 wL_spread=.35, wR_spread=.35, wL_roll=.25, wR_roll=.25, tail=.2, tailfan=.4)
    after = G.pose(st, hpitch=.45, hyaw=.45, head=(18.0, 65.0, 0.0), pitch=.3)
    P = keys(t, [(0, st), (fl - .3, st), (fl + .3, watch), (2.2, follow), (2.7, pre), (2.92, pre), (call, cry), (call + .9, cry),
                 (call + 1.4, after), (8.0, after)])
    P = dict(P)
    if call <= t < call + .9:
        P['gape'] = .8 + .2 * math.sin(t * 40)
    P['blink'] = blink_at(t, [.6, 5.6])
    wb = wind_body('s10', yaw)
    V = G.view_at(G.feet_body(P), x, y, k, yaw=yaw, tilt=.06)
    return Perf(V, P, scarf=('loose', scarf_wind('s10'), t_, None, 0.0, M.get('scale')), gx=x, gy=y)


def act_s12(f, M):
    t_ = f / FPS; d = tw(f); t = d / FPS
    gst = world.ev('s12', 'gust')
    k = k_of(M)
    # shuffle left along the rail in four little side-hops, turn into the wind, open, hesitate, open
    x0, x1 = 1000.0, 760.0
    hops = [(.2, .45), (.6, .85), (1.0, 1.25), (1.4, 1.65)]
    x = x0
    hop = 0.0
    for i, (a, b) in enumerate(hops):
        u = seg(t, a, b)
        x -= (x0 - x1) / len(hops) * u
        if a <= t < b: hop = math.sin(math.pi * (t - a) / (b - a)) * 5.0
    y = rail_y(M, x)
    yaw = keys(t, [(0, math.pi - .25), (1.7, math.pi - .25), (2.1, .35), (2.6, .35), (3.0, 1.0), (7.0, 1.0)])   # turns into the wind, then square to it
    st = G.pose(head=(16.0, 63.0, 0.0), hpitch=.08)
    face = G.pose(st, hpitch=.2, squint=.35, head=(19.0, 60.0, 0.0), pitch=.32)
    opn = G.pose(face, w_spread=1.0, w_roll=.3, w_sweep=.1, w_bend=.2, w_twist=-.3, wL_twist=.75, wR_twist=.75, tailfan=.8, puff=.0)
    half = G.pose(face, w_spread=.55, w_roll=.15, w_sweep=-.05, w_twist=.6, w_bend=.3, tailfan=.4, hpitch=-.05, head=(15.0, 58.0, 0.0), squint=0.0)
    P = keys(t, [(0, st), (1.8, st), (2.2, face), (2.5, face), (3.1, opn), (3.4, opn), (3.8, half), (4.0, half), (4.4, opn), (gst, opn)])
    P = dict(P)
    gx, gy = x, y
    air = hop * k
    if t_ >= gst:
        # the gust: lifted, flipped back over the rail and gone, wings flailing
        tg = t_ - gst
        g = world.gust('s12', f)
        P = flail(P, f, min(1.0, tg / .3))
        P['pitch'] = .3 + tg * 2.2
        P['gape'] = .7 * (tg < 1.0)
        P['squint'] = 0.0; P['hpitch'] = .3
        P['tuck'] = .5
        # lifted first (the peak about 0.4 s in), then thrown back over the top bar and away from us: it shrinks as
        # it goes out beyond the rail, drifts a little with the wind (right to left), and drops behind the bars and
        # then below the walkway's edge, which hides it (the shot draws rails and floor over the gull)
        # (it only goes a little way out: in s13 it hangs just beyond the bars on the caught scarf, so it must not
        # shrink to a far speck here; it drops steeply past the edge instead)
        sc = 1.0 - .18 * _smooth01(tg / 1.2)
        dx = -(80 * tg + 25 * tg * tg)
        dy = -(210 * tg) + 330 * tg * tg
        k = k * sc
        P['roll'] = -tg * 3.2
        V = G.view_at(np.array(P['body']), x + dx, y - 30 * k_of(M) + dy, k, yaw=yaw, tilt=.06, roll=-tg * 3.2)
        air = y - (y - 30 * k + dy)
        gx = x + dx
    else:
        V = G.view_at(G.feet_body(P), x, y - hop * k, k, yaw=yaw, tilt=.06)
    P['blink'] = blink_at(t, [.9, 3.9]) if t_ < gst else 0.0
    # the scarf round its neck: the gust tears at it, the ends stream out downwind and up as it tumbles
    g_ = world.gust('s12', f)
    wb = wind_body('s12', yaw, 2.6 * g_)
    slack = min(1.0, max(0.0, (t_ - gst) / .4)) if t_ >= gst else 0.0
    return Perf(V, P, scarf=('loose', scarf_wind('s12', .9 * g_), t_, None, slack, M.get('scale')), gx=gx, gy=gy, air=air)


def _smooth01(u):
    u = min(max(u, 0.0), 1.0); return u * u * (3 - 2 * u)


def act_s13(f, M):
    """s13 picks up where s12 left it: blown over the top bar it dropped past the walkway's edge, and the long end of
    the scarf caught over the low bar (the 0.26 m one).  So it opens hanging there, beyond the bars and just below
    the edge, head and thrashing wings above the edge line, choked by the loop round its neck.  Its weight drags the
    caught end down off the bar; the otter's paw closes on that end at `grab` as it slips; one jerk, then the loops
    run out and the gull drops out of sight below the edge."""
    t_ = f / FPS
    grab = world.ev('s13', 'grab')
    # it hangs about a quarter metre beyond the rail, so it is further off than the otter at the bars: the shot's
    # gull_scale is 0.7 x the otter's at the otter's own distance; at the hanging point the camera's scale is about
    # three quarters of that (gallery cam.scale at radius 3.05 m against 2.7 m).  A shot may give it as gull_scale_hang.
    gs = float(M.get('gull_scale_hang') or .75 * (M.get('gull_scale') or .7 * M.get('scale', 300)))
    k = gs / G.STAND_U
    ground = M.get('ground', 1010)
    gf = int(grab * FPS + .5)
    op, _ = otter_points('s13', gf, M)
    gx0, gy0 = M.get('grab', (840, 690))
    paw = op.get('paw', np.array([gx0, gy0 + 80], float))
    # the caught end: over the low bar straight above where the paw will close, sliding down off it from 0.7 s
    bar = np.array([paw[0], rail_y(M, paw[0], 'rail_lean') if M.get('rail_lean') is not None else paw[1] - 70], float)
    P = G.pose(head=(18.0, 62.0, 0.0), gape=.55, hpitch=.55, tuck=.15, puff=.45, pitch=-.1)
    # hanging, it beats both wings out wide (not the tumble's flail, whose far wing stood up behind the head
    # like a crest): spread, beating up and down on ones, the tips flung outward
    for s_, ph in (('L', 0.0), ('R', 1.3)):
        P['w' + s_ + '_spread'] = .88 + .12 * math.sin(f * .9 + ph)
        P['w' + s_ + '_roll'] = .55 * math.sin(f * 1.25 + ph)
        P['w' + s_ + '_bend'] = .25 + .2 * math.sin(f * 1.25 + ph + .8)
        P['w' + s_ + '_sweep'] = .15
    P['tailfan'] = .6 + .3 * math.sin(f * .7)
    if t_ < grab:
        slip = seg(t_, .7, grab - .04)
        end = bar * (1 - slip) + paw * slip
        # hangs below and a little downwind (left) of the caught end, swinging; slides lower as the loops give
        # (it hangs downwind of the caught end, so the otter's lunge toward the end doesn't cover it)
        hang = 130 + 35 * seg(t_, 0.0, grab)
        swing = math.sin(t_ * 3.4 + .6) * (1 - .4 * seg(t_, 0, grab))
        nk = end + np.array([-70 - 60 * slip - 14 * swing, hang]) + np.array([3 * math.sin(f * 1.1), 2 * math.cos(f * 1.7)])
        rl = .18 * swing - .1
        reach = (end[0], end[1], 1.0)
    else:
        tf = t_ - grab
        # the jerk: caught short for a beat (bounced up toward the paw), then out of the loops and down
        end = paw
        hang = 130 + 35
        jerk = -30 * math.sin(min(tf / .25, 1) * math.pi) * (tf < .25)
        drop = max(tf - .25, 0)
        nk = paw + np.array([-130 - 14 * math.sin(grab * 3.4 + .6) * .6 + 40 * min(tf / .25, 1) - 25 * tf,
                             hang + jerk + 160 * drop + 900 * drop * drop])
        rl = -.1 + 2.6 * drop
        reach = None
    yaw = math.pi - .6
    # place the body so that its neck lands on nk
    V0 = G.view_at(np.array(P['body']), 0.0, 0.0, k, yaw=yaw, tilt=.06, roll=rl)
    nb = V0.p(np.array(P['body']) + np.array([12.0, 18.0, 0.0]))
    bx, by = nk[0] - nb[0], nk[1] - nb[1]
    V = G.view_at(np.array(P['body']), bx, by, k, yaw=yaw, tilt=.06, roll=rl)
    perf = Perf(V, P, gx=bx, gy=ground, air=ground - by)
    perf.points['neck'] = nk
    if world.scarf_holder('s13', f) == 'gull_loose':
        perf.scarf = ('loose', scarf_wind('s13'), t_, reach, .5, M.get('scale'))
    return perf


def flail(P, f, amt=1.0):
    """panic: each wing on its own, on ones, half folding and snapping open, the tips whipping"""
    Q = dict(P)
    for s_, ph in (('L', 0.0), ('R', 2.1)):
        Q['w' + s_ + '_spread'] = .62 + .38 * math.sin(f * .85 + ph) * amt
        Q['w' + s_ + '_roll'] = .95 * math.sin(f * 1.35 + ph * 1.3) * amt
        Q['w' + s_ + '_bend'] = .7 * math.sin(f * 1.9 + ph + .5) * amt
        Q['w' + s_ + '_sweep'] = .3 * math.sin(f * 1.05 + ph * .7) * amt
    Q['tailfan'] = .5 + .5 * math.sin(f * .7)
    return Q


# ================================================================== s14: falling, seen from above
def act_s14(f, M):
    t_ = f / FPS
    fall = world.ev('s14', 'fall')
    p0, p1 = np.array(M.get('fall_from', (1040, 240)), float), np.array(M.get('fall_to', (1100, 960)), float)
    s0, s1 = M.get('gull_scale', 140), M.get('gull_scale_end', 40)
    u = np.clip((t_ - fall) / (4.0 - fall), 0, 1)
    q = 1 - (1 - u) ** 1.6           # falling away from the lens: fast near, slowing on screen
    pos = p0 + (p1 - p0) * q
    gs = s0 * (s1 / s0) ** q
    k = gs / G.STAND_U
    P = G.pose(head=(18.0, 60.0, 0.0), gape=.5, tuck=.7)
    P = flail(P, f)
    V = G.view_at(np.array(P['body']), pos[0], pos[1], k, yaw=.3 + t_ * 2.0, tilt=1.2, roll=t_ * 3.1)
    return Perf(V, P, gx=pos[0], gy=pos[1], air=0.0)


# ================================================================== s16: it flies
def act_s16(f, M):
    t_ = f / FPS
    rise, cry = world.ev('s16', 'rise'), world.ev('s16', 'cry')
    k0 = k_of(M, 1.06)                          # a little bigger than in the crevice: it has grown
    pan = M.get('pan', 0.0)
    pan = float(pan(f) if callable(pan) else pan)
    # the rail's height before the tilt: the path is written in the picture as it stands at `rise`, then lifted with
    # the tilt, so the bird climbs in the frame while the frame itself climbs (the rail sinks out of the bottom)
    ry = (rail_y(M, 1000.0) if 'rail_top' in M else 780.0) - pan
    # below the rail -> over it at `rise` -> a steady climb, wingbeat by wingbeat, up the gold sky -> the long call
    # while gliding -> up and away, smaller
    ks = [(0.0, (1000.0, 1360.0)), (rise - .5, (1000.0, 1300.0)), (rise, (1010.0, ry - 40)), (2.0, (975.0, ry - 110)),
          (3.0, (920.0, ry - 185)), (cry - .3, (872.0, ry - 230)), (cry + 1.6, (760.0, ry - 270)), (7.0, (620.0, ry - 300)),
          (10.0, (360.0, ry - 350))]
    pos = np.array(keys(t_, ks, e=lambda x: x))
    scale = keys(t_, [(0.0, 1.0), (cry, .9), (7.0, .7), (10.0, .45)], e=lambda x: x)
    k = k0 * scale
    glide = seg(t_, cry - .5, cry - .2) * (1 - seg(t_, cry + 1.4, cry + 1.8))
    # climbing: quicker, deeper strokes; each downstroke is a small lift (the climb is the sum of them)
    climb = seg(t_, rise - .3, rise + .2) * (1 - seg(t_, cry - .6, cry - .2))
    w, lift = flap_at(f, 3.0 + .6 * climb, power=1.0 + .25 * climb)
    wg = dict(spread=1.0, roll=.15, bend=.18, sweep=.05)
    ww = {k_: w[k_] * (1 - glide) + wg.get(k_, 0.0) * glide for k_ in wg}
    P = G.pose(body=(0.0, 30.0, 0.0), pitch=.35 + .12 * climb - .15 * glide, tuck=1.0, head=(18.0, 62.0, 0.0), hpitch=.15,
               tailfan=.08, slim=1.0)
    P = with_wings(P, ww)
    # a gull's wing, not a hawk's: long and narrow, the wrist bent forward and the hand swept back to a pointed tip,
    # the primaries closed together (a raptor's spread "fingers" and fanned tail were what made it read as a hawk)
    P = with_wings(P, dict(fan=.45, crook=.55, chord=.82))
    # the far wing is seen from below and behind, never edge-on: a touch more twist shows its whole underside
    P['wL_twist'] = P.get('wL_twist', 0.0) + .35
    if cry <= t_ < cry + 1.2:
        P['gape'] = 1.0; P['hpitch'] = .38; P['head'] = (23.0, 62.0, 0.0)
    lift = lift * (1 - glide)
    V = G.view_at(np.array(P['body']), pos[0], pos[1] - lift * k, k, yaw=math.pi - S16_VIEW[0], tilt=S16_VIEW[1])
    ground = M.get('ground', 1060)
    return Perf(V, P, gx=pos[0], gy=ground, air=ground - pos[1], env=juvenile_against_sun('s16', M))


S16_VIEW = (-.42, -.5)     # seen from behind and below as it climbs away: both wings spread either side of the body


def juvenile_against_sun(key, M):
    """s16: the low sun behind it, but still our grey-brown juvenile, not a black cut-out: a warm brown half-tone that
    keeps the pale belly and head lighter than the mottled back, the sun showing warm through the spread flight
    feathers (the underwing goes amber), and a gold edge.  The shot darkens the bird further after drawing it."""
    # round 3: the sky fill is the pale rose of the sunset sky, not a brown, so the bird keeps the grey-and-cream
    # juvenile it is in s10-s12 (pale head and belly, grey-brown back, dark wing tips), warmed by the sun
    env = env_for(key, M, dark=.16, front=-.05, rim=1.7, amb='#c8a0a0')
    env.pal.update(under='#f0d0b0', under_sh='#c0987c', pale='#ece0d0', pale_sh='#b8a090', edge='#f0e0c8', edge_sh='#c0a488')
    return env


def act_s17(f, M):
    t_ = f / FPS
    tx, ty = M.get('tower_top', (1600, 300))
    k = k_of(M, .55)
    if t_ < 6.0:
        a = math.pi * .5 + 2 * math.pi * t_ / 6.0
        pos = np.array([tx + 170 * math.cos(a), ty + 40 * math.sin(a) + 20])
        behind = math.sin(a) < -.2
        yaw = (-a + math.pi / 2)
        depth = 1 + .25 * math.sin(a)
    else:
        u = seg(t_, 6.0, 11.0, e=lambda x: x)
        b = M['boat_px'](f) if callable(M.get('boat_px')) else (700 - 200 * u, 760, 1.0)
        tgt = np.array([b[0] + 60, b[1] - 120])
        start = np.array([tx + 170 * math.cos(math.pi * 2.5), ty + 20])
        pos = start + (tgt - start) * ease(u)
        behind = False; yaw = math.pi - .2; depth = 1 - .35 * u
    w, lift = flap_at(f, 2.6, ph0=.3)
    P = with_wings(G.pose(tuck=1.0, pitch=.1), w)
    V = G.view_at(np.array(P['body']), pos[0], pos[1] - lift * k, k * depth, yaw=yaw, tilt=.3)
    perf = Perf(V, P, gx=pos[0], gy=M.get('ground', 900), air=M.get('ground', 900) - pos[1],
                env=juvenile_backlit('s17', M) if M.get('backlit') else None)
    if behind and callable(M.get('tower_clip')):
        perf.clip = M['tower_clip']
    return perf


# ================================================================== s19: a shadow in the beam
def act_s19(f, M):
    t_ = f / FPS
    gl = world.ev('s19', 'glimpse')
    if not (gl - .5 <= t_ < gl + .5):
        return None
    wx, wy = M.get('window', (560, 420))
    u = (t_ - (gl - .5)) / 1.0
    path = M.get('glimpse_path')
    if path is not None:
        p = np.asarray(path, float)
        pos = p[0] + (p[-1] - p[0]) * u
    else:
        pos = np.array([wx + 160 - 320 * u, wy - 20 + 10 * math.sin(u * 3)])
    k = M.get('glimpse_scale', 40) / G.STAND_U
    # a glide seen from a little below and ahead: the wings out in a gull's shallow M (arm raised, the wrist leading,
    # the long narrow hand swept back and bowed down, the outer primaries parted into fingers), the body sleeked,
    # the head turned so the beak shows against the beam.  One soft beat as it enters the beam, then it sails through
    wg = dict(spread=1.0, roll=.5, bend=-1.5, sweep=.2, twist=0.0, fan=.45, chord=.8, crook=.5)
    ub = seg(t_, gl - .42, gl - .02, e=lambda x: x)
    b = math.sin(math.pi * ub)
    wf, lift = flap(.08 + .84 * ub, power=.3)
    w = {k_: wg[k_] * (1 - b) + wf.get(k_, wg[k_]) * b for k_ in wg}
    P = with_wings(G.pose(tuck=1.0, slim=1.4, pitch=-.25 + .1 * b, head=(48.0, 27.0, 0.0), hyaw=-.9, hpitch=.1,
                          tail=.05, tailfan=.8), w)
    bank = .16 - .1 * u                         # left wing a touch high as it climbs leftward, levelling out
    V = G.view_at(np.array(P['body']), pos[0], pos[1] - lift * b * k, k, yaw=2.3, tilt=-.15, roll=bank)
    pf = Perf(V, P, sil=M.get('glimpse_col', '#2d2b40'), gx=pos[0], gy=pos[1], air=1.0)
    pf.rim = ('#c4c8e4', max(2.0, .03 * M.get('glimpse_scale', 40)), .5)   # the beam's haze on the feather edges
    return pf


# ================================================================== dispatch
ACTS = dict(s3=act_s3, s4=act_s4, s5=act_s5, s6=act_s6, s7=act_s7, s9=act_s9, s10=act_s10, s12=act_s12, s13=act_s13,
            s14=act_s14, s16=act_s16, s17=act_s17, s19=act_s19)


def perf(key, f, M):
    fn = ACTS.get(key)
    return fn(f, M) if fn else None


def draw(img, key, f, M):
    p = perf(key, f, M)
    if p is None or not p.visible: return img
    sd = (tw(f) // 2 if p.seed is None else p.seed) + 23 * (sum(map(ord, key)) % 97)
    if p.sil is not None:
        G.silhouette(img, p.V, p.P, p.sil, adult=False, seed=sd, rim=getattr(p, 'rim', None))
        return img
    env = p.env or env_for(key, M, **SIDE_LIT.get(key, {}))
    post = getattr(p, 'post', None)
    if post is None:
        G.draw(img, p.V, p.P, env, seed=sd, scarf=p.scarf, extra=p.extra, clip=p.clip, lw=p.lw)
        return img
    # a layer pass: shade the whole bird at once, then let the shot's foreground (M['gull_clip']) cover it
    buf, X0, Y0, _ = G.draw(img, p.V, p.P, env, seed=sd, scarf=p.scarf, extra=p.extra, clip=p.clip, lw=p.lw, ret_layer=True)
    buf = post(buf, X0, Y0, M)
    Hh, Ww = img.shape[:2]
    x0, y0 = max(0, X0), max(0, Y0); x1, y1 = min(Ww, X0 + buf.shape[1]), min(Hh, Y0 + buf.shape[0])
    if x1 <= x0 or y1 <= y0: return img
    s = buf[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    fc = M.get('gull_clip')
    if callable(fc):
        s = s * np.asarray(fc(x0, y0, x1 - x0, y1 - y0), f32)[..., None]
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - s[..., 3:4]) + s[..., :3]
    return img


def actors(key, f, M):
    p = perf(key, f, M)
    if p is None: return []
    V, P = p.V, p.P
    pts = {}
    pts['feet'] = V.p(G.feet_body(P))[:2]
    pts['beak'] = V.p(G.beak_body(P))[:2]
    pts['body'] = V.p(np.array(P['body'], float))[:2]
    pts['seat'] = V.p(G.seat_body(P))[:2]
    pts['crown'] = V.p(G.crown_body(P))[:2]
    pts.update(p.points)
    if p.scarf is not None and p.scarf[0] == 'wrap' and key == 's4':
        # the roots of the two hanging ends of the wrapped scarf (where the otter's paws would let go of it)
        _, geo = G.build(P, V)
        sc = p.scarf
        _, anc = G.scarf_wrap_layers(P, V, geo, env_for(key, M), sc[1], sc[2] if len(sc) > 2 else 0.0,
                                     sc[3] if len(sc) > 3 else None, sc[4] if len(sc) > 4 else None)
        pts['scarfA'], pts['scarfB'] = anc[0], anc[1]
    a = dict(name='海鸥', x=float(p.gx if p.gx is not None else pts['feet'][0]), y=float(p.gy if p.gy is not None else pts['feet'][1]),
             s=float(V.k * G.STAND_U / 230.0), points={k_: [float(v[0]), float(v[1])] for k_, v in pts.items()})
    if p.air is not None and p.air > .5: a['air'] = float(p.air)
    if p.ballistic: a['ballistic'] = True
    if p.facing: a['facing'] = p.facing
    return [a]
