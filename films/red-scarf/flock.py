"""The adult herring gulls: s10 overhead (7), s11 and s17 behind the fishing boat (9).  Owned by the gull lane.

  img = draw(img, key, f, M)    # composite the flock for shot `key` at shot frame f
  birds(key, f, M)              # [(x, y, k, yaw, tilt, roll, pose, z)] for every bird this frame

Each bird is the gull model with the adult palette (gull.PAL_ADULT): its own size, wingbeat rate and phase,
its own line through the sky and its own glides, all from a fixed seed per bird; nothing is copied.  The flock
drifts with world.WIND.  Wingbeats run on ones (they are fast and small); positions are a pure function of f.
"""
import math
import numpy as np
import gull as G
import world
from gullact import flap, with_wings, env_for

FPS = 24
N = dict(s10=7, s11=9, s17=9)


def _bird_rng(key, i):
    return np.random.default_rng(5200 + 97 * i + (sum(map(ord, key)) % 89) * 1009)


def _wing(f, hz, ph0, glide_ph, i):
    """flapping, with a glide now and then (a slow cycle of its own per bird)"""
    t = f / FPS
    g = .5 + .5 * math.sin(2 * math.pi * (t / (3.2 + .4 * (i % 3)) + glide_ph))
    glide = float(np.clip((g - .62) / .2, 0, 1))
    w, lift = flap(ph0 + t * hz, 1.0)
    wg = dict(spread=1.0, roll=.12, bend=.2, sweep=.05)
    return {k: w[k] * (1 - glide) + wg[k] * glide for k in wg}, lift * (1 - glide)


def boat_at(key, f, M):
    b = M.get('boat_px')
    if callable(b):
        return b(f)
    # an estimate until the gallery lane gives the boat: right to left across the lower third
    t = f / FPS
    if key == 's11':
        return (1500 - 40 * t, 760, .6)
    return (900 - 30 * t, 820, .5)


def birds(key, f, M):
    n = N.get(key, 0)
    out = []
    t = f / FPS
    wdx, wdy, wst = world.WIND.get(key, (-1.0, 0.0, .4))
    for i in range(n):
        r = _bird_rng(key, i)
        size = r.uniform(.85, 1.15)
        hz = r.uniform(2.4, 3.3)
        ph0 = r.uniform(0, 1)
        gph = r.uniform(0, 1)
        P0 = G.pose(tuck=1.0, pitch=r.uniform(-.05, .15), head=(18.0, 61.0, 0.0), hpitch=r.uniform(-.1, .2), hyaw=r.uniform(-.2, .2))
        w, lift = _wing(f, hz, ph0, gph, i)
        P = with_wings(P0, w)
        if key == 's10':
            # a loose skein: the leader first at `flock`, the others strung out behind it over a second and a half
            t0 = world.ev('s10', 'flock') + i * .22 + r.uniform(-.08, .12)
            sp = r.uniform(600, 740)                       # px per second, right to left overhead
            lo, hi = M.get('flock_band', (20, 130))            # high in the frame, both wings of every bird inside it
            y0 = lo + (hi - lo) * ((i * .61 + r.uniform(0, .3)) % 1.0)
            x = 2250 + r.uniform(0, 120) - sp * (t - t0) + 40 * math.sin(t * r.uniform(.6, 1.1) + i)
            y = y0 + 18 * math.sin(t * r.uniform(.5, .9) + 2 * i) + wdy * 10
            gs = r.uniform(56, 86) * size
            k = gs / G.STAND_U
            # crossing over the gallery a little toward us, seen obliquely from below: the wings spread across the
            # frame (white bellies and underwings), not one wing hanging down from a bird cut by the frame edge
            yaw = 2.5 + r.uniform(-.2, .2)
            tilt = -.4 - .3 * float(np.clip((hi - y0) / (hi - lo + 1e-6), 0, 1))
            if t < t0 - .5 or x < -400: continue
            # the call: an open beak now and then
            if (int((t + r.uniform(0, 2)) * 2) % 5) == 0: P['gape'] = .8
            out.append((x, y - lift * k, k, yaw, tilt, r.uniform(-.1, .1), P, -gs))
        else:
            bx, by, bs = boat_at(key, f, M)
            gs = (r.uniform(18, 30) if key == 's11' else r.uniform(16, 26)) * size * (bs / .6) ** .5
            k = gs / G.STAND_U
            # loose loops above and behind the boat's wake: each bird on its own figure-of-eight, drifting with the wind
            ax_, ay_ = r.uniform(60, 220), r.uniform(20, 70)
            cx, cy = bx + r.uniform(40, 260), by - r.uniform(60, 190)
            om = r.uniform(.25, .5) * (1 if r.random() < .5 else -1)
            a = om * t * 2 * math.pi + r.uniform(0, 6.3)
            x = cx + ax_ * math.sin(a) + wdx * wst * 20 * math.sin(t * .3 + i)
            y = cy + ay_ * math.sin(2 * a) * .5
            vx = ax_ * math.cos(a) * om
            yaw = math.pi - .25 if vx < 0 else .25
            out.append((x, y - lift * k, k, yaw, r.uniform(.05, .35), r.uniform(-.15, .15) - .25 * math.cos(a) * np.sign(om), P, -gs))
    out.sort(key=lambda b: b[-1])
    return out


def draw(img, key, f, M):
    if key not in N: return img
    env = env_for(key, M, rim=1.0)
    env = G.GEnv(dict(M.get('light') or dict(dir=(.6, -.8), color='#fff4e0', amt=.7)), adult=True,
                 amb=env.amb if not isinstance(env.amb, str) else env.amb, rim2col=env.rim2col)
    H, W = img.shape[:2]
    for i, (x, y, k, yaw, tilt, roll, P, z) in enumerate(birds(key, f, M)):
        if x < -300 or x > W + 300 or y < -300 or y > H + 300: continue
        V = G.view_at(np.array(P['body']), x, y, k, yaw=yaw, tilt=tilt, roll=roll)
        G.draw(img, V, P, env, seed=f // 2 + 31 * i, adult=True, detail=k * G.STAND_U > 60)
    return img
