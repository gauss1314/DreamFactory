"""s13 只抓住围巾.  The densest action of the film, closer in on the same gallery.  The young gull has been thrown back
past the railing and hangs beyond it in the wind, the scarf streaming up; at 0.6 s the otter throws itself from the right
across the walkway to the rail (x1 -> x0); at 1.4 s it catches the scarf's end at `grab` (just beyond the low bar), the
loops unwind, the gull slides out and drops out of the bottom of the frame; the otter is left half over the bar with the
empty scarf flying from its fist.

Camera on ones from the coil to the grab: a quick follow left with the throw, a small jolt at the catch, then a slow
push in on the otter and the empty scarf.

Here M['rail_top'] is the low bar (0.26 m, the one the otter throws itself over: chest height on it); the gull is not on
the rail in this shot.  The real top rail is M['rails'][3]."""
import math
import numpy as np
from lp import W, H, comp
import gallery as G
import world

KEY = 's13'
SET = G.GallerySet(KEY, 'a', dict(yaw=3., eh=.40, er=1.2, focal=1450., hz=480.), 'day', sun_off=58., ver='v2',
                   banks=((1300, 420, 1400, 300, 31), (150, 440, 700, 170, 32), (1900, 200, 520, 130, 33)),
                   sky_seed=13)
RAIL_AZ, RAIL_R = 5.0, 2.72          # where the throw ends: up against the bars
START_AZ, START_R = -9.0, 2.66      # where the otter starts, on the walkway to the right
GRAB = (5.0, 3.0, .25)               # azimuth, radius, height above the floor of the caught scarf end (beyond the rail)
Z0 = 1.06                            # the picture is a touch inside the plate so the follow never shows an edge


def _marks():
    S = SET
    M = dict(S.marks0)
    x0, g0, s0 = S.otter_at(RAIL_AZ, RAIL_R)
    x1, g1, s1 = S.otter_at(START_AZ, START_R)
    q = G.GL.ring(G.AT, GRAB[0], GRAB[1], G.ZD + GRAB[2])[0]
    gx, gy = S.cam.project(np.asarray(q, float)[None])[0][0]
    sx, sy = S.sun
    sd = np.array([sx - x0, sy - (g0 - s0 * .6)]); sd /= np.linalg.norm(sd)
    M.update(ground=.5 * (g0 + g1), x0=x0, x1=x1, scale=.5 * (s0 + s1), gull_scale=.70 * .5 * (s0 + s1), grab=(float(gx), float(gy)),
             light=dict(dir=(float(sd[0]), float(sd[1])), color='#fff4e0', amt=.75),
             fill=dict(dir=(0., -1.), color='#a8c4e0', amt=.35), rim=dict(color='#fff4e0', amt=.7),
             order=('gull', 'otter'))
    M['rail_top'] = M['rail_lean']
    return M


def _ss(a, b, t):
    u = float(np.clip((t - a) / (b - a), 0, 1))
    return u * u * (3 - 2 * u)


class Shot(G.GalleryShot):
    n = 120
    finish = dict(hal_amt=.20, vig=.12)
    SET = SET
    M = _marks()
    CX, CY = W / 2., 700.

    def move(self, f):
        t = f / 24.
        lunge, grab = world.ev(KEY, 'lunge'), world.ev(KEY, 'grab')
        # follow the throw (the picture slides right as we turn left with the otter), settle, then push in
        fol = 52. * _ss(lunge - .05, grab + .1, t)
        jolt = 0.
        if grab <= t < grab + .35:
            k = (t - grab) / .35
            jolt = 9. * math.sin(k * math.pi * 3) * (1 - k)
        push = .045 * _ss(grab + .3, 5.0, t)
        zn = Z0 + push
        zf = Z0 + push * .45
        return (zn, fol + jolt * .4, jolt), (zf, fol * .92 + jolt * .3, jolt * .8)

    def marks(self, f):
        M = super().marks(f)
        M['rail_top'] = M['rail_lean']
        return M

    def rail_top_at(self, M, x):
        return None                   # the gull is never on the rail here
