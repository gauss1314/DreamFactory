"""s3 礁缝里.  Close on the crevice at the foot of the big rock: the gull huddled in the dark gap between the two slabs,
its left wing drooping, snow on its back, shivering.  The lantern's warm light comes in from the right, out of frame,
and sways on the stone (the otter is holding it, standing just off to the right).  At `hiss` (2.0 s) it gapes and
hisses, the good wing half raised.  The camera is low, at the gull's eye."""
import math
import numpy as np
from lp import FPS, W, H
from lp.cam import Camera3D
import shore
import world

KEY = 's3'
FOCAL, CX = 1800., 1024.
GULL_X, GULL_Y, GULL_S = 900., 860., 420.     # the gull's feet on screen and its standing height (CONTRACT marks)
EYE_Z = .17
DEPTH = FOCAL * .28 / GULL_S                  # the gull stands 0.28 m: how far the lens is from the crevice
CY = GULL_Y - FOCAL * EYE_Z / DEPTH
EYE = (shore.CREVICE[0] - (GULL_X - CX) * DEPTH / FOCAL, shore.CREVICE[1] - DEPTH - .06, EYE_Z)


def _cam():
    E = np.array(EYE, float)
    return Camera3D(E, E + (0, 100, 0), focal=FOCAL, cx=CX, cy=CY)


def _marks():
    return dict(gull=(GULL_X, GULL_Y), ground=GULL_Y, gull_scale=GULL_S, scale=round(GULL_S / .7, 1), x0=GULL_X, x1=GULL_X,
                light=dict(dir=(1.0, -.25), color='#ffc46b', amt=.85),         # the lantern, low, out of frame right
                fill=dict(dir=(-.2, -1.0), color='#8a86c0', amt=.35),          # the dusk sky, cool, from above
                wind=world.WIND[KEY], crevice=(GULL_X, GULL_Y - .2 * GULL_S))


class Shot(shore.ShoreShot):
    n = 144
    key = KEY
    VER = 'v4'
    SEED = 30
    EYE, FOCAL, CX, CY = EYE, FOCAL, CX, CY
    CAST = ('gull',)
    SLAB = 0.
    DABS = 0.
    DRIFT = .3
    LAMP_AIR = .03
    TEX = .03
    CAP_SIZES = (12., 6.)
    ROCK_SIZES = (16, 8, 3.2)
    SUN_X = -300.
    LAMP_R = 3.2
    LAMP_AMT = .8
    NEAR_OP = .55
    finish = dict(hal_amt=.14, vig=.16)
    M = _marks()

    def after_rocks(self, cam, R):
        return shore.crevice_dark(cam, R, w=shore.CREVICE_W, h=shore.CREVICE_H)

    def lantern(self, f, acts):
        """the lantern in the otter's paw, out of frame right and low: it sways a little as the otter breathes and
        shifts its weight, so the warm light moves on the stone (a slow, smooth sway; nothing jumps)"""
        t = f / FPS
        x = W + 260 + 40 * math.sin(t * 1.3 + .4) + 18 * math.sin(t * 3.1)
        y = GULL_Y - .35 * GULL_S + 30 * math.sin(t * 1.3 + 1.9) + 10 * math.sin(t * 2.6 + .3)
        return (x, y), 1.0
