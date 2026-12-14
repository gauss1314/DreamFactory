"""s4 红围巾.  A low mid shot on the shore at dusk, snow falling: the big snowy rock on the left with the crevice at its
foot where the gull huddles; the otter crouches to its right.  At `setdown` (0.8 s) the lantern goes down on a flat
stone and from then on its warm light, from low on the right, lies on the snow, the rocks and the two of them.  `peck`
(2.5 s), `wrap` (5.5 s): the characters' business.  The sea and the dusk sky beyond."""
import numpy as np
from lp import W, H, FPS
from lp.cam import Camera3D
import shore
import props
import world

KEY = 's4'
EYE = (shore.CREVICE[0] + .472, shore.CREVICE[1] - 2.18, .546)
FOCAL, CX, CY = 1800., 1150., 430.


def _cam():
    E = np.array(EYE, float)
    return Camera3D(E, E + (0, 100, 0), focal=FOCAL, cx=CX, cy=CY)


def _marks():
    cam = _cam()
    nest = cam.project(shore.CREVICE)[0]
    lx, ly, lz = shore.LAMP_ROCK
    rk = [q for q in shore.shore_rocks() if q['name'] == 'lamp'][0]
    size = float(np.mean(np.linalg.norm(rk['rings'][-1][:, :2] - rk['c'][:2], axis=1)))
    th = min(world.SNOW_DEPTH[KEY] * shore.ShoreShot.THICK, .25 * max(.06, rk['z1'] - rk['z0']) + .025) * (1 + .3 * min(1, size / 2.5))
    spot = cam.project(np.array([lx, ly - .03, rk['z1'] + th * .85]))[0]       # on the snow on the stone (snow.caps' thickness)
    return dict(ground=950, x0=1240, x1=1240, scale=380, gull_scale=210,
                nest=(round(float(nest[0]), 1), round(float(nest[1]), 1)),
                lantern_spot=(round(float(spot[0]), 1), round(float(spot[1]), 1)),
                light=dict(dir=(.75, .66), color='#ffc46b', amt=.8),          # from the characters toward the lantern: low right
                fill=dict(dir=(-.6, -.8), color='#8a86c0', amt=.35),          # the dusk sky, cool, from the upper left
                wind=world.WIND[KEY], order=('gull', 'otter'), horizon=CY)


class Shot(shore.ShoreShot):
    n = 192
    key = KEY
    VER = "v15"
    SEED = 40
    EYE, FOCAL, CX, CY = EYE, FOCAL, CX, CY
    CAST = ('gull', 'otter')
    SLAB = 0.
    DABS = .08
    TEX = .022
    CAP_SIZES = (8., 4.)
    ROCK_SIZES = (12, 6, 2.6)
    SUN_X = -300.
    LAMP_R = 1.0
    LAMP_ABOVE = 1.7
    LAMP_BELOW = 1.9
    NIGHT = .55
    LAMP_AMT = .9
    LAMP_AIR = .08
    M = _marks()

    def after_rocks(self, cam, R):
        return shore.crevice_dark(cam, R)

    def after_bank(self, cam, img):
        return shore.mouth(img, self.M['nest'], 230, 330)

    def lantern(self, f, acts):
        if f / FPS >= world.ev(KEY, 'setdown'):
            x, y = self.M['lantern_spot']
            h = props.LANTERN_REL * self.M['scale']
            return (x, y - h * .55), 1.0
        return super().lantern(f, acts)

    def draw_props(self, img, f):
        if f / FPS >= world.ev(KEY, 'setdown'):
            props.lantern(img, self.M['lantern_spot'], props.LANTERN_REL * self.M['scale'], light=self.M['light'], f=f, seed=4, snow=1.0)
        return img

    def actors(self, f):
        acts = self.actors_raw(f)
        if f / FPS >= world.ev(KEY, 'setdown'):
            x, y = self.M['lantern_spot']
            acts.append(dict(name='礁石', x=x, y=y, s=1.0, prop=True, points={'spot': [x, y]}))
            if not any(a.get('name') == '马灯' for a in acts):
                acts.append(dict(name='马灯', x=x, y=y, s=1.0, prop=True, points={'base': [x, y]}))
        return acts
