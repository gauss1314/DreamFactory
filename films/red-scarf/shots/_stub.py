"""Placeholder shot used until a lane writes the real one: a flat wash in the shot's colour-script colour,
with the characters' stand-ins where the contract's first marks put them.  Remove a shot's use of it when you own it."""
import json, os
import numpy as np
from lp import W, H
from lp.paint import rgb

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PAL = json.load(open(os.path.join(HERE, 'expect.json')))['palette']


class StubShot:
    finish = dict(hal_amt=.18, vig=.10)
    M = None
    cast = ()            # ('otter', 'gull') in back-to-front order

    def setup(self):
        c = rgb(_PAL[self.scene['id']])
        y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        self.bg = (c * (1.15 - .3 * y) * np.ones((1, W, 1), np.float32)).astype(np.float32)

    def frame(self, f):
        img = self.bg.copy()
        key = self.scene['id']
        for who in self.cast:
            if who == 'otter':
                import otteract
                img = otteract.draw(img, key, f, self.M)
            elif who == 'gull':
                import gullact
                img = gullact.draw(img, key, f, self.M)
        return img

    def actors(self, f):
        key, out = self.scene['id'], []
        for who in self.cast:
            if who == 'otter':
                import otteract
                out += otteract.actors(key, f, self.M)
            elif who == 'gull':
                import gullact
                out += gullact.actors(key, f, self.M)
        return out
