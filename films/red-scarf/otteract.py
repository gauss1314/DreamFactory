"""The otter's acting in every shot of The Red Scarf.  Owned by the otter lane.

  img = draw(img, key, f, M)    # composite the otter for shot `key` at shot frame f, from the shot's marks M
  acts = actors(key, f, M)      # what the checks need: position on the ground, scale, facing, contact points

Placeholder: a grey stand-in at the contract's first marks, until the otter lane writes the acting.
"""
import numpy as np
import cv2

STAND_H = 330.0


def _where(key, f, M):
    x = .5 * (M['x0'] + M['x1'])
    return x, float(M['ground']), float(M['scale'])


def draw(img, key, f, M):
    x, y, h = _where(key, f, M)
    m = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(m, (int(x), int(y - h * .45)), (int(h * .22), int(h * .45)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    k = m[..., None] * .85
    return (img * (1 - k) + np.float32([.55, .55, .58]) * k).astype(np.float32)


def actors(key, f, M):
    x, y, h = _where(key, f, M)
    return [dict(name='水獭', x=x, y=y, s=h / STAND_H, points=dict(head=[x, y - h], paw=[x - h * .25, y - h * .5]))]
