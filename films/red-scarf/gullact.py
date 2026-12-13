"""The young gull's acting in every shot of The Red Scarf.  Owned by the gull lane.

  img = draw(img, key, f, M)    # composite the gull for shot `key` at shot frame f, from the shot's marks M
  acts = actors(key, f, M)      # position, scale, contact points (feet, beak, body)

Placeholder: a grey-brown stand-in at the contract's first marks, until the gull lane writes the acting.
"""
import numpy as np
import cv2


def _where(key, f, M):
    for k in ('gull', 'nest', 'basket', 'crate_top', 'drum_top', 'grab'):
        if k in M:
            x, y = M[k]
            return float(x), float(y), float(M.get('gull_scale', 200))
    if 'rail_top' in M:
        (x0, y0), (x1, y1) = M['rail_top'][0], M['rail_top'][-1]
        return .45 * x0 + .55 * x1 - 400, .45 * y0 + .55 * y1, float(M.get('gull_scale', 200))
    return W2, float(M['ground']), float(M.get('gull_scale', 200))


W2 = 1024.0


def draw(img, key, f, M):
    x, y, h = _where(key, f, M)
    m = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(m, (int(x), int(y - h * .45)), (int(h * .35), int(h * .42)), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    k = m[..., None] * .85
    return (img * (1 - k) + np.float32([.6, .54, .48]) * k).astype(np.float32)


def actors(key, f, M):
    x, y, h = _where(key, f, M)
    return [dict(name='海鸥', x=x, y=y, s=h / 230.0, points=dict(feet=[x, y], beak=[x - h * .3, y - h * .7], body=[x, y - h * .4]))]
