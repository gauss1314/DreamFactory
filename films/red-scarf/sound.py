"""The Red Scarf: score and effects.  Owned by the sound lane.

build(ctx) -> dict(music=(2, N) float array at 48 kHz, sfx=(2, N), cues=[{name, t, stem, band}])
Placeholder: a quiet pink-ish hum and a click at every declared event, so the pipeline runs end to end.
"""
import numpy as np

SR = 48000


def build(ctx):
    n = int(round(ctx['duration'] * SR))
    rng = np.random.default_rng(1)
    music = np.zeros((2, n), np.float32)
    t = np.arange(n) / SR
    music += (.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sfx = np.zeros((2, n), np.float32)
    cues = []
    for name, at in sorted(ctx['events'].items(), key=lambda a: a[1]):
        i = int(at * SR)
        k = min(n - i, 2400)
        if k > 0:
            sfx[:, i:i + k] += (rng.standard_normal(k) * np.exp(-np.arange(k) / 300.)).astype(np.float32) * .3
        cues.append(dict(name=name, t=float(at), stem='sfx', band=[1500, 5000]))
    return dict(music=music, sfx=sfx, cues=cues)
