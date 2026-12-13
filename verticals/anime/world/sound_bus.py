"""Shared soundtrack bus for the anime films (from The Lighthouse Keeper): render the parts in worker processes, put every
(stem, epoch, room) through its room, ride the per-shot faders, and bring the mix to -14 LUFS under a soft limiter.

A film's sound.py lists its parts and calls render() -> mixdown() -> finish().
"""
import time
import numpy as np
import core
from core import *
import rooms


def render(jobs, runner, E, workers=4, log=print):
    """Run runner(name, E) -> (name, {(stem, epoch, room): (start sample, float32 stereo)}, seconds) for every job.
    workers > 1 forks a pool (the parts are pure functions of E). Returns {(stem, epoch, room): [segments]}."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    acc, tim = {}, {}
    if workers > 1:
        ctx = mp.get_context('fork')
        with ProcessPoolExecutor(workers, mp_context=ctx) as ex:
            res = list(ex.map(runner, jobs, [E] * len(jobs)))
    else:
        res = [runner(j, E) for j in jobs]
    for name, d, t in res:
        tim[name] = t
        for k, v in d.items():
            acc.setdefault(k, []).append(v)
    log('parts: ' + ', '.join(f'{k.split(".")[1]} {v:.1f}s' for k, v in sorted(tim.items(), key=lambda a: -a[1])))
    return acc


def timed(fn, E):
    t = time.time()
    d = fn(E)
    return d, time.time() - t


def rides(shots, shot_m, shot_s, ramp):
    """Per-shot faders: music ramps across a cut over `ramp` seconds, effects step with the cut. -> (music pts, sfx pts)"""
    m, x = [], []
    for k, sh in enumerate(shots):
        a, b, i = sh['start'], sh['end'], sh['id']
        m += [(a + (ramp / 2 if k else 0), shot_m.get(i, 0)), (b - (ramp / 2 if k < len(shots) - 1 else 0), shot_m.get(i, 0))]
        x += [(a, shot_s.get(i, 0)), (b - 1e-4, shot_s.get(i, 0))]
    return m, x


def mixdown(acc, N, shots, epochs, shot_m, shot_s, ramp=.4, music_db=0.0, sfx_db=0.0, start_fade=(0.0, 1.5), end_fade=None,
            music_rides=(), sfx_rides=()):
    """Sum the parts per (stem, epoch, room), convolve each with its room, ride and fade. -> {'music': (2, N), 'sfx': (2, N)}
    music_rides / sfx_rides: extra [(t, dB)] automation multiplied on top of the shot faders (empty: none)."""
    irs = rooms.all_rooms()
    bus = {'music': np.zeros((2, N)), 'sfx': np.zeros((2, N))}
    for (stem, e, room), segs in acc.items():
        i0, i1, w = epochs.window(stem, e, N)
        buf = np.zeros((2, i1 - i0))
        for a, x in segs:
            lo, hi = max(a, i0), min(a + x.shape[1], i1)
            if hi > lo:
                buf[:, lo - i0:hi - i0] += x[:, lo - a:hi - a]
        if room != 'dry':
            h = irs[room]
            buf = np.stack([conv(buf[c], h[c])[:buf.shape[1]] for c in (0, 1)])
        bus[stem][:, i0:i1] += buf * w
    rm, rs = rides(shots, shot_m, shot_s, ramp)
    bus['music'] *= float(db(music_db)) * curve(rm, N, kind='db')
    bus['sfx'] *= float(db(sfx_db)) * curve(rs, N, kind='db')
    if len(music_rides):
        bus['music'] *= curve(list(music_rides), N, kind='db')
    if len(sfx_rides):
        bus['sfx'] *= curve(list(sfx_rides), N, kind='db')
    for k in bus:
        bus[k] = hp(bus[k], 22, 2)
    bus['music'] = eq(bus['music'], 9000, 1.5, .7, 'hs')
    # one centre for the low end
    for k, f in dict(music=130, sfx=95).items():
        mid, side = (bus[k][0] + bus[k][1]) / 2, (bus[k][0] - bus[k][1]) / 2
        side = hp(side, f, 2) * .9
        bus[k] = np.stack([mid + side, mid - side])
    t = np.arange(N) / SR
    edge = smoothstep((t - start_fade[0]) / (start_fade[1] - start_fade[0])) ** .5
    if end_fade is not None:
        edge *= np.cos(np.pi / 2 * np.clip((t - end_fade[0]) / (end_fade[1] - end_fade[0]), 0, 1)) ** 2
    for k in bus:
        bus[k] *= edge
    return bus


def finish(bus, log=print, target=-14.0, ceil=-2.6):
    """Bring the mix to -14 LUFS under a soft limiter (the same gain on both stems), so the driver's limiter has no work."""
    mix = bus['music'] + bus['sfx']
    I0 = core.loudness(mix)[0]
    g = float(db(target - I0))
    lg = core.limiter_gain(mix * g, ceil, look=.006, rel=.25)
    red = -20 * np.log10(lg.min())
    hit = np.flatnonzero(lg < .84)
    secs = sorted(set((hit // (SR // 10)).tolist()))
    log(f'pre {I0:.1f} LUFS, gain {20 * np.log10(g):+.1f} dB, limiter max {red:.1f} dB, >1.5 dB at {[round(s / 10, 1) for s in secs][:30]}')
    return {k: v * g * lg for k, v in bus.items()}


def cue_list(E, table, log=print):
    """[{name, t, stem, band}] for every event in E that the table names; warn about the rest."""
    cues = []
    for name, t in sorted(E.items(), key=lambda a: a[1]):
        if name in table:
            stem, band = table[name]
            cues.append(dict(name=name, t=float(t), stem=stem, band=list(band)))
        else:
            log(f'warning: event {name} at {t:.2f}s has no sound')
    return cues
