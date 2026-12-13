"""The Red Scarf: the instruments the shared orchestra lacks, the woodwinds and the plucked strings.

Woodwinds: a reed or an air jet driving a tube. Each kind has a family of wavetables from soft to loud (odd harmonics for
the clarinet's cylinder, a nasal double formant for the oboe and bassoon, an almost pure flute tone with a lot of breath),
played through the engine's brass kernel (wavetable + breath noise), with the player's own pitch drift, vibrato, tonguing
and slurs, then a body resonance. Pizzicato: plucked string partials ringing a violin/cello body.

Every part is seated on the scoring stage like the rest of the orchestra (sound_orch), same room, same distances.
"""
import numpy as np
from core import *
from inst import HOP, CR, NLEV, brass_kernel, body_fir, modes, BODY, _note
import rooms

# ---------------------------------------------------------------- woodwind tables
# per kind: harmonic level curve (dB) at soft and loud, formants (Hz, dB, width in octaves), breath, vibrato (cents, Hz)
WW = dict(
    fl=dict(tilt=(-15, -8), odd=0.0, form=((1500, 2, .9),), hp=200, breath=(.11, .05), vib=(9, 5.0), chiff=.30, rng=(59, 98)),
    picc=dict(tilt=(-17, -10), odd=0.0, form=((3000, 2, .9),), hp=500, breath=(.09, .04), vib=(8, 5.4), chiff=.25, rng=(74, 108)),
    cl=dict(tilt=(-8, -4.5), odd=1.0, form=((1500, 3, .7), (3000, 2, .6)), hp=120, breath=(.035, .018), vib=(0, 5), chiff=.12, rng=(50, 94)),
    ob=dict(tilt=(-4.5, -2.8), odd=0.0, form=((1100, 9, .35), (2900, 6, .45)), hp=380, breath=(.03, .015), vib=(13, 5.6), chiff=.10, rng=(58, 91)),
    bsn=dict(tilt=(-5, -3.2), odd=0.0, form=((480, 9, .45), (1150, 6, .5), (2400, 2, .5)), hp=70, breath=(.03, .015), vib=(6, 5.0), chiff=.10,
             rng=(34, 75)))
# stage positions behind the strings (x right, y away from the mics, z up), like rooms.SEATS
WSEATS = dict(fl=[(-1.6, 8.2, 1.3)], picc=[(-2.3, 8.3, 1.3)], cl=[(-.9, 9.0, 1.3)], ob=[(.4, 8.2, 1.3)], bsn=[(1.1, 9.0, 1.3)],
              pz_vn1=rooms.SEATS['vn1'], pz_vn2=rooms.SEATS['vn2'], pz_vla=rooms.SEATS['vla'], pz_vc=rooms.SEATS['vc'], pz_cb=rooms.SEATS['cb'])
WWET = dict(fl=-9, picc=-9, cl=-9, ob=-9, bsn=-10, pz_vn1=-11, pz_vn2=-11, pz_vla=-11, pz_vc=-12, pz_cb=-13)
_TB = {}
_SEAT = {}


def _tables(kind, f0):
    key = (kind, int(round(f0 * 4)))
    if key in _TB:
        return _TB[key]
    w = WW[kind]
    size = 2048
    nh = int(min(16000 / f0, 120))
    k = np.arange(1, nh + 1)
    f = k * f0
    tabs = []
    for q in range(NLEV):
        dy = q / (NLEV - 1)
        slope = w['tilt'][0] + (w['tilt'][1] - w['tilt'][0]) * dy
        g = slope * np.log2(k)
        if w['odd']:
            # a cylinder closed at the reed: even harmonics weak in the low register, filling in up high and when loud
            weak = (k % 2 == 0) & (f < 1800 + 1400 * dy)
            g = g - np.where(weak, 18 - 8 * dy, 0) * w['odd']
        for (ff, gg, q_) in w['form']:
            g = g + gg / (1 + (np.log2(f / ff) / q_) ** 2)
        g = g - 10 * np.log10(1 + (w['hp'] / f) ** 4) - 10 * np.log10(1 + (f / 9000) ** 4)
        a = db(g)
        a /= np.sqrt((a ** 2).sum() / 2)
        X = np.zeros(size // 2 + 1, complex)
        X[1:nh + 1] = a * np.exp(1j * (-np.pi / 2 - .05 * k ** 1.3)) * size / 2
        wv = np.fft.irfft(X, size)
        tabs.append(np.concatenate([wv, wv[:1]]))
    _TB[key] = np.stack(tabs)
    return _TB[key]


def winds(notes, kind='cl', players=1, seed=1, expr=None, tail=.5, art='leg'):
    """notes: (t, dur, midi, dyn or (dyn0, dyn1) [, {art: leg|stac|ten|flutter, glide}]). Returns (t0, array[players, n])."""
    w = WW[kind]
    notes = [_note(tuple(n)) for n in notes]
    t0 = notes[0][0] - .2
    t1 = max(n[0] + n[1] for n in notes) + tail
    nc = int((t1 - t0) * CR) + 2
    n = nc * HOP
    tc = t0 + np.arange(nc) / CR
    ex = np.ones(nc) if expr is None else curve(expr, nc, t0, CR, 'db')
    out = np.zeros((players, n))
    for p in range(players):
        r = rng(seed * 1000 + p)
        bias = r.normal(0, 3.0)
        lag = r.normal(.003, .006)
        pit_t, pit_v = [], []
        dyn = np.zeros(nc)
        chf = np.zeros(nc)
        vdep = np.zeros(nc)
        flut = np.zeros(nc)
        prev_end, prev_m = -9, None
        for q, (t, d, m, v, o) in enumerate(notes):
            a_ = o.get('art', art)
            v0, v1 = v if isinstance(v, tuple) else (v, v)
            on = t + lag + r.normal(0, .006)
            slur = (t - prev_end) < .04 and prev_m is not None and a_ in ('leg', 'flutter')
            pm = m + (bias + r.normal(0, 2.0)) / 100
            if slur:
                gl = o.get('glide', .028 * r.uniform(.7, 1.3))
                pit_t += [on - gl * .6, on + gl * .4]
                pit_v += [pit_v[-1], pm]
            else:
                # hold the last note's pitch up to this attack: without it the line glides across the whole of the
                # last note (a tongued or soft change of note is a step, not a portamento)
                if pit_t:
                    pit_t.append(on - .012)
                    pit_v.append(pit_v[-1])
                pit_t += [on - .01, on + .045]
                pit_v += [pm - .25 * w['chiff'], pm]
            if a_ == 'stac':
                d_eff = min(d * .55, .16)
                P = [(on - .005, 0), (on + .018, v0 * 1.05), (on + d_eff * .6, v0 * .8), (on + d_eff, 0)]
            else:
                atk = {'leg': .05, 'ten': .035, 'flutter': .05, 'soft': .14}.get(a_, .05) * r.uniform(.8, 1.25)
                end = t + d
                rel = .07 if a_ != 'soft' else .18
                if slur:
                    P = [(on - .01, v0 * .9), (on + .03, v0)]
                else:
                    P = [(on - .006, 0), (on + atk * .5, v0 * .7), (on + atk, v0)]
                P += [(max(end - .03, P[-1][0] + .005), v1), (end + rel, 0)]
                nxt = notes[q + 1][0] if q + 1 < len(notes) else 1e9
                if nxt - end < .04:
                    P = P[:-1] + [(end + .01, v1)]
                if d > .35 and a_ != 'stac':
                    i = (tc > on) & (tc < end + .1)
                    rv = smoothstep((tc - on - .18) / .35) * min(1, (d / .6) ** .8)
                    vdep = np.where(i, np.maximum(vdep * (tc < on + .05), rv), vdep)
                if a_ == 'flutter':
                    i = (tc > on) & (tc < end)
                    flut = np.where(i, 1.0, flut)
            P = np.array(P)
            P[:, 0] = np.maximum.accumulate(P[:, 0] + np.arange(len(P)) * 1e-5)
            seg = np.interp(tc, P[:, 0], P[:, 1], left=0, right=0)
            dyn = np.maximum(dyn, seg)
            if not slur:
                chf += np.exp(-np.maximum(tc - on, 0) / .022) * (tc > on - .003) * w['chiff'] * v0
            prev_end, prev_m = t + d, m
        k2 = 7
        wv = np.hanning(k2 + 2)[1:-1]
        dyn = np.convolve(np.pad(dyn, k2 // 2, mode='edge'), wv / wv.sum(), 'valid')[:nc]
        # attacks closer together than the points above: keep the times rising so np.interp stays defined
        pt = np.maximum.accumulate(np.array(pit_t) + np.arange(len(pit_t)) * 1e-6)
        pit = np.interp(tc, pt, pit_v)
        vd, vr = w['vib']
        vph = 2 * np.pi * np.cumsum(vr * r.uniform(.94, 1.06) * (1 + .05 * slow(nc, 2, seed * 7 + p, CR))) / CR + r.uniform(0, 6.28)
        cents = vd * vdep * np.sin(vph) * r.uniform(.8, 1.2) + 2.0 * slow(nc, 2.0, seed * 11 + p, CR)
        fr = mtof(pit + cents / 100)
        am = 1 + .04 * slow(nc, 3, seed * 13 + p, CR) + .02 * slow(nc, 11, seed * 17 + p, CR) + vdep * .05 * np.sin(vph)
        if flut.any():
            am *= 1 - flut * .45 * (.5 + .5 * np.sin(2 * np.pi * 24 * tc + r.uniform(0, 6)))
        lvl = np.clip(dyn * np.clip(ex, 0, 2) ** .4, 0, 1)
        lvl = signal.lfilter([.08], [1, -.92], lvl)
        amp = np.maximum(dyn, 0) ** 1.5 * ex * am
        b0, b1 = w['breath']
        noi = (b0 + (b1 - b0) * np.clip(dyn, 0, 1)) + chf * 2.5 + flut * .25
        # one table set for the line, at its middle register
        f_mid = float(mtof(float(np.median([nn[2] for nn in notes]))))
        brass_kernel(out[p], fr, amp, lvl, noi, _tables(kind, f_mid), seed * 91 + p * 17, r.uniform())
    out /= np.sqrt(players)
    return t0, out


def _seat(name):
    if name not in _SEAT:
        k = sum(ord(c) for c in name)
        _SEAT[name] = [seat_ir(p, rooms.DIMS, 900 + k + i, refl=.76, order=3, length=.13, er_db=-1.5) for i, p in enumerate(WSEATS[name])]
    return _SEAT[name]


def _put(out, name, t0, g, gdb, ep=None, wet=None):
    s = _seat(name)
    acc = None
    for i in range(len(g)):
        h = s[i % len(s)]
        st = np.stack([conv(g[i], h[0]), conv(g[i], h[1])])
        acc = st if acc is None else acc + st
    out.put('music', t0, acc, gdb, room='stage', wet=(WWET[name] if wet is None else wet), ep=ep)


_BODYW = dict(fl=([200, 500, 1000, 2000, 4000, 8000, 16000], [-6, -1, 0, 0, -2, -6, -14]),
              picc=([400, 1000, 2000, 4000, 8000, 16000], [-8, -2, 0, 0, -4, -12]),
              cl=([100, 200, 400, 800, 1600, 3200, 6400, 12000], [-8, -2, 0, 1, -1, -3, -9, -20]),
              ob=([200, 400, 800, 1600, 3200, 6400, 12000], [-10, -3, 0, 1, 0, -6, -16]),
              bsn=([60, 120, 250, 500, 1000, 2000, 4000, 8000], [-10, -3, 0, 1, -1, -5, -12, -24]))


def WD(out, kind, notes, gdb=0.0, seed=1, players=1, ep=None, wet=None, expr=None, tail=.5, art='leg'):
    """A woodwind line into the stage."""
    t0, g = winds(notes, kind, players, seed, expr, tail, art)
    fp, gd = _BODYW[kind]
    h = body_fir(fp, gd, seed % 5 * 50 + 7, rough=2.0, dens=6.0, n=1024)
    g = np.stack([conv(x, h)[:len(x)] for x in g])
    _put(out, kind, t0, g * 1.25, gdb, ep, wet)


# ---------------------------------------------------------------- pizzicato
PZK = dict(vn1='vn', vn2='vn', vla='va', vc='vc', cb='cb')


def pizz_note(m, vel, seed, kind='vn'):
    """One finger-plucked string: partials with a soft pluck spectrum, the low ones ringing longest, through the body."""
    r = rng(seed)
    f0 = float(mtof(m))
    B = {'vn': 1.2e-4, 'va': 1.0e-4, 'vc': 6e-5, 'cb': 4e-5}[kind]
    K = int(min(9000 / f0, 40))
    k = np.arange(1, K + 1)
    fk = k * f0 * np.sqrt(1 + B * k * k)
    pos = r.uniform(.12, .2)
    fc = (900 + 2200 * vel) * (f0 / 300) ** .3
    a = np.abs(np.sin(k * np.pi * pos)) / k ** 1.4 / (1 + (fk / fc) ** 2) ** .7 * db(r.normal(0, 1.5, K))
    T1 = {'vn': .55, 'va': .7, 'vc': 1.1, 'cb': 1.5}[kind] * (440 / f0) ** .2
    tk = T1 / (1 + .35 * (k - 1) + (fk / 2500) ** 1.5)
    n = ns(T1 * 1.6 + .1)
    x = modes(n, fk, a, tk, seed, att=.0012, phase=.1)
    q = ns(.03)
    x[:q] += bp(white(q, seed + 1), 400, 3500, 1) * np.exp(-np.arange(q) / SR / .003) * .06 * vel
    return x * vel ** 1.25 * fade(n, 0, .08)


def PZ(out, name, notes, gdb=0.0, seed=1, players=4, ep=None, spread=.016):
    """Section pizzicato: notes [(t, midi or (midi, ...), vel)]; every player plucks a hair early or late."""
    kind = PZK[name]
    t0 = min(nn[0] for nn in notes) - .05
    t1 = max(nn[0] for nn in notes) + 2.6
    g = np.zeros((players, ns(t1 - t0)))
    for p in range(players):
        r = rng(seed * 100 + p)
        for q, (t, mm, v) in enumerate(notes):
            for j, m in enumerate(mm if isinstance(mm, (tuple, list)) else (mm,)):
                x = pizz_note(m + r.normal(0, .05), v * r.uniform(.8, 1.1), seed * 1000 + p * 50 + q * 3 + j, kind)
                i = ns(t + j * .012 + r.normal(0, spread) - t0)
                i = max(i, 0)
                e = min(len(x), g.shape[1] - i)
                g[p, i:i + e] += x[:e]
    fp, gd = BODY[kind]
    for p in range(players):
        h = body_fir(fp, gd, seed % 7 * 100 + p + 3)
        g[p] = conv(g[p], h)[:g.shape[1]]
    _put(out, 'pz_' + name, t0, g / np.sqrt(players) * 2.2, gdb, ep)
