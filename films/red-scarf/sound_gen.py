"""The Red Scarf: effects the island had not needed before, each from its mechanism (snow, a gull chick, a stove, a scarf).

Everything returns mono or stereo float arrays starting at the sound's onset (t = 0 is the moment it begins), like the
shared sound_fx. The sea, the horn, the clockwork, the wick, the latch and the adult gulls come from sound_fx itself.
"""
import numpy as np
from core import *
from inst import modes
import sfx as SX
import sound_fx as FX


# ================================================================ snow
def snow_step(seed, vel=.6, soft=0.0):
    """A paw pressing into cold snow: the pad's thud, then a dense crunch of grains packing (and a faint squeak)."""
    r = rng(seed)
    d = r.uniform(.14, .22) * (1 + .4 * soft)
    n = ns(d + .12)
    t = np.arange(n) / SR
    a = SX.crackle(d + .13, [(0, 0), (.012, 7000 * vel), (d * .45, 4200 * vel), (d, 300), (d + .13, 0)], seed, 'thin', width=.3, rr=(.8, 1.6))
    b = SX.crackle(d + .13, [(0, 0), (.02, 1800 * vel), (d * .6, 900 * vel), (d, 0), (d + .13, 0)], seed + 1, 'thick', width=.3, rr=(.9, 1.5))
    y = (a.mean(0)[:n] * .9 + b.mean(0)[:n] * .7)
    y = lp(hp(y, 500, 1), 7000 - 2500 * soft, 2)
    pad = lp(white(n, seed + 2), 260, 2) * (1 - np.exp(-t / .004)) * np.exp(-t / .03) * 1.2
    sq = np.sin(2 * np.pi * np.cumsum(r.uniform(900, 1300) * (1 + .3 * t / d)) / SR) * np.exp(-((t - d * .5) / (d * .25)) ** 2) * .012 * r.uniform(0, 1)
    return (y + pad + sq) * vel * fade(n, .0005, .04)


def snowfall(t0, t1, seed, level=1.0):
    """Fine snow settling on snow: a breath of high, sparse hiss, never louder than a whisper. Stereo."""
    n = ns(t1 - t0)
    c = SX.crackle(t1 - t0, 900, seed, 'dust', width=1.0, tail=3.0, gcap=2.5)[:, :n]
    z = np.stack([shaped(n, seed + 3 + k, [500, 2000, 5000, 9000, 14000, 20000], [-40, -14, -4, 0, -6, -24]) for k in (0, 1)])
    z /= z.std() + 1e-12
    e = 1 + .25 * slow(n, .4, seed + 5)
    return (c * .35 + z * .006) * e * level


# ================================================================ the chick
def peep(seed, f0=3300, vel=1.0, dur=.24, slur=-.18, rough=.25):
    """A gull chick's thin begging whistle: 'pee-u', a quick rise, a falling slur, a voice that breaks a little."""
    r = rng(seed)
    n = ns(dur + .03)
    t = np.arange(n) / SR
    u = np.clip(t / dur, 0, 1)
    f = f0 * r.uniform(.96, 1.04) * (1 + .06 * np.sin(np.pi * np.clip(u / .25, 0, 1) * .5) + slur * np.clip((u - .2) / .8, 0, 1) ** 1.3)
    f *= 1 + .012 * np.sin(2 * np.pi * r.uniform(28, 40) * t) + .006 * slow(n, 60, seed + 1)
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = np.sin(ph) + .22 * np.sin(2 * ph + .7) + .07 * np.sin(3 * ph + 1.9)
    # the voice breaks: rough amplitude flutter in the middle
    y *= 1 + rough * slow(n, 90, seed + 2) * np.sin(np.pi * u)
    e = (1 - np.exp(-t / .006)) * (1 - smoothstep((u - .7) / .3))
    y += bp(white(n, seed + 3), f0 * .7, f0 * 1.8, 1) * e * .18
    return y * e * vel * .5 * fade(n, .0003, .02)


def chick_cry(seed, vel=1.0, f0=3100, calls=((0, .26), (.36, .2))):
    """A weak cry from the rocks: two peeps, the second smaller."""
    out = np.zeros(ns(max(a + b for a, b in calls) + .1))
    for q, (a, d) in enumerate(calls):
        x = peep(seed + q * 7, f0 * (1 - .05 * q), (1.0 if q == 0 else .6), d)
        i = ns(a)
        out[i:i + len(x)] += x[:len(out) - i]
    return out * vel


def hiss(seed, vel=1.0, dur=.75):
    """Open-beak hiss of a frightened chick: a hard breath through the throat, rasping, with a squawk at its front."""
    r = rng(seed)
    n = ns(dur)
    t = np.arange(n) / SR
    z = white(n, seed)
    e = (1 - np.exp(-t / .004)) * (np.exp(-t / (dur * .45)) * .7 + .3 * (1 - smoothstep((t - dur * .5) / (dur * .5))))
    h = svf(z, 3200 + 1500 * np.exp(-t / .1), .5) * 1.0 + bp(z, 5000, 10000, 1) * .5
    h *= 1 + .5 * np.sin(2 * np.pi * r.uniform(55, 75) * t) * (t < dur * .7)
    sq_n = ns(.12)
    ts = np.arange(sq_n) / SR
    f = 2300 * (1 + .2 * np.exp(-ts / .03))
    sq = (np.sin(2 * np.pi * np.cumsum(f) / SR) + .5 * np.sin(4 * np.pi * np.cumsum(f) / SR)) * (1 - np.exp(-ts / .003)) * np.exp(-ts / .04) * .4
    y = h * e * .35
    y[:sq_n] += sq
    return y * vel * fade(n, .0003, .08)


def long_call(seed, vel=1.0, f0=1700, young=.5):
    """The gull's long call, a young voice: one long 'kyaaaow' that climbs and falls, then three short 'kyow's.
    young (0..1) raises it, thins it and lets it crack."""
    r = rng(seed)
    segs = [(0.0, .78, .55), (.92, .22, .4), (1.2, .2, .42), (1.46, .26, .45)]
    n = ns(2.0)
    out = np.zeros(n)
    for q, (a, d, up) in enumerate(segs):
        m = ns(d)
        t = np.arange(m) / SR
        u = t / d
        fq = f0 * (1 + .35 * young) * r.uniform(.97, 1.03) * (1 + up * np.sin(np.pi * np.clip(u / .3, 0, 1) * .5) - .5 * np.clip((u - .35) / .65, 0, 1) ** 1.2)
        fq *= 1 + .015 * np.sin(2 * np.pi * 65 * t)
        ph = 2 * np.pi * np.cumsum(fq) / SR
        y = np.zeros(m)
        for k, aa in ((1, 1), (2, .75 - .3 * young), (3, .45 - .2 * young), (4, .3 - .15 * young), (5, .15), (6, .08)):
            y += aa * np.sin(k * ph + k)
        y *= 1 + (.5 + .3 * young) * np.sin(2 * np.pi * r.uniform(50, 60) * t)
        if young and q == 0:
            # the voice cracks once near the top
            y *= 1 - .6 * np.exp(-((u - .42) / .04) ** 2)
        e = (1 - np.exp(-t / .008)) * (1 - smoothstep((u - .65) / .35))
        y = bp(y * e, 900, 7000, 1)
        i = ns(a)
        out[i:i + m] += y[:n - i] * (1.0 if q == 0 else .7)
    return out / (np.abs(out).max() + 1e-9) * vel * fade(n, .0005, .05)


def peck(seed, vel=1.0):
    """A beak hits a paw: a hard keratin tick and the soft pad under it."""
    r = rng(seed)
    n = ns(.12)
    t = np.arange(n) / SR
    tick = modes(n, np.array([2600, 3900, 5300, 7100]) * r.uniform(.95, 1.05), [1, .7, .45, .25], [.006, .005, .004, .003], seed, att=.00004, phase=0)
    tick += hp(white(n, seed + 1), 2500, 2) * np.exp(-t / .0015) * .8
    pad = lp(white(n, seed + 2), 500, 2) * (1 - np.exp(-t / .001)) * np.exp(-t / .012) * .6
    return (tick * .6 + pad) * vel * fade(n, .0002, .02)


def gulp(seed, vel=1.0):
    """A whole fish swallowed: the beak snaps shut, a wet 'glunk' slides down the throat, and a smaller one after."""
    r = rng(seed)
    n = ns(.5)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for q, (a, f0, g, dec) in enumerate(((0.0, 560, 1.0, .07), (.17, 420, .55, .06))):
        i = ns(a)
        m = n - i
        tt = t[:m]
        f = f0 * r.uniform(.95, 1.05) * (.55 + .45 * np.exp(-tt / .035))
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * (1 - np.exp(-tt / .0015)) * np.exp(-tt / dec)
        y += lp(white(m, seed + q), 900, 2) * (1 - np.exp(-tt / .001)) * np.exp(-tt / .02) * .5
        out[i:] += y * g
    snap = modes(ns(.03), np.array([1900, 2900, 4100]), [1, .6, .3], [.004, .003, .002], seed + 5, att=.00005, phase=0)
    out[:len(snap)] += snap * .35
    return out * vel * fade(n, .0002, .05)


def drip(seed, vel=1.0, f0=1300):
    """A drop from the icicle lands in the little pool on the sill: a tick, and a bubble ringing up in pitch."""
    r = rng(seed)
    n = ns(.25)
    t = np.arange(n) / SR
    o = ns(.002)
    f = f0 * r.uniform(.9, 1.1) * (1 + .9 * (1 - np.exp(-t / .012)))
    b = np.sin(2 * np.pi * np.cumsum(f) / SR) * (1 - np.exp(-t / .0007)) * np.exp(-t / .028)
    tick = hp(white(n, seed + 1), 2500, 2) * np.exp(-t / .0008) * .5
    y = tick
    y[o:] += b[:n - o] * .8
    y += modes(n, np.array([2400, 3700]) * r.uniform(.95, 1.05), [.3, .15], [.04, .03], seed + 2, att=.0001, phase=0) * .2
    return y * vel * fade(n, .0001, .05)


# ================================================================ wings, feathers, feet
def wingbeat(seed, size=.5, vel=1.0):
    """One downstroke: a push of air with the flight feathers' rustle and the quick clap of the stroke turning."""
    r = rng(seed)
    d = .08 + .14 * size
    n = ns(d * 2.6)
    t = np.arange(n) / SR
    z = white(n, seed)
    e = (1 - np.exp(-t / (.006 + .01 * size))) * np.exp(-t / (d * .55))
    air = svf(z, (380 + 900 * (1 - size)) * (1 + 1.5 * np.exp(-t / (d * .5))), .7, 'lp') * e * 1.6
    rus = SX.crackle(d * 2.6, [(0, 0), (.005, 5000 * vel), (d, 1500), (d * 2.6, 0)], seed + 1, 'crease', width=.2, rr=(.9, 1.4)).mean(0)[:n]
    clap = bp(white(ns(.012), seed + 2), 600, 4500, 1) * np.exp(-np.arange(ns(.012)) / SR / .002) * .5
    y = air + rus * e * .9
    y[:len(clap)] += clap
    return y * vel * .3 * fade(n, .0005, .03)


def flurry(times, seed, size=.4, vel=1.0, pan=0.0):
    """Wings beaten at the given local times (seconds from 0). Stereo."""
    end = max(times) + .6
    tr = Track(0.0, end)
    r = rng(seed)
    for q, t in enumerate(times):
        tr.add(t, wingbeat(seed + q * 3, size * r.uniform(.85, 1.15), vel * r.uniform(.75, 1.05)), 1.0, np.clip(pan + r.normal(0, .08), -1, 1))
    return tr.x


def ruffle(seed, dur=.35, vel=1.0):
    """Feathers shaken or pulled in: a short dry rustle."""
    n = ns(dur)
    c = SX.crackle(dur, [(0, 0), (.03, 2600), (dur * .5, 1400), (dur, 0)], seed, 'crease', width=.3, rr=(.8, 1.5)).mean(0)[:n]
    return (c * .9 + SX.fur(dur, seed + 1, 3000) * 1.2) * vel


def bird_feet(seed, vel=.5):
    """Webbed feet landing on wood: a soft slap and two claw ticks."""
    p = SX.paw(seed, vel, 'wood', claws=True)
    return p * .8


# ================================================================ wood, iron, cloth
def crate_knock(seed, vel=1.0):
    """A small body pushing off an empty wooden crate: the box booms hollow, the lid rattles."""
    r = rng(seed)
    n = ns(.6)
    t = np.arange(n) / SR
    f, a, T = SX.wood_modes(seed, f0=95, K=28, hi=2600, T=.12)
    x = modes(n, f, a, T, seed + 1, att=.0009)
    x /= np.abs(x).max() + 1e-9
    x += lp(white(n, seed + 2), 300, 2) * (1 - np.exp(-t / .0015)) * np.exp(-t / .02) * 1.2
    x += bp(white(n, seed + 3), 800, 5000, 1) * np.exp(-t / .004) * .4
    o = ns(r.uniform(.03, .05))
    x[o:] += x[:n - o] * .25
    return x * vel * .5 * fade(n, .0003, .1)


def door_open(seed, vel=1.0):
    """The cottage door shouldered open: the latch lifts, the hinges groan, the door swings and knocks the wall."""
    r = rng(seed)
    n = ns(1.8)
    out = np.zeros(n)
    la = FX.latch(seed, 1.0)
    out[:len(la)] += la * .45
    sh = SX.jolt(seed + 1, .7)
    out[:len(sh)] += sh * .45
    cr = SX.stickslip(1.0, [(0, 30), (.3, 55), (.7, 22), (1.0, 12)], *SX.wood_modes(seed + 2, 110, 22, 2200, .07), seed + 3,
                      gain=[(0, .2), (.15, .9), (.5, .6), (.9, .2), (1.0, 0)])
    o = ns(.1)
    out[o:o + len(cr)] += cr[:n - o] * .45
    th = FX.thump(seed + 4, 95, .5)
    o = ns(1.12)
    out[o:o + len(th)] += th[:n - o] * .75
    return out * vel * fade(n, .0002, .15)


def scarf_snap(seed, size=.6, vel=1.0):
    """Wool pulled taut in the wind: a soft whip-crack and the rush of the cloth. Returns (y, lead) like SX.snap."""
    y, lead = SX.snap(seed, size)
    y = lp(y, 6500, 2)
    n = len(y) + ns(.5)
    out = np.zeros(n)
    out[:len(y)] += y * 1.0
    # wool is not paper: the crack has body, a short bright burst of cloth going taut (energy rather than a needle peak),
    # and a dull whump as the weight comes onto it
    o = ns(lead)
    m = ns(.09)
    tt = np.arange(m) / SR
    burst = bp(white(m, seed + 11), 1400, 7000, 1) * (1 - np.exp(-tt / .0006)) * np.exp(-tt / .014)
    whump = bp(white(m, seed + 12), 140, 900, 1) * (1 - np.exp(-tt / .002)) * np.exp(-tt / .03)
    out[o:o + m] += burst * .55 * vel + whump * .9 * size
    w = SX.whoosh(.55, [(0, 1800), (.1, 900), (.55, 500)], .7, [(0, 0), (lead + .01, 1), (.55, 0)], 0, seed + 3).mean(0)
    out[:len(w)] += w * .25
    return out * vel, lead


def flutter(dur, seed, amt, rate=(7, 12)):
    """Cloth flapping in the wind like a small flag: amt [(t, 0..1)] local seconds. Stereo-ish mono."""
    n = ns(dur)
    t = np.arange(n) / SR
    r = rng(seed)
    a = curve(amt, n, kind='cos')
    fr = rate[0] + (rate[1] - rate[0]) * (.5 + .5 * slow(n, 1.5, seed + 1))
    # cloth is not a clock: the phase stumbles and every flap has its own strength
    ph = np.cumsum(fr) / SR + .22 * slow(n, 4.5, seed + 5)
    puls = np.clip(np.sin(2 * np.pi * ph) + .3 * slow(n, 20, seed + 2), 0, None) ** 2.2
    puls *= .35 + .65 * np.clip(.5 + .5 * slow(n, rate[1] * .8, seed + 6), 0, 1) ** 1.5
    z = white(n, seed + 3)
    y = svf(z, 900 + 1800 * puls * a, .8) * puls * a * .5
    y += SX.crackle(dur, [(0, 0), (.1, 900), (dur, 900)], seed + 4, 'leather', width=.2).mean(0)[:n] * a * puls * 1.5
    return y * fade(n, .01, .05)


def wrap_cloth(dur, seed, vel=1.0):
    """A knitted scarf folded round a small body: soft woollen brushing, slower than paper, low and close."""
    n = ns(dur)
    t = np.arange(n) / SR
    e = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 1.2 * (1 + .5 * slow(n, 5, seed))
    z = white(n, seed + 1)
    y = svf(z, 700 + 900 * e, .6) * e * .35
    y += SX.crackle(dur, [(0, 0), (dur * .3, 500), (dur * .7, 300), (dur, 0)], seed + 2, 'leather', width=.2).mean(0)[:n] * 1.2
    return lp(y, 4500, 2) * vel * fade(n, .01, .05)


def lantern_bail(seed, vel=1.0):
    """The lantern's wire bail squeaking in its eyes as it swings."""
    r = rng(seed)
    y = SX.squeak(seed, r.uniform(1600, 2100), r.uniform(.12, .2), .08) * 6
    n = len(y)
    t = np.arange(n) / SR
    y += modes(n, np.array([2900, 4400, 6100]) * r.uniform(.97, 1.03), [1, .5, .3], [.03, .02, .015], seed + 1, att=.0002, phase=0) * .02 * r.uniform(.3, 1)
    return y * vel


def lantern_on_rock(seed):
    """The lantern set down on a snowy rock: tin base on stone, the bail falling and ringing."""
    x = SX.lantern_down(seed)
    n = len(x)
    t = np.arange(n) / SR
    x += hp(white(n, seed + 7), 1200, 2) * np.exp(-t / .002) * .06
    return x


# ================================================================ fire
def stove(t0, t1, seed, level=1.0, avoid=()):
    """A small iron stove: the fire's soft roar inside the box, wood crackling and popping, the iron ticking as it warms."""
    n = ns(t1 - t0)
    fl = SX.flame(t1 - t0, seed)[:, :n] * 1.2
    r = rng(seed + 1)
    nk = int((t1 - t0) * 1000) + 1
    tt = SX.times(np.full(nk, 7.0), seed + 2) + t0
    tt = FX.gate_times(tt, avoid, .25) - t0
    out = np.zeros((2, n))
    g = np.minimum((1 - r.random(len(tt))) ** (-1 / 2.2), 5.0) * r.choice([-1, 1], len(tt))
    SX.scatter(out, SX.bank('thick'), tt * SR, g, np.clip(r.normal(-.1, .25, len(tt)), -1, 1), r.integers(0, 64, len(tt)), r.uniform(.7, 1.2, len(tt)))
    pops = np.zeros((2, n))
    tp = FX.gate_times(np.sort(r.uniform(t0, t1, max(1, int((t1 - t0) * .6)))), avoid, .3) - t0
    for q, t in enumerate(tp):
        x = SX.crackle(.12, [(0, 9000), (.02, 2000), (.12, 0)], seed + 10 + q, 'thin', width=.2)
        i = ns(t)
        e = min(n, i + x.shape[1])
        pops[:, i:e] += x[:, :e - i] * r.uniform(.4, 1.0)
    tk = FX.gate_times(np.sort(r.uniform(t0, t1, max(1, int((t1 - t0) * .3)))), avoid, .3) - t0
    for q, t in enumerate(tk):
        m = ns(.08)
        x = modes(m, np.array([1800, 2700, 4100]) * r.uniform(.9, 1.1), [1, .5, .3], [.02, .015, .01], seed + 40 + q, att=.0001, phase=0)
        i = ns(t)
        e = min(n, i + m)
        out[:, i:e] += pan2(x[:e - i], -.2) * .01
    return (fl * .6 + out * .05 + pops * .25) * level
