"""The Red Scarf: the sound of every shot, placed in its space.

Event times come from film.json (C['E']) and shot times from the shot list (C['S']); nothing is retyped here. Offsets
inside a shot (a footstep, a squeak) are performance details around those moments.
"""
import numpy as np
from core import *
import sfx as SX
import sound_fx as FX
import sound_gen as G
from sound_orch import Out


def ctx(C, sid):
    a, b = C['S'][sid]
    ep = C['ep'].of('sfx', a + .01)
    o = Out(C['ep'])

    def put(t, x, gdb=0.0, p=0.0, room=None, wet=-12.0):
        o.put('sfx', t, x, gdb, p=p, room=room, wet=wet, ep=ep)
    return o, put, a, b, C['E']


def evs(E, prefix):
    return sorted(t for k, t in E.items() if k.startswith(prefix))


def env_gain(x, t0, pts, kind='db'):
    return x * curve(pts, x.shape[-1], t0, SR, kind)


def wind_dir(C, sid):
    """pan travel for the wind: world.WIND gives the screen direction (dx < 0: right to left)"""
    w = C['wind'].get(sid)
    if not w:
        return 0.0
    return float(np.sign(w[0]))


def outside(put, C, sid, a, b, seed, gust, level=0.0, sea=0.0, sea_lp=900, snow=0.0, whistle=.05, waves=None, avoid=()):
    """The open air of a shot: wind (moving the way world.WIND blows), the sea at some distance, snow settling."""
    k = .6 + .9 * C['wind'].get(sid, (0, 0, .45))[2]
    w = SX.wind(a, b + .02, [(t, v * k) for t, v in gust], seed, whistle=whistle, wf=(480, 760))
    d = wind_dir(C, sid)
    if d:
        # the wind's image drifts the way it blows
        n = w.shape[1]
        pc = .25 * d * np.linspace(1, -1, n)
        w = np.stack([w[0] * (1 - pc), w[1] * (1 + pc)])
    put(a, w, level, room='sky', wet=-12)
    if sea > -60:
        wv = waves if waves is not None else [(t, .6 + .3 * ((k * 7) % 3) / 2, .4 * (-1) ** k) for k, t in enumerate(np.arange(a + .6, b, 3.1))]
        s = FX.sea(a, b + .02, wv, seed + 5, bed=.8)
        put(a, lp(s, sea_lp, 2), sea, room='sky', wet=-10)
    if snow > -60:
        put(a, G.snowfall(a, b + .02, seed + 9), snow)


# ================================================================ s1 dusk: the island far away
def x_s1(C):
    o, put, a, b, E = ctx(C, 's1')
    outside(put, C, 's1', a, b, 3101, [(a, .3), (a + 3, .42), (a + 6, .3), (a + 9, .45), (b, .35)], -6, sea=-4, sea_lp=700, snow=-6)
    return o.pack()


# ================================================================ s2 the shore: footsteps in snow, the lantern, a cry
def x_s2(C):
    o, put, a, b, E = ctx(C, 's2')
    cry = E['s2.cry']
    outside(put, C, 's2', a, b, 3201, [(a, .4), (a + 2.5, .5), (cry - .8, .35), (cry + .5, .3), (b, .45)], -5, sea=-2, sea_lp=1800, snow=-3,
            waves=[(a + .5, .7, .3), (a + 3.4, .6, -.2), (cry + 1.6, .8, .2)])
    # the otter walks right to left until it stops, just before the cry
    stop = cry - .25
    steps = np.arange(a + .15, stop - .1, .37)
    for k, t in enumerate(steps):
        p = .45 - .55 * (t - a) / max(stop - a, 1)
        put(t, G.snow_step(3210 + k, .55 + .1 * (k % 2)), -6, p=p, room='sky', wet=-14)
        if k % 2 == 1:
            put(t + .08, G.lantern_bail(3230 + k, .7), -10, p=p + .05, room='sky', wet=-12)
    put(stop - .05, G.lantern_bail(3240, .5), -12, p=-.05, room='sky', wet=-12)
    # the cry: faint, from low on the left, among the rocks
    put(cry, lp(G.chick_cry(3250, 1.0), 6500, 2), -10, p=-.55, room='sky', wet=-8)
    put(cry + .45, SX.fur(.35, 3251, 2400), -4, p=-.05, room='sky', wet=-14)
    return o.pack()


# ================================================================ s3 the crevice: shivering, the hiss
def x_s3(C):
    o, put, a, b, E = ctx(C, 's3')
    hs = E['s3.hiss']
    # the wind whistles through the gap in the rocks
    outside(put, C, 's3', a, b, 3301, [(a, .45), (a + 1.5, .6), (hs - .3, .4), (hs + 1.0, .5), (b, .55)], -6, sea=-6, sea_lp=600, snow=0, whistle=.3)
    # small cold peeps and a shiver of feathers, never near the hiss
    for k, t in enumerate((a + .35, a + .9)):
        if abs(t - hs) > .4:
            put(t, G.peep(3310 + k, 3500, .5, .14, -.1), -16, p=.05, room='sky', wet=-14)
    put(a + 1.25, G.ruffle(3315, .4, .5), -14, p=.0)
    put(hs, G.hiss(3320, 1.0), -12, p=.0, room='sky', wet=-14)
    put(hs + .05, G.ruffle(3321, .3, 1.0), -8, p=.05)
    # the lantern light swinging in from the right: its bail squeaks
    for k, t in enumerate((a + .5, hs + 1.2, hs + 2.6)):
        put(t, G.lantern_bail(3330 + k, .6), -12, p=.7, room='sky', wet=-12)
    for k, t in enumerate((hs + 1.8, hs + 3.1)):
        put(t, G.peep(3340 + k, 3600, .4, .12, -.12), -20, p=.0, room='sky', wet=-14)
    return o.pack()


# ================================================================ s4 the scarf
def x_s4(C):
    o, put, a, b, E = ctx(C, 's4')
    sd, pk, wr = E['s4.setdown'], E['s4.peck'], E['s4.wrap']
    outside(put, C, 's4', a, b, 3401, [(a, .35), (a + 3, .45), (wr - 1, .3), (b, .35)], -7, sea=-6, sea_lp=900, snow=-3)
    put(sd, G.lantern_on_rock(3410), 1, p=.25, room='sky', wet=-14)
    # crouching in the snow, reaching out
    put(sd + .3, G.snow_step(3411, .5, soft=1.0), -8, p=.15, room='sky', wet=-14)
    put(sd + .55, G.snow_step(3412, .4, soft=1.0), -10, p=.1, room='sky', wet=-14)
    put(pk - .9, SX.fur(.6, 3413, 2200), -2, p=0.0)
    # the peck, the flinch, the shaken paw
    put(pk, G.peck(3420, 1.0), -8, p=-.05, room='sky', wet=-16)
    put(pk + .12, SX.whoosh(.3, [(0, 900), (.1, 2000), (.3, 700)], .8, [(0, 0), (.05, 1), (.3, 0)], .1, 3421) * .15, 0)
    put(pk + .2, G.snow_step(3422, .45, soft=1.0), -9, p=.15, room='sky', wet=-14)
    for k, t in enumerate((pk + .5, pk + .7)):
        put(t, SX.fur(.18, 3423 + k, 2800), 0, p=.15)
    # off comes the scarf, held out, and wrapped round the chick
    put(pk + 1.1, G.wrap_cloth(1.0, 3430, .8), -4, p=.1, room='sky', wet=-16)
    put(wr - .25, G.wrap_cloth(1.1, 3431, 1.0), -2, p=-.05, room='sky', wet=-16)
    put(wr - .9, G.ruffle(3432, .45, .5), -14, p=-.1)
    # warm now: the chick peeks out with a small contented peep
    put(wr + 1.6, G.peep(3440, 3000, .5, .2, -.08, .1), -16, p=-.1, room='sky', wet=-14)
    return o.pack()


# ================================================================ s5 carried home; the door
def x_s5(C):
    o, put, a, b, E = ctx(C, 's5')
    dr = E['s5.door']
    outside(put, C, 's5', a, b, 3501, [(a, .55), (a + 2, .7), (dr - .5, .6), (dr + .3, .5), (b, .45)], -4, sea=-8, sea_lp=700, snow=-2, whistle=.1)
    # up the snowy stone steps, the lantern swinging from a wrist
    steps = np.arange(a + .2, dr - .35, .45)
    for k, t in enumerate(steps):
        put(t, G.snow_step(3510 + k, .5, soft=.5), -7, p=.35 - .5 * k / max(len(steps), 1), room='sky', wet=-14)
        put(t + .03, lp(SX.paw(3530 + k, .35, 'stone', claws=False), 2500, 1), -12, p=.3 - .5 * k / max(len(steps), 1))
        if k % 2 == 0:
            put(t + .15, G.lantern_bail(3550 + k, .6), -12, p=.2, room='sky', wet=-12)
    put(a + 1.9, G.peep(3560, 3100, .4, .18, -.1, .1), -18, p=.1, room='sky', wet=-14)
    # the door: shouldered open, warm light, and the stove inside
    put(dr, G.door_open(3570, 1.0), 0, p=-.35, room='room', wet=-12)
    put(dr + .4, env_gain(lp(G.stove(dr + .4, b + .02, 3571), 2500, 2), dr + .4, [(dr + .4, -30), (dr + 1.0, -6), (b, -4)]), -4, p=-.4, room='room', wet=-12)
    return o.pack()


# ================================================================ s6 by the stove: the fish
def x_s6(C):
    o, put, a, b, E = ctx(C, 's6')
    tu, gp = E['s6.turn'], E['s6.gulp']
    put(a, G.stove(a, b + .02, 3601, 1.0, avoid=(tu, gp)), 1, p=-.45, room='room', wet=-12)
    w = SX.wind(a, b + .02, [(a, .4), (a + 4, .55), (b, .45)], 3602, whistle=.2, wf=(520, 700))
    put(a, lp(w, 500, 2), -10, room='room', wet=-8)
    # the otter shuffles closer, holding out the fish; the basket creaks as the chick turns away and back
    put(a + .4, SX.fur(.5, 3610, 1800), -2, p=.2, room='room', wet=-14)
    cr = SX.stickslip(.5, [(0, 30), (.3, 50), (.5, 20)], *SX.wood_modes(3611, 180, 20, 3000, .05), 3612, gain=[(0, .3), (.2, .8), (.5, 0)])
    put(tu - 1.05, cr * .02, 0, p=-.1, room='room', wet=-12)
    put(tu - .02, G.ruffle(3613, .25, .6), -10, p=-.1, room='room', wet=-14)
    # the gulp
    put(gp, G.gulp(3620, 1.0), -3, p=-.1, room='room', wet=-14)
    put(gp + .06, G.ruffle(3621, .3, .7), -12, p=-.1, room='room', wet=-14)
    put(gp + 1.9, SX.fur(.4, 3622, 2000), -4, p=.2, room='room', wet=-14)
    return o.pack()


# ================================================================ s7 the lamp room at night: oil, clockwork, the beam
def x_s7(C):
    o, put, a, b, E = ctx(C, 's7')
    ducks = evs(E, 's7.duck')
    put(a, FX.wick(a, b + .02, 3701), -2, room='room', wet=-14)
    put(a, FX.gears(a, b + .02, 3702, .42, ducks), -6, p=.1, room='room', wet=-10)
    w = SX.wind(a, b + .02, [(a, .45), (a + 3, .6), (a + 6, .4), (b, .55)], 3703, whistle=.12, wf=(600, 800))
    put(a, lp(w, 1600, 2), -9, room='room', wet=-10)
    s = FX.sea(a, b + .02, [(a + 1.0, .6, -.3), (a + 5.5, .7, .3)], 3704, bed=.8)
    put(a, lp(s, 600, 2), -4)
    # the otter oils the lamp between the passes of the beam
    p0 = ducks[0] + .6
    put(p0, FX.pour(1.8, 3710), -10, p=.1, room='room', wet=-11)
    put(p0, FX.glug(3711, 470, .8), -13, p=.1, room='room', wet=-11)
    # every time the beam comes round: its sweep past the glass, and the chick ducks its neck into the scarf
    for q, d in enumerate(ducks):
        put(d - .45, SX.whoosh(1.1, [(0, 600), (.45, 2400), (1.1, 700)], .9, [(0, 0), (.42, .8), (.5, 1.0), (1.1, 0)], [(0, .6), (1.1, -.6)], 3720 + q) * .03, 0, room='room', wet=-8)
        put(d + .02, G.ruffle(3725 + q, .3, .8), -6, p=.35, room='room', wet=-14)
    return o.pack()


# ================================================================ s8 the thaw: drops from the icicle
def x_s8(C):
    o, put, a, b, E = ctx(C, 's8')
    drips = evs(E, 's8.drip')
    w = SX.wind(a, b + .02, [(a, .3), (a + 2, .45), (a + 4, .25), (b, .3)], 3801, whistle=.05)
    put(a, lp(w, 900, 2), -4, room='room', wet=-8)
    put(a, lp(G.stove(a, b + .02, 3802, .5, avoid=drips), 1800, 2), -6, p=.5, room='room', wet=-12)
    for q, t in enumerate(drips):
        put(t, G.drip(3810 + q, 1.0, 1200 + 150 * q), -10, p=-.1 + .1 * q, room='room', wet=-12)
    return o.pack()


# ================================================================ s9 learning to fly
def x_s9(C):
    o, put, a, b, E = ctx(C, 's9')
    fp, jp, ld = E['s9.flap'], E['s9.jump'], E['s9.land']
    put(a, lp(G.stove(a, b + .02, 3901, .5, avoid=(fp, jp, ld)), 2000, 2), -12, p=-.6, room='room', wet=-12)
    w = SX.wind(a, b + .02, [(a, .25), (b, .3)], 3902)
    put(a, lp(w, 700, 2), -16, room='room', wet=-8)
    # the chick shuffles on the crate
    for k, t in enumerate((a + .5, a + .85, a + 1.4)):
        put(t, G.bird_feet(3910 + k, .35), -6, p=.35, room='room', wet=-14)
    # flap: a flurry of wingbeats, both wings working now
    put(fp, G.flurry([0, .11, .22, .34, .45, .57], 3920, .35, 1.0, .35), 0, room='room', wet=-12)
    # the jump: the crate knocks, wings beat hard, carrying it across to the otter (right to left)
    put(jp, G.crate_knock(3930, 1.0), -4, p=.35, room='room', wet=-12)
    put(jp + .05, G.flurry(list(np.arange(0, ld - jp - .15, .13)), 3931, .45, 1.0, 0.0), 0, room='room', wet=-12)
    # the landing on the otter's head: a soft thump in fur, feet gripping, the scarf sliding down
    n = ns(.25)
    t_ = np.arange(n) / SR
    thud = lp(white(n, 3940), 350, 2) * (1 - np.exp(-t_ / .0015)) * np.exp(-t_ / .03)
    put(ld, thud, -4, p=-.25, room='room', wet=-14)
    put(ld + .02, G.bird_feet(3941, .4), -8, p=-.25, room='room', wet=-14)
    put(ld + .3, G.wrap_cloth(.7, 3942, .8), -4, p=-.25, room='room', wet=-14)
    put(ld + 2.4, G.ruffle(3943, .3, .6), -12, p=-.25, room='room', wet=-14)
    return o.pack()


# ================================================================ s10 the gallery: the flock passes, the chick answers
def x_s10(C):
    o, put, a, b, E = ctx(C, 's10')
    fk, cl = E['s10.flock'], E['s10.call']
    outside(put, C, 's10', a, b, 4001, [(a, .5), (a + 3, .65), (a + 6, .5), (b, .6)], -9, sea=-6, sea_lp=1500, snow=-90, whistle=.12)
    # seven gulls overhead, right to left, calling; the first on the moment, none on the chick's answer
    r = rng(4010)
    t = fk
    k = 0
    while t < fk + 3.6:
        if abs(t - cl) > .45 or k == 0:
            p = .7 - 1.3 * (t - fk) / 3.6
            put(t, FX.gull(4011 + k, r.uniform(1350, 1750), 1.0, int(r.integers(1, 3))), -10 if k == 0 else -15 - 2 * r.random(), p=p, room='sky', wet=-6)
        t += r.uniform(.35, .6)
        k += 1
    for q in range(5):
        put(fk + .3 + q * .5, G.flurry([0, .2, .4], 4030 + q, .8, .5, .6 - .3 * q), -10, room='sky', wet=-8)
    # the chick answers, stretching up
    put(cl, G.chick_cry(4040, 1.0, 2900, ((0, .3), (.4, .24), (.75, .3))), -4, p=-.1, room='sky', wet=-10)
    put(cl - .2, G.ruffle(4041, .3, .6), -10, p=-.1)
    put(cl + 2.5, SX.fur(.5, 4042, 2000), -6, p=.35)
    return o.pack()


# ================================================================ s11 the boat far off
def x_s11(C):
    o, put, a, b, E = ctx(C, 's11')
    hn = E['s11.horn']
    outside(put, C, 's11', a, b, 4101, [(a, .35), (b, .4)], -7, sea=0, sea_lp=2200, snow=-90,
            waves=[(a + .3, .5, .5), (a + 1.9, .45, -.4), (hn + 1.0, .5, .2)])
    r = rng(4110)
    for k, t in enumerate((a + .5, a + 1.4, hn + .9, hn + 1.5)):
        put(t, lp(FX.gull(4111 + k, r.uniform(1400, 1700), .6, 2), 3500, 2), -26, p=-.3 + .2 * k, room='sky', wet=-4)
    put(hn, lp(FX.horn(130.8, 1.0, 4120, rough=.2, release=.12, atk=.012), 1400, 2), -8, p=-.35, room='sky', wet=-3)
    return o.pack()


# ================================================================ s12 opening the wings; the gust
def x_s12(C):
    o, put, a, b, E = ctx(C, 's12')
    gu = E['s12.gust']
    outside(put, C, 's12', a, b, 4201, [(a, .5), (a + 2, .65), (gu - .5, .7), (gu - .05, .6), (gu + .15, 1.25), (gu + 1.2, 1.0), (b, .85)], -4,
            sea=-8, sea_lp=1500, snow=-90, whistle=.25)
    # the scarf on the chick, flapping more and more
    put(a, G.flutter(gu - a + .1, 4210, [(0, .2), (gu - a - 1.0, .5), (gu - a, .6), (gu - a + .1, 0)]), -10, p=-.2, room='sky', wet=-12)
    # small feet sidling along the iron rail
    for k, t in enumerate(np.arange(a + .4, a + 2.6, .32)):
        put(t, lp(FX.iron_step(4220 + k, .15), 5000, 1), -14, p=.1 - .1 * k, room='sky', wet=-12)
    put(a + 2.8, G.ruffle(4230, .5, .8), -6, p=-.3)
    put(gu - 1.3, SX.fur(.5, 4231, 2000), -4, p=.3)
    # the gust: the scarf cracks taut, the wind tears past the rail, the chick is swept off flapping
    y, lead = G.scarf_snap(4240, .8, 1.0)
    put(gu - lead, y, -10, p=-.3, room='sky', wet=-12)
    put(gu + .1, G.flurry([0, .09, .2, .28, .4, .5, .63], 4241, .5, .9, -.4), -9, room='sky', wet=-10)
    put(gu, G.flutter(b - gu, 4242, [(0, 1.0), (b - gu, .7)], (10, 16)), -6, p=-.5, room='sky', wet=-12)
    return o.pack()


# ================================================================ s13 the lunge, the grab
def x_s13(C):
    o, put, a, b, E = ctx(C, 's13')
    lg, gr = E['s13.lunge'], E['s13.grab']
    # the wind holds its breath for a moment before the paw closes, then tears past again
    outside(put, C, 's13', a, b, 4301, [(a, 1.0), (gr - .35, 1.1), (gr - .03, .6), (gr + .25, 1.15), (b, .9)], -10, sea=-10, sea_lp=1500,
            snow=-90, whistle=.3)
    for k, t in enumerate((lg - .25, lg - .1, lg + .05)):
        put(t, SX.paw(4310 + k, .7, 'stone', claws=True), -8, p=.4 - .15 * k, room='sky', wet=-14)
    put(lg - .05, SX.whoosh(.6, [(0, 600), (.2, 1600), (.6, 500)], .8, [(0, 0), (.12, 1), (.6, 0)], [(0, .4), (.6, -.3)], 4313) * .15, 0, room='sky', wet=-12)
    y, lead = G.scarf_snap(4320, .9, 1.0)
    # the fist closing on wool: thick rather than sharp, so it reads through the chord without a needle peak
    pk = np.abs(y).max()
    y = np.tanh(3.0 * y / pk) / np.tanh(3.0) * pk
    put(gr - lead, y, -2, p=-.25, room='sky', wet=-12)
    put(gr + .05, G.flutter(b - gr, 4321, [(0, 1.0), (1.2, .8), (b - gr, .6)], (9, 14)), -4, p=-.25, room='sky', wet=-12)
    # the chick slips out of the scarf and away, wings flailing, falling out of hearing
    fl = G.flurry(list(np.arange(0, 1.6, .1)), 4330, .5, 1.0, -.3)
    put(gr + .2, env_gain(fl, gr + .2, [(gr + .2, 0), (gr + 1.8, -24)]), -2, room='sky', wet=-8)
    return o.pack()


# ================================================================ s14 looking down: the fall
def x_s14(C):
    o, put, a, b, E = ctx(C, 's14')
    fa = E['s14.fall']
    outside(put, C, 's14', a, b, 4401, [(a, .8), (b, 1.0)], -5, sea=-2, sea_lp=3000, snow=-90, whistle=.15,
            waves=[(a + .4, 1.0, -.2), (a + 2.4, .9, .3)])
    fl = G.flurry(list(np.arange(0, b - fa, .085)), 4410, .5, 1.0, .0)
    put(fa, env_gain(lp(fl, 6000, 1), fa, [(fa, 0), (b, -26)]), 0, room='sky', wet=-6)
    put(fa, SX.whoosh(b - fa, [(0, 2500), (b - fa, 500)], .7, [(0, 0), (.06, 1), (b - fa, .2)], 0, 4411) * .12, 0, room='sky', wet=-8)
    return o.pack()


# ================================================================ s15 empty: only the wind
def x_s15(C):
    o, put, a, b, E = ctx(C, 's15')
    sh = E['s15.shadow']
    outside(put, C, 's15', a, b, 4501, [(a, .55), (a + 1.5, .7), (sh - .6, .5), (sh - .1, .45), (sh + .8, .7), (b, .6)], -1, sea=-14, sea_lp=900, snow=-90,
            whistle=.2)
    # the scarf's fringe and the whiskers in the wind, and nothing else
    put(a, G.flutter(b - a, 4510, [(0, .15), (b - a, .2)], (12, 18)), -20, p=.1, room='sky', wet=-14)
    # a shadow crosses its face: one big wingbeat going past, close, left to right
    put(sh, G.flurry([0, .32], 4520, .9, 1.0, -.5), 9, room='sky', wet=-10)
    put(sh + .5, SX.fur(.4, 4521, 2200), -6, p=.2)
    return o.pack()


# ================================================================ s16 the rise
def x_s16(C):
    o, put, a, b, E = ctx(C, 's16')
    rs, cr = E['s16.rise'], E['s16.cry']
    outside(put, C, 's16', a, b, 4601, [(a, .5), (rs, .7), (b, .55)], -4, sea=-10, sea_lp=1500, snow=-90, whistle=.1)
    # strong, even wingbeats from below the rail, up past it
    put(a + .1, G.flurry(list(np.arange(0, 2.2, .26)), 4610, .7, 1.0, -.1), -6, room='sky', wet=-10)
    for k, t in enumerate((rs + .2, rs + .38, rs + .55)):
        put(t, SX.paw(4620 + k, .6, 'stone', claws=True), -6, p=.35, room='sky', wet=-14)
    # its first real call, long and high above
    put(cr, G.long_call(4630, 1.0, 1650, .4), -2, p=-.2, room='sky', wet=-6)
    put(cr + 2.0, lp(G.flurry([0, .3, .6, .9], 4631, .7, .6, -.3), 4000, 1), -12, room='sky', wet=-8)
    return o.pack()


# ================================================================ s17 the sunset sea: the boat's two blasts
def x_s17(C):
    o, put, a, b, E = ctx(C, 's17')
    hs = evs(E, 's17.horn')
    outside(put, C, 's17', a, b, 4701, [(a, .3), (b, .35)], -10, sea=0, sea_lp=2500, snow=-90,
            waves=[(a + .5, .6, .4), (a + 3.0, .5, -.3), (hs[-1] + 1.5, .6, .2), (b - 2.5, .5, -.2)])
    # the gulls behind the boat, far, never over the horns
    r = rng(4710)
    t = a + .4
    k = 0
    while t < b - .5:
        if all(abs(t - h) > .7 for h in hs) and not (hs[0] - .3 < t < hs[-1] + 1.5):
            put(t, lp(FX.gull(4711 + k, r.uniform(1400, 1800), .7, int(r.integers(1, 4))), 4500, 2), -20 - 4 * r.random(), p=r.uniform(-.6, .2), room='sky', wet=-5)
        t += r.uniform(.6, 1.4)
        k += 1
    # the boat says thank you, as it did at dawn in the first film: two clean blasts, a warm major third
    for k, (t, d) in enumerate(((hs[0], hs[1] - hs[0] - .2), (hs[1], 1.0))):
        put(t, FX.horn(155.6, d, 4720 + k, rough=0.0, release=.04, chord=(1.0, 1.26), atk=.012), -6, p=-.3, room='sky', wet=-16)
    return o.pack()


# ================================================================ s18 waving the scarf; tying it back on
def x_s18(C):
    o, put, a, b, E = ctx(C, 's18')
    wv, ti = E['s18.wave'], E['s18.tie']
    outside(put, C, 's18', a, b, 4801, [(a, .45), (wv + .5, .6), (ti - .5, .4), (b, .35)], -6, sea=-8, sea_lp=1500, snow=-90)
    put(a + .3, SX.fur(.5, 4810, 1800), -6, p=.1)
    y, lead = G.scarf_snap(4820, .6, 1.0)
    put(wv - lead, y, -11, p=.1, room='sky', wet=-12)
    put(wv + .05, G.flutter(ti - wv - .5, 4821, [(0, 1.0), (ti - wv - 1.5, .9), (ti - wv - .5, 0)], (6, 9)), -9, p=.1, room='sky', wet=-12)
    put(ti - .3, G.wrap_cloth(1.2, 4830, .9), -2, p=.05, room='sky', wet=-14)
    put(ti + 1.1, G.wrap_cloth(.4, 4831, .7), -6, p=.05, room='sky', wet=-14)
    r = rng(4840)
    for k, t in enumerate((a + 1.8, ti + 1.8)):
        put(t, lp(FX.gull(4841 + k, r.uniform(1400, 1700), .4, 2), 3000, 2), -30, p=-.6, room='sky', wet=-4)
    return o.pack()


# ================================================================ s19 night in the lamp room: a far cry, a shadow in the beam
def x_s19(C):
    o, put, a, b, E = ctx(C, 's19')
    ca, gl = E['s19.call'], E['s19.glimpse']
    put(a, FX.wick(a, b + .02, 4901), -2, room='room', wet=-14)
    put(a, FX.gears(a, b + .02, 4902, .42, (ca, gl)), -7, p=.1, room='room', wet=-10)
    w = SX.wind(a, b + .02, [(a, .3), (a + 5, .4), (a + 10, .3), (b, .3)], 4903, whistle=.08, wf=(600, 800))
    put(a, lp(w, 1500, 2), -12, room='room', wet=-10)
    s = FX.sea(a, b + .02, [(a + 2.0, .5, -.3), (a + 9.0, .5, .3)], 4904, bed=.7)
    put(a, lp(s, 600, 2), -6)
    # the scarf's corner polishing the lens, until the cry
    put(a + .5, FX.wipe([(0, .55), (.7, .5), (1.4, .55), (2.1, .5)], 4910), -9, p=.12, room='room', wet=-12)
    # far away over the sea: a gull's call
    put(ca, lp(G.long_call(4920, 1.0, 1600, .2), 4200, 2), -14, p=-.45, room='sky', wet=-2)
    # the beam sweeping past the window, and a tug at the scarf
    put(gl - .45, SX.whoosh(1.2, [(0, 600), (.45, 2200), (1.2, 700)], .9, [(0, 0), (.4, .8), (.5, 1.0), (1.2, 0)], [(0, .5), (1.2, -.5)], 4930) * .025, 0, room='room', wet=-8)
    put(gl + 3.0, G.wrap_cloth(.5, 4940, .5), -8, p=.1, room='room', wet=-14)
    return o.pack()


PARTS = [x_s1, x_s2, x_s3, x_s4, x_s5, x_s6, x_s7, x_s8, x_s9, x_s10, x_s11, x_s12, x_s13, x_s14, x_s15, x_s16, x_s17, x_s18, x_s19]
