"""THE RED SCARF, music.

Two tunes. The lamp's theme from The Lighthouse Keeper (shared sound_theme, Eb major, 3/4):

    Bb | Eb . F G | F Eb C | Bb          and its full statement, which climbs to Bb5 and comes home to Eb.

The gull's motif, new: two pecks on the third, a leap of a sixth up to the octave (the shape of a gull's cry), then a run
down to the fifth. In Eb major, 2/4:

    G G | Eb' D' C' Bb        (3 3 | 8 7 6 5)            in minor, slow:  Eb Eb | C' Bb Ab G  (C minor)

s1-s5 cold: felt piano, string harmonics, only the theme's head, never its answer. s4 the first warm chord, as the scarf
goes round the chick. s6-s9 the gull's motif, whole, in the clarinet, oboe and pizzicato strings; jokes on the gulp and
the landing. s10 the motif in C minor, slow, on the oboe. s11-s14 tension, action, the fall. s15 nothing. s16 the theme,
whole, for the first time, full orchestra and choir, the gull's motif answering above it in the flutes. s17 broad, the
horns answer the boat. s18 tender, the warm chord again as the scarf goes back on. s19 the piano alone; the last note
stays in the air.

Every time comes from the shot list or an event (C['S'], C['E']); offsets inside a shot are musical, not story times.
"""
import numpy as np
from core import *
from inst import *
from sound_orch import *
from sound_theme import TH8, HAR, VV8, COUNTER
from sound_winds import WD, PZ

KEY_DOWN = -12


def vs(v, k):
    """scale a dynamic that may be a (start, end) pair"""
    return (v[0] * k, v[1] * k) if isinstance(v, tuple) else v * k


def ctx(C, sid):
    """(Out for the epoch, shot start, shot end, events, epoch) for the parts of one shot"""
    a, b = C['S'][sid]
    ep = C['ep'].of('music', a + .01)
    return Out(C['ep']), a, b, C['E'], ep


def gull_motif(t, beat, tonic, vel=.6, minor=False, arts=None):
    """the gull's motif from the first peck: [(t, dur, midi, vel, opts)]; beat = an eighth's length"""
    third = 3 if minor else 4
    sixth, seventh = (8, 10) if minor else (9, 11)
    steps = [(0, 1, third, 'stac'), (1, 1, third, 'stac'), (2, 2, 12, 'leg'), (4, 1, seventh, 'leg'), (5, 1, sixth, 'leg'), (6, 3, 7, 'leg')]
    out = []
    for k, (b, d, s, a) in enumerate(steps):
        art = (arts or {}).get(k, a)
        v = vel * (1.12 if k == 2 else 1.0 if k < 2 else .95 - .05 * (k - 3))
        out.append((t + b * beat, d * beat * (.92 if art == 'stac' else 1.0), tonic + s, v, dict(art=art)))
    return out


def theme_head(t1, beat, semis=0, vel=.5):
    """the lamp theme's head: Bb | Eb . F G, bar 1 downbeat at t1"""
    return [(t1 + b * beat, d * beat, K(nm) + semis, vel) for b, d, nm in ((-1, 1, 'Bb4'), (0, 1.5, 'Eb5'), (1.5, .5, 'F5'), (2, 1, 'G5'))]


# ================================================================== s1 snow at dusk: almost nothing, and the lamp
def m_s1(C):
    o, a, b, E, ep = ctx(C, 's1')
    L = E['s1.lampon']
    # far violin harmonics, as on the first night: Bb5, then Eb6
    S(o, 'vn1', [(a + .8, b - a + 2.5, K('Bb5'), (.05, .14), dict(art='harm'))], -10, 1101, n=6, sord=True, art='harm', ep=ep,
      expr=[(a + .6, -30), (a + 3.0, -8), (a + 8.0, -3), (b + 2, -6)], tail=.6)
    S(o, 'vn2', [(L + 1.6, b - L + 1.0, K('Eb6'), (.05, .12), dict(art='harm'))], -13, 1102, n=6, sord=True, art='harm', ep=ep,
      expr=[(L + 1.4, -30), (L + 3.5, -8), (b + 2, -4)], tail=.6)
    # the cold: an open fifth, no third, very low and veiled
    S(o, 'vc', [(L + .7, b - L + 2.4, K('Eb2'), (.10, .16))], -14, 1103, n=4, sord=True, ep=ep, expr=[(L + .5, -40), (L + 3.0, -8), (b + 2, -2)], tail=.6)
    S(o, 'vla', [(L + 1.2, b - L + 2.0, K('Bb3'), (.06, .12), dict(art='harm'))], -16, 1104, n=4, sord=True, art='harm', ep=ep,
      expr=[(L + 1.0, -40), (L + 3.5, -8), (b + 2, -3)], tail=.6)
    # snowflakes: a few soft glockenspiel notes, far apart, never near the lamp
    flakes = [(a + 1.2, 'Bb6', .16), (a + 4.4, 'G6', .13), (a + 5.6, 'Eb7', .10), (a + 8.9, 'F6', .12), (a + 10.4, 'C7', .09)]
    glock(o, [(t, K(m), v) for t, m, v in flakes if abs(t - L) > .5], -18, 1105, ep=ep, soft=True)
    # the lamp comes on: one felt piano note, the theme's first (Bb, a question), over the low fifth
    beat = .8
    t1 = a + 7.0
    hd = theme_head(t1, beat, 0, .32)
    piano(o, [(L, 'Bb4', .36, 3.4), (L + .004, 'Eb2', .20, 3.4), (L + .012, 'Bb2', .16, 3.2)] +
          [(t, m, v * .95, d + .1) for t, d, m, v in hd[1:3]] + [(hd[3][0], hd[3][2], .30, 4.2)] +
          [(t1, 'Eb3', .15, 2.4), (t1 + .02, 'Bb3', .13, 2.3), (t1 + 2 * beat, 'Ab2', .15, 3.4), (t1 + 2 * beat + .02, 'Eb3', .12, 3.2)],
          -.5, 1110, peds=((L - .15, .7), (t1 - .1, .6), (t1 + 2 * beat - .05, .6)))
    return o.pack()


# ================================================================== s2 the shore: a lonely piano, then the cry
def m_s2(C):
    o, a, b, E, ep = ctx(C, 's2')
    cry = E['s2.cry']
    # the walk: the theme's head again, a fourth lower and in a colder room (Ab under it), left unanswered
    beat = .8
    t1 = a + 1.4
    hd = theme_head(t1, beat, -5, .30)
    piano(o, [(t, m, v, d + .1) for t, d, m, v in hd[:3]] + [(hd[3][0], hd[3][2], .28, cry - hd[3][0] + .4)] +
          [(t1, 'Ab2', .16, 2.6), (t1 + .02, 'Eb3', .13, 2.5), (t1 + 2 * beat, 'Db3', .13, 2.0)],
          3.0, 1201, peds=((t1 - beat - .1, .6), (t1 - .05, .5)))
    bw = bowed_bar(K('C6'), cry - a - 1.2, .10, 1202)
    o.put('music', a + .6, bw, -24, room='stage', wet=-8, ep=ep)
    S(o, 'vc', [(a, cry - a - .2, K('Ab1'), (.14, .10))], -16, 1203, n=4, sord=True, ep=ep, expr=[(a - .3, -6), (cry - 1.0, -10), (cry - .2, -40)], tail=.3)
    # after the cry: two harmonics a semitone apart, and the lowest C on the piano, very soft
    S(o, 'vn1', [(cry + .5, b - cry + 1.0, K('C6'), (.05, .14), dict(art='harm'))], -15, 1204, n=6, sord=True, art='harm', ep=ep,
      expr=[(cry + .3, -40), (cry + 1.8, -6), (b + 1.0, -2)], tail=.5)
    S(o, 'vn2', [(cry + .9, b - cry + .6, K('B5'), (.04, .12), dict(art='harm'))], -17, 1205, n=6, sord=True, art='harm', ep=ep,
      expr=[(cry + .7, -40), (cry + 2.2, -8), (b + 1.0, -3)], tail=.5)
    piano(o, [(cry + .9, 'C2', .30, 3.0), (cry + .906, 'C1', .18, 3.0)], 3.0, 1206, wet=-10)
    return o.pack()


# ================================================================== s3 the crevice: a frightened little thing
def m_s3(C):
    o, a, b, E, ep = ctx(C, 's3')
    hs = E['s3.hiss']
    # shivering: tremolo sul ponticello, a cold cluster swelling towards the hiss, cut by it
    ex = [(a - .2, -30), (a + 1.0, -14), (hs - .15, -4), (hs - .01, -40)]
    for nm, m, sd in (('vn1', 'C6', 1301), ('vn1', 'Db6', 1302), ('vn2', 'G5', 1303), ('vla', 'Ab4', 1304)):
        S(o, nm, [(a - .1, hs - a + .05, K(m), (.18, .32), dict(art='trem'))], -14, sd, n=5, art='trem', bright=1.5, ep=ep, expr=ex, tail=.05)
    # the hiss: a pizzicato jolt, low
    PZ(o, 'vc', [(hs + .01, (K('C2'), K('G2')), .9)], -13, 1305, ep=ep)
    PZ(o, 'cb', [(hs + .01, K('C1'), .9)], -12, 1306, ep=ep)
    # after: the cold returns, with the chick's shiver in the high piano
    S(o, 'vla', [(hs + .8, b - hs, K('Eb4'), (.08, .14), dict(art='trem'))], -16, 1307, n=4, art='trem', sord=True, ep=ep,
      expr=[(hs + .6, -40), (hs + 2.0, -10), (b, -12)], tail=.3)
    piano(o, [(hs + 1.5, 'C6', .16, .9), (hs + 2.2, 'Bb5', .15, .9), (hs + 2.8, 'C6', .13, .9), (hs + 3.3, 'G5', .14, 1.6)], 2.0, 1308, wet=-10)
    return o.pack()


# ================================================================== s4 the scarf: the first warm chord
def m_s4(C):
    o, a, b, E, ep = ctx(C, 's4')
    sd, pk, wr = E['s4.setdown'], E['s4.peck'], E['s4.wrap']
    # cool Ab, muted: the otter reaches out
    for nm, m, g, s_ in (('vc', 'Ab2', -12, 1401), ('vla', 'C4', -15, 1402), ('vn2', 'Eb4', -16, 1403)):
        S(o, nm, [(a - .1, pk - a + .05, K(m), (.12, .16))], g, s_, n=5, sord=True, ep=ep, expr=[(a - .3, -8), (pk - .3, -6), (pk, -40)], tail=.05)
    WD(o, 'cl', [(sd + .2, .55, K('Ab3'), .30), (sd + .75, .55, K('C4'), .32), (sd + 1.3, pk - sd - 1.4, K('Eb4'), (.34, .36))], -6, 1404, ep=ep,
       expr=[(pk - .12, 0), (pk - .02, -30)], tail=.05)
    # the peck: a small 'ouch' high in the pizzicato, then the otter thinks (one held cello note, far away)
    PZ(o, 'vn1', [(pk + .03, K('Db6'), .55)], -12, 1405, players=3, ep=ep)
    S(o, 'vc', [(pk + .5, 1.2, K('Eb3'), (.06, .02))], -18, 1406, n=3, sord=True, ep=ep, tail=.1)
    # it decides: only the high strings rise (nothing low until the scarf is round the chick)
    up = [(pk + .9, -40), (pk + 1.6, -20), (wr - .8, -8), (wr - .2, -3), (wr - .05, -12), (wr, 0), (wr + 1.6, -2), (b + .5, -8)]
    S(o, 'vn1', [(pk + 1.0, wr - pk - 1.0, K('D5'), (.18, .55)), (wr, b - wr + .3, K('Eb5'), (.55, .4))], -4, 1407, ep=ep, expr=up, tail=.6)
    S(o, 'vn1', [(pk + 1.2, wr - pk - 1.2, K('Bb5'), (.15, .45), dict(art='trem')), (wr, b - wr + .3, K('G5'), (.5, .35))], -9, 1408, n=8, ep=ep, expr=up, tail=.6)
    S(o, 'vn2', [(pk + 1.1, wr - pk - 1.1, K('F5'), (.16, .5)), (wr, b - wr + .3, K('Bb4'), (.5, .38))], -6, 1409, ep=ep, expr=up, tail=.6)
    # the scarf round it: Eb major with the ninth, low and warm, harp and piano on the moment
    ex = [(wr - .02, 0), (wr + .6, 0), (wr + 2.0, -3), (b + .5, -8)]
    S(o, 'vla', [(wr, b - wr + .3, K('G4'), (.5, .38))], -5, 1410, ep=ep, expr=ex, tail=.6)
    S(o, 'vc', [(wr, b - wr + .3, K('Eb3'), (.6, .4))], -3, 1411, ep=ep, expr=ex, tail=.6)
    S(o, 'vc', [(wr, b - wr + .3, K('Bb2'), (.55, .35))], -6, 1412, n=5, ep=ep, expr=ex, tail=.6)
    S(o, 'cb', [(wr, b - wr + .3, K('Eb2'), (.6, .4))], -7, 1413, ep=ep, expr=ex, tail=.6)
    piano(o, [(wr, 'Eb2', .34, 3.5), (wr + .006, 'Bb2', .30, 3.5), (wr + .012, 'G3', .28, 3.4), (wr + .02, 'F4', .22, 3.0), (wr + .03, 'Bb4', .22, 3.0)],
          1.0, 1414, peds=((wr - .08, .6),))
    harp(o, [(wr + .015 + i * .06, K(m), .5 - .02 * i) for i, m in enumerate(['Eb2', 'Bb2', 'Eb3', 'G3', 'Bb3', 'F4', 'G4', 'Bb4', 'Eb5'])], -3, 1415, ep=ep)
    glock(o, [(wr + .55, K('G6'), .25)], -10, 1416, ep=ep, soft=True)
    # the chick looks out: the horn, very soft, sings the theme's head over the warm chord
    BRS(o, 'horn', [(t, d * .98, m - 12, v, dict(art='leg')) for t, d, m, v in theme_head(wr + 1.9, .75, 0, .42)], -9, 1417, n=1, ep=ep,
        expr=[(wr + 1.0, 0), (b, -2)])
    return o.pack()


# ================================================================== s5 carried home; the door
def m_s5(C):
    o, a, b, E, ep = ctx(C, 's5')
    dr = E['s5.door']
    ex = [(a - .3, -6), (a + .5, -4), (dr - .3, -6), (dr + .4, 0), (b + .5, -3)]
    # warm and walking: the strings hold Eb, the basses pluck the steps
    for nm, m, g, s_ in (('vn1', 'G5', -10, 1501), ('vn2', 'Bb4', -10, 1502), ('vla', 'Eb4', -10, 1503)):
        S(o, nm, [(a - .1, dr - a - .1, K(m), (.35, .3)), (dr, b - dr + .3, K(m) + (1 if m == 'G5' else -2 if m == 'Bb4' else 0), (.38, .4))], g, s_, ep=ep, expr=ex, tail=.5)
    steps = np.arange(a + .3, dr - .3, .6)
    PZ(o, 'vc', [(t, K('Eb2') if k % 2 == 0 else K('Bb1'), .45) for k, t in enumerate(steps)], -10, 1504, ep=ep)
    # the chick peeks: the clarinet tries the first three notes of a tune nobody has heard yet
    WD(o, 'cl', [(a + 1.6, .18, K('G4'), .32, dict(art='stac')), (a + 1.85, .18, K('G4'), .32, dict(art='stac')), (a + 2.1, .9, K('Eb5'), (.36, .2))], -6, 1505, ep=ep)
    # the door: a harp sweep into A-flat, the warm room
    harp(o, [(dr - .42 + i * .05, K(m), .25 + .03 * i) for i, m in enumerate(['Ab2', 'Eb3', 'Ab3', 'C4', 'Eb4', 'Ab4', 'C5', 'Eb5', 'Ab5'])], -2, 1506, ep=ep)
    S(o, 'vc', [(dr, b - dr + .3, K('Ab2'), (.45, .4))], -6, 1507, ep=ep, expr=ex, tail=.5)
    S(o, 'cb', [(dr, b - dr + .3, K('Ab1'), (.4, .35))], -8, 1508, ep=ep, expr=ex, tail=.5)
    return o.pack()


# ================================================================== s6 by the stove: the gull's motif, whole, and the gulp
def m_s6(C):
    o, a, b, E, ep = ctx(C, 's6')
    tu, gp = E['s6.turn'], E['s6.gulp']
    e8 = .25
    # tiptoe: pizzicato on the beats, the bassoon offering the fish
    PZ(o, 'cb', [(a + .2 + k * .5, K('Bb1') if k % 2 == 0 else K('F1'), .5) for k in range(int((tu - a - .3) / .5))], -10, 1601, ep=ep)
    PZ(o, 'vn2', [(a + .45 + k * .5, (K('D4'), K('F4')), .35) for k in range(int((tu - a - .5) / .5))], -14, 1602, ep=ep)
    WD(o, 'bsn', [(a + .3 + k * .25, .2, K(m), .45, dict(art='stac')) for k, m in enumerate(['Bb2', 'C3', 'D3', 'Eb3', 'F3'])], -6, 1603, ep=ep)
    # the chick turns its head away: a huffy fall in the clarinet
    WD(o, 'cl', [(tu - 1.0, .3, K('F5'), .42), (tu - .7, .4, K('D5'), (.36, .15))], -6, 1604, ep=ep)
    # and back: eyes on the fish
    glock(o, [(tu, K('Bb6'), .55)], -4, 1605, ep=ep)
    PZ(o, 'vn1', [(tu + .005, K('F5'), .7)], -8, 1606, players=3, ep=ep)
    WD(o, 'fl', [(tu + .01, .18, K('F6'), .5, dict(art='stac'))], -8, 1607, ep=ep)
    # the motif, whole for the first time, clarinet in B-flat, the pizzicato keeping time
    t0 = tu + .55
    mo = gull_motif(t0, e8, K('Bb4'), .55)
    WD(o, 'cl', mo, -3, 1608, ep=ep)
    PZ(o, 'vc', [(t0 + 2 * e8, K('Bb2'), .55), (t0 + 4 * e8, K('F2'), .5), (t0 + 6 * e8, K('Bb2'), .5)], -8, 1609, ep=ep)
    PZ(o, 'vn2', [(t0 + 3 * e8, (K('D4'), K('F4')), .4), (t0 + 5 * e8, (K('Eb4'), K('F4')), .4), (t0 + 7 * e8, (K('D4'), K('F4')), .38)], -12, 1610, ep=ep)
    # staring at the fish: a tremolo creeping up, then a held breath
    ex = [(t0 + 2.3, -30), (gp - .5, -6), (gp - .2, -2), (gp - .12, -40)]
    S(o, 'vn1', [(t0 + 2.3, gp - t0 - 2.4, K('C5'), (.2, .5), dict(art='trem'))], -10, 1611, n=8, art='trem', ep=ep, expr=ex, tail=.05)
    S(o, 'vn2', [(t0 + 2.3, gp - t0 - 2.4, K('F4'), (.2, .5), dict(art='trem'))], -11, 1612, n=8, art='trem', ep=ep, expr=ex, tail=.05)
    # gulp: the bassoon slides down with it, the basses pluck under it
    WD(o, 'bsn', [(gp + .02, .1, K('Bb3'), .55), (gp + .12, .45, K('F2'), (.6, .3), dict(glide=.16))], -6, 1613, ep=ep)
    PZ(o, 'cb', [(gp + .03, K('F1'), .8)], -9, 1614, ep=ep)
    hit(o, 'timp', gp + .03, timp(K('F2'), .35, 1615, 1.4), -17, ep=ep)
    # the otter blinks; then laughs: the motif's tail, quick and high, and a plucked B-flat chord
    WD(o, 'fl', [(gp + .9, 1.1, K('A5'), (.18, .14))], -10, 1616, ep=ep)
    lt = gp + 2.1
    WD(o, 'ob', [(lt, .2, K('Bb5'), .5), (lt + .2, .2, K('A5'), .46), (lt + .4, .2, K('G5'), .44), (lt + .6, .5, K('F5'), (.42, .2))], -5, 1617, ep=ep)
    WD(o, 'fl', [(lt + .2, .2, K('D6'), .3), (lt + .4, .2, K('C6'), .3), (lt + .6, .5, K('Bb5'), (.3, .1))], -12, 1618, ep=ep)
    PZ(o, 'vn1', [(lt + 1.2, (K('Bb4'), K('D5'), K('F5')), .5)], -10, 1619, ep=ep)
    PZ(o, 'vc', [(lt + 1.2, (K('Bb2'), K('F3')), .55)], -9, 1620, ep=ep)
    return o.pack()


# ================================================================== s7 the lamp room at night: a lullaby, and the ducks
def m_s7(C):
    o, a, b, E, ep = ctx(C, 's7')
    ducks = sorted(t for k, t in E.items() if k.startswith('s7.duck'))
    bar = ducks[1] - ducks[0] if len(ducks) > 1 else 4.0
    e8 = bar / 6
    # a slow harp rocking in 3/4, one bar per pass of the beam; it rests on the downbeat (the beam's moment)
    first = ducks[0] - bar * np.ceil((ducks[0] - a) / bar)
    hp_notes = []
    chords = [['Eb3', 'Bb3', 'G4', 'Bb3', 'Eb4'], ['Ab2', 'Eb3', 'C4', 'Eb3', 'Ab3']]
    k = 0
    t = first
    while t < b:
        ch = chords[k % 2]
        for j in range(1, 6):
            tt = t + j * e8
            if a + .05 < tt < b - .1:
                hp_notes.append((tt, K(ch[j - 1]), .26 if j % 2 else .2))
        t += bar
        k += 1
    harp(o, hp_notes, -6, 1701, ep=ep)
    for nm, m1, m2, g, s_ in (('vn2', 'G4', 'Ab4', -12, 1702), ('vla', 'Eb4', 'Eb4', -12, 1703), ('vc', 'Eb3', 'Ab2', -12, 1704)):
        nts = []
        t = max(first, a - .2)
        q = 0
        while t < b:
            nts.append((t, bar - .05, K(m1 if q % 2 == 0 else m2), .22))
            t += bar
            q += 1
        S(o, nm, nts, g, s_, n=5, sord=True, ep=ep, expr=[(a - .3, -6), (b, -4)], tail=.4)
    # each time the beam comes round, the chick ducks: a little glint up high
    for q, d in enumerate(ducks):
        glock(o, [(d, K('Bb6'), .5), (d + .16, K('Eb7'), .22)], -8, 1710 + q, ep=ep)
        PZ(o, 'vn1', [(d + .01, K('Bb5'), .35)], -16, 1715 + q, players=3, ep=ep)
    # half asleep, the clarinet hums the theme's head in the dark
    WD(o, 'cl', [(t, d, m - 12, v * .8, dict(art='soft')) for t, d, m, v in theme_head(ducks[-1] + 1.25, e8 * 1.5, 0, .4)] , -8, 1720, ep=ep, tail=.8)
    return o.pack()


# ================================================================== s8 the thaw: days go by
def m_s8(C):
    o, a, b, E, ep = ctx(C, 's8')
    drips = sorted(t for k, t in E.items() if k.startswith('s8.drip'))
    # four chords, one for each turn of the light, slow bowed vibraphone and violas: each arrives between the drops
    chords = [('Ab', ['Ab4', 'C5', 'Eb5', 'Bb5']), ('Bb', ['F4', 'Bb4', 'D5', 'C6']), ('Cm', ['G4', 'C5', 'Eb5', 'Bb5']), ('Eb', ['G4', 'Bb4', 'Eb5', 'F5'])]
    starts = [a - .3] + [d + 1.0 for d in drips]
    for q, (t, (nm, ms)) in enumerate(zip(starts, chords)):
        d = (starts[q + 1] if q + 1 < len(starts) else b + .4) - t
        for j, m in enumerate(ms):
            o.put('music', t, bowed_bar(K(m), d, .12, 1800 + q * 10 + j), -11, p=-.4 + .27 * j, room='stage', wet=-8, ep=ep)
    S(o, 'vla', [(a - .2, b - a + .4, K('Eb3'), (.08, .1))], -11, 1820, n=4, sord=True, ep=ep, tail=.4)
    # the wing mends: the flute remembers the motif's first three notes, slowly
    if drips:
        t0 = drips[-1] + .45
        WD(o, 'fl', [(t0, .4, K('G5'), .2, dict(art='soft')), (t0 + .45, .4, K('G5'), .2, dict(art='soft')), (t0 + .9, b - t0 - .7, K('Eb6'), (.24, .12), dict(art='soft'))],
           -10, 1821, ep=ep, tail=.6)
    return o.pack()


# ================================================================== s9 learning to fly: the landing
def m_s9(C):
    o, a, b, E, ep = ctx(C, 's9')
    fp, jp, ld = E['s9.flap'], E['s9.jump'], E['s9.land']
    e8 = .25
    # practice: plucked chords, the bassoon hopping, the clarinet trying the motif's head
    PZ(o, 'vc', [(a + .2 + k * .5, K('Eb2') if k % 2 == 0 else K('Bb1'), .45) for k in range(int((fp - a - .2) / .5))], -10, 1901, ep=ep)
    PZ(o, 'vn2', [(a + .45 + k * .5, (K('G4'), K('Bb4')), .32) for k in range(int((fp - a - .4) / .5))], -14, 1902, ep=ep)
    WD(o, 'cl', [(a + .5, .2, K('G5'), .45, dict(art='stac')), (a + .75, .2, K('G5'), .45, dict(art='stac')), (a + 1.0, .5, K('Eb6'), (.5, .3))], -6, 1903, ep=ep)
    # flap: flutter-tongued flutes and a burst of tremolo
    WD(o, 'fl', [(fp + .02, .9, K('Bb5'), (.5, .3), dict(art='flutter'))], -8, 1904, ep=ep)
    WD(o, 'picc', [(fp + .04, .8, K('C7'), (.3, .15), dict(art='flutter'))], -14, 1905, ep=ep)
    S(o, 'vn1', [(fp, .9, K('Bb5'), (.4, .2), dict(art='trem'))], -10, 1906, n=8, art='trem', ep=ep, tail=.2)
    # creeping up to the edge of the crate
    WD(o, 'bsn', [(fp + 1.1 + k * .25, .18, K(m), .4 + .03 * k, dict(art='stac')) for k, m in enumerate(['Eb2', 'E2', 'F2', 'F#2', 'G2', 'Ab2', 'A2'])], -6, 1907, ep=ep)
    # the jump: up the scale, then hanging in the air on a high tremolo with a timpani roll under it
    run = ['Eb5', 'F5', 'G5', 'Ab5', 'Bb5', 'C6', 'D6', 'Eb6']
    rn = [(jp + .02 + k * .1, .1, K(m), .45 + .03 * k) for k, m in enumerate(run)]
    WD(o, 'fl', rn, -13, 1908, ep=ep)
    WD(o, 'cl', [(t, d, m - 12, v) for t, d, m, v in rn], -14, 1909, ep=ep)
    S(o, 'vn1', [(jp + .82, ld - jp - .9, K('F6'), (.3, .5), dict(art='trem'))], -11, 1910, n=8, art='trem', ep=ep,
      expr=[(ld - .2, 0), (ld - .08, -40)], tail=.05)
    roll(o, 'timp', jp + 1.2, ld - .1, lambda v, s: timp(K('Bb1'), v, s, .8), .08, .3, -14, seed=1911, ep=ep)
    # the landing, on the otter's head: a plucked thump at the bottom of the orchestra
    PZ(o, 'cb', [(ld + .01, K('Eb1'), 1.0)], -17, 1912, ep=ep)
    PZ(o, 'vc', [(ld + .01, (K('Eb2'), K('Bb2')), .9)], -16, 1913, ep=ep)
    WD(o, 'bsn', [(ld + .01, .22, K('Eb2'), .7, dict(art='stac'))], -6, 1914, ep=ep)
    hit(o, 'timp', ld + .01, timp(K('Eb2'), .55, 1915, 1.6), -17, ep=ep)
    hit(o, 'bd', ld + .01, bassdrum(.35, 1916), -20, ep=ep)
    # the scarf slides down over its eyes: the clarinet slides with it
    WD(o, 'cl', [(ld + .35 + k * .12, .12, K('Bb4') - k, .4 - .02 * k) for k in range(7)], -6, 1917, ep=ep)
    # and the chick, pleased with itself, sings the motif on the oboe; the last note is a question (it tilts its head)
    t0 = ld + 1.35
    WD(o, 'ob', gull_motif(t0, e8, K('Eb5'), .5), -5, 1918, ep=ep)
    PZ(o, 'vc', [(t0 + 2 * e8, K('Eb2'), .45), (t0 + 4 * e8, K('Ab2'), .42), (t0 + 6 * e8, K('Bb1'), .42)], -15, 1919, ep=ep)
    PZ(o, 'vn2', [(t0 + 3 * e8, (K('G4'), K('Bb4')), .32), (t0 + 5 * e8, (K('Ab4'), K('C5')), .32)], -14, 1920, ep=ep)
    glock(o, [(t0 + 8 * e8 + .1, K('F7'), .3)], -12, 1921, ep=ep)
    return o.pack()


# ================================================================== s10 the flock: the motif in C minor, slow
def m_s10(C):
    o, a, b, E, ep = ctx(C, 's10')
    fk, cl = E['s10.flock'], E['s10.call']
    nxt = C['S']['s11'][0]
    # high air while the flock passes
    S(o, 'vn1', [(a - .1, cl - a + .8, K('G5'), (.1, .14))], -16, 2001, n=6, sord=True, ep=ep, expr=[(a - .3, -12), (fk, -10), (cl + .5, -6)], tail=.4)
    S(o, 'vn2', [(a - .1, cl - a + .8, K('C5'), (.1, .14))], -17, 2002, n=6, sord=True, ep=ep, expr=[(a - .3, -12), (fk, -10), (cl + .5, -6)], tail=.4)
    # after its answer the chick goes quiet; the oboe sings its motif in C minor, slowly
    e8 = .55
    t0 = cl + .9
    WD(o, 'ob', gull_motif(t0, e8, K('Eb5') - 3, .42, minor=True, arts={0: 'ten', 1: 'ten'}), -6, 2003, ep=ep, tail=.8)
    # under it the cellos go down step by step, like the otter's ears
    ch = [(t0 + 2 * e8, 'Ab2', ['C4', 'Eb4']), (t0 + 4 * e8, 'F2', ['C4', 'Ab4']), (t0 + 6 * e8, 'G2', ['B3', 'D4'])]
    for q, (t, bs, up) in enumerate(ch):
        d = (ch[q + 1][0] if q + 1 < len(ch) else nxt + 1.0) - t
        S(o, 'vc', [(t, d, K(bs), (.28, .24))], -8, 2010 + q, n=6, ep=ep, tail=.4)
        for j, m in enumerate(up):
            S(o, 'vla' if j == 0 else 'vn2', [(t, d, K(m), (.18, .2))], -12, 2020 + q * 3 + j, n=6, sord=True, ep=ep, tail=.4)
    S(o, 'cb', [(t0 + 2 * e8, nxt - t0 - 2 * e8 + 1.0, K('C2'), (.22, .2))], -12, 2030, n=4, ep=ep, tail=.4)
    return o.pack()


# ================================================================== s11 homecoming far away; the tension begins
def m_s11(C):
    o, a, b, E, ep = ctx(C, 's11')
    hn = E['s11.horn']
    nxt_end = C['S']['s12'][0]
    # a heartbeat: soft timpani on G, the low strings holding a pedal
    for k, t in enumerate(np.arange(a + .4, nxt_end, .8)):
        if abs(t - hn) > .5:
            hit(o, 'timp', t, timp(K('G1') if k % 2 == 0 else K('G2'), .18 + .02 * (k % 3), 2101 + k, 1.2), -14, ep=ep)
    S(o, 'cb', [(a - .1, nxt_end - a + .4, K('G1'), (.25, .32), dict(art='trem'))], -12, 2110, n=4, art='trem', ep=ep, tail=.3)
    WD(o, 'cl', [(a + .6, 1.4, K('Ab3'), (.25, .3)), (a + 2.0, hn - a - 2.3, K('G3'), (.3, .1))], -9, 2111, ep=ep)
    S(o, 'vla', [(hn + .8, nxt_end - hn - .5, K('Ab4'), (.12, .25), dict(art='trem'))], -14, 2112, n=6, art='trem', ep=ep, tail=.3)
    return o.pack()


# ================================================================== s12 opening the wings: the motif's head climbs, the gust
def m_s12(C):
    o, a, b, E, ep = ctx(C, 's12')
    gu = E['s12.gust']
    # the leap tried three times, each a step higher, the tremolo growing
    for q, (tn, t) in enumerate(((K('C5'), a + .4), (K('D5'), a + 1.6), (K('Eb5'), a + 2.8))):
        ln = [(t, .22, tn + 3, .3 + .08 * q, dict(art='marc')), (t + .25, .22, tn + 3, .3 + .08 * q, dict(art='marc')), (t + .5, .7, tn + 12, (.4 + .1 * q, .3), dict(art='trem'))]
        S(o, 'vn1', ln, -8 + q, 2201 + q, n=10, art='trem', bright=1.25, ep=ep, tail=.2)
        S(o, 'vn2', [(x, d, m - 12, v, op) for x, d, m, v, op in ln], -10 + q, 2205 + q, n=8, art='trem', bright=1.25, ep=ep, tail=.2)
    S(o, 'vc', [(a - .1, gu - a, K('C3'), (.25, .6), dict(art='trem'))], -8, 2210, n=6, art='trem', ep=ep, expr=[(gu - .2, 0), (gu - .1, -30)], tail=.05)
    S(o, 'cb', [(a - .1, gu - a, K('G1'), (.3, .6), dict(art='trem'))], -8, 2211, n=4, art='trem', ep=ep, expr=[(gu - .2, 0), (gu - .1, -30)], tail=.05)
    BRS(o, 'horn', [(a + 1.0, gu - a - 1.15, K('G3'), (.3, .7), dict(art='swell'))], -8, 2212, n=3, ep=ep)
    roll(o, 'timp', a + 2.4, gu - .12, lambda v, s: timp(K('G2'), v, s, 1.0), .1, .6, -8, seed=2213, ep=ep)
    # the gust: everything at once, then the cellos drive in C minor
    crash(o, gu, -16, 2214, ep=ep)
    hit(o, 'bd', gu, bassdrum(.8, 2215), -14, ep=ep)
    hit(o, 'timp', gu, timp(K('C2'), .9, 2216, 2.0), -12, ep=ep)
    BRS(o, 'horn', [(gu, .5, K('Ab3'), .85, dict(art='marc'))], -9, 2217, n=3, ep=ep)
    BRS(o, 'tbn', [(gu, .5, K('C3'), .85, dict(art='marc'))], -11, 2218, n=2, ep=ep)
    e8 = .25
    cel = []
    pat = ['C3', 'G2', 'C3', 'Eb3', 'D3', 'G2', 'C3', 'G2']
    t = gu + .5
    j = 0
    # the drive stops with the cut: nothing low may run into the lunge
    while t < b - .12:
        cel.append((t, e8 * .85, K(pat[j % 8]), .5 + (.12 if j % 4 == 0 else 0), dict(art='marc' if j % 4 == 0 else 'spic')))
        t += e8
        j += 1
    S(o, 'vc', cel, -8, 2219, art='spic', bright=1.15, ep=ep)
    S(o, 'vn1', [(gu + .05, b - gu, K('Eb6'), (.4, .55), dict(art='trem')), ], -10, 2220, n=10, art='trem', bright=1.3, ep=ep, tail=.2)
    S(o, 'vn2', [(gu + .05, b - gu, K('Ab5'), (.4, .55), dict(art='trem'))], -10, 2221, n=8, art='trem', bright=1.3, ep=ep, tail=.2)
    return o.pack()


# ================================================================== s13 the lunge, the grab: only the scarf
def m_s13(C):
    o, a, b, E, ep = ctx(C, 's13')
    lg, gr = E['s13.lunge'], E['s13.grab']
    # the high strings keep the tremolo; nothing low before the lunge
    S(o, 'vn1', [(a - .05, b - a - .02, K('Eb6'), (.55, .7), dict(art='trem'))], -9, 2301, n=10, art='trem', bright=1.35, ep=ep, tail=.04)
    S(o, 'vn2', [(a - .05, gr - a, K('Ab5'), (.5, .6), dict(art='trem')), (gr, b - gr - .02, K('G5'), (.7, .7), dict(art='trem'))], -9, 2302, n=8, art='trem', bright=1.35, ep=ep, tail=.04)
    # the lunge: the bottom of the orchestra, all at once
    hit(o, 'timp', lg, timp(K('C2'), 1.0, 2303, 2.2), -10, ep=ep)
    hit(o, 'bd', lg, bassdrum(1.0, 2304), -11, ep=ep)
    S(o, 'cb', [(lg, .45, K('C2'), (1.0, .7), dict(art='marc'))], -2, 2305, ep=ep, tail=.2)
    S(o, 'vc', [(lg, .45, K('C3'), (1.0, .7), dict(art='marc'))], -4, 2306, ep=ep, tail=.2)
    BRS(o, 'tbn', [(lg, .5, K('C2'), .95, dict(art='marc'))], -4, 2307, n=3, ep=ep)
    BRS(o, 'tuba', [(lg, .5, K('C1'), .9, dict(art='marc'))], -4, 2308, ep=ep)
    BRS(o, 'horn', [(lg + .02, .55, K('G3'), .9, dict(art='marc')), (gr, 1.6, K('Ab3'), (.95, .6), dict(art='marc'))], -3, 2309, n=4, ep=ep)
    # the grab: a cymbal and a sharp chord; then only the scarf in the paw, and the falling motif
    crash(o, gr, -18, 2310, ep=ep)
    BRS(o, 'tpt', [(gr, .4, K('Db5'), .85, dict(art='marc'))], -6, 2311, n=2, ep=ep)
    hit(o, 'timp', gr, timp(K('Db2'), .85, 2312, 2.0), -7, ep=ep)
    e8 = .2
    fall = gull_motif(gr + .7, e8, K('C5'), .7, minor=True, arts={0: 'marc', 1: 'marc'})
    S(o, 'vla', [(t, d, m, v, op if op.get('art') == 'marc' else {}) for t, d, m, v, op in fall], -4, 2313, ep=ep, bright=1.2)
    WD(o, 'ob', [(t, d, m + 12, v, op) for t, d, m, v, op in fall], -6, 2314, ep=ep)
    roll(o, 'timp', gr + 2.4, b - .06, lambda v, s: timp(K('C2'), v, s, .35), .2, .6, -8, seed=2315, ep=ep)
    S(o, 'cb', [(gr + 1.0, b - gr - 1.02, K('C1'), (.3, .5), dict(art='trem'))], -6, 2316, n=4, art='trem', ep=ep, tail=.04)
    return o.pack()


# ================================================================== s14 the fall
def m_s14(C):
    o, a, b, E, ep = ctx(C, 's14')
    fa = E['s14.fall']
    # a gasp: almost nothing until the fall
    S(o, 'cb', [(a - .2, b - a + .2, K('C1'), (.25, .5), dict(art='trem'))], -10, 2401, n=4, art='trem', ep=ep, tail=.05)
    # the fall: a cluster stabbed by trumpets, horns and violins
    BRS(o, 'tpt', [(fa, .6, K('C5'), 1.0, dict(art='marc'))], -5, 2402, n=1, ep=ep)
    BRS(o, 'tpt', [(fa, .6, K('Db5'), 1.0, dict(art='marc'))], -5, 2403, n=1, ep=ep)
    BRS(o, 'horn', [(fa, .8, K('G4'), .95, dict(art='marc'))], -4, 2404, n=4, ep=ep)
    piano(o, [(fa, 'C5', .7, 1.0), (fa + .004, 'Db5', .7, 1.0), (fa + .008, 'G4', .65, 1.0)], -9, 2405, felt=.3)
    # and down: the violins fall chromatically two octaves, the harp after them, a roll swelling to the cut
    ds = []
    t = fa + .15
    m = K('C7')
    dt = .16
    while t < b - .1 and m > K('C5'):
        ds.append((t, dt, m, .7, dict(art='leg')))
        t += dt
        m -= 1
        dt *= .985
    S(o, 'vn1', ds, -4, 2406, n=12, bright=1.2, ep=ep, tail=.05)
    S(o, 'vn2', [(x, d, mm - 7, v, op) for x, d, mm, v, op in ds], -6, 2407, n=10, bright=1.2, ep=ep, tail=.05)
    up = gliss(fa + .3, b - .4, 'C3', 'C7', [0, 1, 3, 5, 7, 8, 10], .5, .3)
    harp(o, [(t, m, v) for (t, _, v), (_, m, _) in zip(up, up[::-1])], -2, 2408, ep=ep)
    roll(o, 'timp', fa + .6, b - .02, lambda v, s: timp(K('C2'), v, s, 1.0), .15, .9, -10, seed=2409, ep=ep)
    sw = cymbal_roll(b - fa - .8, 2410)
    o.put('music', fa + .8, sw * fade(sw.shape[1], .01, .02), -15, room='stage', wet=-10, ep=ep)
    return o.pack()


# ================================================================== s16 the rise: the theme, whole, full orchestra
def s16_grid(C):
    a, b = C['S']['s16']
    rise = C['E']['s16.rise']
    cry = C['E']['s16.cry']
    # the chick's cry lands on the theme's peak note (Bb5, beats 3-5): beat = (cry - rise) / 4.55
    beat = (cry - rise) / 4.55
    return rise, beat


def x16(C):
    rise, beat = s16_grid(C)
    cry = C['E']['s16.cry']
    end = C['S']['s17'][1]
    # breathe for the chick: the orchestra eases under its cry
    return [(rise - 1.0, -14), (rise - .02, -10), (rise, 0), (cry - .5, 0), (cry - .1, -9), (cry + 1.3, -8), (cry + 2.4, 0),
            (rise + 13 * beat, 0), (rise + 15 * beat, -4), (end - 6, -8), (end, -12)]


def m_s16a(C):
    """strings and woodwinds"""
    ep = C['ep'].of('music', C['S']['s16'][0] + .01)
    o = Out(C['ep'])
    t1, b = s16_grid(C)
    X = x16(C)
    M = [(t1 + x * b, d * b, K(nm), VV8[i], dict(swell=.12 if d > 1 else .05)) for i, (x, d, nm) in enumerate(TH8)]
    # the pickup only in the high strings: nothing low before the downbeat
    S(o, 'vn1', M, 4.0, 3001, ep=ep, expr=X, vib=1.25, loose=.8)
    S(o, 'vn2', [(a_, d, m - 12, v, op) for a_, d, m, v, op in M], 2.0, 3002, ep=ep, expr=X, vib=1.2, loose=.8)
    S(o, 'vn1', [(a_, d, m + 12, v, dict(art='trem')) for a_, d, m, v, op in M if t1 + 5.5 * b < a_ < t1 + 12.5 * b], -9, 3003, n=8, ep=ep, art='trem', expr=X)
    S(o, 'vla', [(t1 + x * b, d * b, K(v[1]), .85) for x, d, bs, v in HAR], 0, 3004, ep=ep, expr=X)
    S(o, 'vla', [(t1 + x * b, d * b, K(v[0]), .8) for x, d, bs, v in HAR], -2, 3005, n=6, ep=ep, expr=X)
    S(o, 'vc', [(t1 + x * b, d * b, K(nm), .88 if x < 12 else (.7, .3)) for x, d, nm in COUNTER], 0, 3006, ep=ep, expr=X, vib=1.2)
    bl = [(t1 + x * b - (.02 if x else 0), d * b * .98, K(bs), .95 if x < 12 else (.75, .3), dict(art='det')) for x, d, bs, v in HAR]
    S(o, 'cb', bl, 3, 3007, ep=ep, art='det', expr=X)
    S(o, 'cb', [(a_, d, m + 12, v, op) for a_, d, m, v, op in bl], -2, 3008, n=4, ep=ep, art='det', expr=X)
    # woodwinds double the tune (clarinet, oboe) and the bass (bassoon)
    WD(o, 'cl', [(a_, d, m - 12, vs(v, .8), {}) for a_, d, m, v, op in M if a_ >= t1 - .01], -4, 3009, players=2, ep=ep, expr=X)
    WD(o, 'ob', [(a_, d, m, vs(v, .8), {}) for a_, d, m, v, op in M if a_ >= t1 - .01], -6, 3010, players=2, ep=ep, expr=X)
    WD(o, 'bsn', [(t1 + x * b, d * b * .96, K(bs) + 12, .7 if x < 12 else (.5, .2)) for x, d, bs, v in HAR], -6, 3011, players=2, ep=ep, expr=X)
    # the gull answers above: its motif in the flutes, first in the gap after its cry, then once more, higher, at home
    fl1 = gull_motif(t1 + 6 * b, b / 2, K('Eb5'), .6)
    WD(o, 'fl', fl1, -2, 3012, players=2, ep=ep)
    fl2 = gull_motif(t1 + 12.5 * b, b / 2, K('Eb6'), .55)
    WD(o, 'picc', fl2, -6, 3013, ep=ep)
    WD(o, 'fl', [(t, d, m - 12, v, op) for t, d, m, v, op in fl2], -4, 3014, players=2, ep=ep)
    # the rise from below: a harp sweep and the violins' pickup
    harp(o, gliss(t1 - .85, t1 - .06, 'Eb3', 'Bb6', [3, 5, 7, 8, 10, 0, 2], .35, .7), 0, 3015, ep=ep)
    return o.pack()


def m_s16b(C):
    """brass, choir, percussion"""
    ep = C['ep'].of('music', C['S']['s16'][0] + .01)
    o = Out(C['ep'])
    t1, b = s16_grid(C)
    X = x16(C)
    M = [(t1 + x * b, d * b, K(nm), VV8[i], dict(art='leg' if i > 1 else 'ten')) for i, (x, d, nm) in enumerate(TH8) if x >= 0]
    BRS(o, 'horn', [(a_, d, m - 12, v, op) for a_, d, m, v, op in M], 0, 3101, ep=ep, expr=X)
    BRS(o, 'tpt', [(a_, d * .97, m - 12, (v if np.isscalar(v) else v[0]) * .85, dict(art='ten')) for a_, d, m, v, op in M if t1 + 2.5 * b < a_ < t1 + 9.5 * b], -4, 3102, ep=ep, expr=X, n=3)
    for j in range(3):
        BRS(o, 'tbn', [(t1 + x * b, d * b * .96, K(v[j]) - 12, .8 if x < 12 else (.55, .2), dict(art='ten')) for x, d, bs, v in HAR], -7, 3103 + j, n=2, ep=ep, expr=X)
    BRS(o, 'tuba', [(t1 + x * b, d * b * .96, K(bs), .9 if x < 12 else (.55, .2)) for x, d, bs, v in HAR], -5, 3106, ep=ep, expr=X)
    sop = [(t1 + x * b, d * b, K(nm), .9 if i < 12 else (.6, .2), dict(vowel='a' if i < 12 else 'a>u')) for i, (x, d, nm) in enumerate(TH8) if x >= 0]
    CH(o, 'S', sop, -1, 3110, n=10, ep=ep, expr=X)
    for p, j, sd in (('A', 2, 3111), ('T', 1, 3112)):
        CH(o, p, [(t1 + x * b, d * b, K(v[j]), .85 if x < 12 else (.55, .2), dict(vowel='a')) for x, d, bs, v in HAR], -2, sd, n=10, ep=ep, expr=X)
    CH(o, 'B', [(t1 + x * b, d * b, K(bs) + 12, .85 if x < 12 else (.55, .2), dict(vowel='a')) for x, d, bs, v in HAR], -2, 3114, n=10, ep=ep, expr=X)
    # the downbeat as the chick clears the rail: everything at once
    for t, m, v in ((t1, 'Eb2', 1.0), (t1 + 3 * b, 'Ab2', .8), (t1 + 6 * b, 'C2', .7), (t1 + 9 * b, 'Ab2', .7), (t1 + 10.5 * b, 'Bb2', .75)):
        hit(o, 'timp', t, timp(K(m), v, 3120 + int(t * 10), 2.4), -7, ep=ep)
    roll(o, 'timp', t1 + 10.5 * b + .1, t1 + 12 * b - .05, lambda v, s: timp(K('Bb1'), v, s, 1.2), .35, .55, -6, seed=3130, ep=ep)
    hit(o, 'timp', t1 + 12 * b, timp(K('Eb2'), .6, 3131, 3.0), -6, ep=ep)
    hit(o, 'bd', t1, bassdrum(1.0, 3132), -8, ep=ep)
    hit(o, 'bd', t1 + 12 * b, bassdrum(.6, 3133), -7, ep=ep)
    crash(o, t1, -10, 3134, ep=ep)
    crash(o, t1 + 12 * b, -12, 3135, ep=ep)
    a = C['S']['s16'][0]
    sw = cymbal_roll(t1 - a - .3, 3136)
    o.put('music', a + .3, sw[:, :ns(t1 - a - .3 + .02)] * fade(ns(t1 - a - .3 + .02), .01, .02), -14, room='stage', wet=-10, ep=ep)
    harp(o, [(t1 + 12 * b + i * .11, K(m), .4 - .015 * i) for i, m in enumerate(['Eb2', 'Bb2', 'Eb3', 'G3', 'Bb3', 'Eb4', 'G4', 'Bb4', 'Eb5', 'G5'])], 1, 3137, ep=ep)
    glock(o, [(t, m + 12, v * .8) for t, d, m, v, op in gull_motif(t1 + 12.5 * b, b / 2, K('Eb5'), .5)], -6, 3138, ep=ep)
    return o.pack()


# ================================================================== s17 following the boat: broad, the horns answer
def m_s17(C):
    o, a, b, E, ep = ctx(C, 's17')
    h1, h2 = sorted(t for k, t in E.items() if k.startswith('s17.horn'))
    # the gull circles the tower: harp and glockenspiel, its motif bright and small
    e8 = .2
    t0 = a + 1.6
    mo = gull_motif(t0, e8, K('Eb6'), .45)
    glock(o, [(t, m, v * .7) for t, d, m, v, op in mo], -10, 3201, ep=ep)
    harp(o, [(t, m - 12, v * .6) for t, d, m, v, op in mo], -6, 3202, ep=ep)
    # the strings hold Eb wide open; they fall away under the boat's horns
    ex = [(a, -6), (a + 1.0, -4), (h1 - 1.0, -12), (h1 - .3, -20), (h2 + 1.5, -18), (h2 + 2.5, -6), (b, -6)]
    for nm, m, g, s_ in (('vn1', 'G5', -6, 3210), ('vn2', 'Bb4', -6, 3211), ('vla', 'Eb4', -6, 3212), ('vc', 'Eb3', -6, 3213), ('cb', 'Eb2', -8, 3214)):
        S(o, nm, [(a + 1.0, b - a, K(m), (.5, .45))], g, s_, ep=ep, expr=ex, tail=.6)
    # after the two blasts, the orchestra's horns answer with the theme's head, as the boat did in the first film
    t1 = h2 + 2.6
    hd = theme_head(t1, .72, 0, .62)
    BRS(o, 'horn', [(t, d * .98, m - 12, v, dict(art='leg')) for t, d, m, v in hd] + [(t1 + 3 * .72, 1.8, K('Bb3'), (.55, .4), dict(art='leg'))], -5, 3220, n=4, ep=ep)
    BRS(o, 'tbn', [(t1, 3 * .72 + 1.8, K('Eb3'), (.4, .3))], -10, 3221, n=2, ep=ep)
    harp(o, [(t1 + i * .09, K(m), .35) for i, m in enumerate(['Eb2', 'Bb2', 'G3', 'Eb4', 'G4', 'Bb4'])], -4, 3222, ep=ep)
    return o.pack()


# ================================================================== s18 the scarf back on: the warm chord again
def m_s18(C):
    o, a, b, E, ep = ctx(C, 's18')
    wv, ti = E['s18.wave'], E['s18.tie']
    ex = [(a - .3, -8), (wv, -6), (ti - .4, -10), (ti - .05, -16)]
    # high strings only before the tie, so nothing low gets there first
    S(o, 'vn1', [(a - .2, ti - a + .2, K('Bb5'), (.2, .3))], -12, 3301, n=8, sord=True, ep=ep, expr=ex, tail=.2)
    S(o, 'vn2', [(a - .2, ti - a + .2, K('Eb5'), (.2, .3))], -12, 3302, n=8, sord=True, ep=ep, expr=ex, tail=.2)
    S(o, 'vla', [(a - .2, ti - a - .2, K('G4'), (.18, .2))], -14, 3303, n=6, sord=True, ep=ep, expr=ex, tail=.05)
    # goodbye: the gull's motif once more, slow and tender, on the clarinet
    # nine eighths that end just before the tie, so the warm chord arrives on a clean breath
    e8 = (ti - .2 - (wv + .4)) / 9
    WD(o, 'cl', gull_motif(wv + .4, e8, K('Eb4'), .4, arts={0: 'ten', 1: 'ten'}), -6, 3304, ep=ep, tail=.15)
    # the scarf goes back on: the chord from the shore, the same voicing
    ex2 = [(ti - .02, 0), (ti + .6, 0), (ti + 2.0, -3), (b + .5, -6)]
    S(o, 'vla', [(ti, b - ti + .4, K('G4'), (.45, .35))], -6, 3310, ep=ep, expr=ex2, tail=.6)
    S(o, 'vc', [(ti, b - ti + .4, K('Eb3'), (.55, .4))], -4, 3311, ep=ep, expr=ex2, tail=.6)
    S(o, 'vc', [(ti, b - ti + .4, K('Bb2'), (.5, .35))], -7, 3312, n=5, ep=ep, expr=ex2, tail=.6)
    S(o, 'cb', [(ti, b - ti + .4, K('Eb2'), (.55, .4))], -7, 3313, ep=ep, expr=ex2, tail=.6)
    piano(o, [(ti, 'Eb2', .32, 3.0), (ti + .004, 'Bb2', .28, 3.0), (ti, 'G3', .26, 3.0), (ti + .003, 'F4', .2, 2.8), (ti + .006, 'Bb4', .2, 2.8)],
          1.0, 3314, peds=((ti - .08, .6),))
    harp(o, [(ti + .015 + i * .06, K(m), .45 - .02 * i) for i, m in enumerate(['Eb2', 'Bb2', 'Eb3', 'G3', 'Bb3', 'F4', 'G4', 'Bb4', 'Eb5'])], -4, 3315, ep=ep)
    # the violins sing the theme's answer at last: F Eb C | Bb
    t1 = ti + 1.0
    S(o, 'vn1', [(t1, .7, K('F5'), .35), (t1 + .7, .7, K('Eb5'), .33), (t1 + 1.4, .7, K('C5'), .3), (t1 + 2.1, b - t1 - 1.8, K('Bb4'), (.32, .2))], -6, 3316, ep=ep, tail=.6)
    return o.pack()


# ================================================================== s19 the piano alone; the last note stays in the air
def m_s19(C):
    o, a, b, E, ep = ctx(C, 's19')
    ca, gl = E['s19.call'], E['s19.glimpse']
    beat = .78
    t1 = a + 1.4
    hd = theme_head(t1, beat, 0, .34)
    notes = [(t, m, v, d + .12) for t, d, m, v in hd[:3]] + [(hd[3][0], hd[3][2], .32, ca - hd[3][0] + .3)]
    notes += [(t1, 'Eb3', .18, 2.4), (t1 + .02, 'Bb3', .15, 2.3), (t1 + 2 * beat, 'Ab2', .17, 2.0), (t1 + 2 * beat + .02, 'C4', .14, 1.9)]
    # after the far cry: the answer, F Eb C
    t2 = ca + .9
    notes += [(t2, 'F5', .30, .8), (t2 + beat, 'Eb5', .28, .8), (t2 + 2 * beat, 'C5', .26, gl - t2 - 2 * beat - .5)]
    notes += [(t2, 'Bb2', .16, 2.0), (t2 + .02, 'F3', .14, 1.9), (t2 + 2 * beat, 'Ab2', .15, 1.6)]
    # the gull in the beam: its motif, high, the leap landing on the moment
    g = gull_motif(gl - .5, .25, K('Eb5'), .3)
    notes += [(t, m, v * (1.2 if k == 2 else .8), d + .1) for k, (t, d, m, v, op) in enumerate(g)]
    # home: Ab, Bb, and the theme's last note, alone
    t3 = gl + 2.6
    notes += [(t3, 'Ab2', .2, 2.0), (t3 + .02, 'Eb3', .16, 1.9), (t3 + .04, 'C4', .15, 1.8),
              (t3 + 1.6, 'Bb1', .18, 2.0), (t3 + 1.62, 'F2', .15, 1.9), (t3 + 1.64, 'D4', .13, 1.8)]
    last = t3 + 3.4
    notes += [(last, 'Bb4', .30, b - last + 1.0), (last + .01, 'Eb3', .12, b - last + 1.0)]
    piano(o, notes, 4.0, 3401, peds=((t1 - beat - .1, .6), (t2 - .1, .5), (gl - .6, .5), (t3 - .1, .5), (last - .1, .7)))
    return o.pack()


PARTS = [m_s1, m_s2, m_s3, m_s4, m_s5, m_s6, m_s7, m_s8, m_s9, m_s10, m_s11, m_s12, m_s13, m_s14, m_s16a, m_s16b, m_s17, m_s18, m_s19]
