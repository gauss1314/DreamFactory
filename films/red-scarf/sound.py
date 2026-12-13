"""The Red Scarf: score and effects.  Owned by the sound lane.

build(ctx) -> dict(music=(2, N) float array at 48 kHz, sfx=(2, N), cues=[{name, t, stem, band}])
ctx: film, duration, shots [{id, start, end, scene}], events {'s4.wrap': 30.5, 's7.duck.1': ...}, eventList.

Music is in sound_music.py (woodwinds and pizzicato in sound_winds.py), effects in sound_effects.py (new generators in
sound_gen.py; the sea, horn, clockwork, wick and adult gulls from the shared sound_fx). The lamp's theme is the shared
sound_theme; the orchestra, the accumulator and the mix bus are the shared sound_orch and sound_bus (The Lighthouse Keeper
uses the same three). The parts run in worker processes (at most two); sound_bus sums them per (stem, epoch, room), puts
them through their rooms and mixes.
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import core  # noqa: E402
from core import *  # noqa: E402,F401
import sound_bus  # noqa: E402
from sound_orch import Epochs  # noqa: E402

SR = 48000

# every declared event: which stem carries its onset, and the band where that onset is plainest
CUES = {
    's1.lampon': ('music', [250, 700]),       # one felt piano note, Bb4, as the lamp lights
    's2.cry': ('sfx', [2500, 6000]),          # the chick's faint peep among the rocks
    's3.hiss': ('sfx', [2000, 7000]),         # open-beak hiss
    's4.setdown': ('sfx', [300, 1500]),       # the lantern's tin base on the rock
    's4.peck': ('sfx', [2500, 8000]),         # beak on paw: a hard tick
    's4.wrap': ('music', [60, 200]),         # the first warm chord: piano, harp and low strings arrive together
    's5.door': ('sfx', [2000, 7000]),         # the latch lifting
    's6.turn': ('music', [1500, 4500]),       # glockenspiel: eyes back on the fish
    's6.gulp': ('sfx', [250, 800]),           # the wet glunk
    's7.duck.1': ('music', [1500, 4500]),     # a glint in the glockenspiel each time the beam comes round
    's7.duck.2': ('music', [1500, 4500]),
    's8.drip.1': ('sfx', [1500, 6000]),       # a drop lands: tick and rising bubble
    's8.drip.2': ('sfx', [1500, 6000]),
    's8.drip.3': ('sfx', [1500, 6000]),
    's9.flap': ('sfx', [400, 3000]),          # the first wingbeat
    's9.jump': ('sfx', [100, 600]),           # the crate knocks as it pushes off
    's9.land': ('music', [60, 300]),          # the plucked thump at the bottom of the orchestra
    's10.flock': ('sfx', [1000, 4000]),       # the first adult gull's call
    's10.call': ('sfx', [2000, 6000]),        # the chick answers
    's11.horn': ('sfx', [200, 1000]),         # far horn
    's12.gust': ('sfx', [1500, 6000]),        # the scarf cracks taut in the gust
    's13.lunge': ('music', [50, 250]),        # timpani, bass drum and basses
    's13.grab': ('sfx', [1500, 6000]),        # the scarf snaps in the paw
    's14.fall': ('music', [400, 1500]),       # trumpets and horns stab a cluster
    's15.shadow': ('sfx', [400, 3000]),       # one wingbeat going past
    's16.rise': ('music', [50, 250]),         # the downbeat: timpani, bass drum, basses, tuba
    's16.cry': ('sfx', [1500, 5000]),         # its first real call
    's17.horn.1': ('sfx', [450, 1400]),       # the boat's two blasts
    's17.horn.2': ('sfx', [450, 1400]),
    's18.wave': ('sfx', [1500, 6000]),        # the scarf thrown up into the wind
    's18.tie': ('music', [150, 600]),         # the warm chord again
    's19.call': ('sfx', [1500, 5000]),        # a far gull
    's19.glimpse': ('music', [900, 2500]),    # the piano's high Eb, the gull's leap
}

# per-shot faders (dB); music ramps across a cut over RAMP seconds, effects step with the cut
SHOT_M = dict(s1=0, s2=0, s3=0, s4=0, s5=0, s6=0, s7=0, s8=0, s9=0, s10=0, s11=0, s12=0, s13=0, s14=0, s15=0, s16=0, s17=0, s18=0, s19=0)
SHOT_S = dict(s1=11, s2=7.5, s3=7.5, s4=7, s5=6.5, s6=6.5, s7=9, s8=6.5, s9=8.5, s10=4.5, s11=-1, s12=7, s13=3, s14=3, s15=6, s16=-1.5, s17=4.5, s18=7, s19=8.5)
RAMP = .4
# per-part gain (dB) for the music, applied to the whole part so a tail that rings over a cut keeps its level
PART_DB = dict(m_s1=9.5, m_s2=7, m_s3=2.5, m_s4=0, m_s5=5, m_s6=-1.5, m_s7=5, m_s8=5, m_s9=0, m_s10=-1.5, m_s11=3, m_s12=0,
               m_s13=-6, m_s14=-4.5, m_s16a=-15, m_s16b=-15, m_s17=-3.5, m_s18=1.5, m_s19=8.5)
MUSIC_DB = 0.0
SFX_DB = 0.0


def epochs(shots, dur):
    """Music: everything up to the empty shot (cut off with it), nothing in s15, then the rise to the end.
    Effects cut with the picture, one epoch per shot."""
    st = {s['id']: (s['start'], s['end']) for s in shots}
    q0, q1 = st['s15']
    music = [(0.0, q0), (q0, q1), (q1, dur)]
    music_fade = [(0, .08), (.01, .01), (.01, .05)]
    sfx = [(s['start'], s['end']) for s in shots]
    return Epochs(music, music_fade, sfx, .012)


def parts_list():
    import sound_music
    import sound_effects
    jobs = ['music.' + f.__name__ for f in sound_music.PARTS] + ['effects.' + f.__name__ for f in sound_effects.PARTS]
    heavy = ['music.m_s16b', 'music.m_s16a', 'music.m_s13', 'music.m_s12', 'music.m_s14', 'music.m_s4']
    return [j for j in heavy if j in jobs] + [j for j in jobs if j not in heavy]


def _job(name, C):
    import sound_music
    import sound_effects
    mod, fn = name.split('.')
    m = {'music': sound_music, 'effects': sound_effects}[mod]
    d, t = sound_bus.timed(getattr(m, fn), C)
    g = float(db(PART_DB.get(fn, 0.0)))
    return name, {k: (a, x * g) for k, (a, x) in d.items()}, t


def build(ctx):
    T0 = time.time()
    log = lambda s: print('[sound] ' + s, file=sys.stderr)
    import world
    E = dict(ctx['events'])
    N = int(round(ctx['duration'] * SR))
    shots = ctx['shots']
    C = dict(E=E, S={s['id']: (s['start'], s['end']) for s in shots}, ep=epochs(shots, ctx['duration']), wind=dict(world.WIND))
    acc = sound_bus.render(parts_list(), _job, C, min(2, int(os.environ.get('RS_SOUND_JOBS', 2))), log)
    # the film fades in and out with the picture (film.json's fadeIn on the first shot, fadeOut on the last)
    fi = shots[0]['scene'].get('fadeIn', 0) or .05
    fo = shots[-1]['scene'].get('fadeOut', 0) or .05
    bus = sound_bus.mixdown(acc, N, shots, C['ep'], SHOT_M, SHOT_S, RAMP, MUSIC_DB, SFX_DB, (0.0, fi), (ctx['duration'] - fo, ctx['duration']))
    out = sound_bus.finish(bus, log)
    cues = sound_bus.cue_list(E, CUES, log)
    log(f'build {time.time() - T0:.1f}s')
    return dict(music=out['music'].astype(np.float32), sfx=out['sfx'].astype(np.float32), cues=cues)
