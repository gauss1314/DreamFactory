"""The world settings table of The Red Scarf, as code.  Owned by the main lane; every other lane only reads it.

Everything that shows in more than one shot and is not a shared model (otter, lighthouse, island, boat: those live
in verticals/anime/world/) is defined here once: film-time of each shot, the lamp and its lens, snow, wind, sun,
and who holds the red scarf.  CONTRACT.md, section "世界设定表", is the same table in words.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 24

with open(os.path.join(HERE, 'film.json'), encoding='utf8') as _fh:
    _FILM = json.load(_fh)

# ------------------------------------------------------------------ film time
STARTS = {}          # shot id -> film seconds at its first frame
FRAMES = {}          # shot id -> frame count
EVENTS = {}          # shot id -> {name: shot seconds or [shot seconds]}
_t = 0.0
for _sc in _FILM['scenes']:
    STARTS[_sc['id']] = _t
    FRAMES[_sc['id']] = int(round(_sc['duration'] * FPS))
    EVENTS[_sc['id']] = dict(_sc.get('events') or {})
    _t += _sc['duration']
DURATION = _t


def film_t(key, f):
    """film seconds at shot frame f"""
    return STARTS[key] + f / FPS


def ev(key, name, k=0):
    """an event's moment in shot seconds (k-th of a list)"""
    v = EVENTS[key][name]
    return v[k] if isinstance(v, list) else v


def ev_f(key, name, k=0):
    """an event's moment as a shot frame"""
    return int(round(ev(key, name, k) * FPS))


# ------------------------------------------------------------------ the lamp and its lens
# Two bull's-eyes, two beams, one turn every 8 s (lighthouse.BEAM_PERIOD).  The angle runs on this film's clock and is
# continuous over cuts.  The lamp burns from s1's `lampon` to the end of s1 (night falls), in s7, and in s19; in the
# daytime shots the lens is parked at LENS_PARKED and does not turn.
BEAM_PERIOD = 8.0
LENS_ROT0 = 0.35
LENS_PARKED = 1.10


def lamp_on(key, f):
    """0..1: the lamp's light.  s1 comes up over 0.6 s from `lampon`; it stays lit
    the rest of that evening and night (s2-s7) and in the last night (s19)"""
    if key == 's1':
        t = f / FPS - ev('s1', 'lampon')
        return float(min(max(t / 0.6, 0.0), 1.0))
    return 1.0 if key in ('s2', 's3', 's4', 's5', 's6', 's7', 's19') else 0.0


def lens_angle(key, f):
    """lens rotation (radians) at shot frame f; the same clock as lighthouse.beam_az(film_t)"""
    if lamp_on(key, f) <= 0 and key not in ('s1',):
        return LENS_PARKED
    return LENS_ROT0 + 2 * math.pi * film_t(key, f) / BEAM_PERIOD


def beam_az(key, f):
    """azimuth of the first beam outside (the second is opposite): what lighthouse.beam_az gives on this film's clock"""
    return lens_angle(key, f)


# ------------------------------------------------------------------ snow
SNOW_DEPTH = dict(s1=.10, s2=.10, s3=.10, s4=.10, s5=.10, s6=.10, s8=.10, s9=0.0, s10=0.0)   # metres on open ground
SNOWFALL = dict(s1=.6, s2=.8, s3=.7, s4=.8, s5=1.0, s6=.5)                                    # 0..1, flakes in the air


def snow_depth_s8(f):
    """s8: days pass at the window; the snow outside thins from 0.10 m to none"""
    t = f / max(1, FRAMES['s8'] - 1)
    return .10 * (1 - t) ** 1.3


# ------------------------------------------------------------------ wind: screen direction (dx, dy) and strength 0..1
# s1-s5: from screen right to left, the snow leans with it.  s10-s18: the sea wind on the gallery, right to left.
WIND = dict(s1=(-.35, 1.0, .35), s2=(-.45, 1.0, .45), s3=(-.40, 1.0, .40), s4=(-.45, 1.0, .45), s5=(-.55, 1.0, .55),
            s10=(-1.0, 0.0, .45), s11=(-1.0, 0.0, .40), s12=(-1.0, 0.0, .55), s13=(-1.0, 0.0, .75), s14=(-1.0, 0.0, .60),
            s15=(-1.0, 0.0, .55), s16=(-1.0, -.15, .50), s17=(-1.0, 0.0, .35), s18=(-1.0, 0.0, .55))


def gust(key, f):
    """extra wind 0..1: s12's gust from `gust`, rising in 0.25 s and dying over 1.5 s"""
    if key != 's12':
        return 0.0
    t = f / FPS - ev('s12', 'gust')
    if t < 0:
        return 0.0
    return float(min(t / .25, 1.0) * math.exp(-max(t - .25, 0) / 1.5))


# ------------------------------------------------------------------ sun: screen side and height, colour of the key light
SUN = dict(s1=dict(side='left', alt=-.02, col='#e0b0a8'),           # just set: a rose band on the horizon
           s2=dict(side='left', alt=-.05, col='#b08aa8'), s3=dict(side='left', alt=-.05, col='#b08aa8'),
           s4=dict(side='left', alt=-.06, col='#9a80a8'), s5=dict(side='left', alt=-.08, col='#8a78a8'),
           s8=dict(side='left', alt=.25, col='#c8d2e6'), s9=dict(side='left', alt=.20, col='#ffe2b0'),
           s10=dict(side='left', alt=.45, col='#fff4e0'), s11=dict(side='left', alt=.45, col='#fff4e0'),
           s12=dict(side='left', alt=.42, col='#fff2dc'), s13=dict(side='left', alt=.42, col='#fff2dc'),
           s14=dict(side='left', alt=.40, col='#fff0d8'), s15=dict(side='left', alt=.38, col='#ffeed4'),
           s16=dict(side='left', alt=.15, col='#f2c890'), s17=dict(side='left', alt=.02, col='#fff0c0'),
           s18=dict(side='left', alt=.01, col='#ffd8a0'))


# ------------------------------------------------------------------ the red scarf: who holds it, and who draws it
# 'otter_neck' | 'otter_paw' | 'otter_eyes' | 'gull' | 'gull_loose'.  Whoever holds it draws it (otter lane for otter_*,
# gull lane for gull*).  At a hand-over both report the scarf's ends as points 围巾.a / 围巾.b.
def scarf_holder(key, f):
    t = f / FPS
    if key in ('s2', 's3'):
        return 'otter_neck'
    if key == 's4':
        if t < 4.2:
            return 'otter_neck'            # untied between 4.2 s and the wrap
        if t < ev('s4', 'wrap'):
            return 'otter_paw'
        return 'gull'
    if key in ('s5', 's6', 's7'):
        return 'gull'
    if key == 's9':
        land = ev('s9', 'land')
        if land + .25 <= t < land + 2.2:
            return 'otter_eyes'            # slid off the gull over the otter's eyes; it pushes it back after 2 s
        return 'gull_loose'
    if key in ('s10', 's12'):
        return 'gull_loose'
    if key == 's13':
        return 'gull_loose' if t < ev('s13', 'grab') else 'otter_paw'
    if key in ('s15', 's16'):
        return 'otter_paw'
    if key == 's18':
        return 'otter_paw' if t < ev('s18', 'tie') + 1.2 else 'otter_neck'
    if key == 's19':
        return 'otter_neck'
    return None


# ------------------------------------------------------------------ the gull's wing
def left_wing_hurt(key):
    """the injured left wing droops in s3-s7; from s9 it opens"""
    return key in ('s3', 's4', 's5', 's6', 's7')


SNOW_ON_OTTER = ('s2', 's3', 's4', 's5')       # flakes caught on its back and head


# ------------------------------------------------------------------ characters' exposure (round 3)
# In the night shots the cels came out 20-28 % brighter than the painted set around them (measured: mean luminance of
# the characters' pixels against a ring of set around them), so they read as pasted on.  Both character lanes take
# their colours through env.colors(); scaling them here puts the otter and the gull in the same light as the set.
EXPO = dict(s3=.82, s4=.80, s6=.90, s19=.84)


def expose(env, key):
    """scale every colour env.colors() returns by EXPO[key] (the env is returned, changed in place)"""
    x = EXPO.get(key)
    if not x:
        return env
    import numpy as np
    c0 = env.colors
    env.colors = lambda name, c0=c0, x=x: tuple((np.asarray(v) * x).astype(np.float32) for v in c0(name))
    return env
