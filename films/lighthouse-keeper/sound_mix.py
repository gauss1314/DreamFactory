"""Shared plumbing for the Lighthouse Keeper soundtrack: epochs, the per-part accumulator, orchestral seating.

The accumulator, the orchestra, the piano and the percussion helpers live in the shared sound_orch (world/); this file says
how this film's soundtrack is cut into epochs. Every part is a function E -> Out.pack(), where E maps event names to film
seconds. Parts run in worker processes; sound.py sums them, puts every (stem, epoch, room) bus through its room and mixes.
"""
import sound_orch
from sound_orch import *

# ------------------------------------------------------------------ epochs
# Music lives in three worlds: everything up to the flame going out (a hard cut, reverb and all), the dark and the lost
# boat, and the relit lamp to the end. Effects cut with the picture: one epoch per shot (s2 and s3 share the lamp room).
MUSIC_EP = [(0.0, 30.5), (30.5, 40.0), (40.0, 70.0)]
MUSIC_FADE = [(.0, .012), (.004, .20), (.01, .05)]          # fade in / out lengths at each window's edges
SFX_EP = [(0.0, 7.0), (7.0, 19.0), (19.0, 27.0), (27.0, 34.0), (34.0, 40.0), (40.0, 49.0), (49.0, 57.0), (57.0, 70.0)]
SFX_FADE = .012


EPOCHS = Epochs(MUSIC_EP, MUSIC_FADE, SFX_EP, SFX_FADE)


def ep_of(stem, t):
    return EPOCHS.of(stem, t)


def ep_window(stem, e, n_total):
    """(start sample, end sample, gain window) for epoch e of a stem; the window covers [start, end)."""
    return EPOCHS.window(stem, e, n_total)


class Out(sound_orch.Out):
    """Collects (stem, epoch, room) contributions as positioned segments, in this film's epochs."""

    def __init__(self):
        super().__init__(EPOCHS)
