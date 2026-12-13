"""The lamp's theme (The Lighthouse Keeper), shared by every film set on the island.

Eb major, 3/4. A question that climbs like a lit wick and settles on the fifth:

    Bb | Eb . F G | F Eb C | Bb - -        (5 | 1 . 2 3 | 2 1 6 | 5)

and its full statement, which climbs to the peak (Bb5) and comes home to Eb:

    Bb | Eb . F G | Bb5 - Ab | G F Eb | C . Bb D | Eb

Items are (beat, beats, note name) relative to bar 1's downbeat; transpose() moves a line by semitones.
"""
from core import nt

# the plain statement on a lonely felt piano: (beat, beats, name, velocity)
STATEMENT = [(-1, 1, 'Bb4', .40), (0, 1.5, 'Eb5', .46), (1.5, .5, 'F5', .38), (2, 1, 'G5', .44),
             (3, 1, 'F5', .40), (4, 1, 'Eb5', .38), (5, 1, 'C5', .36), (6, 3.2, 'Bb4', .40)]
# its left hand: (beat, name, velocity, held beats)
STATEMENT_LH = [(0, 'Eb2', .26, 2.9), (0.02, 'Bb2', .22, 2.8), (1, 'G3', .20, 1.9), (2, 'Bb3', .19, .95),
                (3, 'Ab2', .25, 2.9), (4, 'Eb3', .20, 1.9), (5, 'C4', .18, .95),
                (6, 'Bb2', .24, 4.0), (6.5, 'F3', .19, 3.4), (7, 'Eb4', .18, .95), (8, 'D4', .20, 3.0)]

# the full statement: Bb | Eb . F G | Bb5 - Ab | G F Eb | C . Bb D | Eb
TH8 = [(-1, 1, 'Bb4'), (0, 1.5, 'Eb5'), (1.5, .5, 'F5'), (2, 1, 'G5'), (3, 2, 'Bb5'), (5, 1, 'Ab5'),
       (6, 1, 'G5'), (7, 1, 'F5'), (8, 1, 'Eb5'), (9, 1.5, 'C5'), (10.5, .5, 'Bb4'), (11, 1, 'D5'), (12, 3.5, 'Eb5')]
# harmony per segment: (beat, beats, bass, [tenor, alto, soprano-ish inner])
HAR = [(0, 3, 'Eb2', ['Bb3', 'Eb4', 'G4']), (3, 2, 'Ab1', ['Ab3', 'C4', 'Eb4']), (5, 1, 'F1', ['Ab3', 'C4', 'F4']),
       (6, 1, 'C2', ['G3', 'C4', 'Eb4']), (7, 1, 'Ab1', ['Ab3', 'C4', 'F4']), (8, 1, 'Bb1', ['G3', 'Bb3', 'Eb4']),
       (9, 1.5, 'Ab1', ['Ab3', 'C4', 'Eb4']), (10.5, 1.5, 'Bb1', ['Ab3', 'D4', 'F4']), (12, 3.5, 'Eb2', ['Bb3', 'Eb4', 'G4'])]
# the dynamics of the full statement, one per melody note
VV8 = [.78, .86, .84, (.88, .92), (.95, 1.05), .95, 1.0, .94, .9, .84, .78, .74, (.6, .25)]
# the cellos' tenor counter-line under the full statement
COUNTER = [(0, 1, 'G3'), (1, 1, 'Ab3'), (2, 1, 'Bb3'), (3, 1.5, 'C4'), (4.5, .5, 'Bb3'), (5, 1, 'Ab3'), (6, 1, 'G3'), (7, 1, 'Ab3'),
           (8, 1, 'Bb3'), (9, 1.5, 'Eb4'), (10.5, 1.5, 'D4'), (12, 3.5, 'Eb3')]


def midi(items, semis=0):
    """[(beat, beats, name, ...)] -> same items with the name as a MIDI number, moved by semis."""
    return [(it[0], it[1], nt(it[2]) + semis) + tuple(it[3:]) for it in items]
