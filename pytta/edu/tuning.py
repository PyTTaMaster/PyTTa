# -*- coding: utf-8 -*-
"""
Tuning and temperaments: why twelve notes cannot all be in tune.

Intervals that sound smooth have frequencies in ratios of small whole
numbers, 3:2 for the fifth and 5:4 for the major third, because their
harmonics then coincide. Twelve pure fifths overshoot seven octaves by the
Pythagorean comma, and four pure fifths overshoot a pure major third (two
octaves up) by the syntonic comma, so a keyboard has to give something up.
Each temperament is a choice of where:

    * Pythagorean: pure fifths, and major thirds a syntonic comma wide;
    * just intonation: pure fifths and thirds in one key, and intervals
      that are badly off in others;
    * quarter-comma meantone: pure major thirds, and fifths a quarter of
      a syntonic comma narrow;
    * equal temperament: twelve equal semitones, with fifths 2 cents
      narrow and major thirds 14 cents wide, the same in every key.

An interval that is not pure beats: the harmonics that should coincide
are a few hertz apart. The beat rate is what a tuner counts.

Real strings add another departure: their stiffness raises the partials
above the harmonics, f_n = n f0 (1 + B n^2)^(1/2), which is why pianos are
tuned with stretched octaves.

Available functions and windows:

    >>> pytta.edu.tuning.NOTES, pytta.edu.tuning.TEMPERAMENTS
    >>> pytta.edu.tuning.cents(ratio)
    >>> pytta.edu.tuning.scale(temperament, tonic)
    >>> pytta.edu.tuning.beat_rate(lower, upper, ratio)
    >>> pytta.edu.tuning.stiff_string_partials(fundamental, B, numPartials)
    >>> pytta.edu.tuning.TemperamentDemo()
"""

from fractions import Fraction

import numpy as np

from ._demo import Demo


__all__ = ['NOTES', 'TEMPERAMENTS', 'PYTHAGOREAN_COMMA', 'SYNTONIC_COMMA',
           'cents', 'scale', 'beat_rate', 'stiff_string_partials',
           'TemperamentDemo']

#: Names of the twelve notes from the tonic, for a tonic of C.
NOTES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'G#', 'A', 'Bb', 'B')

#: 3^12 / 2^19, the excess of twelve pure fifths over seven octaves.
PYTHAGOREAN_COMMA = 3.**12 / 2.**19

#: 81 / 80, the excess of four pure fifths over a pure major third and
#: two octaves.
SYNTONIC_COMMA = 81. / 80.


def _from_fifths(fifth):
    # Twelve notes from a chain of fifths, from Eb, three fifths below
    # the tonic, to G#, eight above it, each brought into one octave.
    steps = {3: -3, 10: -2, 5: -1, 0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5,
             6: 6, 1: 7, 8: 8}
    ratios = np.empty(12)
    for note, count in steps.items():
        ratio = fifth**count
        ratios[note] = ratio / 2.**np.floor(np.log2(ratio))
    return ratios


#: Frequency ratio of each of the twelve notes to the tonic.
TEMPERAMENTS = {
    'equal': 2.**(np.arange(12) / 12),
    'Pythagorean': _from_fifths(1.5),
    'just': np.array([float(Fraction(r)) for r in (
        '1', '16/15', '9/8', '6/5', '5/4', '4/3', '45/32', '3/2', '8/5',
        '5/3', '9/5', '15/8')]),
    'meantone': _from_fifths(5.**0.25),
}

# Pure ratio and semitones of the intervals of the window.
_INTERVALS = {'fifth': (1.5, 7), 'major third': (1.25, 4),
              'minor third': (1.2, 3), 'fourth': (4 / 3, 5)}


def cents(ratio):
    """
    Size of an interval in cents, 1200 log2(ratio). An octave has 1200,
    an equal-tempered semitone 100.
    """
    return 1200 * np.log2(np.asarray(ratio, dtype=float))


def scale(temperament='equal', tonic=261.63):
    """
    Frequencies of the twelve notes of a temperament, in Hz.

    Parameters (default), (type):
    ------------------------------

        * temperament ('equal'), (str):
            'equal', 'Pythagorean', 'just' (five-limit, in the key of
            the tonic) or 'meantone' (quarter-comma, with the chain of
            fifths from the minor third to the augmented fifth of the
            tonic);

        * tonic (261.63), (float):
            frequency of the tonic, in Hz;

    Return (type):
    --------------

        * frequencies (ndarray):
            the twelve notes, from the tonic upwards.
    """
    if temperament not in TEMPERAMENTS:
        raise ValueError("The temperaments are %s." % sorted(TEMPERAMENTS))
    return tonic * TEMPERAMENTS[temperament]


def beat_rate(lower, upper, ratio=1.5):
    """
    Beats per second of an interval that should have the pure `ratio`.

    For a ratio p / q in lowest terms, the harmonic p of the lower note
    and the harmonic q of the upper one should coincide, and they beat
    at |p lower - q upper| Hz.

    Parameters (default), (type):
    ------------------------------

        * lower, upper (), (float):
            frequencies of the two notes, in Hz;

        * ratio (1.5), (float):
            pure ratio of the interval: 1.5 for a fifth, 1.25 for a
            major third, 1.2 for a minor third, 4/3 for a fourth;

    Return (type):
    --------------

        * beats (float):
            beat rate, in Hz. Zero for a pure interval.
    """
    fraction = Fraction(ratio).limit_denominator(16)
    return abs(fraction.numerator * lower - fraction.denominator * upper)


def stiff_string_partials(fundamental, B, numPartials=8):
    """
    Partials of a stiff string, in Hz: n f0 (1 + B n^2)^(1/2), with the
    inharmonicity coefficient B, which is about 0.0004 in the middle of
    a piano and larger towards its ends.
    """
    n = np.arange(1, int(numPartials) + 1)
    return n * fundamental * np.sqrt(1 + B * n**2)


class TemperamentDemo(Demo):
    """
    Each temperament against equal temperament, note by note, and the
    beats of an interval built on the tonic, to hear.
    """

    title = 'Tuning and temperaments'
    sliders = (('tonic', 'Tonic [Hz]', 110., 440., 220., 1.),)
    choices = (('temperament', 'Temperament', ('equal', 'Pythagorean',
                                               'just', 'meantone')),
               ('interval', 'Interval', ('fifth', 'major third',
                                         'minor third', 'fourth')))

    def build(self, area):
        self.axes = self.figure.add_subplot(area)
        self.axes.set_ylabel('Cents from equal temperament')
        self._bars = self.axes.bar(np.arange(12), np.zeros(12),
                                   color='tab:blue')
        self.axes.set_xticks(np.arange(12))
        self.axes.set_xticklabels(NOTES)
        self.axes.axhline(0, color='0.5', linewidth=0.6)
        self.axes.set_ylim(-30, 30)

    def deviation(self):
        """Cents of each note above its equal-tempered value."""
        return cents(TEMPERAMENTS[self.values['temperament']]
                     / TEMPERAMENTS['equal'])

    def notes(self):
        """Frequencies of the two notes of the interval, in Hz."""
        ratio, semitones = _INTERVALS[self.values['interval']]
        frequencies = scale(self.values['temperament'],
                            self.values['tonic'])
        return frequencies[0], frequencies[semitones]

    @property
    def beats(self):
        """Beat rate of the interval on the tonic, in Hz."""
        lower, upper = self.notes()
        return beat_rate(lower, upper, _INTERVALS[self.values['interval']][0])

    def draw(self):
        for bar, value in zip(self._bars, self.deviation()):
            bar.set_height(value)
        lower, upper = self.notes()
        self.axes.set_title(
            '%s on the tonic: %.1f cents, %.2f beats per second'
            % (self.values['interval'], cents(upper / lower), self.beats),
            fontsize=9)

    def sound(self):
        time = np.arange(4 * 44100) / 44100
        lower, upper = self.notes()
        # Harmonic tones, so that the harmonics that should meet beat.
        tone = sum(np.sin(2 * np.pi * n * f * time) / n
                   for f in (lower, upper) for n in range(1, 7))
        return 0.3 * tone / np.max(np.abs(tone)), 44100
