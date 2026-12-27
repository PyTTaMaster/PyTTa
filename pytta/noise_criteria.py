# -*- coding: utf-8 -*-
"""
Rating of the background noise of rooms with NC, NR and RC curves.

A spectrum in octave bands is compared with a family of curves, and the
room gets the number of the curve that it reaches:

    * NC, the noise criteria curves, by the tangency method: the lowest
      curve that no band exceeds;
    * NR, the noise rating curves of ISO/R 1996:1971, by the same method;
    * RC, the room criteria curves of ANSI S12.2, where the number is the
      mean level of the 500 Hz, 1 kHz and 2 kHz bands and a letter tells
      whether the spectrum is neutral, rumbly or hissy.

Sources and their limits:

    * the NC table is Table 2 of ABNT NBR 10152:1987, which takes it from
      the ASHRAE handbook of 1980. Other editions of the NC curves differ
      from it by 1 dB in a few bands. The standard accepts 1 dB of
      tolerance on the curves (Annex, A-1.3);
    * the NR curves are L = a + b NR with the constants of each octave
      band. The constants were written from memory of the usual table and
      could not be checked against the text of ISO/R 1996, which was not
      at hand. They do give the known values of the NR 40 curve: 83, 67
      and 33 dB at 31.5 Hz, 63 Hz and 8 kHz;
    * the RC procedure follows the description of ANSI S12.2 in Tocci
      (2000): curves with -5 dB per octave, rumble when a band up to
      500 Hz is more than 5 dB above the curve, and hiss when a band from
      1 kHz to 4 kHz is more than 3 dB above it. The criteria for
      vibration caused by low-frequency sound (RV) are not included.

References:

    * ABNT NBR 10152:1987, "Niveis de ruido para conforto acustico".
    * G. C. Tocci, "Room noise criteria: the state of the art in the year
      2000", Noise/News International 8 (3), 106-119, 2000.

Available functions:

    >>> pytta.noise_criteria.nc_curve(number)
    >>> pytta.noise_criteria.nc_rating(levels)
    >>> pytta.noise_criteria.nr_curve(number)
    >>> pytta.noise_criteria.nr_rating(levels, bands)
    >>> pytta.noise_criteria.rc_curve(number)
    >>> pytta.noise_criteria.rc_rating(levels, bands)
"""

import numpy as np


__all__ = ['NC_BANDS', 'NR_BANDS', 'RC_BANDS', 'nc_curve', 'nc_rating',
           'nr_curve', 'nr_rating', 'rc_curve', 'rc_rating']

#: Octave bands of the NC curves, in Hz.
NC_BANDS = np.array([63., 125., 250., 500., 1000., 2000., 4000., 8000.])

_NC_NUMBERS = np.arange(15, 75, 5)
_NC = np.array([[47, 36, 29, 22, 17, 14, 12, 11],
                [50, 41, 33, 26, 22, 19, 17, 16],
                [54, 44, 37, 31, 27, 24, 22, 21],
                [57, 48, 41, 36, 31, 29, 28, 27],
                [60, 52, 45, 40, 36, 34, 33, 32],
                [64, 57, 50, 45, 41, 39, 38, 37],
                [67, 60, 54, 49, 46, 44, 43, 42],
                [71, 64, 58, 54, 51, 49, 48, 47],
                [74, 67, 62, 58, 56, 54, 53, 52],
                [77, 71, 67, 63, 61, 59, 58, 57],
                [80, 75, 71, 68, 66, 64, 63, 62],
                [83, 79, 75, 72, 71, 70, 69, 68]], dtype=float)

#: Octave bands of the NR curves, in Hz.
NR_BANDS = np.array([31.5, 63., 125., 250., 500., 1000., 2000., 4000.,
                     8000.])

_NR_A = np.array([55.4, 35.5, 22.0, 12.0, 4.8, 0.0, -3.5, -6.1, -8.0])
_NR_B = np.array([0.681, 0.790, 0.870, 0.930, 0.974, 1.000, 1.015, 1.025,
                  1.030])

#: Octave bands of the RC curves, in Hz.
RC_BANDS = np.array([16., 31.5, 63., 125., 250., 500., 1000., 2000.,
                     4000.])


def _match(bands, reference, name):
    # Index in `reference` of each band given, by nominal frequency.
    bands = np.atleast_1d(np.asarray(bands, dtype=float))
    index = np.array([np.argmin(np.abs(np.log(reference / f)))
                      for f in bands])
    if np.any(np.abs(np.log(reference[index] / bands)) > 0.1):
        raise ValueError("The %s curves have the octave bands %s Hz."
                         % (name, reference.tolist()))
    return index


def nc_curve(number):
    """
    Levels of an NC curve in the eight octave bands of `NC_BANDS`, in dB.

    The curves are tabulated from NC 15 to NC 70 in steps of 5. A number
    in between is interpolated linearly, band by band, between the two
    curves next to it.
    """
    if not 15 <= number <= 70:
        raise ValueError("The NC curves go from 15 to 70.")
    return np.array([np.interp(number, _NC_NUMBERS, _NC[:, band])
                     for band in range(8)])


def nc_rating(levels, bands=None, tolerance=0.):
    """
    NC rating of a spectrum by the tangency method.

    In each band the level is placed between the two tabulated curves
    next to it, which gives an NC value for the band. The rating is the
    highest of them, rounded up to a whole number.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            sound pressure levels of the octave bands, in dB;

        * bands (None), (array-like):
            centre frequencies of `levels`, in Hz. None means the eight
            bands of `NC_BANDS`, from 63 Hz to 8 kHz;

        * tolerance (0.), (float):
            excess over a curve that is accepted, in dB. ABNT NBR
            10152:1987 admits 1 dB;

    Return (type):
    --------------

        * rating (float):
            the NC number. 15 means NC 15 or lower, and np.inf means
            above NC 70, where the curves end;

        * band (float):
            centre frequency of the band that sets the rating, in Hz.
    """
    levels = np.asarray(levels, dtype=float) - tolerance
    index = np.arange(8) if bands is None else _match(bands, NC_BANDS, 'NC')
    if levels.shape != index.shape:
        raise ValueError("One level is needed for each band.")
    values = np.empty(levels.size)
    for k, (level, band) in enumerate(zip(levels, index)):
        column = _NC[:, band]
        if level > column[-1]:
            values[k] = np.inf
        else:
            values[k] = np.interp(level, column, _NC_NUMBERS)
    worst = int(np.argmax(values))
    rating = values[worst]
    if np.isfinite(rating):
        rating = float(np.ceil(np.round(rating, 6)))
    return rating, float(NC_BANDS[index[worst]])


def nr_curve(number):
    """
    Levels of an NR curve in the nine octave bands of `NR_BANDS`, in dB:
    L = a + b NR, which at 1 kHz is the NR number itself.
    """
    return _NR_A + _NR_B * number


def nr_rating(levels, bands=None):
    """
    NR rating of a spectrum by the tangency method: the highest value of
    (L - a) / b among the bands, rounded up to a whole number.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            sound pressure levels of the octave bands, in dB;

        * bands (None), (array-like):
            centre frequencies of `levels`, in Hz. None means the nine
            bands of `NR_BANDS`, from 31.5 Hz to 8 kHz;

    Return (type):
    --------------

        * rating (float):
            the NR number;

        * band (float):
            centre frequency of the band that sets the rating, in Hz.
    """
    levels = np.asarray(levels, dtype=float)
    index = np.arange(9) if bands is None else _match(bands, NR_BANDS, 'NR')
    if levels.shape != index.shape:
        raise ValueError("One level is needed for each band.")
    values = (levels - _NR_A[index]) / _NR_B[index]
    worst = int(np.argmax(values))
    return (float(np.ceil(np.round(values[worst], 6))),
            float(NR_BANDS[index[worst]]))


def rc_curve(number):
    """
    Levels of an RC curve in the nine octave bands of `RC_BANDS`, in dB:
    the RC number at 1 kHz and -5 dB per octave, from 16 Hz to 4 kHz.
    """
    return number - 5 * np.round(np.log2(RC_BANDS / 1000.))


def rc_rating(levels, bands=None):
    """
    RC rating of a spectrum, as RC XX(YY).

    XX is the mean of the levels of the 500 Hz, 1 kHz and 2 kHz bands,
    rounded to a whole number. YY tells the balance of the spectrum
    against the RC curve of that number: 'R' (rumbly) when a band up to
    500 Hz is more than 5 dB above it, 'H' (hissy) when a band from 1 kHz
    to 4 kHz is more than 3 dB above it, 'RH' for both, and 'N' (neutral)
    otherwise.

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            sound pressure levels of the octave bands, in dB;

        * bands (None), (array-like):
            centre frequencies of `levels`, in Hz. None means the nine
            bands of `RC_BANDS`, from 16 Hz to 4 kHz. The bands of
            500 Hz, 1 kHz and 2 kHz are required;

    Return (type):
    --------------

        * number (int):
            the RC number;

        * balance (str):
            'N', 'R', 'H' or 'RH'.
    """
    levels = np.asarray(levels, dtype=float)
    index = np.arange(9) if bands is None else _match(bands, RC_BANDS, 'RC')
    if levels.shape != index.shape:
        raise ValueError("One level is needed for each band.")
    middle = [np.flatnonzero(index == k) for k in (5, 6, 7)]
    if any(m.size == 0 for m in middle):
        raise ValueError("The RC rating needs the 500 Hz, 1 kHz and 2 kHz "
                         "bands.")
    mean = np.mean([levels[m[0]] for m in middle])
    excess = levels - rc_curve(mean)[index]
    rumble = np.any(excess[index <= 5] > 5)
    hiss = np.any(excess[index >= 6] > 3)
    balance = ('R' if rumble else '') + ('H' if hiss else '')
    return int(np.floor(mean + 0.5)), balance or 'N'
