# -*- coding: utf-8 -*-
"""
Thresholds of hearing and equal-loudness contours.

    * `threshold`: the reference threshold of hearing of otologically
      normal persons from 18 to 25 years, listening with both ears to
      pure tones in a free field from the front, or to one-third-octave
      bands of noise in a diffuse field (ISO 389-7:2005, Table 1);
    * `equal_loudness_contour`: the sound pressure level of a pure tone
      that is as loud as a 1 kHz tone of a given level, the loudness
      level in phon (ISO 226:2003);
    * `loudness_level`: the other way, the loudness level of a pure
      tone;
    * `phon_to_sone` and `sone_to_phon`: the loudness scale on which
      twice the number is twice as loud, with 1 sone at 40 phon.

Sources and what could be checked. The thresholds were read in
ISO 389-7:2005, Table 1. For the contours I did not have ISO 226: the
formula and the parameters alpha_f and L_U of its Table 1 were written
from the form in which they are widely reproduced, and only the third
parameter, the threshold T_f, could be checked, against ISO 389-7, which
states that it shares those values with ISO 226. ISO 226 was revised in
2023, with contours that differ a little from those of 2003 given here.
The contours should be checked against the standard before they support
a result.

Available functions:

    >>> pytta.hearing.threshold(frequency, field='free')
    >>> pytta.hearing.equal_loudness_contour(phon)
    >>> pytta.hearing.loudness_level(level, frequency)
    >>> pytta.hearing.phon_to_sone(phon)
    >>> pytta.hearing.sone_to_phon(sone)
"""

import numpy as np


__all__ = ['threshold', 'equal_loudness_contour', 'loudness_level',
           'phon_to_sone', 'sone_to_phon', 'FREQUENCIES']

# ISO 389-7:2005, Table 1: frequency in Hz, free-field threshold T_f and
# diffuse-field threshold T'_f, in dB re 20 uPa.
_ISO389 = np.array([
    [20., 78.5, 78.5], [25., 68.7, 68.7], [31.5, 59.5, 59.5],
    [40., 51.1, 51.1], [50., 44.0, 44.0], [63., 37.5, 37.5],
    [80., 31.5, 31.5], [100., 26.5, 26.5], [125., 22.1, 22.1],
    [160., 17.9, 17.9], [200., 14.4, 14.4], [250., 11.4, 11.4],
    [315., 8.6, 8.4], [400., 6.2, 5.8], [500., 4.4, 3.8],
    [630., 3.0, 2.1], [750., 2.4, 1.2], [800., 2.2, 1.0],
    [1000., 2.4, 0.8], [1250., 3.5, 1.9], [1500., 2.4, 1.0],
    [1600., 1.7, 0.5], [2000., -1.3, -1.5], [2500., -4.2, -3.1],
    [3000., -5.8, -4.0], [3150., -6.0, -4.0], [4000., -5.4, -3.8],
    [5000., -1.5, -1.8], [6000., 4.3, 1.4], [6300., 6.0, 2.5],
    [8000., 12.6, 6.8], [9000., 13.9, 8.4], [10000., 13.9, 9.8],
    [11200., 13.0, 11.5], [12500., 12.3, 14.4], [14000., 18.4, 23.2],
    [16000., 40.2, 43.7], [18000., 73.2, np.nan]])

#: The 29 one-third-octave frequencies of ISO 226, in Hz.
FREQUENCIES = np.array([
    20., 25., 31.5, 40., 50., 63., 80., 100., 125., 160., 200., 250., 315.,
    400., 500., 630., 800., 1000., 1250., 1600., 2000., 2500., 3150., 4000.,
    5000., 6300., 8000., 10000., 12500.])

# ISO 226:2003, Table 1: exponent of loudness perception and magnitude of
# the linear transfer function normalized at 1 kHz. Not checked against
# the standard; see the note at the top.
_ALPHA = np.array([
    0.532, 0.506, 0.480, 0.455, 0.432, 0.409, 0.387, 0.367, 0.349, 0.330,
    0.315, 0.301, 0.288, 0.276, 0.267, 0.259, 0.253, 0.250, 0.246, 0.244,
    0.243, 0.243, 0.243, 0.242, 0.242, 0.245, 0.254, 0.271, 0.301])
_LU = np.array([
    -31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5,
    -3.1, -2.0, -1.1, -0.4, 0.0, 0.3, 0.5, 0.0, -2.7, -4.1, -1.0, 1.7,
    2.5, 1.2, -2.1, -7.1, -11.2, -10.7, -3.1])


def threshold(frequency, field='free'):
    """
    Reference threshold of hearing, in dB re 20 uPa (ISO 389-7:2005).

    Parameters (default), (type):
    ------------------------------

        * frequency (), (array-like):
            frequency in Hz, from 20 Hz to 18 kHz (16 kHz in a diffuse
            field). Between the frequencies of the table the threshold
            is interpolated on a logarithmic frequency axis, which is
            not in the standard;

        * field ('free'), (str):
            'free' for pure tones from the front in a free field, or
            'diffuse' for one-third-octave bands of noise in a diffuse
            field;

    Return (type):
    --------------

        * T (ndarray):
            threshold, nan outside the range of the table.
    """
    if field not in ('free', 'diffuse'):
        raise ValueError("'field' is 'free' or 'diffuse'.")
    column = _ISO389[:, 1 if field == 'free' else 2]
    known = np.isfinite(column)
    frequency = np.asarray(frequency, dtype=float)
    return np.interp(np.log(frequency), np.log(_ISO389[known, 0]),
                     column[known], left=np.nan, right=np.nan)


def _free_field_threshold():
    return threshold(FREQUENCIES)


def equal_loudness_contour(phon):
    """
    Normal equal-loudness-level contour for pure tones in a free field
    from the front (ISO 226:2003, Formula 1):

        L_p = (10 / alpha_f) lg(A_f) - L_U + 94

        A_f = 4.47e-3 (10^(0.025 L_N) - 1.15)
              + (0.4 x 10^((T_f + L_U) / 10 - 9))^alpha_f

    Parameters (default), (type):
    ------------------------------

        * phon (), (float):
            loudness level L_N, in phon. The standard gives the
            contours from 20 to 90 phon up to 4 kHz and from 20 to
            80 phon from 5 to 12.5 kHz; outside that the formula
            extrapolates;

    Return (type):
    --------------

        * frequency (ndarray):
            the 29 frequencies of `FREQUENCIES`, in Hz;

        * level (ndarray):
            sound pressure level of the contour at each one, in dB.
    """
    T = _free_field_threshold()
    A = 4.47e-3 * (10**(0.025 * phon) - 1.15) \
        + (0.4 * 10**((T + _LU) / 10 - 9))**_ALPHA
    return FREQUENCIES.copy(), 10 / _ALPHA * np.log10(A) - _LU + 94


def loudness_level(level, frequency):
    """
    Loudness level of a pure tone, in phon (ISO 226:2003, Formula 2):

        L_N = 40 lg(B_f) + 94

        B_f = (0.4 x 10^((L_p + L_U) / 10 - 9))^alpha_f
              - (0.4 x 10^((T_f + L_U) / 10 - 9))^alpha_f + 0.005135

    Parameters (default), (type):
    ------------------------------

        * level (), (float | array-like):
            sound pressure level of the tone, in dB;

        * frequency (), (float | array-like):
            its frequency, in Hz, one of the 29 of `FREQUENCIES`;

    Return (type):
    --------------

        * phon (ndarray):
            loudness level. nan below the threshold of hearing.
    """
    frequency = np.atleast_1d(np.asarray(frequency, dtype=float))
    index = np.array([np.argmin(np.abs(FREQUENCIES - f))
                      for f in frequency])
    if np.any(np.abs(FREQUENCIES[index] - frequency) > 1e-6 * frequency):
        raise ValueError("The frequency has to be one of the 29 of ISO 226, "
                         "in pytta.hearing.FREQUENCIES.")
    alpha, LU = _ALPHA[index], _LU[index]
    T = _free_field_threshold()[index]
    level = np.asarray(level, dtype=float)
    B = (0.4 * 10**((level + LU) / 10 - 9))**alpha \
        - (0.4 * 10**((T + LU) / 10 - 9))**alpha + 0.005135
    with np.errstate(invalid='ignore', divide='ignore'):
        phon = 40 * np.log10(B) + 94
    return np.where((B > 0) & (level >= T), phon, np.nan)


def phon_to_sone(phon):
    """
    Loudness in sone from the loudness level in phon:
    N = 2^((L_N - 40) / 10), so that 40 phon is 1 sone and 10 phon more
    is twice as loud. It holds from 40 phon up; below that the loudness
    falls faster than this rule says.
    """
    return 2**((np.asarray(phon, dtype=float) - 40) / 10)


def sone_to_phon(sone):
    """Loudness level in phon from the loudness in sone:
    L_N = 40 + 10 log2(N), for 1 sone and above."""
    return 40 + 10 * np.log2(np.asarray(sone, dtype=float))
