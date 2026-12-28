# -*- coding: utf-8 -*-
"""
Field measurement of sound insulation in buildings, ISO 16283.

The functions turn the levels measured in the source and receiving rooms,
by one-third octave band, into the quantities that ISO 717 rates:

    * airborne sound insulation, ISO 16283-1:2014: the level difference D,
      the standardized level difference DnT and the apparent sound
      reduction index R';
    * impact sound insulation with the tapping machine, ISO 16283-2: the
      normalized and the standardized impact sound pressure levels, L'n
      and L'nT;
    * sound insulation of facades, ISO 16283-3: the level differences
      D2m, D2m,nT and D2m,n with the outdoor microphone 2 m in front of
      the facade, and the apparent sound reduction indexes R'45 and
      R'tr,s with it on the test surface.

They cover the calculations of the standard: the energy average of the
levels, the correction for background noise, the low-frequency procedure
for rooms smaller than 25 m3, the combination of loudspeaker positions and
the conversion to octave bands. The choice of positions, distances and
averaging times is in the standard and is not checked here.

The clauses and formulas of Part 1 were read in BS EN ISO 16283-1:2014.
Those of Part 2 were read in the draft ISO/DIS 16283-2 (2013) and those
of Part 3 in the draft ISO/DIS 16283-3 (2014), so they should be checked
against the published standards. The rubber ball of Part 2 is not
covered.

Available functions:

    >>> pytta.iso16283.energy_average(levels)
    >>> pytta.iso16283.background_correction(Lsb, Lb)
    >>> pytta.iso16283.corner_level(cornerLevels)
    >>> pytta.iso16283.low_frequency_level(L, LCorner)
    >>> pytta.iso16283.absorption_area(volume, T)
    >>> pytta.iso16283.level_difference(L1, L2)
    >>> pytta.iso16283.standardized_level_difference(L1, L2, T)
    >>> pytta.iso16283.apparent_reduction_index(L1, L2, area, volume, T)
    >>> pytta.iso16283.combine_positions(values)
    >>> pytta.iso16283.to_octave(values)
    >>> pytta.iso16283.normalized_impact_level(Li, volume, T)
    >>> pytta.iso16283.standardized_impact_level(Li, T)
    >>> pytta.iso16283.facade_level_difference(L1, L2, T)
    >>> pytta.iso16283.facade_normalized_level_difference(L1, L2, volume, T)
    >>> pytta.iso16283.facade_reduction_index(L1s, L2, area, volume, T)
"""

import numpy as np


__all__ = ['energy_average', 'background_correction', 'corner_level',
           'low_frequency_level', 'absorption_area', 'level_difference',
           'standardized_level_difference', 'apparent_reduction_index',
           'combine_positions', 'to_octave', 'normalized_impact_level',
           'standardized_impact_level', 'facade_level_difference',
           'facade_normalized_level_difference', 'facade_reduction_index']


def _one_decimal(values):
    # "XX,XYZZZ is rounded to XX,X if Y is less than 5 and to XX,X + 0,1 if
    # Y is equal to or greater than 5" (9.2 and Clause 11).
    values = np.asarray(values, dtype=float)
    return np.floor(values * 10 + 0.5) / 10


def energy_average(levels, axis=0):
    """
    Energy-average sound pressure level of the positions in a room.

    ISO 16283-1:2014, Formula (9) for fixed microphone positions and
    Formula (11) for traverses or scans: L = 10 lg(1/n sum(10^(Li/10))).

    Parameters (default), (type):
    ------------------------------

        * levels (), (array-like):
            levels in dB, e.g. (positions, bands);

        * axis (0), (int):
            axis of the positions;

    Return (type):
    --------------

        * L (ndarray):
            energy-average level of each band, in dB.
    """
    levels = np.asarray(levels, dtype=float)
    return 10 * np.log10(np.mean(10**(levels / 10), axis=axis))


def background_correction(Lsb, Lb):
    """
    Correction of the signal level for the background noise.

    ISO 16283-1:2014, 9.2, with both levels reduced to one decimal place
    first. By the difference Lsb - Lb:

        * 10 dB or more: no correction;
        * above 6 dB and below 10 dB: L = 10 lg(10^(Lsb/10) - 10^(Lb/10)),
          Formula (14);
        * 6 dB or less: L = Lsb - 1,3 dB, and the value is at the limit of
          the measurement, which the report has to state.

    Parameters (default), (type):
    ------------------------------

        * Lsb (), (array-like):
            level of signal and background noise combined, in dB;

        * Lb (), (array-like):
            background noise level, in dB;

    Return (type):
    --------------

        * L (ndarray):
            corrected signal level, in dB;

        * atLimit (ndarray of bool):
            True where the 1,3 dB correction was used.
    """
    Lsb, Lb = np.broadcast_arrays(_one_decimal(Lsb), _one_decimal(Lb))
    difference = np.round(Lsb - Lb, 1)
    atLimit = difference <= 6
    L = np.array(Lsb, dtype=float)
    between = (difference > 6) & (difference < 10)
    L[between] = 10 * np.log10(10**(Lsb[between] / 10)
                               - 10**(Lb[between] / 10))
    L[atLimit] = Lsb[atLimit] - 1.3
    return L, atLimit


def corner_level(cornerLevels):
    """
    Corner sound pressure level of the low-frequency procedure.

    ISO 16283-1:2014, 8.4: for each loudspeaker position the highest level
    among the measured corners is taken, band by band, and the positions
    are energy-averaged, Formula (12). With loudspeakers operated at the
    same time there is one set of corners, and the result is its highest
    level.

    Parameters (default), (type):
    ------------------------------

        * cornerLevels (), (array-like):
            levels in dB, (loudspeaker positions, corners, bands) or
            (corners, bands) for one set of corners;

    Return (type):
    --------------

        * LCorner (ndarray):
            corner level of each band, in dB.
    """
    cornerLevels = np.asarray(cornerLevels, dtype=float)
    if cornerLevels.ndim < 3:
        return np.max(cornerLevels, axis=0)
    return energy_average(np.max(cornerLevels, axis=1), axis=0)


def low_frequency_level(L, LCorner):
    """
    Low-frequency energy-average sound pressure level.

    ISO 16283-1:2014, Formula (13), for the 50 Hz, 63 Hz and 80 Hz bands
    in a room smaller than 25 m3:
    LLF = 10 lg((10^(0,1 LCorner) + 2 10^(0,1 L)) / 3).

    Parameters (default), (type):
    ------------------------------

        * L (), (array-like):
            energy-average level of the default procedure, in dB;

        * LCorner (), (array-like):
            corner level, in dB, from `corner_level`;

    Return (type):
    --------------

        * LLF (ndarray):
            low-frequency energy-average level, in dB.
    """
    L, LCorner = np.asarray(L, dtype=float), np.asarray(LCorner, dtype=float)
    return 10 * np.log10((10**(LCorner / 10) + 2 * 10**(L / 10)) / 3)


def absorption_area(volume, T):
    """
    Equivalent absorption area of the receiving room, in m2, by Sabine's
    formula as the standard writes it: A = 0,16 V / T (ISO 16283-1:2014,
    Formula 5), with the volume in m3 and the reverberation time in s.
    """
    return 0.16 * volume / np.asarray(T, dtype=float)


def level_difference(L1, L2):
    """
    Level difference D = L1 - L2 (ISO 16283-1:2014, Formula 1), with the
    energy-average levels of the source and receiving rooms, in dB.
    """
    return np.asarray(L1, dtype=float) - np.asarray(L2, dtype=float)


def standardized_level_difference(L1, L2, T, T0=0.5):
    """
    Standardized level difference DnT = D + 10 lg(T / T0).

    ISO 16283-1:2014, Formula (2).

    Parameters (default), (type):
    ------------------------------

        * L1, L2 (), (array-like):
            energy-average levels in the source and receiving rooms, in
            dB, the second one corrected for background noise;

        * T (), (array-like):
            reverberation time in the receiving room, in s;

        * T0 (0.5), (float):
            reference reverberation time, 0,5 s for dwellings;

    Return (type):
    --------------

        * DnT (ndarray):
            standardized level difference of each band, in dB.
    """
    return level_difference(L1, L2) + 10 * np.log10(
        np.asarray(T, dtype=float) / T0)


def apparent_reduction_index(L1, L2, area, volume, T):
    """
    Apparent sound reduction index R' = D + 10 lg(S / A).

    ISO 16283-1:2014, Formula (4), with A from `absorption_area`.

    Parameters (default), (type):
    ------------------------------

        * L1, L2 (), (array-like):
            energy-average levels in the source and receiving rooms, in
            dB, the second one corrected for background noise;

        * area (), (float):
            area S of the common partition, in m2;

        * volume (), (float):
            volume of the receiving room, in m3;

        * T (), (array-like):
            reverberation time in the receiving room, in s;

    Return (type):
    --------------

        * R (ndarray):
            apparent sound reduction index of each band, in dB.
    """
    return level_difference(L1, L2) + 10 * np.log10(
        area / absorption_area(volume, T))


def combine_positions(values, axis=0):
    """
    Result of a single loudspeaker used in several positions.

    ISO 16283-1:2014, Formulas (6) and (7): DnT or R' is calculated for
    each loudspeaker position, and the positions are combined as
    -10 lg(1/m sum(10^(-Xj/10))).

    Parameters (default), (type):
    ------------------------------

        * values (), (array-like):
            DnT or R' in dB, e.g. (loudspeaker positions, bands);

        * axis (0), (int):
            axis of the loudspeaker positions;

    Return (type):
    --------------

        * combined (ndarray):
            DnT or R' of each band, in dB.
    """
    values = np.asarray(values, dtype=float)
    return -10 * np.log10(np.mean(10**(-values / 10), axis=axis))


def to_octave(values):
    """
    DnT or R' in octave bands from the one-third octave band values.

    ISO 16283-1:2014, Clause 11, Formulas (15) and (16): each octave is
    -10 lg(1/3 sum(10^(-Xn/10))) of its three one-third octave bands,
    reduced to one decimal place before use.

    Parameters (default), (type):
    ------------------------------

        * values (), (array-like):
            DnT or R' in dB, in a number of bands that is a multiple of
            three, starting at the lowest band of an octave (e.g. 100 Hz);

    Return (type):
    --------------

        * octave (ndarray):
            DnT or R' of each octave band, in dB.
    """
    values = _one_decimal(values)
    if values.ndim != 1 or values.size % 3:
        raise ValueError("'values' must hold three one-third octave bands "
                         "for each octave band.")
    return combine_positions(values.reshape(-1, 3), axis=1)


def normalized_impact_level(Li, volume, T, A0=10.):
    """
    Normalized impact sound pressure level L'n = Li + 10 lg(A / A0).

    ISO 16283-2, Equation (2), with the tapping machine as the source and
    A from `absorption_area`.

    Parameters (default), (type):
    ------------------------------

        * Li (), (array-like):
            energy-average impact sound pressure level in the receiving
            room, corrected for background noise, in dB;

        * volume (), (float):
            volume of the receiving room, in m3;

        * T (), (array-like):
            reverberation time in the receiving room, in s;

        * A0 (10.), (float):
            reference absorption area, 10 m2 for dwellings;

    Return (type):
    --------------

        * Ln (ndarray):
            normalized impact sound pressure level of each band, in dB.
    """
    return np.asarray(Li, dtype=float) + 10 * np.log10(
        absorption_area(volume, T) / A0)


def standardized_impact_level(Li, T, T0=0.5):
    """
    Standardized impact sound pressure level L'nT = Li - 10 lg(T / T0).

    ISO 16283-2, Equation (1), with the tapping machine as the source.

    Parameters (default), (type):
    ------------------------------

        * Li (), (array-like):
            energy-average impact sound pressure level in the receiving
            room, corrected for background noise, in dB;

        * T (), (array-like):
            reverberation time in the receiving room, in s;

        * T0 (0.5), (float):
            reference reverberation time, 0,5 s for dwellings;

    Return (type):
    --------------

        * LnT (ndarray):
            standardized impact sound pressure level of each band, in dB.
    """
    return np.asarray(Li, dtype=float) - 10 * np.log10(
        np.asarray(T, dtype=float) / T0)


def facade_level_difference(L1, L2, T=None, T0=0.5):
    """
    Level difference of a facade, with the outdoor microphone 2 m in
    front of it.

    D2m = L1,2m - L2 (ISO/DIS 16283-3, Formula 4), and with the
    reverberation time of the receiving room the standardized level
    difference D2m,nT = D2m + 10 lg(T / T0) (Formula 5). The results
    are written Dls,2m and Dls,2m,nT when the source is a loudspeaker,
    and Dtr,2m and Dtr,2m,nT when it is road traffic.

    Parameters (default), (type):
    ------------------------------

        * L1 (), (array-like):
            outdoor level 2 m in front of the facade, in dB;

        * L2 (), (array-like):
            energy-average level in the receiving room, corrected for
            background noise, in dB;

        * T (None), (array-like):
            reverberation time of the receiving room, in seconds. None
            gives D2m;

        * T0 (0.5), (float):
            reference reverberation time, 0,5 s for dwellings;

    Return (type):
    --------------

        * D (ndarray):
            D2m, or D2m,nT when `T` is given, in dB.
    """
    D = np.asarray(L1, dtype=float) - np.asarray(L2, dtype=float)
    if T is None:
        return D
    return D + 10 * np.log10(np.asarray(T, dtype=float) / T0)


def facade_normalized_level_difference(L1, L2, volume, T, A0=10.):
    """
    Normalized level difference of a facade,
    D2m,n = D2m - 10 lg(A / A0) (ISO/DIS 16283-3, Formula 6), with the
    equivalent absorption area A of the receiving room from
    `absorption_area` and A0 = 10 m2.

    Parameters (default), (type):
    ------------------------------

        * L1, L2 (), (array-like):
            as in `facade_level_difference`;

        * volume (), (float):
            volume of the receiving room, in m3;

        * T (), (array-like):
            reverberation time of the receiving room, in seconds;

        * A0 (10.), (float):
            reference absorption area, in m2;

    Return (type):
    --------------

        * D2mn (ndarray):
            normalized level difference of each band, in dB.
    """
    return facade_level_difference(L1, L2) - 10 * np.log10(
        absorption_area(volume, T) / A0)


def facade_reduction_index(L1s, L2, area, volume, T, source='loudspeaker'):
    """
    Apparent sound reduction index of a facade element, with the
    outdoor microphone on the test surface.

    With a loudspeaker at 45 degrees,
    R'45 = L1,s - L2 + 10 lg(S / A) - 1,5 dB (ISO/DIS 16283-3,
    Formula 2), for sound that arrives from one angle. With road
    traffic, R'tr,s = L1,s - L2 + 10 lg(S / A) - 3 dB (Formula 3), for
    sound that arrives from all angles.

    Parameters (default), (type):
    ------------------------------

        * L1s (), (array-like):
            average outdoor level on the test surface, in dB;

        * L2 (), (array-like):
            energy-average level in the receiving room, corrected for
            background noise, in dB;

        * area (), (float):
            area S of the test specimen, in m2;

        * volume (), (float):
            volume of the receiving room, in m3;

        * T (), (array-like):
            reverberation time of the receiving room, in seconds;

        * source ('loudspeaker'), (str):
            'loudspeaker' for R'45 or 'traffic' for R'tr,s;

    Return (type):
    --------------

        * R (ndarray):
            apparent sound reduction index of each band, in dB.
    """
    if source not in ('loudspeaker', 'traffic'):
        raise ValueError("'source' is 'loudspeaker' or 'traffic'.")
    term = 1.5 if source == 'loudspeaker' else 3.
    return np.asarray(L1s, dtype=float) - np.asarray(L2, dtype=float) \
        + 10 * np.log10(area / absorption_area(volume, T)) - term

