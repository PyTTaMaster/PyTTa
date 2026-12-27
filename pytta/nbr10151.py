# -*- coding: utf-8 -*-
"""
Assessment of noise in inhabited areas, ABNT NBR 10151:2000.

The Brazilian standard for community noise compares the corrected level of
the noise under assessment, Lc, with a criterion level, NCA, that depends
on the kind of area, on the period of the day and on whether the
measurement is outdoors or indoors:

    * Lc is the A-weighted equivalent level LAeq, with 5 dB(A) added for
      noise with tonal components. For impulsive noise it is the maximum
      level with Fast time weighting plus 5 dB(A) (5.4);
    * NCA comes from Table 1, with -10 dB(A) indoors with the window open
      and -15 dB(A) with the window closed, and is replaced by the level
      of the ambient noise, Lra, when that is higher (6.2).

The text was read in the edition of 2000. The standard was revised in 2019
with other methods for the tonal and impulsive character, and that text
was not at hand: this module is the edition of 2000, still named in many
municipal laws, and should not be reported as the edition in force.

Available functions:

    >>> pytta.nbr10151.AREAS
    >>> pytta.nbr10151.laeq_from_readings(levels)
    >>> pytta.nbr10151.corrected_level(LAeq, LAFmax, impulsive, tonal)
    >>> pytta.nbr10151.criterion_level(area, period, indoors, Lra)
    >>> pytta.nbr10151.assess(LAeq, area, period, ...)
"""

import numpy as np


__all__ = ['AREAS', 'laeq_from_readings', 'corrected_level',
           'criterion_level', 'assess']

#: Criterion level NCA outdoors, in dB(A), by day and by night (Table 1).
AREAS = {
    'rural': (40, 35),              # areas de sitios e fazendas
    'residential': (50, 45),        # estritamente residencial urbana,
                                    # hospitais ou escolas
    'mixed_residential': (55, 50),  # mista, predominantemente residencial
    'mixed_commercial': (60, 55),   # mista, comercial e administrativa
    'mixed_recreational': (65, 55),  # mista, com vocacao recreacional
    'industrial': (70, 60),         # predominantemente industrial
}

_INDOORS = {None: 0, 'open': -10, 'closed': -15}


def _whole(level):
    # 5.1: every measured level is taken to the nearest whole number.
    return float(np.floor(level + 0.5))


def laeq_from_readings(levels):
    """
    Equivalent level from readings of a sound level meter with no
    integration (Annex A): LAeq = 10 lg(1/n sum(10^(Li/10))), with the
    levels Li in dB(A) read with Fast time weighting every 5 s.
    """
    levels = np.asarray(levels, dtype=float)
    return float(10 * np.log10(np.mean(10**(levels / 10))))


def corrected_level(LAeq, LAFmax=None, impulsive=False, tonal=False):
    """
    Corrected level Lc of the noise under assessment (5.4).

        * no special character: Lc = LAeq (5.4.1);
        * impulsive or impact noise: Lc = LAFmax + 5 (5.4.2);
        * tonal components: Lc = LAeq + 5 (5.4.3);
        * both: the higher of the two (5.4.4).

    The measured levels are taken to the nearest whole number first
    (5.1).

    Parameters (default), (type):
    ------------------------------

        * LAeq (), (float):
            A-weighted equivalent level of the measurement, in dB(A);

        * LAFmax (None), (float):
            maximum A-weighted level with Fast time weighting, in dB(A),
            needed for impulsive noise;

        * impulsive (False), (bool):
            the noise has impulses shorter than 1 s that repeat at
            intervals longer than 1 s (3.2);

        * tonal (False), (bool):
            the noise has pure tones (3.3);

    Return (type):
    --------------

        * Lc (float):
            corrected level, in dB(A).
    """
    candidates = []
    if impulsive:
        if LAFmax is None:
            raise ValueError("Impulsive noise needs 'LAFmax'.")
        candidates.append(_whole(LAFmax) + 5)
    if tonal:
        candidates.append(_whole(LAeq) + 5)
    return max(candidates) if candidates else _whole(LAeq)


def criterion_level(area, period='day', indoors=None, Lra=None):
    """
    Criterion level NCA (6.2).

    Parameters (default), (type):
    ------------------------------

        * area (), (str):
            a key of `AREAS`: 'rural', 'residential' (strictly
            residential, hospitals or schools), 'mixed_residential',
            'mixed_commercial', 'mixed_recreational' or 'industrial';

        * period ('day'), (str):
            'day' or 'night'. The local authority sets the hours, with
            the night starting at 22 h at the latest and ending at 7 h at
            the earliest, or 9 h on Sundays and holidays (6.2.2);

        * indoors (None), (str):
            None for a measurement outdoors, 'open' for indoors with the
            window open (-10 dB(A)) and 'closed' with the window closed
            (-15 dB(A)) (6.2.3);

        * Lra (None), (float):
            level of the ambient noise, in dB(A): the LAeq at the same
            place and time without the source under assessment. When it
            is above the value of the table, with the indoor correction
            where it applies, it becomes the NCA (6.2.4);

    Return (type):
    --------------

        * NCA (float):
            criterion level, in dB(A).
    """
    if area not in AREAS:
        raise ValueError("'area' is one of %s." % sorted(AREAS))
    if period not in ('day', 'night'):
        raise ValueError("'period' is 'day' or 'night'.")
    if indoors not in _INDOORS:
        raise ValueError("'indoors' is None, 'open' or 'closed'.")
    NCA = float(AREAS[area][period == 'night'] + _INDOORS[indoors])
    if Lra is not None and _whole(Lra) > NCA:
        NCA = _whole(Lra)
    return NCA


def assess(LAeq, area, period='day', indoors=None, Lra=None, LAFmax=None,
           impulsive=False, tonal=False):
    """
    Compare the corrected level with the criterion level (6.1).

    The arguments are those of `corrected_level` and `criterion_level`.

    Return (type):
    --------------

        * result (dict):

            - 'Lc': corrected level, in dB(A);
            - 'NCA': criterion level, in dB(A);
            - 'excess': Lc - NCA, in dB(A);
            - 'complies': True when Lc is not above NCA.
    """
    Lc = corrected_level(LAeq, LAFmax, impulsive, tonal)
    NCA = criterion_level(area, period, indoors, Lra)
    return {'Lc': Lc, 'NCA': NCA, 'excess': Lc - NCA, 'complies': Lc <= NCA}
